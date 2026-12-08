"""
mouse_classifier_final.py

Detection of long-period disturbances ("mice") in broadband seismic records
with an ensemble of one-dimensional convolutional neural networks.

Commands
  cv       cross-validation by earthquake on a labelled data set
  train    train the final ensemble on all clean records and save it
  predict  apply a saved ensemble to a data set and write one row per record

Examples
  python mouse_classifier_final.py predict --data my_data.npz --model-dir models
  python mouse_classifier_final.py cv --data data.npz --table table.csv --paz paz.pkl --labels labels.csv

Requirements: numpy, scipy, pandas, torch, scikit-learn.
The commands cv and train also require realmouse_v02.py.
See README.md for the input format and the reference publication.
"""
import os
import sys
import json
import time
import pickle
import hashlib
import argparse
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from scipy import signal
from scipy.ndimage import uniform_filter1d
from sklearn.metrics import roc_auc_score

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

VERSION = "1.9"              # stored with each saved model and checked by predict

# =====================================================================
# Run settings
# =====================================================================
COMMAND = "predict"          # default command: "cv" | "train" | "predict"
N_MODELS = 5                 # number of networks in the ensemble
COMBINE = "mean"             # combination of the network scores: "mean" | "median"
NORM = "common"              # input normalization: "common" (same noise level for N, E, Z) | "per_component"
HARD_NEG_FRAC = 0.25         # fraction of examples without a disturbance that contain a tapered sinusoid
BIP_NEG_FRAC = 0.25          # fraction of examples without a disturbance that contain a two-sided pulse
TAG = "run"                  # name of the output folder, runs/<TAG>
DATA_FILE = os.path.join(HERE, "data", "dataset.npz")
MODEL_DIR = os.path.join(HERE, "models")
TABLE_FILE = os.path.join(HERE, "data", "disturbance_parameters.csv")
PAZ_FILE = os.path.join(HERE, "data", "record_paz.pkl")
LABELS_FILE = os.path.join(HERE, "data", "labels.csv")

# =====================================================================
# Fixed settings (used to produce the published results)
# =====================================================================
# --- Data quality ---
DEAD_RATIO = 0.02                 # a component is "dead" if its range is below 2% of the strongest component
EXCLUDE_STATIONS = ("HA.LAKA",)   # stations excluded entirely ("NETWORK.STATION")

# --- Input ---
LOWPASS_HZ = 0.1                  # low-pass corner (4th-order zero-phase Butterworth)
FS_LOW = 1.0                      # sampling rate after decimation (Hz)
NOISE_START_S = 10.0              # pre-event noise window starts here ...
NOISE_GAP_S = 10.0                # ... and ends this many seconds before the P arrival
TRIGGER_PRE_S = 90.0              # noise window for the P detection; reset from the data set (origin - 10 s)

# --- Synthetic disturbances ---
P_REAL = 0.7                      # fraction with parameters from real disturbances (others: wide ranges)
P_TYPE_II = 0.3                   # fraction of Mouse II (others: Mouse I)
D_MIN, D_MAX = 10.0, 2000.0       # range of the signal-to-noise ratio d
ORIGIN_S = 100.0                  # origin time from the start of the record; read from the data set
VPVS = 1.78                       # S arrival estimated as ORIGIN_S + VPVS * (P - ORIGIN_S)
REL_ONSET_JITTER_S = 2.0          # perturbation of the onset time (s)
LN_D_SIGMA = 0.5                  # perturbation of ln(d)
AZ_SIGMA_DEG = 15.0               # perturbation of the azimuth (deg)
INCL_SIGMA_DEG = 3.0              # perturbation of the inclination (deg)
WIDE_REL_ONSET = (0.0, 40.0)      # wide ranges: onset in s after the P arrival
WIDE_LOG10_D = (float(np.log10(D_MIN)), float(np.log10(D_MAX)))   # wide ranges: log-uniform d
WIDE_INCL = (-45.0, 45.0)         # wide ranges: inclination (deg)
END_MARGIN_S = 20.0               # minimum time between the onset and the end of the record (s)
DEFAULT_PAZ = SimpleNamespace(    # used only if the response of a record is missing
    poles=np.array([-0.03701 + 0.03701j, -0.03701 - 0.03701j, -251.3 + 0j], dtype=complex),
    zeros=np.array([0 + 0j, 0 + 0j, 0 + 0j], dtype=complex),
    gain=1.0, sensitivity=1.0)

# --- Training ---
BATCH_SIZE = 32
LR = 1e-3
EPOCHS = 35
TRAIN_SIZE = 2000        # examples per epoch
VAL_REPEATS = 5          # each validation record is used 5 times with different disturbances
VAL_EVENT_FRAC = 0.15    # fraction of training earthquakes kept for validation (epoch selection, calibration)
SEED = 42
MODEL_SEED_STEP = 1000   # network j of the ensemble: seed = SEED (+ fold) + j * MODEL_SEED_STEP

# --- Evaluation ---
CV_FOLDS = 5
CV_SEED = 7
REPORT_D = (6, 8, 10, 14, 20, 28, 40, 56, 80, 100, 140, 200)   # values of d for the sensitivity curve
TYPE_D = 20                           # d for Mouse I and Mouse II evaluated separately
CONTROL_D = (20, 200)                 # d for the signals that are not disturbances
BIPOLAR_PERIOD_S = (30.0, 120.0)      # two-sided pulse: one sine cycle with period in this range
SINE_PERIOD_S = (20.0, 100.0)         # continuous sinusoid over the whole record
LP3_PERIOD_S = (15.0, 60.0)           # tapered sinusoid: period
LP3_CYCLES = (2.0, 3.0)               # ... number of cycles (Hann taper)
LP3_DELAY_S = (0.0, 20.0)             # ... start after the P arrival
LP3_INCL = (20.0, 70.0)               # ... inclination (deg, random sign): strong vertical part
# control "bip3": two-sided pulse with the inclination of LP3_INCL
# control "bipg": Gaussian derivative, v(t) = -(t-tc)/s^2 exp(-(t-tc)^2/2s^2), s = T/2pi, T in BIPOLAR_PERIOD_S,
#                 tc = onset + 3s, zero outside [onset, onset + 6s], direction as for the disturbances
INJECT_SEED = 42
N_BOOT = 500             # bootstrap repetitions (by earthquake)
TARGET_TPR = 0.80        # recall at which the false-alarm rate is reported
CLEAN_FPR = 0.05         # false-alarm rate that defines the threshold
LP_STRONG_A = 10.0       # clean records with A >= 10 are reported separately (strong long-period signal)

DEVICE = ("mps" if torch.backends.mps.is_available()
          else "cuda" if torch.cuda.is_available() else "cpu")

CLEAN_SPLITS = ("train", "val", "test")
COMP = ("N", "E", "Z")


# =====================================================================
# Signal processing: P detection, low-pass filter, noise, network input
# =====================================================================
_SOS = {}


def lowpass(x, fs):
    """4th-order zero-phase Butterworth low-pass at LOWPASS_HZ, along the last axis."""
    if fs not in _SOS:
        _SOS[fs] = signal.butter(4, LOWPASS_HZ, btype="low", fs=fs, output="sos")
    return signal.sosfiltfilt(_SOS[fs], x, axis=-1)


def estimate_trigger(vel_counts, fs, pre_s=None):
    """
    P arrival (s) on Z: first time at which the smoothed (1 s) |velocity| exceeds 8 times the noise
    of the first pre_s seconds. If not found, ORIGIN_S is returned.
    """
    pre_s = TRIGGER_PRE_S if pre_s is None else pre_s
    xz = np.asarray(vel_counts[2], dtype=np.float64)
    n_pre = int(pre_s * fs)
    xz = xz - np.median(xz[:n_pre])
    env = uniform_filter1d(np.abs(xz), size=max(int(fs), 1))
    mad = 1.4826 * np.median(np.abs(xz[:n_pre]))
    sigma = max(mad, 1e-3 * np.abs(xz).max(), 1e-12)
    above = np.where(env[n_pre:] > 8 * sigma)[0]
    return (n_pre + above[0]) / fs if len(above) else ORIGIN_S


def lp_and_noise(vel_counts, fs, trig):
    """
    (3, T) raw counts -> (v_lp (3, T), sigma (3,)).
    Only the pre-event mean is removed (no detrend or high-pass, which would remove the disturbance).
    sigma = standard deviation of v_lp in [NOISE_START_S, trig - NOISE_GAP_S], per component.
    """
    v = np.asarray(vel_counts, dtype=np.float64)
    n0 = max(int((trig - 5.0) * fs), int(10 * fs))
    v = v - v[:, :n0].mean(axis=1, keepdims=True)
    v_lp = lowpass(v, fs)
    a0 = int(NOISE_START_S * fs)
    a1 = max(int((trig - NOISE_GAP_S) * fs), a0 + int(10 * fs))
    sigma = v_lp[:, a0:a1].std(axis=1)
    floor = 1e-9 * np.abs(v).max() + 1e-12                   # protection against zero noise
    return v_lp, np.maximum(sigma, floor)


def time_image(vel_counts, fs, trig):
    """
    (3, T) raw counts -> (3, T_low) float32, decimated to FS_LOW. Network input:
      NORM = "per_component":  arcsinh(v_LP,c / sigma_c)
      NORM = "common":         arcsinh(v_LP,c / median(sigma_N, sigma_E, sigma_Z))
    """
    v_lp, sigma = lp_and_noise(vel_counts, fs, trig)
    if NORM == "common":
        sigma = np.full(3, np.median(sigma))
    elif NORM != "per_component":
        raise ValueError(f'NORM = "{NORM}": must be "common" or "per_component".')
    q = max(int(round(fs / FS_LOW)), 1)
    return np.arcsinh(v_lp[:, ::q] / sigma[:, None]).astype(np.float32)


# =====================================================================
# Data
# =====================================================================
def load_dataset(path):
    global ORIGIN_S, TRIGGER_PRE_S
    d = np.load(path)
    ORIGIN_S = float(d["pre_event_seconds"])
    TRIGGER_PRE_S = ORIGIN_S - 10.0
    X = d["X_counts"].astype(np.float32)
    fs = float(d["fs"])
    data = dict(X=X, split=d["split"].astype(str), fs=fs, event_id=d["event_id"].astype(str),
                network=d["network"].astype(str), station=d["station"].astype(str))
    data["sta"] = np.char.add(np.char.add(data["network"], "."), data["station"])
    data["triggers"] = np.array([estimate_trigger(x, fs) for x in X])
    noise, A = np.zeros((len(X), 3)), np.zeros(len(X))
    for i in range(len(X)):
        v_lp, sig = lp_and_noise(X[i], fs, data["triggers"][i])
        noise[i] = sig
        A[i] = (np.abs(v_lp[:, int(data["triggers"][i] * fs):]).max(axis=1) / sig).max()
    data["noise"], data["A"] = noise, A                                                                         # (records, 3), (records,)

    ptp = np.ptp(X, axis=2)
    dead = ptp.min(axis=1) < DEAD_RATIO * np.maximum(ptp.max(axis=1), 1e-12)
    qc = np.full(len(X), "ok", dtype=object)
    qc[dead] = "dead_channel"
    qc[np.isin(data["sta"], EXCLUDE_STATIONS)] = "excluded_station"
    data["qc"] = qc.astype(str)

    h = hashlib.sha1("|".join(map(str, data["event_id"])).encode() + "|".join(map(str, data["station"])).encode())
    data["fingerprint"] = h.hexdigest()[:12]
    return data


def resolve_files(data_file, table_file, paz_file, labels_file=None):
    """Default paths next to the data set."""
    base = os.path.dirname(os.path.abspath(data_file))
    return (table_file or os.path.join(base, "runs", "mouse_table_v2", "mouse_table_v2.csv"),
            paz_file or os.path.join(base, "record_paz.pkl"),
            labels_file or os.path.join(base, "runs", "scan_v2", "scan_v2_labels.csv"))


def load_paz(path):
    if not os.path.exists(path):
        print(f"[!] {os.path.basename(path)} not found: DEFAULT_PAZ is used for all records.")
        return {}
    with open(path, "rb") as f:
        raw = pickle.load(f)
    return {int(i): SimpleNamespace(poles=np.asarray(p["poles"], dtype=complex), zeros=np.asarray(p["zeros"], dtype=complex),
                                    gain=float(p["gain"]), sensitivity=float(p["sensitivity"])) for i, p in raw.items()}


def unit_projection(az_deg, incl_deg):
    """Unit vector [N, E, Z] from azimuth and inclination."""
    phi, theta = np.radians(az_deg), np.radians(incl_deg)
    return np.array([np.cos(phi) * np.cos(theta), np.sin(phi) * np.cos(theta), np.sin(theta)])


def mouse_unit(paz, n, fs, onset, typ="I"):
    """
    Disturbance in velocity (counts, maximum 1) starting at onset, computed from the instrument response
    (realmouse_v02.synthetic_mice, which returns the shapes in the integrated record):
        typ = "I"  : response to a step in acceleration
        typ = "II" : response to a step in velocity
    """
    import realmouse_v02 as rm
    dt = 1.0 / fs
    _, m1, m2 = rm.synthetic_mice(paz.zeros, paz.poles, paz.gain, dt, (n - 1) * dt, onset)
    u = np.zeros(n)
    m = (m1 if typ == "I" else m2)[:n]
    u[:len(m)] = np.gradient(m, dt)
    return u / (np.abs(u).max() + 1e-30)


def d_index(u_lp, sigma, fs):
    """Signal-to-noise ratio d = sqrt(2B * dt * sum(u_LP^2)) / sigma, with B = LOWPASS_HZ."""
    return float(np.sqrt(2.0 * LOWPASS_HZ / fs * np.sum(np.asarray(u_lp) ** 2)) / sigma)


def load_table(path, data, paz):
    """
    Parameters of the real Mouse I disturbances (onset, azimuth, inclination, R_H) for the same data set.
    Two columns are added:
      d_real = d of the fitted disturbance on the stronger horizontal component,
               d_real = R_H * sqrt(2B * dt * sum(u_LP^2)) / max|u_LP|
      qc     = "ok" or the reason for excluding the record
    """
    t = pd.read_csv(path, dtype={"event_id": str})
    idx = t["index"].to_numpy(int)
    ok = (data["event_id"][idx] == t["event_id"].to_numpy(str)) & (data["sta"][idx] == t["station"].to_numpy(str))
    if not ok.all():
        raise ValueError(f"The table {os.path.basename(path)} does not match the data set ({(~ok).sum()} rows "
                         f"differ).")
    n, fs = data["X"].shape[2], data["fs"]
    d_real = np.full(len(t), np.nan)
    for j, (_, r) in enumerate(t.iterrows()):
        p = paz.get(int(r["index"]))
        if p is None:
            continue
        u_lp = lowpass(mouse_unit(p, n, fs, float(r["onset_s"]), "I"), fs)
        d_real[j] = float(r["R_H"]) * d_index(u_lp, 1.0, fs) / np.abs(u_lp).max()
    t["d_real"] = d_real
    t["qc"] = data["qc"][idx]
    return t


def load_labels(path, data):
    """
    Labels per record -> data["label"], data["mouse_type"], data["R_H"].
    Records with qc != ok in the labels file take that qc and are excluded.
    """
    t = pd.read_csv(path, dtype={"event_id": str}).set_index("index")
    N = len(data["X"])
    if len(t) != N or not np.array_equal(np.sort(t.index.to_numpy()), np.arange(N)):
        raise ValueError(f"The labels {os.path.basename(path)} have {len(t)} rows, the data set {N} records.")
    t = t.loc[np.arange(N)]
    ok = (data["event_id"] == t["event_id"].to_numpy(str)) & (data["sta"] == t["station"].to_numpy(str))
    if not ok.all():
        raise ValueError(f"The labels {os.path.basename(path)} do not match the data set ({(~ok).sum()} records "
                         f"differ).")
    data["label"] = t["label"].to_numpy(str)
    data["mouse_type"] = t["mouse_type"].fillna("").to_numpy(str)
    data["R_H"] = t["R_H"].to_numpy(float)
    sq = t["qc"].to_numpy(str)
    data["qc"] = np.where((data["qc"] == "ok") & (sq != "ok"), sq, data["qc"]).astype(str)


# =====================================================================
# Synthetic signals added to clean records
# =====================================================================
class RealMouseInjector:
    def __init__(self, table, paz_by_idx, data, exclude_events=(), p_real=None):
        t = table[(table["qc"] == "ok") & np.isfinite(table["d_real"])]
        t = t[~t["event_id"].isin(set(map(str, exclude_events)))]
        if len(t) == 0:
            raise ValueError("The parameter table is empty after filtering.")
        self.rel_onset = t["rel_onset_S_s"].to_numpy(float)                                                     # relative to S
        self.d = t["d_real"].to_numpy(float)
        self.az = t["azimuth_deg"].to_numpy(float)
        self.incl = t["inclination_deg"].to_numpy(float)
        self.n_table = len(t)
        self.paz, self.triggers, self.noise = paz_by_idx, data["triggers"], data["noise"]
        self.p_real = P_REAL if p_real is None else p_real
        self.n_fallback = 0

    def sample_params(self, rng, source=None, d=None):
        if source is None:
            source = "real" if rng.random() < self.p_real else "wide"
        if source == "real":
            k = int(rng.integers(self.n_table))
            rel = self.rel_onset[k] + rng.normal(0.0, REL_ONSET_JITTER_S)
            D = max(self.d[k] * np.exp(rng.normal(0.0, LN_D_SIGMA)), D_MIN)
            az = (self.az[k] + rng.normal(0.0, AZ_SIGMA_DEG)) % 360.0
            incl = float(np.clip(self.incl[k] + rng.normal(0.0, INCL_SIGMA_DEG), -90.0, 90.0))
        else:
            rel = rng.uniform(*WIDE_REL_ONSET)
            D = 10 ** rng.uniform(*WIDE_LOG10_D)
            az = rng.uniform(0.0, 360.0)
            incl = rng.uniform(*WIDE_INCL)
        if d is not None:
            D = d
        return float(rel), float(D), float(az), float(incl), source

    def inject(self, vel, idx, fs, rng, source=None, d=None, kind="mouse", typ=None):
        """
        vel: (3, T) raw counts of the record with global index idx. Returns (vel_injected, info).
        kind: "mouse" (disturbance, Mouse I or II) | "bipolar" (two-sided pulse, one sine cycle)
              | "sine" (continuous sinusoid) | "lp3" (tapered sinusoid, 2-3 cycles, strong vertical part)
              | "bip3" (two-sided pulse with strong vertical part; control only)
              | "bipg" (Gaussian derivative; control only).
              "lp3" and "bipolar" are also used for the training examples without a disturbance.
        typ:  "I" | "II" | None (random, P_TYPE_II for Mouse II)
        Onset: relative to S for parameters from real disturbances, relative to P otherwise; never before P.
        Amplitude: set so that the signal-to-noise ratio below 0.1 Hz equals d on the strongest component.
        """
        n = vel.shape[1]
        t = np.arange(n) / fs
        ev = float(self.triggers[idx])
        rel, D, az, incl, source = self.sample_params(rng, source, d)
        base = ORIGIN_S + VPVS * (ev - ORIGIN_S) if source == "real" else ev
        onset = float(np.clip(base + rel, ev, n / fs - END_MARGIN_S))         # never before the P arrival
        if kind == "mouse":
            if typ is None:
                typ = "II" if rng.random() < P_TYPE_II else "I"
            paz = self.paz.get(int(idx))
            if paz is None:
                paz = DEFAULT_PAZ
                self.n_fallback += 1
            unit = mouse_unit(paz, n, fs, onset, typ)
        elif kind in ("bipolar", "bip3"):
            period = rng.uniform(*BIPOLAR_PERIOD_S)
            unit = np.where((t >= onset) & (t <= onset + period), np.sin(2 * np.pi * (t - onset) / period), 0.0)
            if kind == "bip3":
                az, incl = rng.uniform(0.0, 360.0), rng.choice([-1.0, 1.0]) * rng.uniform(*LP3_INCL)
        elif kind == "bipg":
            s = rng.uniform(*BIPOLAR_PERIOD_S) / (2 * np.pi)
            tc = onset + 3.0 * s
            unit = np.where((t >= onset) & (t <= onset + 6.0 * s), -(t - tc) / s * np.exp(-0.5 * ((t - tc) / s) ** 2), 0.0)
        elif kind == "sine":
            period = rng.uniform(*SINE_PERIOD_S)
            unit = np.sin(2 * np.pi * t / period + rng.uniform(0.0, 2 * np.pi))
        elif kind == "lp3":
            period, ncyc = rng.uniform(*LP3_PERIOD_S), rng.uniform(*LP3_CYCLES)
            t0, dur = ev + rng.uniform(*LP3_DELAY_S), ncyc * period
            w = (t >= t0) & (t <= t0 + dur)
            unit = np.where(w, np.sin(2 * np.pi * (t - t0) / period) * (0.5 - 0.5 * np.cos(2 * np.pi * (t - t0) / dur)), 0.0)
            az, incl = rng.uniform(0.0, 360.0), rng.choice([-1.0, 1.0]) * rng.uniform(*LP3_INCL)
            onset = t0
        else:
            raise ValueError(kind)
        proj = unit_projection(az, incl)
        k = int(np.argmax(np.abs(proj)))
        a = D * self.noise[idx, k] / (abs(proj[k]) * d_index(lowpass(unit, fs), 1.0, fs) + 1e-30)
        return vel + a * proj[:, None] * unit[None, :], dict(source=source, onset_s=onset, d=D, kind=kind,
                                                               typ=typ if kind == "mouse" else "")


# =====================================================================
# Network (1D CNN on the low-pass-filtered velocity, three components)
# =====================================================================
class MouseClassifier(nn.Module):
    """
    Input (B, 3, T_low). Four convolutional blocks with dilation, so that the receptive field (~130 s)
    covers a whole disturbance, followed by global mean and max pooling and a fully connected head.
    No normalization of the input: its scale (in units of noise) is meaningful.
    """

    def __init__(self, in_ch=3):
        super().__init__()

        def block(cin, cout, dilation, pool):
            layers = [nn.Conv1d(cin, cout, 7, padding=3 * dilation, dilation=dilation), nn.BatchNorm1d(cout), nn.GELU()]
            if pool:
                layers.append(nn.MaxPool1d(2))
            return nn.Sequential(*layers)

        self.net = nn.Sequential(block(in_ch, 32, 1, False), block(32, 64, 1, True), block(64, 64, 2, True), block(64, 64, 4, False))
        self.head = nn.Sequential(nn.Linear(128, 32), nn.GELU(), nn.Dropout(0.3), nn.Linear(32, 1))

    def forward(self, x):                                   # (B, 3, T_low)
        s = self.net(x)
        feats = torch.cat([s.mean(dim=2), s.amax(dim=2)], dim=1)
        return self.head(feats).squeeze(-1)                 # logit


# =====================================================================
# Training examples
# =====================================================================
class MouseDataset(Dataset):
    """
    Training: random examples, half with a disturbance. Validation: deterministic and paired
    (each record with and without a disturbance). Background records: clean records only.
    """

    def __init__(self, data, idxs, is_train, seed, injector, inject_prob=0.5):
        self.data, self.idxs, self.is_train, self.seed = data, np.asarray(idxs), is_train, seed
        self.injector, self.inject_prob = injector, inject_prob
        self.rng = np.random.default_rng(seed)
        self.size = TRAIN_SIZE if is_train else 2 * len(self.idxs) * VAL_REPEATS

    def __len__(self):
        return self.size

    def __getitem__(self, i):
        if self.is_train:
            rng = self.rng
            gi = int(self.idxs[i % len(self.idxs)])
            has = bool(rng.random() < self.inject_prob)
        else:
            rng = np.random.default_rng([self.seed, i])
            gi = int(self.idxs[(i // 2) % len(self.idxs)])
            has = (i % 2 == 0)
        vel = self.data["X"][gi].copy()
        if has:
            vel, _ = self.injector.inject(vel, gi, self.data["fs"], rng)
        elif self.is_train:
            r = rng.random()
            if r < HARD_NEG_FRAC:
                vel, _ = self.injector.inject(vel, gi, self.data["fs"], rng, kind="lp3")       # tapered sinusoid, label 0
            elif r < HARD_NEG_FRAC + BIP_NEG_FRAC:
                vel, _ = self.injector.inject(vel, gi, self.data["fs"], rng, kind="bipolar")   # two-sided pulse, label 0
        x = time_image(vel, self.data["fs"], self.data["triggers"][gi])
        return torch.from_numpy(x), torch.tensor(float(has), dtype=torch.float32)


# =====================================================================
# Training
# =====================================================================
@torch.no_grad()
def eval_auc(model, loader):
    model.eval()
    lo, ys = [], []
    for x, y in loader:
        lo.append(model(x.to(DEVICE)).cpu())
        ys.append(y)
    return roc_auc_score(torch.cat(ys).numpy(), torch.cat(lo).numpy())


def split_train_val_events(data, pool_idx, seed):
    """Splits the training records into training and validation by earthquake."""
    ev = sorted(set(data["event_id"][pool_idx]))
    rng = np.random.default_rng(seed)
    n_val = max(1, int(round(VAL_EVENT_FRAC * len(ev)))) if len(ev) > 1 else 0
    val_ev = set(rng.choice(ev, size=n_val, replace=False)) if n_val else set()
    is_val = np.array([data["event_id"][i] in val_ev for i in pool_idx])
    return pool_idx[~is_val], pool_idx[is_val]


def train_model(data, tr_idx, va_idx, injector, seed, log):
    """Trains one network and returns (state_dict of the best epoch, best validation AUC)."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    train_ds = MouseDataset(data, tr_idx, True, seed, injector)
    tl = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True, num_workers=0)
    vl = None
    if len(va_idx):
        vds = MouseDataset(data, va_idx, False, seed + 1, injector)                              # computed once
        xs, ys = zip(*(vds[k] for k in range(len(vds))))
        vds = torch.utils.data.TensorDataset(torch.stack(xs), torch.stack(ys))
        vl = DataLoader(vds, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)
    model = MouseClassifier().to(DEVICE)
    opt = torch.optim.Adam(model.parameters(), lr=LR)
    crit = nn.BCEWithLogitsLoss()
    best, best_state = -1.0, None
    for ep in range(1, EPOCHS + 1):
        model.train()
        tot = 0.0
        for x, y in tl:
            x, y = x.to(DEVICE), y.to(DEVICE)
            opt.zero_grad()
            loss = crit(model(x), y)
            loss.backward()
            opt.step()
            tot += loss.item() * len(y)
        auc = eval_auc(model, vl) if vl is not None else float(ep)
        log(f"  epoch {ep:2d}/{EPOCHS}  train loss {tot / len(train_ds):.4f}  val AUC {auc:.4f}")
        if auc > best:
            best = auc
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    return best_state, best


@torch.no_grad()
def logits_for(model, vels, trigs, fs, batch=64):
    """List of (3, T) raw counts and their P arrivals -> logit per record."""
    model.eval()
    out = []
    for s in range(0, len(vels), batch):
        x = np.stack([time_image(v, fs, tr) for v, tr in zip(vels[s:s + batch], trigs[s:s + batch])])
        out.append(model(torch.from_numpy(x).to(DEVICE)).cpu().numpy().astype(np.float64))
    return np.concatenate(out) if out else np.zeros(0)


def calibration(model, data, va_idx):
    """
    Calibration on clean validation records not used for training:
    returns (median logit, 1.4826 * MAD, number of records), so that z = (logit - median) / scale.
    """
    if len(va_idx) < 5:
        return 0.0, 1.0, int(len(va_idx))
    lg = logits_for(model, [data["X"][i] for i in va_idx], data["triggers"][va_idx], data["fs"])
    med = float(np.median(lg))
    scale = float(max(1.4826 * np.median(np.abs(lg - med)), 1e-3))
    return med, scale, int(len(va_idx))


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-np.asarray(x, dtype=np.float64)))


def combine(zs, how=None):
    """zs: (records, N_MODELS) -> one score per record: median or mean of the networks."""
    how = COMBINE if how is None else how
    zs = np.asarray(zs, dtype=np.float64)
    if how == "median":
        return np.median(zs, axis=1)
    if how == "mean":
        return zs.mean(axis=1)
    raise ValueError(f'COMBINE = "{how}": must be "median" or "mean".')


def train_ensemble(data, tr_idx, va_idx, injector, base_seed, log):
    """Trains N_MODELS networks (same data, different seeds). Returns a list of (model, best_val_auc, med, scale)."""
    out = []
    for j in range(N_MODELS):
        seed = base_seed + j * MODEL_SEED_STEP
        log(f"   network {j + 1}/{N_MODELS} (seed {seed})")
        state, best = train_model(data, tr_idx, va_idx, injector, seed, log)
        model = MouseClassifier().to(DEVICE)
        model.load_state_dict(state)
        med, scale, n_cal = calibration(model, data, va_idx)
        out.append((model, best, med, scale))
    return out


# =====================================================================
# Evaluation
# =====================================================================
def score_records(model, data, clean_idx, cand_idx, injector, unc_idx=()):
    """
    Returns DataFrame(index, event_id, group, logit) with the groups:
      clean              clean records
      cand               records with a disturbance
      unc                uncertain records (reported separately)
      syn_real           synthetic disturbance with parameters from real disturbances
      syn_wide           synthetic disturbance with parameters from wide ranges
      syn_d<d>           synthetic disturbance with fixed d (sensitivity curve)
      syn_I_d<d>, syn_II_d<d>   the same, Mouse I or Mouse II only
      ctrl_<kind>_d<d>   signals that are not disturbances, with fixed d
    The synthetic signals are added to the same clean records.
    """
    X, fs, trig = data["X"], data["fs"], data["triggers"]
    rows = []

    def add(group, idxs, lg):
        rows.extend(dict(index=int(i), event_id=data["event_id"][i], group=group, logit=float(v)) for i, v in zip(idxs, lg))

    add("clean", clean_idx, logits_for(model, [X[i] for i in clean_idx], trig[clean_idx], fs))
    if len(cand_idx):
        add("cand", cand_idx, logits_for(model, [X[i] for i in cand_idx], trig[cand_idx], fs))
    unc_idx = np.asarray(unc_idx, dtype=int)
    if len(unc_idx):
        add("unc", unc_idx, logits_for(model, [X[i] for i in unc_idx], trig[unc_idx], fs))
    variants = [("syn_real", dict(source="real")), ("syn_wide", dict(source="wide"))]
    variants += [(f"syn_d{d}", dict(source="real", d=float(d))) for d in REPORT_D]
    variants += [(f"syn_{ty}_d{TYPE_D}", dict(source="real", d=float(TYPE_D), typ=ty)) for ty in ("I", "II")]
    for kind in ("bipolar", "bipg", "sine", "lp3", "bip3"):
        variants += [(f"ctrl_{kind}_d{d}", dict(source="real", d=float(d), kind=kind)) for d in CONTROL_D]
    for name, kw in variants:
        vels = [injector.inject(X[i].copy(), int(i), fs, np.random.default_rng([INJECT_SEED, int(i)]), **kw)[0] for i in clean_idx]
        add(name, clean_idx, logits_for(model, vels, trig[clean_idx], fs))
    return pd.DataFrame(rows)


def _auc(neg, pos):
    if len(neg) < 2 or len(pos) < 2:
        return float("nan")
    return roc_auc_score([0] * len(neg) + [1] * len(pos), np.concatenate([neg, pos]))


def _fpr_at_tpr(neg, pos, tpr):
    if len(neg) == 0 or len(pos) == 0:
        return float("nan")
    return float(np.mean(neg >= np.quantile(pos, 1.0 - tpr)))


def bootstrap(neg_df, pos_df, col, n_boot, seed=0):
    """Bootstrap by earthquake. Returns (auc, ci), (fpr, ci)."""
    neg, pos = neg_df[col].to_numpy(), pos_df[col].to_numpy()
    auc0, fpr0 = _auc(neg, pos), _fpr_at_tpr(neg, pos, TARGET_TPR)
    evs = sorted(set(neg_df["event_id"]) | set(pos_df["event_id"]))
    ng = {e: g[col].to_numpy() for e, g in neg_df.groupby("event_id")}
    pg = {e: g[col].to_numpy() for e, g in pos_df.groupby("event_id")}
    rng = np.random.default_rng(seed)
    aucs, fprs = [], []
    for _ in range(n_boot):
        pick = rng.choice(len(evs), size=len(evs), replace=True)
        nn_ = [ng[evs[k]] for k in pick if evs[k] in ng]
        pp_ = [pg[evs[k]] for k in pick if evs[k] in pg]
        if not nn_ or not pp_:
            continue
        n_, p_ = np.concatenate(nn_), np.concatenate(pp_)
        aucs.append(_auc(n_, p_))
        fprs.append(_fpr_at_tpr(n_, p_, TARGET_TPR))
    ci = lambda v: (np.nanpercentile(v, 2.5), np.nanpercentile(v, 97.5)) if len(v) else (float("nan"), float("nan"))
    return (auc0, ci(aucs)), (fpr0, ci(fprs))


def make_report(df, n_boot=None):
    """
    df: columns index, event_id, group, logit, z, A.
    Main score: mean logit of the networks. The calibrated z is given for comparison.
    """
    n_boot = N_BOOT if n_boot is None else n_boot
    clean = df[df.group == "clean"]
    thr_z = float(np.quantile(clean["z"], 1.0 - CLEAN_FPR))
    thr_l = float(np.quantile(clean["logit"], 1.0 - CLEAN_FPR))
    L = []
    L.append(f"Clean records: {len(clean)}  (earthquakes: {clean['event_id'].nunique()})")
    L.append(f"Clean records with logit >= 0 (p >= 0.5): {np.mean(clean['logit'] >= 0):.1%}")
    L.append(f"Threshold for a false-alarm rate of {CLEAN_FPR:.0%}:  logit >= {thr_l:.2f} (p >= {sigmoid(thr_l):.4f})  |  "
             f"for comparison: z >= {thr_z:.2f}")
    if "A" in clean:
        quiet, lp = clean[clean["A"] < LP_STRONG_A], clean[clean["A"] >= LP_STRONG_A]
        L.append(f"  of which  weak long-period signal (A < {LP_STRONG_A:g}): {len(quiet)}, flagged {np.mean(quiet['logit'] >= thr_l):.1%}  |  "
                 f"strong long-period signal (A >= {LP_STRONG_A:g}): {len(lp)}, flagged {np.mean(lp['logit'] >= thr_l):.1%}")
        pf = clean.groupby("fold")["logit"].quantile(1.0 - CLEAN_FPR) if "fold" in clean else None
        if pf is not None and len(pf) > 1:
            L.append(f"  threshold per fold (logit): {', '.join(f'{v:.2f}' for v in pf.to_numpy())}")
    L.append("")
    head = (f"{'group':<26}{'n':>5}  {'recall@FPR5% (logit)':>21}  {'(z)':>7}  {'AUC logit [95% CI]':>22}  "
            f"{'AUC z':>6}  {'FPR@TPR' + str(int(TARGET_TPR * 100)) + '% [95% CI]':>24}")

    def line(name, pos):
        (a, (alo, ahi)), (fp, (flo, fhi)) = bootstrap(clean, pos, "logit", n_boot)
        a_z = _auc(clean["z"].to_numpy(), pos["z"].to_numpy())
        return (f"{name:<26}{len(pos):>5}  {np.mean(pos['logit'] >= thr_l):>21.1%}  {np.mean(pos['z'] >= thr_z):>7.1%}  "
                f"{a:>6.3f} [{alo:.3f}, {ahi:.3f}]  {a_z:>6.3f}  {fp:>8.1%} [{flo:.1%}, {fhi:.1%}]")

    L.append("REAL DISTURBANCES")
    L.append(head)
    cand = df[df.group == "cand"]
    if len(cand):
        L.append(line("all", cand))
        if "mouse_type" in cand:
            for ty in ("I", "II"):
                sub = cand[cand["mouse_type"] == ty]
                if len(sub) > 1:
                    L.append(line(f"Mouse {ty}", sub))
    unc = df[df.group == "unc"]
    if len(unc):
        L.append(f"Uncertain (not in the main result): {len(unc)} records, flagged {np.mean(unc['logit'] >= thr_l):.1%}")
    L.append("")
    L.append("SYNTHETIC DISTURBANCES (added to the same clean records)")
    L.append(head)
    for g, name in [("syn_real", "real parameters"), ("syn_wide", "wide ranges")] + \
                   [(f"syn_d{d}", f"fixed d = {d}") for d in REPORT_D] + \
                   [(f"syn_{ty}_d{TYPE_D}", f"Mouse {ty} only, d = {TYPE_D}") for ty in ("I", "II")]:
        pos = df[df.group == g]
        if len(pos):
            L.append(line(name, pos))
    L.append("")
    L.append("SIGNALS THAT ARE NOT DISTURBANCES (the rate should remain close to the 5% of the clean records)")
    L.append(f"{'signal':<30}{'n':>5}  {'flagged (logit)':>19}  {'(z)':>7}")
    for kind, name in (("bipolar", "two-sided pulse*"), ("bipg", "Gaussian derivative"), ("sine", "continuous sinusoid"),
                       ("lp3", "tapered sinusoid*"), ("bip3", "two-sided pulse, strong Z")):
        for r in CONTROL_D:
            pos = df[df.group == f"ctrl_{kind}_d{r}"]
            if len(pos):
                L.append(f"{name + f', d = {r}':<30}{len(pos):>5}  {np.mean(pos['logit'] >= thr_l):>19.1%}  {np.mean(pos['z'] >= thr_z):>7.1%}")
    L.append("")
    L.append("* also used for the training examples without a disturbance (HARD_NEG_FRAC, BIP_NEG_FRAC). "
             "Not used in training: Gaussian derivative, two-sided pulse with strong Z, continuous sinusoid.")
    L.append("logit = mean logit of the networks (main score). z = calibrated logit (for comparison only). "
             "d = sqrt(2B*dt*sum(u_LP^2)) / sigma, sigma = pre-event noise below 0.1 Hz. "
             "A = max|velocity below 0.1 Hz after P| / sigma, on the strongest component.")
    return "\n".join(L), thr_z, thr_l


def key_numbers(df, col):
    """Main numbers for one score (column col), with its own threshold at a false-alarm rate of 5%."""
    clean = df[df.group == "clean"][col].to_numpy()
    thr = np.quantile(clean, 1.0 - CLEAN_FPR)
    cand = df[df.group == "cand"]
    g = lambda name: df[df.group == name][col].to_numpy()
    rate = lambda v: np.mean(v >= thr) if len(v) else np.nan
    sub = lambda ty: cand[cand["mouse_type"] == ty][col].to_numpy() if "mouse_type" in cand else np.zeros(0)
    return dict(rec_all=rate(cand[col].to_numpy()), auc_all=_auc(clean, cand[col].to_numpy()),
                rec_I=rate(sub("I")), rec_II=rate(sub("II")), unc=rate(g("unc")),
                syn20=rate(g("syn_d20")), bip200=rate(g("ctrl_bipolar_d200")), bg200=rate(g("ctrl_bipg_d200")), lp200=rate(g("ctrl_lp3_d200")),
                b3_20=rate(g("ctrl_bip3_d20")), b3_200=rate(g("ctrl_bip3_d200")))


def compare_table(df, n_models):
    """Combined score and each network separately, with the same main numbers."""
    rows = [("mean logit", "logit"), ("median z", "z_median"), ("mean z", "z_mean")] + \
           [(f"network {j + 1} alone", f"z_m{j}") for j in range(n_models)]
    L = ["COMPARISON: combined score and each network separately (threshold at a false-alarm rate of 5% for each)",
         f"{'score':<22}{'all':>8}{'AUC':>7}{'Mouse I':>9}{'Mouse II':>10}{'uncert.':>9}"
         f"{'syn. d=20':>12}{'pulse* d=200':>13}{'Gauss d=200':>13}{'taper* d=200':>14}{'pulseZ d=20':>13}{'pulseZ d=200':>14}"]
    for name, col in rows:
        k = key_numbers(df, col)
        L.append(f"{name:<22}{k['rec_all']:>8.1%}{k['auc_all']:>7.3f}{k['rec_I']:>9.1%}{k['rec_II']:>10.1%}{k['unc']:>9.1%}"
                 f"{k['syn20']:>12.1%}{k['bip200']:>13.1%}{k['bg200']:>13.1%}{k['lp200']:>14.1%}{k['b3_20']:>13.1%}{k['b3_200']:>14.1%}")
    return "\n".join(L)


# =====================================================================
# Commands
# =====================================================================
def make_logger(run_dir):
    path = os.path.join(run_dir, "log.txt")

    def log(msg):
        print(msg, flush=True)
        with open(path, "a") as f:
            f.write(msg + "\n")
    return log


def setup(data_file, table_file, paz_file, labels_file, log):
    data = load_dataset(data_file)
    tpath, ppath, lpath = resolve_files(data_file, table_file, paz_file, labels_file)
    paz = load_paz(ppath)
    load_labels(lpath, data)
    table = load_table(tpath, data, paz)
    lab = pd.Series(data["label"]).value_counts().to_dict()
    qc = pd.Series(data["qc"]).value_counts().to_dict()
    log(f"Data set: {os.path.basename(data_file)} | fingerprint {data['fingerprint']} | records {len(data['X'])}")
    log(f"Labels: {lab}  <- {os.path.relpath(lpath, HERE)}")
    log(f"Data quality: {qc}  (excluded: dead component < {DEAD_RATIO:.0%}, stations {list(EXCLUDE_STATIONS)}, qc of the labels)")
    use = table[(table["qc"] == "ok") & np.isfinite(table["d_real"])]
    q = use["d_real"].quantile([0.1, 0.5, 0.9]).to_numpy()
    log(f"Parameter table: {len(table)} Mouse I disturbances | used: {len(use)} | d (10/50/90%): "
        f"{q[0]:.0f} / {q[1]:.0f} / {q[2]:.0f}  <- {os.path.relpath(tpath, HERE)}")
    log(f"Synthetic: Mouse II {P_TYPE_II:.0%} | wide-range d {D_MIN:g}-{D_MAX:g} | responses for {len(paz)} records | device: {DEVICE}")
    return data, table, paz


def usable(data, mask):
    return np.where(mask & (data["qc"] == "ok"))[0]


def cmd_cv(a):
    run_dir = os.path.join(HERE, "runs", a.tag)
    os.makedirs(run_dir, exist_ok=True)
    log = make_logger(run_dir)
    log(f"=== CV | mouse_classifier v{VERSION} | tag={a.tag} | {time.strftime('%Y-%m-%d %H:%M')} ===")
    log(f"Ensemble: {N_MODELS} networks per fold | combination of z: {COMBINE} | normalization: {NORM} | "
        f"examples with tapered sinusoid: {HARD_NEG_FRAC:.0%} | with two-sided pulse: {BIP_NEG_FRAC:.0%}")
    data, table, paz = setup(a.data, a.table, a.paz, a.labels, log)
    lab, evid = data["label"], data["event_id"]
    clean = usable(data, lab == "clean")
    mouse = usable(data, lab == "mouse")
    unc = usable(data, lab == "uncertain")
    n_excl = int(np.isin(lab, ("clean", "mouse", "uncertain")).sum() - len(clean) - len(mouse) - len(unc))
    log(f"Clean: {len(clean)} | disturbed: {len(mouse)} | uncertain (reported only): {len(unc)} | excluded for quality: {n_excl}")

    events = sorted(set(evid[clean]) | set(evid[mouse]) | set(evid[unc]))
    perm = np.random.default_rng(CV_SEED).permutation(len(events))
    fold_of = {events[j]: int(k % CV_FOLDS) for k, j in enumerate(perm)}
    all_rows = []
    for k in range(CV_FOLDS):
        pred_path = os.path.join(run_dir, f"cv_fold{k}.csv")
        if os.path.exists(pred_path):
            log(f"-- fold {k + 1}/{CV_FOLDS}: already done, skipped (delete {os.path.basename(pred_path)} to repeat)")
            all_rows.append(pd.read_csv(pred_path, dtype={"event_id": str}))
            continue
        test_ev = {e for e in events if fold_of[e] == k}
        pool = clean[[evid[i] not in test_ev for i in clean]]
        tr, va = split_train_val_events(data, pool, SEED + k)
        inj = RealMouseInjector(table, paz, data, exclude_events=test_ev)
        log(f"-- fold {k + 1}/{CV_FOLDS}: train {len(tr)} | val {len(va)} | test earthquakes {len(test_ev)} | table parameters {inj.n_table}")
        t0 = time.time()
        ens = train_ensemble(data, tr, va, inj, SEED + k, log)
        test_clean = clean[[evid[i] in test_ev for i in clean]]
        test_mouse = mouse[[evid[i] in test_ev for i in mouse]]
        test_unc = unc[[evid[i] in test_ev for i in unc]]
        df, logits, zs = None, [], []
        for j, (model, best, med, scale) in enumerate(ens):
            d_j = score_records(model, data, test_clean, test_mouse, inj, test_unc)                             # same records and signals for all networks
            if df is None:
                df = d_j[["index", "event_id", "group"]].copy()
            logits.append(d_j["logit"].to_numpy())
            zs.append((d_j["logit"].to_numpy() - med) / scale)
            df[f"z_m{j}"] = zs[-1]
        zs = np.stack(zs, axis=1)
        df["logit"] = np.mean(logits, axis=0)                 # mean logit of the networks (main score)
        df["z_median"], df["z_mean"] = combine(zs, "median"), combine(zs, "mean")
        df["z"] = df["z_median"] if COMBINE == "median" else df["z_mean"]
        df["p"] = sigmoid(df["logit"])
        df["fold"] = k
        df.to_csv(pred_path, index=False)
        all_rows.append(df)
        log(f"   fold {k + 1}: val AUC per network {', '.join(f'{e[1]:.3f}' for e in ens)} | "
            f"clean {len(test_clean)}, disturbed {len(test_mouse)}, uncertain {len(test_unc)} | {(time.time() - t0) / 60:.1f} min | default response used: {inj.n_fallback}")
    df = pd.concat(all_rows, ignore_index=True)
    is_real = df["group"].isin(["cand", "unc"])
    df["mouse_type"] = np.where(is_real, data["mouse_type"][df["index"].to_numpy()], "")
    df["R_H"] = np.where(is_real, data["R_H"][df["index"].to_numpy()], np.nan)
    df["A"] = data["A"][df["index"].to_numpy()]                       # long-period signal of the record (without added signal)
    df.to_csv(os.path.join(run_dir, "cv_predictions.csv"), index=False)
    report, thr_z, thr_l = make_report(df)
    report = (f"Ensemble of {N_MODELS} networks | main score: mean logit (z with {COMBINE} for comparison only) | "
              f"normalization: {'common for the three components' if NORM == 'common' else 'per component'} | "
              f"examples with tapered sinusoid: {HARD_NEG_FRAC:.0%} | with two-sided pulse: {BIP_NEG_FRAC:.0%}\n"
              + report + "\n\n" + compare_table(df, N_MODELS))
    log("\n" + "=" * 20 + " CV REPORT (all predictions are out of sample) " + "=" * 20)
    log(report)
    with open(os.path.join(run_dir, "cv_report.txt"), "w", encoding="utf-8") as f:
        f.write(report + "\n")
    log(f"\nSaved: cv_predictions.csv, cv_report.txt, log.txt  ->  {run_dir}")


def cmd_train(a):
    run_dir = os.path.join(HERE, "runs", a.tag)
    os.makedirs(run_dir, exist_ok=True)
    log = make_logger(run_dir)
    log(f"=== TRAIN | mouse_classifier v{VERSION} | tag={a.tag} | {time.strftime('%Y-%m-%d %H:%M')} ===")
    data, table, paz = setup(a.data, a.table, a.paz, a.labels, log)
    clean = usable(data, data["label"] == "clean")
    tr, va = split_train_val_events(data, clean, SEED)
    inj = RealMouseInjector(table, paz, data)
    log(f"Training on {len(clean)} clean records (train {len(tr)} | val {len(va)} for epoch selection and calibration) | table parameters {inj.n_table}")
    ens = train_ensemble(data, tr, va, inj, SEED, log)
    for j, (model, best, med, scale) in enumerate(ens):
        torch.save(model.state_dict(), os.path.join(run_dir, f"model_{j}.pt"))
        log(f"Network {j + 1}: val AUC {best:.4f} | calibration: median logit {med:.2f}, scale {scale:.2f}")
    n_cal = int(len(va))
    thr_z, thr_l = None, None
    cvp = os.path.join(run_dir, "cv_predictions.csv")
    if os.path.exists(cvp):
        c = pd.read_csv(cvp)
        col = "z_median" if COMBINE == "median" else "z_mean"
        thr_z = float(np.quantile(c[c.group == "clean"][col], 1.0 - CLEAN_FPR))
        thr_l = float(np.quantile(c[c.group == "clean"]["logit"], 1.0 - CLEAN_FPR))
        log(f"Threshold for a false-alarm rate of {CLEAN_FPR:.0%} from the cross-validation: logit >= {thr_l:.2f} (main)  |  z >= {thr_z:.2f} (comparison)")
    else:
        log("[!] No cv_predictions.csv in this folder: no threshold is saved. Run cv first.")
    cfg = dict(version=VERSION, tag=a.tag, trained=time.strftime("%Y-%m-%d %H:%M"), n_models=N_MODELS, combine=COMBINE, norm=NORM, hard_neg_frac=HARD_NEG_FRAC, bip_neg_frac=BIP_NEG_FRAC,
               best_val_auc=[e[1] for e in ens], data_file=os.path.basename(a.data), fingerprint=data["fingerprint"],
               n_clean=int(len(clean)), calib_median_logit=[e[2] for e in ens], calib_scale_logit=[e[3] for e in ens],
               calib_n=n_cal, threshold_z_fpr5_cv=thr_z, threshold_logit_fpr5_cv=thr_l, score="logit", fs=data["fs"],
               frozen=dict(LOWPASS_HZ=LOWPASS_HZ, FS_LOW=FS_LOW, NOISE_START_S=NOISE_START_S, NOISE_GAP_S=NOISE_GAP_S,
                           DEAD_RATIO=DEAD_RATIO, EXCLUDE_STATIONS=list(EXCLUDE_STATIONS), P_REAL=P_REAL, P_TYPE_II=P_TYPE_II,
                           D_MIN=D_MIN, D_MAX=D_MAX, ORIGIN_S=ORIGIN_S, VPVS=VPVS, LN_D_SIGMA=LN_D_SIGMA,
                           WIDE_REL_ONSET=WIDE_REL_ONSET, WIDE_LOG10_D=WIDE_LOG10_D, WIDE_INCL=WIDE_INCL,
                           EPOCHS=EPOCHS, LR=LR, TRAIN_SIZE=TRAIN_SIZE, BATCH_SIZE=BATCH_SIZE, SEED=SEED))
    with open(os.path.join(run_dir, "config.json"), "w") as f:
        json.dump(cfg, f, indent=2)
    log(f"Saved model_0..{N_MODELS - 1}.pt and config.json -> {run_dir}")


def cmd_predict(a):
    global NORM
    mdir = a.model_dir
    with open(os.path.join(mdir, "config.json")) as f:
        cfg = json.load(f)
    NORM = cfg.get("norm", "per_component")               # the normalization is defined by the model
    if cfg["version"] != VERSION:
        print(f"[!] The model is from version {cfg['version']}, the script is version {VERSION}.")
    models = []
    for j in range(cfg["n_models"]):
        m = MouseClassifier().to(DEVICE)
        m.load_state_dict(torch.load(os.path.join(mdir, f"model_{j}.pt"), map_location=DEVICE))
        models.append(m)
    data = load_dataset(a.data)
    has_lab = False
    lpath = resolve_files(a.data, None, None, a.labels)[2]
    if os.path.exists(lpath):
        try:
            load_labels(lpath, data)
            has_lab = True
        except ValueError as e:
            print(f"[!] {e}  -> the summary is given per split, without labels.")
    if data["fingerprint"] == cfg["fingerprint"]:
        print("[!] This is the training data set: the scores of the clean records are NOT out of sample. "
              "Use cv to evaluate it.")
    if abs(data["fs"] - cfg["fs"]) > 1e-6:
        print(f"[!] Different sampling rate ({data['fs']} Hz instead of {cfg['fs']} Hz). Check the data set.")
    use_logit = cfg.get("score") == "logit"
    thr = a.threshold if a.threshold is not None else cfg.get("threshold_logit_fpr5_cv" if use_logit else "threshold_z_fpr5_cv")
    lgs = np.stack([logits_for(m, list(data["X"]), data["triggers"], data["fs"]) for m in models], axis=1)
    zs = (lgs - np.array(cfg["calib_median_logit"])) / np.array(cfg["calib_scale_logit"])
    z = combine(zs, cfg["combine"])
    lg = lgs.mean(axis=1)
    if thr is None:
        thr = 0.0 if use_logit else float(np.median((0.0 - np.array(cfg["calib_median_logit"])) / np.array(cfg["calib_scale_logit"])))
        print("[!] The ensemble has no threshold from cv: logit 0 (p = 0.5) is used.")
    score = lg if use_logit else z
    out = pd.DataFrame(dict(index=np.arange(len(lg)), event_id=data["event_id"], network=data["network"],
                            station=data["station"], split=data["split"], qc=data["qc"],
                            label=data["label"] if has_lab else "", p=sigmoid(lg), logit=lg, z=z,
                            detected=(score >= thr) & (data["qc"] == "ok")))
    out_path = a.out or os.path.join(mdir, f"predict_{os.path.splitext(os.path.basename(a.data))[0]}_{data['fingerprint']}.csv")
    out.to_csv(out_path, index=False)
    print(f"Ensemble of {cfg['n_models']} networks | threshold: {'logit' if use_logit else 'z'} >= {thr:.2f}  "
          f"({'set manually' if a.threshold is not None else 'from cv'})")
    n_bad = int((out["qc"] != "ok").sum())
    if n_bad:
        print(f"Records with quality problems (not counted as detected): {n_bad}  {out[out.qc != 'ok']['qc'].value_counts().to_dict()}")
    ok = out[out["qc"] == "ok"]
    key = "label" if has_lab else "split"
    print(f"\n{key:<12}{'n':>6}{'median z':>12}{'median p':>12}{'detected':>11}")
    for s, g in ok.groupby(key):
        print(f"{s:<12}{len(g):>6}{g['z'].median():>12.2f}{g['p'].median():>12.3f}{g['detected'].mean():>11.1%}")
    if has_lab:
        c, m = ok[ok.label == "clean"]["logit"].to_numpy(), ok[ok.label == "mouse"]["logit"].to_numpy()
        if len(c) > 1 and len(m) > 1:
            print(f"\nAUC clean vs disturbed = {_auc(c, m):.3f}")
    print(f"\nSaved -> {out_path}")


def main():
    ap = argparse.ArgumentParser(description="mouse_classifier: cv | train | predict")
    ap.add_argument("command", nargs="?", default=COMMAND, choices=["cv", "train", "predict"])
    ap.add_argument("--tag", default=TAG)
    ap.add_argument("--data", default=DATA_FILE)
    ap.add_argument("--table", default=TABLE_FILE)
    ap.add_argument("--paz", default=PAZ_FILE)
    ap.add_argument("--labels", default=LABELS_FILE)
    ap.add_argument("--model-dir", dest="model_dir", default=MODEL_DIR)
    ap.add_argument("--out", default=None)
    ap.add_argument("--threshold", type=float, default=None, help="threshold on the logit")
    a = ap.parse_args()
    {"cv": cmd_cv, "train": cmd_train, "predict": cmd_predict}[a.command](a)


if __name__ == "__main__":
    main()
