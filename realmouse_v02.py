"""
realmouse_v02.py  --  Ανίχνευση Mouse I και Mouse II σε ένα record ενός σταθμού.
                      Μετατροπή σε Python του my_realmouse_v02.m (Jiri Zahradnik, 2026), με τα ίδια βήματα και αριθμούς.

ΤΙ ΚΑΝΕΙ (όπως ο κώδικας MATLAB)
  1 Από την απόκριση του οργάνου (zeros, poles, gain) φτιάχνει δύο συνθετικά mice, κανονικοποιημένα σε μέγιστο 1:
        Mouse II = ∫ (απόκριση σε βήμα ταχύτητας)       -> στην ολοκληρωμένη καταγραφή: μονόπλευρος παλμός
        Mouse I  = ∫∫ (απόκριση σε βήμα ταχύτητας)      -> στην ολοκληρωμένη καταγραφή: εξομαλυμένο σκαλοπάτι
     Και τα δύο ξεκινούν στο swavetime.
  2 Για ΚΑΘΕ συνιστώσα (N, E, Z) χωριστά: αφαίρεση μέσου όρου στο [0, 0.9*pwavetime], ολοκλήρωση χωρίς φίλτρο,
     κανονικοποίηση με max|ολοκληρωμένης|. Αγνοείται το 5% σε κάθε άκρο.
  3 Αναζήτηση σε πλέγμα: δύο ανεξάρτητες μετατοπίσεις (Mouse I, Mouse II) στο swavetime ± timlim, βήμα timlim/50.
     Για κάθε ζευγάρι: ελάχιστα τετράγωνα   d ≈ c1*MouseI(t-τ1) + c2*MouseII(t-τ2),   misfit = ||d - Gc|| / ||d||.
  4 Έξοδος ανά συνιστώσα: μετατοπίσεις, πλάτη Mouse I / II σε m/s^2, misfit και τα ίδια μηνύματα με το MATLAB.

ΕΙΣΟΔΟΣ (αρχεία Isola, όπως στο MATLAB): στον φάκελο FOLDER
  Statinfo.dat   όνομα αρχείου record, όνομα αρχείου οργάνου
  Invert.dat     endtime, pwavetime, swavetime, timlim (s)
  <record>       4 στήλες: t, N, E, Z (counts)
  <όργανο>       zeros, poles, A0, count2ground, instTcorner

ΧΡΗΣΗ ΚΑΙ ΜΕ ΑΛΛΑ ΔΕΔΟΜΕΝΑ: η συνάρτηση fit_mice(...) δέχεται απευθείας πίνακα (3, n) σε counts και τα στοιχεία του
οργάνου, ώστε να τρέξει αργότερα και στο δικό μας dataset.

Έλεγχος: αν υπάρχει FOLDER/results_you_should_get/Mice_Fit_<record>.dat, τα αποτελέσματα συγκρίνονται με αυτό.
"""
import os
import re

import numpy as np
from scipy import signal

HERE = os.path.dirname(os.path.abspath(__file__))

# =====================================================================
# ΡΥΘΜΙΣΕΙΣ
# =====================================================================
FOLDER = os.path.join(HERE, "For_Efthimios_2")   # φάκελος με Statinfo.dat, Invert.dat, record, όργανο
OUT_DIR = os.path.join(FOLDER, "mice_python")    # εδώ γράφεται το Mice_Fit_<record>.dat
PLOT = True                                      # σχήματα στην οθόνη (record + φάσμα), όπως στο MATLAB
SAVE_PLOTS = False                               # True = αποθηκεύονται και ως png στο OUT_DIR

# Σταθερές επιλογές του MATLAB (ΜΗΝ ΑΛΛΑΞΟΥΝ, για να βγαίνουν ίδια αποτελέσματα)
PERCTAPER = 0.05        # αγνοείται το 5% σε κάθε άκρο
GRID_DIVISIONS = 50     # βήμα πλέγματος = floor(isetlim / 50)
COMP = ("N", "E", "Z")


# =====================================================================
# Βοηθητικά
# =====================================================================
def mround(x):
    """Στρογγυλοποίηση όπως το round() του MATLAB (το .5 πάει μακριά από το 0). Το round() της Python πάει στο ζυγό."""
    return int(np.sign(x) * np.floor(abs(x) + 0.5))


def read_numbers(path):
    """Αριθμοί από αρχείο με σχόλια τύπου MATLAB (% ...), όπως το textread(...,'commentstyle','matlab')."""
    vals = []
    with open(path) as f:
        for line in f:
            vals += [float(v) for v in line.split("%")[0].split()]
    return vals


def read_strings(path):
    out = []
    with open(path) as f:
        for line in f:
            out += line.split("%")[0].split()
    return out


def read_instrument(path):
    """
    Αρχείο οργάνου του Jiri (5 πρώτες γραμμές):
      zeros (μορφή MATLAB, π.χ. -0.037+0.037i) / poles / A0 / count2ground / instTcorner (s)
    """
    with open(path) as f:
        lines = [f.readline() for _ in range(5)]
    cplx = lambda s: np.array([complex(tok.replace("i", "j")) for tok in s.split()], dtype=complex)
    zeros, poles = cplx(lines[0]), cplx(lines[1])
    gain, count2ground, t_corner = float(lines[2]), float(lines[3]), float(lines[4])
    if t_corner == 0:
        raise ValueError("instTcorner = 0: έλεγξε την περίοδο γωνίας του οργάνου (s)")
    return zeros, poles, gain, count2ground, t_corner


# =====================================================================
# 1. Συνθετικά mice
# =====================================================================
def step_response(zeros, poles, gain, t):
    """
    Απόκριση σε βήμα του H(s) = K * Π(s - z) / Π(s - p), όπως το step(G,t) του MATLAB, αναλυτικά με μερικά κλάσματα:
        Y(s) = H(s) / s   ->   y(t) = H(0) + Σ_k r_k e^{p_k t},   r_k = K Π(p_k - z) / ( p_k Π_{j≠k}(p_k - p_j) )
    (Το scipy.signal.step περνά από μορφή χώρου καταστάσεων, που για όργανα με πολλούς υψίσυχνους πόλους, π.χ.
    Trillium, γίνεται αριθμητικά ασταθής. Ο αναλυτικός τύπος είναι ακριβής για διακριτούς πόλους.)
    """
    z, p = np.asarray(zeros, dtype=complex), np.asarray(poles, dtype=complex)
    dist = np.abs(p[:, None] - p[None, :])
    np.fill_diagonal(dist, np.inf)
    if np.any(dist < 1e-9 * np.maximum(np.abs(p[:, None]), 1.0)):      # διπλοί πόλοι: γενική μέθοδος
        return signal.step(signal.ZerosPolesGain(zeros, poles, gain), T=t)[1]
    h0 = gain * np.prod(-z) / np.prod(-p) if np.all(p != 0) else 0.0
    y = np.full(len(t), h0, dtype=complex)
    for k, pk in enumerate(p):
        rk = gain * np.prod(pk - z) / (pk * np.prod(np.delete(pk - p, k)))
        y += rk * np.exp(pk * t)
    return y.real


def synthetic_mice(zeros, poles, gain, dt, endtime, swavetime):
    """
    Επιστρέφει (t, mouse_I, mouse_II), μήκος round(endtime/dt)+1, με αρχή του βήματος στο swavetime.
    Ίδια βήματα με το MATLAB: step(G,t) -> κανονικοποίηση -> cumsum*dt -> κανονικοποίηση -> cumsum*dt -> κανονικοποίηση.
    """
    n_step = mround((endtime - swavetime) / dt) + 1
    t_step = np.arange(n_step) * dt
    y = step_response(zeros, poles, gain, t_step)                          # MATLAB: [y,t] = step(G,t)
    y = np.concatenate([np.zeros(mround(swavetime / dt)), y])              # μηδενικά από 0 έως swavetime
    t = np.arange(len(y)) * dt
    y = y / y.max()
    y_int = np.cumsum(y) * dt
    y_int = y_int / y_int.max()          # Mouse II στην ολοκληρωμένη καταγραφή
    y_2int = np.cumsum(y_int) * dt
    y_2int = y_2int / y_2int.max()       # Mouse I στην ολοκληρωμένη καταγραφή
    return t, y_2int, y_int


def shifted(x, shift, n):
    """MATLAB: d(i) = x(i - shift) αν 1 <= i-shift <= n, αλλιώς 0  (θετικό shift = μετακίνηση προς τα δεξιά)."""
    out = np.zeros(n)
    i = np.arange(n)
    k = i - shift
    ok = (k >= 0) & (k < min(n, len(x)))
    out[ok] = x[k[ok]]
    return out


# =====================================================================
# 2. Fit σε μία συνιστώσα
# =====================================================================
def fit_component(y, dt, mouse_I, mouse_II, pwavetime, timlim, count2ground, t_corner):
    """
    y: μία συνιστώσα σε counts, από t = 0 έως endtime (μήκος round(endtime/dt)+1).
    Επιστρέφει dict με τα αποτελέσματα της καλύτερης λύσης και τα σήματα για τα σχήματα.
    """
    y = np.asarray(y, dtype=np.float64)
    L2 = mround((pwavetime - 0.1 * pwavetime) / dt)            # παράθυρο θορύβου: [0, 0.9*pwavetime]
    y = y - y[:L2].mean()                                        # μόνο αφαίρεση μέσου όρου (το detrend είναι κλειστό)
    y_int = np.cumsum(y) * dt                                    # "ακατέργαστη μετατόπιση"
    out = np.abs(y_int).max()
    valmax = out * count2ground * 4 * np.pi ** 2 * (1.0 / t_corner) ** 2   # μονάδες m/s^2 (ενεργή γραμμή του MATLAB)
    dataobs = y_int / out

    numpo = len(dataobs)
    taperlen = mround(PERCTAPER * numpo)
    sl = slice(taperlen - 1, numpo - taperlen)                   # MATLAB: taperlen : numpo-taperlen (με 1 = πρώτο)
    d = dataobs[sl]

    isetlim = int(np.ceil(timlim / dt))
    loopstep = int(np.floor(isetlim / GRID_DIVISIONS))
    if loopstep < 1:
        raise ValueError("loopstep < 1: πολύ μικρό timlim για αυτό το dt")
    shifts = np.arange(-isetlim, isetlim + 1, loopstep)

    # Όλες οι μετατοπισμένες εκδοχές (ίδιες για κάθε ζευγάρι) -> λύση ελαχίστων τετραγώνων για όλα τα ζευγάρια μαζί
    D1 = np.stack([shifted(mouse_I, s, numpo)[sl] for s in shifts])     # (n_shift, M)
    D2 = np.stack([shifted(mouse_II, s, numpo)[sl] for s in shifts])
    a11 = np.einsum("ij,ij->i", D1, D1)[:, None]
    a22 = np.einsum("ij,ij->i", D2, D2)[None, :]
    a12 = D1 @ D2.T
    b1 = (D1 @ d)[:, None]
    b2 = (D2 @ d)[None, :]
    det = a11 * a22 - a12 ** 2
    with np.errstate(divide="ignore", invalid="ignore"):
        c1 = (a22 * b1 - a12 * b2) / det
        c2 = (a11 * b2 - a12 * b1) / det
        dd = d @ d
        mis = np.sqrt(np.maximum(dd - (c1 * b1 + c2 * b2), 0.0)) / np.sqrt(dd)
    mis = np.where(np.isfinite(mis), mis, np.inf)
    k = int(np.argmin(mis.ravel()))                              # όπως το min() του MATLAB: το πρώτο ελάχιστο
    i1, i2 = divmod(k, len(shifts))                              # σειρά MATLAB: ish1 εξωτερικός, ish2 εσωτερικός βρόχος

    # Η καλύτερη λύση ξανά, ακριβώς όπως στο MATLAB (GG \ d)
    GG = np.column_stack([D1[i1], D2[i2]])
    cof = np.linalg.lstsq(GG, d, rcond=None)[0]
    dbest = GG @ cof
    misfit = np.linalg.norm(dbest - d) / np.linalg.norm(d)
    return dict(iter_no=k + 1, shift1=int(shifts[i1]), shift2=int(shifts[i2]),
                cof1=float(cof[0]), cof2=float(cof[1]), mouse1=float(cof[0] * valmax), mouse2=float(cof[1] * valmax),
                misfit=float(misfit), valmax=float(valmax), out=float(out), isetlim=isetlim, d=d, dbest=dbest, sl=sl)


def messages(r):
    """Τα ίδια μηνύματα με το MATLAB (γραμμές 619-654)."""
    m = []
    if abs(r["cof1"]) >= 3 * abs(r["cof2"]):
        m.append("Mouse I is dominating (> 3-times) over Mouse II")
    elif abs(r["cof2"]) >= 3 * abs(r["cof1"]):
        m.append("Mouse II is dominating (> 3-times) over Mouse I")
    if abs(r["shift1"]) >= r["isetlim"]:
        m.append("WARNING: shift of Mouse I reached limit, check timlim or swavetime")
    if abs(r["shift2"]) >= r["isetlim"]:
        m.append("WARNING: shift of Mouse II reached limit, check timlim or swavetime")
    if abs(r["cof1"]) <= 0.2 and abs(r["cof2"]) <= 0.2:
        m.append("No large mice found on this component (>= 0.2*dataobs); inversion may be wrong")
    if r["misfit"] > 0.5:
        m.append("WARNING: Misfit on this component is high, > 0.5, i.e. VR < 0.5; inversion may be wrong")
    return m


def tapered_spectrum(dt, x):
    """my_tapered_spectrum του MATLAB: ζυγό μήκος, Tukey 20%, |FFT| * dt έως Nyquist."""
    x = np.asarray(x)[: len(x) - (len(x) % 2)]
    x = x * signal.windows.tukey(len(x), 0.2)
    X = np.fft.fft(x)[: len(x) // 2 + 1]
    freq = np.arange(len(X)) / (len(x) * dt)
    return freq, dt * np.abs(X)


def stopping_frequency(dt, d, dbest):
    """Πρώτη συχνότητα όπου το φάσμα του σήματος > 10 x φάσμα του mouse. (Το MATLAB τυπώνει ifr*df, δηλαδή ένα βήμα df
    πάνω από τη συχνότητα του δείγματος, γιατί μετρά από το 1· εδώ δίνεται η ίδια τιμή για σύγκριση.)"""
    f, s_sig = tapered_spectrum(dt, d)
    _, s_mou = tapered_spectrum(dt, dbest)
    idx = np.where(s_sig > 10 * s_mou)[0]
    return None if len(idx) == 0 else float((idx[0] + 1) * (f[1] - f[0]))


# =====================================================================
# 3. Όλο το record (3 συνιστώσες)
# =====================================================================
def fit_mice(v_counts, dt, zeros, poles, gain, count2ground, t_corner, endtime, pwavetime, swavetime, timlim):
    """
    v_counts: (3, n) σε counts, σειρά N, E, Z, με t = 0 στο πρώτο δείγμα.
    Επιστρέφει (λίστα αποτελεσμάτων ανά συνιστώσα, t_synthetic).
    """
    totlen = (v_counts.shape[1] - 1) * dt
    if endtime > totlen:
        raise ValueError(f"endtime ({endtime} s) > μήκος record ({totlen:.2f} s): μίκρυνε το endtime")
    if swavetime - timlim <= 0 or swavetime - timlim >= endtime:
        raise ValueError("Χρειάζεται αλλαγή του timlim ή του swavetime")
    t, mouse_I, mouse_II = synthetic_mice(zeros, poles, gain, dt, endtime, swavetime)
    n = mround(endtime / dt) + 1
    res = []
    for c in range(3):
        r = fit_component(v_counts[c, :n], dt, mouse_I, mouse_II, pwavetime, timlim, count2ground, t_corner)
        r["component"] = COMP[c]
        r["messages"] = messages(r)
        r["stop_freq"] = stopping_frequency(dt, r["d"], r["dbest"])
        res.append(r)
    return res, t


def report(res, record_name):
    L = [f"Best-fit model of record: {record_name} ", "Shift in multiples of dt, Mouse I and II in units given by valmax "]
    for r in res:
        L += [f"component      {r['component']} ",
              f"{'iter.no.':>10} {'shift1':>10} {'shift2':>10} {'mouse1':>15} {'mouse2':>15} {'misfit':>15}",
              f"{r['iter_no']:10.0f} {r['shift1']:10.0f} {r['shift2']:10.0f} {r['mouse1']:15.6e} {r['mouse2']:15.6e} {r['misfit']:15.6f}"]
        L += r["messages"]
        L.append("")
    return "\n".join(L)


def compare_with_matlab(res, path):
    """Σύγκριση με το Mice_Fit_<record>.dat του MATLAB: ίδιες μετατοπίσεις; πόσο διαφέρουν πλάτη και misfit;"""
    txt = open(path).read()
    rows = re.findall(r"^\s*(\d+)\s+(-?\d+)\s+(-?\d+)\s+(\S+)\s+(\S+)\s+(\S+)\s*$", txt, flags=re.M)
    print("\nΣΥΓΚΡΙΣΗ ΜΕ ΤΟ MATLAB (" + os.path.relpath(path, FOLDER) + ")")
    print(f"{'comp':<5}{'iter':>12}{'shift1':>16}{'shift2':>14}{'mouse1 rel.diff':>18}{'mouse2 rel.diff':>18}{'misfit diff':>14}")
    all_ok = True
    for r, m in zip(res, rows):
        it, s1, s2, m1, m2, mf = int(m[0]), int(m[1]), int(m[2]), float(m[3]), float(m[4]), float(m[5])
        same = (it == r["iter_no"]) and (s1 == r["shift1"]) and (s2 == r["shift2"])
        all_ok &= same
        rd = lambda a, b: abs(a - b) / max(abs(b), 1e-30)
        print(f"{r['component']:<5}{r['iter_no']:>6}/{it:<5}{r['shift1']:>8}/{s1:<7}{r['shift2']:>7}/{s2:<6}"
              f"{rd(r['mouse1'], m1):>18.1e}{rd(r['mouse2'], m2):>18.1e}{abs(r['misfit'] - mf):>14.1e}")
    print("Ίδιες μετατοπίσεις σε όλες τις συνιστώσες:", "ΝΑΙ" if all_ok else "ΟΧΙ")


def plot(res, t, record_name, endtime, pwavetime, swavetime, timlim, dt):
    import matplotlib
    try:
        matplotlib.use("Qt5Agg")
    except Exception:
        pass
    import matplotlib.pyplot as plt
    f1, a1 = plt.subplots(figsize=(10, 6))
    a1.axvline(pwavetime, color="b", lw=0.8, label="Pwavetime")
    a1.axvline(swavetime, color="g", lw=0.8, label="Swavetime")
    a1.axvline(swavetime - timlim, color="g", ls="--", lw=0.8, label="Search limit")
    a1.axvline(swavetime + timlim, color="g", ls="--", lw=0.8)
    f2, a2 = plt.subplots(figsize=(8, 6))
    for r in res:
        tt = t[r["sl"]]
        line, = a1.plot(tt, r["d"], lw=0.8, label=f"SIGNAL {r['component']}")
        a1.plot(tt, r["dbest"], lw=3, color=line.get_color(), alpha=0.6, label=f"MOUSE {r['component']}")
        f, s = tapered_spectrum(dt, r["d"])
        a2.loglog(f, s, lw=0.8, color=line.get_color(), label=f"SIGNAL {r['component']}")
        f, s = tapered_spectrum(dt, r["dbest"])
        a2.loglog(f, s, lw=3, color=line.get_color(), alpha=0.6, label=f"Mouse {r['component']}")
    a1.set_xlim(0, endtime); a1.set_xlabel("time (s)"); a1.legend(); a1.set_title(f"Modeling record: {record_name}")
    a2.set_xlim(1e-3, 1); a2.set_ylim(1e-4, 1e2); a2.set_xlabel("frequency (Hz)"); a2.legend()
    a2.set_title(f"Modeling spectrum: {record_name}")
    if SAVE_PLOTS:
        base = os.path.splitext(record_name)[0]
        f1.savefig(os.path.join(OUT_DIR, f"Mice_Record_{base}.png"), dpi=110)
        f2.savefig(os.path.join(OUT_DIR, f"Mice_Spectrum_{base}.png"), dpi=110)
    plt.show()


# =====================================================================
# Κύριο πρόγραμμα: αρχεία Isola όπως στο MATLAB
# =====================================================================
def main():
    endtime, pwavetime, swavetime, timlim = read_numbers(os.path.join(FOLDER, "Invert.dat"))[:4]
    sig_name, ins_name = read_strings(os.path.join(FOLDER, "Statinfo.dat"))[:2]
    zeros, poles, gain, count2ground, t_corner = read_instrument(os.path.join(FOLDER, ins_name))
    A = np.loadtxt(os.path.join(FOLDER, sig_name))
    dt = A[1, 0] - A[0, 0]
    print(f"Record {sig_name}: dt = {dt:g} s, μήκος {(len(A) - 1) * dt:.2f} s | όργανο {ins_name}: T0 = {t_corner:g} s, "
          f"count2ground = {count2ground:g}")
    print(f"endtime {endtime:g} s, pwavetime {pwavetime:g} s, swavetime {swavetime:g} s, timlim {timlim:g} s")

    res, t = fit_mice(A[:, 1:4].T, dt, zeros, poles, gain, count2ground, t_corner, endtime, pwavetime, swavetime, timlim)
    txt = report(res, sig_name)
    print("\n" + txt)
    for r in res:
        if r["stop_freq"] is not None:
            print(f"{r['component']}: Stopping at frequency {r['stop_freq']:.6e}")

    os.makedirs(OUT_DIR, exist_ok=True)
    out = os.path.join(OUT_DIR, f"Mice_Fit_{os.path.splitext(sig_name)[0]}.dat")
    with open(out, "w") as f:
        f.write(txt + "\n")
    print(f"\nΑποθηκεύτηκε -> {out}")

    ref = os.path.join(FOLDER, "results_you_should_get", f"Mice_Fit_{os.path.splitext(sig_name)[0]}.dat")
    if os.path.exists(ref):
        compare_with_matlab(res, ref)
    if PLOT:
        plot(res, t, sig_name, endtime, pwavetime, swavetime, timlim, dt)


if __name__ == "__main__":
    main()
