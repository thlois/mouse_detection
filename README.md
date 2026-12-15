# Detection of long-period disturbances ("mice") in broadband seismic records

This repository contains the classifier, the trained model and the data tables described in:

> Lois, A., Zahradník, J., Sokos, E. Automated identification of long-period disturbances in broadband seismic records using a deep learning approach.

The classifier is an ensemble of five one-dimensional convolutional neural networks. For each three-component record it returns a score and a decision on whether the record contains a long-period disturbance.

## Contents

| File | Description |
|---|---|
| `mouse_classifier_final.py` | Classifier: cross-validation (`cv`), training (`train`) and application to new data (`predict`) |
| `realmouse_v02.py` | Shapes of the synthetic disturbances (Mouse I and Mouse II) from the instrument response, required by `cv` and `train` |
| `models/model_0.pt` – `model_4.pt` | Trained networks of the ensemble |
| `models/config.json` | Settings, calibration and threshold of the trained ensemble |
| `data/labels.csv` | Labels of the records used in the study |
| `data/disturbance_parameters.csv` | Parameters of the fitted real disturbances (onset, direction, amplitude), used to create the training examples |
| `data/record_paz.pkl` | Instrument responses (poles and zeros) of the records |
| `data/events_stations.csv` | Earthquakes and stations of the records used in the study |
| `data/disturbed_records.csv`, `.xlsx` | Catalog of the 1601 records labelled as disturbed (earthquake, station, epicentral distance and type of disturbance) |
| `LICENSE` | MIT License |

The waveform data set itself (`data/dataset.npz`) is not included. It is available from the authors upon request. The waveforms and instrument responses were obtained from the FDSN web services of the National Observatory of Athens (see the paper).

## Requirements

Python 3 with `numpy`, `scipy`, `pandas`, `scikit-learn` and `torch`.

## Applying the trained model

```
python mouse_classifier_final.py predict --data my_data.npz --model-dir models
```

The output is a CSV file with one row per record (see *Output*). The default threshold corresponds to a false-alarm rate of 5% in the cross-validation of the study (logit ≥ 0.54). A different threshold can be set with `--threshold`.

## Input format

The input is a NumPy `.npz` file with the following arrays:

| Array | Shape | Description |
|---|---|---|
| `X_counts` | (records, 3, samples) | Raw velocity in counts (no instrument correction, no filtering), components in the order N, E, Z |
| `fs` | scalar | Sampling rate in Hz (20 Hz in the study) |
| `pre_event_seconds` | scalar | Time from the start of each record to the origin time, in s (300 s in the study) |
| `event_id` | (records,) | Earthquake identifier |
| `network` | (records,) | Network code |
| `station` | (records,) | Station code |
| `split` | (records,) | Any grouping label, used only to summarize the results |

In the study, each record started 300 s before the origin time and had a length of 800 s. The pre-event part is used to estimate the noise level, so records should contain at least several tens of seconds of noise before the P arrival.

## Output

| Column | Description |
|---|---|
| `index` | Record index in the input file |
| `event_id`, `network`, `station`, `split` | As in the input |
| `qc` | `ok`, or the reason why the record was not classified (e.g., a dead component) |
| `logit` | Mean logit of the five networks (main score) |
| `p` | Corresponding probability, 1 / (1 + exp(−logit)) |
| `z` | Calibrated score (for comparison only) |
| `detected` | `True` if the record is classified as disturbed |

## Cross-validation and training

The commands `cv` and `train` reproduce the evaluation and the training of the study. They require, in addition to the data set, the labels of the records, the parameters of the real disturbances, the instrument responses of the records and the module `realmouse_v02.py`, which computes the shapes of the synthetic disturbances.

## License

MIT License (see `LICENSE`).

## Contact

Athanasios Lois, Laboratory of Seismology, Geology Department, University of Patras, Greece (lois@upatras.gr)

