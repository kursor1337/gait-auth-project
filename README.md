# Intelligent System for Continuous Smartphone User Authentication Based on Gait Biometrics

Master's thesis project — Peter the Great St. Petersburg Polytechnic University,
Institute of Computer Sciences and Cybersecurity, School of Cyber-Physical Systems.
Programme 09.04.01_17 "Intelligent Systems". Supervisor: A. N. Rasskazova.

## Status: Semester 2 deliverable (Interim Report)

This repository currently implements the three Semester 2 milestone tasks
from the approved individual plan:

| Task | Module | Status |
|---|---|---|
| Data preparation and synthesis (WISDM/UCI HAR) | `src/data_loader.py`, `src/augmentation.py` | done |
| Signal preprocessing and segmentation algorithms | `src/preprocessing.py` | done |
| CNN-LSTM architecture design | `src/model.py` | done (untrained) |

Model **training** and the **XAI (Grad-CAM/SHAP) integration** are Semester 3
scope ("Model training and software implementation") and are intentionally
not part of this milestone.

## Project structure

```
gait_auth_project/
├── data/
│   └── README.md          # where to put WISDM / UCI HAR after download
├── src/
│   ├── data_loader.py      # WISDM / UCI HAR loaders + synthetic generator
│   ├── preprocessing.py    # filtering, normalization, sliding-window segmentation
│   ├── augmentation.py     # noise injection, scaling, time warping
│   └── model.py             # CNN-LSTM architecture (Keras, untrained)
├── tests/
│   └── test_pipeline.py    # pytest tests for everything except model.py
├── requirements.txt
└── README.md
```

## Pipeline

```
raw IMU log (WISDM / UCI HAR)
        │  data_loader.py
        ▼
common DataFrame (subject_id, timestamp, ax..gz, activity)
        │  preprocessing.py
        ▼
Butterworth low-pass filter (10 Hz cutoff)
        │
        ▼
per-axis z-score normalization
        │
        ▼
sliding-window segmentation (default: 5s window, 50% overlap, 50 Hz -> 250x6 windows)
        │  augmentation.py  (training-time only)
        ▼
noise injection / scaling / time warping
        │  model.py
        ▼
CNN(64) -> CNN(128) -> LSTM(128) -> Dense -> owner probability (binary)
                                            or subject probabilities (multiclass)
```

## Quickstart

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# 1. run the pipeline tests (no dataset or TensorFlow required for these)
pytest tests/ -v

# 2. try the pipeline end-to-end on synthetic data
python -m src.preprocessing
python -m src.augmentation

# 3. build (but do not yet train) the model — requires TensorFlow
python -m src.model
```

To run on real data instead of the synthetic generator, see `data/README.md`
for where to place WISDM / UCI HAR, then swap `generate_synthetic_gait(...)`
for `load_wisdm(...)` / `load_uci_har(...)` — both return the same
DataFrame schema, so nothing downstream changes.

## Design notes / rationale

- **5s windows, 50% overlap**: literature review (Section 4) reports 5-10s
  as the accuracy/latency trade-off range for continuous authentication;
  5s was chosen as the starting point to keep authentication latency low,
  with `window_seconds` left as a tunable parameter for the Semester 3
  evaluation sweep.
- **Butterworth low-pass, 10 Hz cutoff**: human gait energy is concentrated
  below ~10-15 Hz; this removes high-frequency sensor/placement noise
  while preserving stride dynamics.
- **CNN blocks before LSTM**: CNN layers learn local, translation-invariant
  shape features from the raw axes so the LSTM only has to model temporal
  structure across already-informative features, rather than raw samples —
  the same rationale cited for hybrid CNN-LSTM/BiLSTM approaches in the
  literature review (Section 3.3).
- **Two task modes (`binary` / `multiclass`)**: the deployed on-device
  authenticator is inherently binary (this device's enrolled owner vs.
  everyone else), but a multiclass head is useful during development on
  WISDM/UCI HAR, which have multiple labeled subjects and no natural
  "impostor" split.

## Next steps (Semester 3, not part of this milestone)

Model training/evaluation, XAI integration (Grad-CAM/SHAP), and the
sampling-rate-vs-energy trade-off analysis are scoped for Semester 3 and
are out of scope here.

## Semester 3 control experiment on WISDM

Run the owner-verification comparison with the local WISDM raw file:

```bash
python -m scripts.evaluate_wisdm --output results/wisdm_control.json
```

The script divides each participant's samples in file order into 60/20/20
blocks before preprocessing. It splits runs at clock resets and gaps above
150 ms, interpolates each run to 20 Hz, and extracts 10 s accelerometer windows
with a 5 s stride. Low-pass filtering and normalization use only the samples
inside each window. Owners are sampled from subjects with usable windows in all
three blocks. Each owner has disjoint stranger identities for training,
validation, and testing.

The three configurations share the same splits. The comparison measures the
effect of augmentation within CNN-LSTM and compares the augmented CNN-LSTM to
a 1D CNN with global average pooling. The validation threshold maximizes
balanced accuracy. The JSON records both raw and balanced test accuracy,
ROC-AUC, FAR and FRR by owner, along with their means and standard deviations.
Within a test block, overlapping windows give correlated predictions. The
experiment measures window-level performance within WISDM recordings.

## Temporal Grad-CAM

```bash
python -m scripts.explain_wisdm --owner 32
```

This command retrains the recorded WISDM trial and plots the first test window
in each observed outcome category. Shading indicates positive Grad-CAM
evidence for the predicted class, using gradients of the signed owner logit
with respect to the last convolutional layer. The maps are normalized per
window and describe temporal attribution across the combined channels.

## TensorFlow Lite export

```bash
python -m scripts.export_wisdm_tflite --owner 32
```

The exporter retrains the recorded augmented 1D CNN trial, then checks
scores and accept/reject decisions against Keras on every held-out test
window. It writes a float32 model using built-in TensorFlow Lite operators
and a JSON file containing the owner-specific threshold and parity results.

The model accepts one preprocessed accelerometer window of shape
`[1, 200, 3]` in `ax, ay, az` order. The host resamples continuous
recordings to 20 Hz, applies a fourth-order zero-phase Butterworth
low-pass filter at 8 Hz per 10-second window, and computes the per-axis
z-score in that window with epsilon `1e-8`. The model returns a scalar
owner score. The host accepts at or above the threshold in the JSON file.

## Android and iOS prototype

The Kotlin Multiplatform app shares its Compose screen, preprocessing and
KTensorFlow inference between Android and iOS. The Android foreground
service and iOS Core Motion session use platform-specific adapters.
See [mobile build and usage](android/README.md).
