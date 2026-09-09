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
