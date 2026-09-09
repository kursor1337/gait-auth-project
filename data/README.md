# Dataset placement

This project does not ship any dataset files. Download the public datasets
yourself (each has its own license/terms) and place them here:

## WISDM

1. Download from: https://www.cis.fordham.edu/wisdm/dataset.php
2. Place the raw file as: `data/wisdm/WISDM_ar_v1.1_raw.txt`
3. Load with:
   ```python
   from src.data_loader import load_wisdm
   df = load_wisdm("data/wisdm/WISDM_ar_v1.1_raw.txt")
   ```

## UCI HAR

1. Download from:
   https://archive.ics.uci.edu/ml/datasets/human+activity+recognition+using+smartphones
2. Unzip so you have: `data/uci_har/train/...` and `data/uci_har/test/...`
   (keeping the original `Inertial Signals` folder structure)
3. Load with:
   ```python
   from src.data_loader import load_uci_har
   df_train = load_uci_har("data/uci_har", split="train")
   df_test = load_uci_har("data/uci_har", split="test")
   ```

## No dataset yet?

Use the built-in synthetic generator to develop/test the rest of the
pipeline without downloading anything:

```python
from src.data_loader import generate_synthetic_gait
df = generate_synthetic_gait(n_subjects=5, seconds_per_subject=60)
```

This is a development/testing fixture only — it must not be presented as
real gait data in the final results.
