# WISDM owner-verification comparison

The experiment covers 15 distinct owners across three cohorts of five. Seeds 43 and 45 were selected after seed 42 to avoid repeating owners. Within each owner trial, the three configurations use identical data partitions. Training, validation and test use disjoint sets of stranger identities. The owner contributes separate 60/20/20 blocks of raw samples and each model uses a threshold selected on its validation scores.

## Test performance

Mean ± population standard deviation across owners. Rates are in percent.

| Model | Accuracy | Balanced accuracy | ROC-AUC | FAR | FRR |
|---|---:|---:|---:|---:|---:|
| CNN-LSTM without augmentation | 93.86 ± 8.49 | 85.65 ± 13.60 | 0.911 ± 0.160 | 4.45 ± 9.06 | 24.25 ± 25.50 |
| CNN-LSTM with augmentation | 96.82 ± 3.41 | 90.02 ± 12.62 | 0.940 ± 0.129 | 1.83 ± 4.19 | 18.12 ± 26.14 |
| 1D CNN with augmentation | 96.75 ± 4.34 | 90.10 ± 13.19 | 0.949 ± 0.124 | 1.96 ± 4.73 | 17.85 ± 26.66 |

## Paired comparisons

| Comparison by balanced accuracy | Mean difference (pp) | Wins | Ties | Losses |
|---|---:|---:|---:|---:|
| Augmented CNN-LSTM vs CNN-LSTM without augmentation | +4.37 | 10 | 1 | 4 |
| Augmented CNN-LSTM vs augmented 1D CNN | -0.07 | 7 | 1 | 7 |

## Results by cohort

| Seed | Owners | Balanced accuracy, CNN-LSTM without augmentation | Balanced accuracy, augmented CNN-LSTM | Balanced accuracy, augmented 1D CNN |
|---|---|---:|---:|---:|
| 42 | 32, 23, 3, 11, 9 | 80.01% | 89.46% | 87.40% |
| 43 | 10, 28, 21, 29, 24 | 95.01% | 94.73% | 95.01% |
| 45 | 36, 26, 27, 31, 8 | 81.93% | 85.89% | 87.88% |

## Owner-level variation

| Owner | Owner test windows | Stranger test windows | CNN-LSTM FAR | CNN-LSTM FRR | 1D CNN FAR | 1D CNN FRR |
|---|---:|---:|---:|---:|---:|---:|
| 32 | 22 | 144 | 0.69% | 0.00% | 0.00% | 4.55% |
| 23 | 10 | 120 | 0.00% | 20.00% | 0.00% | 30.00% |
| 3 | 21 | 132 | 0.00% | 4.76% | 0.00% | 9.52% |
| 11 | 22 | 138 | 0.00% | 59.09% | 1.45% | 54.55% |
| 9 | 24 | 119 | 0.00% | 20.83% | 13.45% | 12.50% |
| 10 | 25 | 108 | 0.00% | 12.00% | 0.00% | 24.00% |
| 28 | 27 | 139 | 0.00% | 11.11% | 0.00% | 25.93% |
| 21 | 10 | 144 | 0.69% | 10.00% | 0.00% | 0.00% |
| 29 | 22 | 100 | 0.00% | 18.18% | 0.00% | 0.00% |
| 24 | 7 | 135 | 0.74% | 0.00% | 0.00% | 0.00% |
| 36 | 11 | 130 | 0.00% | 9.09% | 0.00% | 0.00% |
| 26 | 23 | 120 | 15.83% | 0.00% | 0.00% | 0.00% |
| 27 | 2 | 147 | 0.00% | 100.00% | 0.00% | 100.00% |
| 31 | 29 | 131 | 7.63% | 0.00% | 14.50% | 0.00% |
| 8 | 15 | 156 | 1.92% | 6.67% | 0.00% | 6.67% |

The partitions vary stranger identities and model seeds while keeping the 60/20/20 owner split rule fixed. Test windows overlap, and recordings and stranger participants can occur across owner trials. The reported standard deviations describe variation across owners. This evaluation measures window-level performance within WISDM.

Raw results: [wisdm_control](wisdm_control.json), [wisdm_seed43](wisdm_seed43.json), [wisdm_seed45](wisdm_seed45.json).
