# Runtime Prediction and Energy Optimization for HPC Job Scheduling

Reproducible code and experiments for a machine-learning study of job runtime
prediction and energy over-reservation on the NREL Eagle supercomputer, evaluated
under both random and temporally realistic validation.

[![Journal](https://img.shields.io/badge/Informatica-published-1565C0?style=flat-square)](https://doi.org/10.31449/inf.v50i15.15344)
[![Dataset](https://img.shields.io/badge/Dataset-NREL_Eagle-00A86B?style=flat-square)](https://data.openei.org/submissions/5860)
[![License: MIT](https://img.shields.io/badge/License-MIT-15803d?style=flat-square)](LICENSE)
[![Python 3.11](https://img.shields.io/badge/Python-3.11-3776ab?style=flat-square)](https://www.python.org/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-≥1.3-F7931E?style=flat-square)](https://scikit-learn.org/)

**Published in** *Informatica* (Slovenia), vol. 50, no. 15 (2026) —
[doi:10.31449/inf.v50i15.15344](https://doi.org/10.31449/inf.v50i15.15344).
This repository holds the code; the article is distributed open access by the
journal and is not mirrored here.

* * *

## Overview

Supercomputer schedulers reserve resources for the wall-clock time a user *requests*,
not the time a job actually *needs*. Users overestimate systematically, and the gap is
paid in idle, reserved processor-hours.

Across **7.3 million completed jobs** from the NREL Eagle system, median time-limit
utilization is **6.7%**: a median job runs **10.6 minutes** against a **4-hour** request.
This study asks whether machine learning can predict actual runtime well enough to
reclaim that waste — and, critically, whether the answer survives an evaluation protocol
that respects the arrow of time.

It does not survive it intact, and that is the main finding.

![Model performance under random versus temporal validation splits](figures/fig_split_comparison.png)

*The same models under random splits (left) and temporal splits (right). Random splits
overstate performance by leaking future user behaviour into training.*

* * *

## Key findings

**1. Concept drift invalidates static evaluation.** Under a standard random split,
Random Forest reaches R² = 0.602 (MAE = 0.99 h). Under a temporal split — train on
jobs before 2022, test on 2022 onward — the same family of models falls to
R² = 0.172–0.233. That is a drop of roughly 71%. Any reported accuracy that does not
state its split protocol is not comparable.

**2. HistGradientBoosting is the most drift-resilient model.** It generalizes best
under temporal validation (R² = 0.233, MAE = 2.39 h), ahead of Random Forest, standard
Gradient Boosting and an MLP.

**3. User behaviour dominates the feature set.** Historical submission habits — a user's
median runtime and past utilization — outweigh the requested wall-clock limit and the raw
hardware parameters of the job (ΔR² = −0.078 when removed).

**4. Energy savings survive the drift.** Even with degraded predictive accuracy, a
conservative 200% safety margin over predicted runtime eliminates **64.8%** of
over-reserved processor-hours while affecting only **6.7%** of jobs.

The practical reading of 2 and 4 together: the model does not need to be accurate to be
useful, because the baseline it replaces — the user's own estimate — is far worse.

* * *

## Results

### Random split (N = 300,000)

| Model | MAE (h) | RMSE (h) | R² | Notes |
|---|---|---|---|---|
| Mean predictor | 2.38 | 6.68 | 0.000 | Baseline |
| User-median baseline | 1.53 | 6.04 | 0.043 | Pure user-history memorization |
| User estimate (scaled) | 1.65 | 6.04 | 0.184 | User time limit, rescaled |
| Gradient Boosting | 1.19 | 4.43 | 0.562 | |
| **Random Forest** | **0.99** | **4.22** | **0.602** | Best under random split |

### Temporal split (train < 2022, test ≥ 2022)

| Model | MAE (h) | RMSE (h) | R² | 95% CI (R²) |
|---|---|---|---|---|
| Mean predictor | 2.51 | 6.69 | 0.000 | — |
| MLP neural network | 2.55 | 6.29 | 0.114 | [0.095, 0.134] |
| Gradient Boosting | 2.44 | 6.28 | 0.118 | [0.098, 0.138] |
| Random Forest | 2.42 | 6.08 | 0.172 | [0.150, 0.194] |
| **HistGradientBoosting** | **2.39** | **5.85** | **0.233** | **[0.193, 0.271]** |

Confidence intervals are bootstrap estimates.

![Model comparison under the temporal split](figures/fig_temporal_models.png)

*Model comparison under the temporal split, the protocol that reflects deployment.*

### Energy savings by safety margin

The scheduler is given `predicted_runtime × margin` instead of the user's request.
A larger margin wastes more reserved time but fails fewer jobs.

| Safety margin | Over-reservation reduction | Jobs exceeding the reservation | Mean shortfall |
|---|---|---|---|
| 105% | 80.0% | 29.6% | 95 min |
| 110% | 79.1% | 25.8% | 102 min |
| 120% | 77.3% | 20.9% | 111 min |
| 150% | 72.2% | 12.2% | 134 min |
| **200%** (recommended) | **64.8%** | **6.7%** | **147 min** |

200% is recommended as the operating point: it gives up 15 percentage points of savings
relative to the most aggressive margin in exchange for cutting the job-failure rate from
29.6% to 6.7%.

| Predicted vs. actual runtime | Feature importances |
|---|---|
| ![Actual versus predicted runtimes](figures/fig1_actual_vs_predicted.png) | ![Top engineered features](figures/fig2_feature_importances.png) |

| Energy savings at a 200% margin | Error by job duration |
|---|---|
| ![Energy savings](figures/fig3_energy_savings.png) | ![Error analysis](figures/fig4_error_analysis.png) |

* * *

## Validation design

```
        jobs before 2022                jobs from 2022 onward
 |--------------------------------|-----------------------------|
              TRAIN                            TEST
```

No job from the test period, and no feature derived from it, reaches training. User-history
features are computed from past jobs only, so a user's future behaviour cannot leak backward
into their own training rows.

The random-split results are reported alongside the temporal ones deliberately: the contrast
between them is the finding, not an artefact to be hidden.

* * *

## Repository structure

```text
figures/                        Figures reproduced in the article
  fig1_actual_vs_predicted.png
  fig2_feature_importances.png
  fig3_energy_savings.png
  fig4_error_analysis.png
  fig_split_comparison.png
  fig_temporal_models.png
run_all.py                      Runs the four scripts below in order
hpc_eagle_v2.py                 Main pipeline: feature engineering, random-split
                                models, multi-margin energy optimization
hpc_fixes.py                    5-fold cross-validation and feature ablation
hpc_q2_upgrades.py              Temporal split, HistGradientBoosting, MLP,
                                bootstrap confidence intervals
hpc_reviewer_experiments.py     User-median baseline and temporal ablation
requirements.txt                Python dependencies
LICENSE                         MIT
```

* * *

## Reproducing the study

### 1. Install

```bash
git clone https://github.com/rntvargas/hpc-runtime-prediction.git
cd hpc-runtime-prediction
pip install -r requirements.txt
```

### 2. Get the data

The NREL Eagle jobs dataset (241 MB, Parquet) is not versioned here. Download it from the
Open Energy Data Initiative and place it in the project root as `eagle_data.parquet`:

<https://data.openei.org/submissions/5860>

### 3. Run

```bash
python run_all.py                        # all four scripts, in order
python run_all.py /path/to/data.parquet  # or point at the file explicitly
```

To run a single stage:

```bash
python hpc_eagle_v2.py              # main pipeline and energy optimization
python hpc_fixes.py                 # 5-fold CV and ablation
python hpc_q2_upgrades.py           # temporal split and model comparison
python hpc_reviewer_experiments.py  # baselines and revision experiments
```

Results are written to four directories, one per stage:

| Directory | Contents |
|---|---|
| `results_v2/` | Random-split tables and Figures 1–4 |
| `results_v3/` | 5-fold cross-validation and Random Forest ablation |
| `results_q2/` | Temporal split, HistGradientBoosting, MLP, bootstrap CIs |
| `results_revision/` | User-median baseline and temporal ablation |

* * *

## Data

| Property | Value |
|---|---|
| Source | NREL Eagle supercomputer job logs |
| Distribution | Open Energy Data Initiative — [submission 5860](https://data.openei.org/submissions/5860) |
| Format | Parquet, 241 MB |
| Completed jobs analysed | 7,300,000 |
| Sample used for the random split | 300,000 |
| Temporal split boundary | 1 January 2022 |
| Median time-limit utilization | 6.7% |
| Median runtime | 10.6 minutes |
| Median requested wall-clock limit | 4 hours |

The dataset is publicly available; it is not redistributed in this repository.

* * *

## Authors

Universidad Nacional del Altiplano de Puno, Peru.

Listed in the order of the published article.

| Author | ORCID |
|---|---|
| Renato Quispe-Vargas | — |
| Dina Maribel Yana-Yucra | [0009-0003-6218-2735](https://orcid.org/0009-0003-6218-2735) |
| Richar Andre Vilca-Solorzano | [0009-0003-2385-5263](https://orcid.org/0009-0003-2385-5263) |
| Vladimiro Ibáñez-Quispe | [0000-0002-0277-4945](https://orcid.org/0000-0002-0277-4945) |
| Fred Torres-Cruz | [0000-0003-0834-6834](https://orcid.org/0000-0003-0834-6834) |

* * *

## Citation

```bibtex
@article{quispe2026hpc,
  title   = {Machine Learning-Based Runtime Prediction and Energy Optimization
             for HPC Job Scheduling Using the NREL Eagle Supercomputer Dataset},
  author  = {Quispe-Vargas, Renato and
             Yana-Yucra, Dina Maribel and
             Vilca-Solorzano, Richar Andre and
             Ib{\'a}{\~n}ez-Quispe, Vladimiro and
             Torres-Cruz, Fred},
  journal = {Informatica},
  volume  = {50},
  number  = {15},
  year    = {2026},
  doi     = {10.31449/inf.v50i15.15344}
}
```


* * *

## Limitations

- Results are specific to NREL Eagle. Runtime distributions and user populations differ
  across HPC centres, so the models require retraining before use elsewhere.
- Under temporal validation the best model explains 23.3% of runtime variance. This is
  enough to beat the user-estimate baseline and to reclaim reserved time, but it is not
  accurate per-job prediction and should not be presented as such.
- The energy analysis measures reduction in *over-reserved processor-hours*, a scheduling
  quantity. It is not a direct measurement of energy consumed at the wall.
- The 200% margin still leaves 6.7% of jobs exceeding their reservation. In production
  this requires a policy for what happens to those jobs.
- The temporal split uses a single cutoff at 2022; a rolling-origin evaluation would
  characterize drift more thoroughly.

* * *

## License

Code and documentation: MIT, see [LICENSE](LICENSE).
The NREL Eagle dataset is distributed by the Open Energy Data Initiative under its own terms.
