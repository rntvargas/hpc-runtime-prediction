<div align="center">

# ⚡ Machine Learning-Based Runtime Prediction and Energy Optimization for HPC Job Scheduling

### *Using the NREL Eagle Supercomputer Dataset*

[![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-1.3%2B-F7931E?style=for-the-badge&logo=scikit-learn&logoColor=white)](https://scikit-learn.org/)
[![Dataset](https://img.shields.io/badge/Dataset-NREL_Eagle-00A86B?style=for-the-badge&logo=open-access&logoColor=white)](https://data.openei.org/submissions/5860)
[![Journal](https://img.shields.io/badge/Journal-Informatica_(Scopus)-blue?style=for-the-badge)](https://doi.org/10.31449/inf.vXXiXX.XXXX)
[![License](https://img.shields.io/badge/License-MIT-green.svg?style=for-the-badge)](LICENSE)

---

**Renato Quispe-Vargas**<sup>1</sup>, **Dina Maribel Yana-Yucra**<sup>1</sup>, **Richar Andre Vilca-Solorzano**<sup>1</sup>,  
**Vladimiro Ibáñez-Quispe**<sup>1</sup>, **Fred Torres-Cruz**<sup>1</sup>  

<sup>1</sup> *Universidad Nacional del Altiplano, Puno, Perú*  
*Published in **Informatica** (Scopus / ESCI Indexed)*

</div>

---

## 📌 Executive Summary

Modern supercomputers waste enormous amounts of energy because users chronically overestimate job runtimes. Analyzing **7.3 million completed jobs** from the **NREL Eagle supercomputer**, we reveal that median time-limit utilization is just **6.7%** (median execution of 10.6 minutes vs. 4-hour requests). 

This repository provides the official implementation of our machine learning pipeline, feature engineering framework, multi-margin energy optimization, and evaluation of concept drift under temporal splits.

<div align="center">
  <img src="figures/fig_split_comparison.png" alt="Concept Drift Degradation" width="750"/>
</div>

---

## 🔥 Key Contributions & Discoveries

> [!IMPORTANT]
> 1. **Concept Drift Invalidates Static Evaluation (71% Drop)**: Under standard random splits, Random Forest reaches $R^2 = 0.602$ ($MAE = 0.99\text{h}$). Under realistic temporal splits (Train $<2022$, Test $\ge 2022$), performance drops to $R^2 = 0.172\text{--}0.233$. Evaluation method matters fundamentally!
> 
> 2. **HistGradientBoosting Resiliency**: Sklearn's `HistGradientBoosting` demonstrates superior generalization under temporal drift ($R^2 = 0.233, MAE = 2.39\text{h}$), outperforming Random Forest, standard Gradient Boosting, and MLP Neural Networks.
> 
> 3. **User Behavior Dominates Feature Importance**: User historical submission habits (median runtime, utilization history) outweigh requested wall-clock limits and raw hardware resource parameters ($\Delta R^2 = -0.078$).
> 
> 4. **64.8% Massive Energy Savings**: Even under extreme temporal drift, a conservative **200% safety margin** eliminates **64.8% of over-reserved processor-hours** while affecting only 6.7% of jobs.

---

## 💡 Experimental Figures & Highlights

| Performance Evaluation | Feature Importances |
|:----------------------:|:-------------------:|
| <img src="figures/fig1_actual_vs_predicted.png" width="400"/> | <img src="figures/fig2_feature_importances.png" width="400"/> |
| *Actual vs Predicted Runtimes* | *Top Engineered Features* |

| Energy Optimization | Error Range Distribution |
|:-------------------:|:------------------------:|
| <img src="figures/fig3_energy_savings.png" width="400"/> | <img src="figures/fig4_error_analysis.png" width="400"/> |
| *Energy Savings (200% Safety Margin)* | *Errors Segmented by Job Duration* |

---

## 📊 Performance Comparison Tables

### 1. Random Split Evaluation ($N = 300,000$)

| Model | MAE (hrs) | RMSE (hrs) | $R^2$ | Notes |
|:---|:---:|:---:|:---:|:---|
| **Mean Predictor** | 2.38 | 6.68 | 0.000 | Baseline |
| **User-Median Baseline** | 1.53 | 6.04 | 0.043 | Pure user history memorization |
| **User Estimate (scaled)** | 1.65 | 6.04 | 0.184 | User time-limit adjusted |
| **Gradient Boosting** | 1.19 | 4.43 | 0.562 | Original target |
| 🏆 **Random Forest (Original)** | **0.99** | **4.22** | **0.602** | **Best random split model** |

### 2. Temporal Split Evaluation (Train $<2022$, Test $\ge 2022$)

| Model | MAE (hrs) | RMSE (hrs) | $R^2$ | $95\%$ CI ($R^2$) |
|:---|:---:|:---:|:---:|:---:|
| **Mean Predictor** | 2.51 | 6.69 | 0.000 | — |
| **MLP Neural Network** | 2.55 | 6.29 | 0.114 | $[0.095, 0.134]$ |
| **Gradient Boosting** | 2.44 | 6.28 | 0.118 | $[0.098, 0.138]$ |
| **Random Forest** | 2.42 | 6.08 | 0.172 | $[0.150, 0.194]$ |
| 🏆 **HistGradientBoosting** | **2.39** | **5.85** | **0.233** | **$[0.193, 0.271]$** |

### 3. Multi-Margin Energy Savings Analysis

| Safety Margin | Over-Reserved Reduction ($\Delta E\%$) | Jobs Exceeded (%) | Mean Shortfall (min) |
|:---:|:---:|:---:|:---:|
| **105%** | 80.0% | 29.6% | 95 |
| **110%** | 79.1% | 25.8% | 102 |
| **120%** | 77.3% | 20.9% | 111 |
| **150%** | 72.2% | 12.2% | 134 |
| 🛡️ **200% (Recommended)** | **64.8%** | **6.7%** | **147** |

---

## 🛠️ Repository Structure

```text
.
├── figures/                        # Generated plots for paper visualization
│   ├── fig1_actual_vs_predicted.png
│   ├── fig2_feature_importances.png
│   ├── fig3_energy_savings.png
│   ├── fig4_error_analysis.png
│   ├── fig_split_comparison.png
│   └── fig_temporal_models.png
├── run_all.py                      # 🚀 Master runner: executes all 4 scripts sequentially
├── hpc_eagle_v2.py                 # Script 1: Main ML pipeline & energy optimization
├── hpc_fixes.py                    # Script 2: 5-fold CV & feature ablation study
├── hpc_q2_upgrades.py              # Script 3: Temporal split, HistGB, MLP & Bootstrap CIs
├── hpc_reviewer_experiments.py    # Script 4: User-median baseline & temporal ablation
├── requirements.txt                # Python environment requirements
├── LICENSE                         # MIT License
└── README.md                       # Repository documentation
```

---

## 🚀 Quick Start Guide

### 1. Installation

Clone the repository and install the dependencies:

```bash
git clone https://github.com/rntvargas/hpc-runtime-prediction.git
cd hpc-runtime-prediction
pip install -r requirements.txt
```

### 2. Dataset Setup

Download the **NREL Eagle Jobs Dataset** (241 MB Parquet format):
* 🔗 **Open Energy Data Initiative (OEDI)**: [https://data.openei.org/submissions/5860](https://data.openei.org/submissions/5860)

Place the downloaded file as `eagle_data.parquet` in the project root directory.

### 3. Run Experiments

**Option A: Run Complete Suite (Recommended)**
```bash
python run_all.py
```

**Option B: Run Scripts Individually**
```bash
# 1. Main Pipeline & Energy Optimization
python hpc_eagle_v2.py

# 2. 5-Fold Cross-Validation & Ablation
python hpc_fixes.py

# 3. Temporal Split & Model Comparison (HistGB, MLP, RF)
python hpc_q2_upgrades.py

# 4. Baseline Comparison & Revision Experiments
python hpc_reviewer_experiments.py
```

---

## 📜 Citation

If you use this code or dataset analysis in your research, please cite our paper:

```bibtex
@article{quispe2026hpc,
  title={Machine Learning-Based Runtime Prediction and Energy Optimization 
         for HPC Job Scheduling Using the NREL Eagle Supercomputer Dataset},
  author={Quispe-Vargas, Renato and Yana-Yucra, Dina Maribel and 
          Vilca-Solorzano, Richar Andre and Ib{\'a}{\~n}ez-Quispe, Vladimiro 
          and Torres-Cruz, Fred},
  journal={Informatica},
  year={2026}
}
```

---

## 📄 License

Distributed under the **MIT License**. See `LICENSE` for more information.
