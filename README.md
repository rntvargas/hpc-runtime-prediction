# HPC Runtime Prediction and Energy Optimization

**Machine Learning-Based Runtime Prediction and Energy Optimization for HPC Job Scheduling Using the NREL Eagle Supercomputer Dataset**

Renato Quispe Vargas, Dina Maribel Yana Yucra, Richar Andre Vilca Solorzano, Fred Torres Cruz, Vladimiro Ibañez Quispe  
Universidad Nacional del Altiplano, Puno, Perú

## Overview

This repository contains the experimental code for our paper on HPC job runtime prediction using the NREL Eagle supercomputer dataset (7.3M completed jobs). Key findings:

- **User behavioral features dominate prediction** (ΔR² = −0.078 when removed)
- **71% temporal drift** degrades R² from 0.602 to 0.172 under chronological evaluation
- **64.8% energy savings** achievable even with conservative 200% safety margins

## Dataset

Download the NREL Eagle Jobs Dataset (241 MB, Parquet):  
🔗 https://data.openei.org/submissions/5860

Place `eagle_data.parquet` in the project root directory.

## Requirements

```bash
pip install pandas pyarrow scikit-learn matplotlib seaborn numpy
```

- Python 3.11+
- No GPU required
- ~16 GB RAM recommended
- All experiments complete in ~30 minutes

## Scripts

| Script | Purpose | Output |
|--------|---------|--------|
| `hpc_eagle_v2.py` | Main pipeline: feature engineering, model training, evaluation, figures | `results_v2/` |
| `hpc_fixes.py` | Cross-validation, corrected ablation (RF-original), cold-start analysis | `results_v3/` |
| `hpc_q2_upgrades.py` | Temporal split, HistGradientBoosting, MLP, bootstrap CI | `results_q2/` |

## Quick Start

```bash
# 1. Download eagle_data.parquet from the link above

# 2. Run main pipeline
python hpc_eagle_v2.py

# 3. Run validation fixes (CV, ablation, cold-start)
python hpc_fixes.py

# 4. Run temporal split and additional models
python hpc_q2_upgrades.py
```

## Key Results

### Random Split (N=300,000)
| Model | MAE (hrs) | R² |
|-------|-----------|-----|
| Mean Predictor | 2.38 | 0.000 |
| Random Forest | **0.99** | **0.602** |
| Gradient Boosting | 1.19 | 0.562 |

### Temporal Split (Train <2022, Test ≥2022)
| Model | MAE (hrs) | R² |
|-------|-----------|-----|
| HistGradientBoosting | **2.39** | **0.233** |
| Random Forest | 2.42 | 0.172 |
| MLP Neural Network | 2.55 | 0.114 |

### Feature Importance (Ablation)
| Feature Group | ΔR² when removed |
|--------------|-----------------|
| User History | −0.078 |
| Time Limit | −0.042 |
| Temporal | −0.040 |
| Resource params | −0.004 |

## Reproducibility

- All random seeds fixed at 42
- Dataset publicly available under CC BY 4.0
- Python 3.11+, scikit-learn 1.3+

## Citation

If you use this code, please cite:

```bibtex
@article{quispe2026hpc,
  title={Machine Learning-Based Runtime Prediction and Energy Optimization for HPC Job Scheduling Using the NREL Eagle Supercomputer Dataset},
  author={Quispe Vargas, Renato and Vilca Chambilla, Briggitte Jhosselyn and Torres Cruz, Fred},
  journal={Informatica},
  year={2026}
}
```

## License

MIT License
