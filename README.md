# HPC Runtime Prediction and Energy Optimization

**Machine Learning-Based Runtime Prediction and Energy Optimization for HPC Job Scheduling Using the NREL Eagle Supercomputer Dataset**

Renato Quispe-Vargas, Dina Maribel Yana-Yucra, Richar Andre Vilca-Solorzano,
Vladimiro Ibáñez-Quispe, Fred Torres-Cruz
Universidad Nacional del Altiplano, Puno, Perú

*Published in Informatica (Scopus/ESCI indexed)*

---

## Key Findings

1. **User behavioral features dominate prediction** under random split (ΔR² = −0.078 when removed), but **time_limit dominates under temporal split** (ΔR² = −0.133) — the ordering reverses under concept drift.

2. **71% temporal drift**: R² drops from 0.602 (random split) to 0.172–0.233 (temporal split, train <2022, test ≥2022). Random-split evaluation, including our own results, overstates deployable accuracy.

3. **64.8% reduction in over-reserved processor-hours** survives conservative 200% safety margins, because median time-limit utilization is only 6.7%.

4. **User-median baseline** (R²=0.043) confirms the ML model adds ΔR²=+0.557 beyond simple history memorization.

---

## Dataset

Download the NREL Eagle Jobs Dataset (241 MB, Parquet format):
🔗 https://data.openei.org/submissions/5860 (CC BY 4.0)

Place `eagle_data.parquet` in the project root directory.

---

## Requirements

```bash
pip install -r requirements.txt
```

- Python 3.11+
- scikit-learn 1.3+
- No GPU required
- ~16 GB RAM recommended
- All experiments complete in ~30 minutes on a standard workstation

---

## Scripts

Option 1: Run all experiments automatically:
```bash
python run_all.py
```

Option 2: Run scripts individually:
| Script | Purpose | Run order |
|--------|---------|-----------|
| `hpc_eagle_v2.py` | Main pipeline: feature engineering, model training, evaluation, figures | 1st |
| `hpc_fixes.py` | 5-fold CV, ablation on RF-original, cold-start analysis | 2nd |
| `hpc_q2_upgrades.py` | Temporal split, HistGradientBoosting, MLP, bootstrap CI | 3rd |
| `hpc_reviewer_experiments.py` | User-median baseline, ablation on temporal split | 4th |

```bash
python hpc_eagle_v2.py
python hpc_fixes.py
python hpc_q2_upgrades.py
python hpc_reviewer_experiments.py
```

---

## Results Summary

### Random Split (N=300,000)

| Model | MAE (hrs) | R² |
|-------|-----------|-----|
| Mean Predictor | 2.38 | 0.000 |
| User-Median Baseline | 1.53 | 0.043 |
| User Estimate (scaled) | 1.65 | 0.184 |
| **Random Forest** | **0.99** | **0.602** |
| Gradient Boosting | 1.19 | 0.562 |

### Temporal Split (Train <2022, Test ≥2022)

| Model | MAE (hrs) | R² |
|-------|-----------|-----|
| Mean Predictor | 2.51 | 0.000 |
| **HistGradientBoosting** | **2.39** | **0.233** |
| Random Forest | 2.42 | 0.172 |
| Gradient Boosting | 2.44 | 0.118 |
| MLP Neural Network | 2.55 | 0.114 |

### Ablation Study (Random Split — RF)

| Feature Group | ΔR² |
|--------------|-----|
| user_history | −0.078 |
| time_limit | −0.042 |
| temporal | −0.040 |
| resource params | < −0.004 |

### Ablation Study (Temporal Split — RF)

| Feature Group | ΔR² |
|--------------|-----|
| time_limit | −0.133 |
| mem_req | −0.064 |
| user_history | −0.052 |
| temporal features | +0.083 (counterproductive) |

### Over-Reservation Reduction

| Safety Margin | Reduction | Jobs Exceeded |
|--------------|-----------|---------------|
| 110% | 79.1% | 25.8% |
| 150% | 72.2% | 12.2% |
| **200%** | **64.8%** | **6.7%** |

---

## Reproducibility

- All random seeds fixed at 42
- Dataset publicly available under CC BY 4.0
- Python 3.11+, scikit-learn 1.3+, pandas 2.0+, NumPy 1.24+

---

## Citation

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

## License

MIT License
