# Parkinson's Disease Progression Prediction from Clinical & Biomarker Data

![Python](https://img.shields.io/badge/Python-3.11-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-2.x-orange)
![License](https://img.shields.io/badge/License-MIT-green)
![Status](https://img.shields.io/badge/Status-In%20Progress-yellow)

Predicting motor and cognitive progression in Parkinson's disease using clinical assessments, digital biomarkers, and fluid biomarkers from the PPMI cohort. A computational extension of wet-lab biomarker research, closing the loop between bench characterisation and clinical prediction.

---

## Motivation

Parkinson's disease is diagnosed clinically, progresses heterogeneously, and currently lacks validated biomarkers for early-stage or prodromal detection. The past decade of work — including the Luxembourg NCER-PD cohort, PPMI, and the Miro1 retention biomarker programme I contributed to — has generated deep longitudinal datasets that remain underexplored from a predictive modelling perspective.

This project uses the publicly available PPMI dataset to answer two questions:

1. **Cross-sectional:** can baseline clinical and biomarker features (UPDRS, CSF α-synuclein, DAT-SPECT, cognitive scores) distinguish PD patients from healthy controls and prodromal subjects?
2. **Longitudinal:** can early measurements predict rate of motor and cognitive progression at 2- and 4-year follow-up?

The second question is harder and more clinically relevant — and largely unaddressed by existing public analyses of PPMI.

---

## Dataset

**Source:** Parkinson's Progression Markers Initiative (PPMI)  
**URL:** https://www.ppmi-info.org/access-data-specimens/download-data  
**Access:** requires free registration and data use agreement (approved within ~48h)

PPMI provides:
- ~1,500 participants (PD, healthy control, prodromal, genetic cohort LRRK2/GBA/SNCA)
- Longitudinal follow-up up to 10+ years
- Clinical assessments: MDS-UPDRS I-IV, MoCA, SCOPA-AUT, RBD questionnaire
- Fluid biomarkers: CSF α-synuclein, amyloid-β, tau, NfL; blood biomarkers
- Imaging: DAT-SPECT quantification
- Genetic data: LRRK2, GBA, SNCA mutation status
- Digital biomarkers (subset): gait, keyboard typing

**Target variables:**
- Binary: PD vs control (cross-sectional baseline)
- Multiclass: diagnostic category (PD / HC / prodromal / genetic)
- Continuous regression: UPDRS-III score change at 2y / 4y follow-up

---

## Additional Public Datasets

### FOUNDIN-PD — Multi-omics from iPSC-derived Dopaminergic Neurons
**Source:** Cell Genomics (2023) — [doi:10.1016/j.xgen.2023.100261](https://doi.org/10.1016/j.xgen.2023.100261)  
**Access:** via PPMI (same registration)

FOUNDIN-PD extends PPMI with a multi-layer molecular dataset generated from 95 iPSC lines differentiated to dopaminergic neurons. Lines include healthy controls, idiopathic PD, and carriers of LRRK2-G2019S, GBA1-N370S, and SNCA-A53T — exactly the mutations studied in the LCSB papers co-authored during my postdoc. Data layers: DNA, RNA-seq, ATAC-seq, proteomics, cellular phenotypes. This enables molecular feature prediction in addition to clinical progression.

### Schiff et al. (2022) — Cell Painting PD Fibroblasts
**Source:** *Nature Communications* — [doi:10.1038/s41467-022-28423-4](https://doi.org/10.1038/s41467-022-28423-4)  
**Access:** fully public (48 TB, largest public Cell Painting dataset)

High-content imaging of primary skin fibroblasts from 91 PD patients and matched healthy controls, using a Cell Painting assay (6 fluorescent channels). Deep learning classifiers achieve AUC 0.79 in distinguishing LRRK2 and sporadic PD from controls. Direct conceptual connection to the Miro1 retention biomarker study ([Drwesh, Arena, Merk, **Ferrante** et al., npj Parkinson's Disease, 2025](https://doi.org/10.1038/s41531-025-01115-8)), which quantified mitochondrial markers in fibroblasts and iPSC-derived neurons from the same patient populations. This dataset can be used to train a morphological biomarker classifier as an independent task, or as a source of features for the progression models in Task 1.

### NCER-PD — Luxembourg Parkinson's Study (Krüger lab)
**Source:** Front. Neurology (2023) — [doi.org/10.17881/ea65-t027](https://doi.org/10.17881/ea65-t027)  
**Access:** gated — request via ncer-pd@uni.lu; code under Apache-2.0

1,592 participants (783 cases, 809 controls) recruited at the Centre Hospitalier de Luxembourg from 2015–2022. Genetic data (NeuroChip, LRRK2, GBA1, polygenic risk scores) + clinical assessments. PI: Prof. Rejko Krüger (LCSB), with whom I worked directly during my postdoc (2024–2025). This cohort provided the patient fibroblasts and iPSC lines underlying the Miro1 biomarker paper. Not included in the main pipeline (access required), but a natural extension for Luxembourg-specific validation.

---

## Models

### Task 1 — Cross-sectional classification (baseline features → diagnosis)

| Model | Notes |
|---|---|
| Logistic Regression | Baseline, interpretable |
| Random Forest | Feature importance for biomarker ranking |
| MLP (PyTorch) | Non-linear interactions between biomarkers |
| XGBoost | Strong tabular baseline |

### Task 2 — Longitudinal progression prediction

| Model | Notes |
|---|---|
| Linear mixed-effects model | Statistical baseline, handles repeated measures |
| Random Forest Regressor | Non-linear, handles missing data well |
| LSTM (PyTorch) | Sequential model on longitudinal visits |

Missing data handling: multiple imputation (MICE) for cross-sectional; forward fill + masking for longitudinal.

---

## Results

*To be updated after full pipeline run.*

### Task 1 — PD vs HC classification
| Model | AUC-ROC | Macro-F1 |
|---|---|---|
| Logistic Regression | — | — |
| Random Forest | — | — |
| MLP | — | — |

### Task 2 — UPDRS-III progression at 2y
| Model | MAE | R² |
|---|---|---|
| Linear mixed-effects | — | — |
| Random Forest Regressor | — | — |
| LSTM | — | — |

---

## Key Analysis

Beyond top-line metrics, this project includes:

- **Biomarker importance ranking:** which baseline measurements are most predictive of progression? (Random Forest feature importance + SHAP values)
- **Subgroup analysis:** do models perform differently across genetic subtypes (LRRK2 vs GBA vs idiopathic)?
- **Calibration:** are probability estimates well-calibrated for clinical use?
- **Connecting to wet-lab findings:** how does Miro1 retention (Drwesh et al., npj Parkinson's Disease 2025) relate to clinical progression trajectories in this cohort?

---

## Project Structure

```
parkinsons-progression-predictor/
├── README.md
├── requirements.txt
├── LICENSE
├── .gitignore
├── data/
│   ├── raw/              # gitignored — requires PPMI registration
│   └── processed/        # gitignored
├── notebooks/
│   ├── 01_EDA_cohort_description.ipynb
│   ├── 02_preprocessing_imputation.ipynb
│   ├── 03_task1_classification.ipynb
│   ├── 04_task2_progression_regression.ipynb
│   ├── 05_lstm_longitudinal.ipynb
│   └── 06_shap_biomarker_importance.ipynb
├── src/
│   ├── __init__.py
│   ├── data.py           # PPMI data loading, merging visits
│   ├── preprocessing.py  # imputation, normalisation, encoding
│   ├── model.py          # MLP, LSTM classes
│   ├── train.py          # training loops
│   └── evaluate.py       # metrics, calibration, SHAP
├── configs/
│   ├── mlp_classification.yaml
│   └── lstm_progression.yaml
├── results/
│   ├── biomarker_importance/
│   ├── calibration_plots/
│   └── metrics_summary.csv
└── scripts/
    ├── preprocess_ppmi.py
    └── run_pipeline.py
```

---

## Installation

```bash
git clone https://github.com/sharkolsdj/parkinsons-progression-predictor.git
cd parkinsons-progression-predictor
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

**Note on data access:** PPMI data requires free registration at ppmi-info.org. Once approved, download the relevant CSV files and place them in `data/raw/`. See `scripts/preprocess_ppmi.py` for expected file names.

---

## Key Dependencies

```
torch>=2.0
scikit-learn>=1.3
xgboost>=1.7
shap>=0.42
statsmodels>=0.14
pandas>=2.0
numpy>=1.24
matplotlib>=3.7
seaborn>=0.12
jupyter>=1.0
```

---

## Author

**Daniele Ferrante, Ph.D.**  
Neuroscientist | Applied AI Developer  
[LinkedIn](https://www.linkedin.com/in/daniele-ferrante-60bb8381/) | [GitHub](https://github.com/sharkolsdj)

*Background note: this project is the computational extension of three years of Parkinson's disease research at the Luxembourg Centre for Systems Biomedicine (LCSB), including direct contribution to the Miro1 retention biomarker validation study (npj Parkinson's Disease, 2025). The PPMI cohort now includes Luxembourg as a recruitment site (since April 2026), which I was involved with during my time at the LCSB. The questions this model addresses are the same ones we asked in the lab — with different tools.*

---

## License

MIT License — see [LICENSE](LICENSE) for details.

---

## Related Work

- Marek et al. (2011). The Parkinson Progression Marker Initiative (PPMI). *Progress in Neurobiology*.
- Drwesh L, Arena G, Merk DJ, **Ferrante D**, et al. (2025). Methodological validation of Miro1 retention as a candidate Parkinson's disease biomarker. *npj Parkinson's Disease*. doi:10.1038/s41531-025-01115-8
- Bressan E et al. / FOUNDIN-PD Consortium (2023). The Foundational Data Initiative for Parkinson Disease: enabling efficient translation from genetic maps to mechanism. *Cell Genomics*. doi:10.1016/j.xgen.2023.100261
- Schiff L, Migliori B, Chen Y et al. (2022). Integrating deep learning and unbiased automated high-content screening to identify complex disease signatures in human fibroblasts. *Nature Communications*. doi:10.1038/s41467-022-28423-4
- Landoulsi Z, Pachchek S, Bobbili D et al.; the NCER-PD Consortium; Krüger R (2023). Genetic landscape of Parkinson's disease and related diseases in Luxembourg. *Frontiers in Neurology*. doi:10.17881/ea65-t027
- Krüger R et al. NCER-PD — National Centre of Excellence in Research on Parkinson's Disease, Luxembourg.
