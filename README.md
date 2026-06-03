# CMI and prevalent diabetes — an interpretable machine-learning analysis of NHANES 2007–2018

Reproducible code and data for the study:

> **The cardiometabolic index shows the strongest association with prevalent diabetes among four composite
> metabolic, dietary, and inflammatory indices: a cross-sectional interpretable machine-learning analysis of
> NHANES 2007–2018.** *(manuscript under submission to Scientific Reports).*

This repository lets anyone reproduce **every table and figure** from the de-identified analytic dataset.

---

## What the study does

In **7,231** U.S. adults (NHANES 2007–2018; unweighted diabetes prevalence 19.6%), we compare four composite
indices — **CMI** (cardiometabolic index), **VAI** (visceral adiposity index), **DI_GM** (dietary index for gut
microbiota), and **AISI** (aggregate index of systemic inflammation) — for their association with prevalent
diabetes, using survey-weighted logistic regression, restricted cubic splines, quartile trend tests, subgroup
analyses, and interpretable machine learning (nine classifiers + SHAP).

**Headline results**
- Fully adjusted odds ratios (per 1-SD): **CMI 1.43** (1.30–1.58), VAI 1.39, AISI 1.31, DI_GM 0.87 (protective).
- CMI and VAI are highly collinear (Spearman ρ = 0.96; VIF ≈ 16), so their machine-learning importance ranks are
  specification-dependent — **CMI ranks first in every specification**, and conclusions are anchored on
  convergent evidence (regression, incremental value, and SHAP).
- Adding CMI to clinical covariates improves discrimination (ΔAUC +0.011, DeLong *P* < 0.001; NRI +0.367,
  IDI +0.013) with positive net benefit on decision-curve analysis.
- The gradient-boosting model is reported **without resampling** (Brier 0.135), because SMOTEENN harmed
  calibration without improving discrimination.

---

## Reproduce it

### Option A — Google Colab (no setup)
Open `notebook/NHANES_Diabetes_Indices_Colab.ipynb` in Colab and **Runtime → Run all**. It installs packages,
locates the data, and writes all outputs to a timestamped `output/run_<timestamp>/` folder. (~5–10 min.)

### Option B — Local
```bash
git clone https://github.com/y3korea/cmi-diabetes-nhanes.git
cd cmi-diabetes-nhanes
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python notebook/analysis_pipeline.py
```
Outputs are written to `output/run_<timestamp>/` (figures, tables, `All_Results.json`).
A reference copy of the outputs is included in [`results/`](results/).

---

## Repository layout

```
notebook/
  NHANES_Diabetes_Indices_Colab.ipynb   # 3-cell Colab notebook (primary)
  analysis_pipeline.py                  # identical analysis, runnable locally
input/
  NHANES_database_2007_2018.xlsx        # de-identified analytic dataset (N = 7,231)
results/                                # reference outputs (figures, tables, All_Results.json)
requirements.txt · LICENSE · README.md
```

## Methods implemented
Pooled survey weights · leakage-safe 5-fold CV (SMOTEENN inside folds) · DeLong tests + bootstrap 95% CIs ·
calibration (Brier, Hosmer–Lemeshow, calibration curve) · VIF/collinearity · SHAP (+ robustness check) ·
incremental value (ΔAUC, NRI, IDI, decision-curve analysis) · restricted cubic splines · quartile trend ·
subgroup + interaction analysis · sensitivity analyses. Seed fixed at 42.

## Data
Derived from the **National Health and Nutrition Examination Survey (NHANES)**, a public, de-identified dataset
from the U.S. CDC/NCHS — https://www.cdc.gov/nchs/nhanes. The file here contains pre-computed indices and
covariates only (no direct identifiers).

## Scope note
This is a **cross-sectional** analysis of **prevalent** diabetes: it characterises associations, not prediction of
incident diabetes. See the manuscript for the full limitations.

## License
Code: **MIT** (see `LICENSE`). NHANES source data are in the U.S. public domain.

## Citation
If you use this code or data, please cite the manuscript (citation to be added upon acceptance).
