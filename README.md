# Jakarta Dengue Early Warning

Reproducible research artifacts for **Early Warning Prediction of Dengue Risk Using Weather Signals and Historical Case Data: A Time-Series Machine Learning Study**.

This repository contains the DKI Jakarta dengue early-warning experiment, including the original/revised paper files, scripts, panel datasets, model outputs, figures, and the revision package used to improve the IEEE-style manuscript.

## Scope

- Study area: DKI Jakarta, Indonesia
- Spatial units: Jakarta Barat, Jakarta Pusat, Jakarta Selatan, Jakarta Timur, Jakarta Utara, and Kab. Kep. Seribu
- Temporal range: 2016–2025
- Dengue source: DKI Jakarta W2 surveillance portal
- Weather source: NASA POWER Daily API
- Main tasks: multi-horizon count forecasting and high-risk alert prediction

## Main Results

Count forecasting:

| Horizon | Best model | Feature set | MAE | RMSE | Skill vs persistence |
|---:|---|---|---:|---:|---:|
| 1 week | Persistence | Baseline | 8.36 | 15.86 | 0.000 |
| 2 weeks | Persistence | Baseline | 10.12 | 17.65 | 0.000 |
| 4 weeks | MovingAvg4 | Baseline | 11.78 | 20.32 | 0.043 |
| 8 weeks | Random Forest | Full spatial | 12.80 | 22.04 | 0.091 |

High-risk alert prediction:

| Horizon | Best model | Feature set | F1 | AUPRC | AUROC |
|---:|---|---|---:|---:|---:|
| 1 week | Random Forest classifier | Cases + weather | 0.840 | 0.913 | 0.928 |
| 2 weeks | MovingAvg4 | Baseline | 0.827 | 0.908 | 0.917 |
| 4 weeks | MovingAvg4 | Baseline | 0.824 | 0.894 | 0.915 |
| 8 weeks | MovingAvg4 | Baseline | 0.798 | 0.907 | 0.912 |

## Files

- `run_experiment.py` — DKI total weekly time-series experiment.
- `run_panel_experiment.py` — municipality-level panel experiment.
- `panel_outputs/` — panel datasets, results, and figures.
- `revised_ieee_sections_iv_vi.md` — approved revised IEEE Sections IV–VI.
- `Dengue_Early_Warning_IEEE_with_Section_IV.docx` — original DOCX with Section IV.
- `Dengue_Early_Warning_IEEE_revised_panel_results.docx` — generated revised DOCX draft.
- `Dengue_Early_Warning_IEEE_revised_panel_results.pdf` — generated revised PDF draft.
- `dengue_revision_package.zip` — package for external revision with prompt and artifacts.
- `CHATGPT_PRO_PROMPT.md` — prompt for revising the original DOCX using the package.
- `REVISION_CHECKLIST.md` — revision checklist.

## Reproduction

Create a Python environment and install dependencies:

```bash
python -m venv .venv
source .venv/bin/activate
pip install pandas numpy matplotlib requests beautifulsoup4 scikit-learn xgboost tabulate
```

Run the municipality-level experiment:

```bash
python run_panel_experiment.py
```

## Notes

- The W2 week alignment uses a documented approximation for aggregating daily weather to reported surveillance weeks.
- NASA POWER weather is gridded and should be interpreted as a regional proxy, not station-level BMKG observation.
- High-risk thresholds are recomputed inside training folds to avoid leakage.
