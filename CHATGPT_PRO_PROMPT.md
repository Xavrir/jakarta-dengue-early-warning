You are helping revise an IEEE-style dengue early-warning paper. Use the attached ZIP contents.

IMPORTANT SOURCE DOCUMENT
- Original DOCX to revise: `Dengue_Early_Warning_IEEE_with_Section_IV.docx`
- Keep the original paper title exactly:
  "Early Warning Prediction of Dengue Risk Using Weather Signals and Historical Case Data: A Time-Series Machine Learning Study"

GOAL
Revise the original DOCX, especially from Section IV onward, so the paper becomes a stronger IEEE-style empirical paper using the municipality-level DKI Jakarta panel experiment. Keep Sections I-III mostly intact unless wording must be synchronized. Replace the current generic Section IV with the approved experimental setup, results, discussion, and conclusion content from `revised_ieee_sections_iv_vi.md`.

FILES TO USE
- `revised_ieee_sections_iv_vi.md`: scientifically reviewed replacement content for Sections IV-VI plus references [23]-[24]. Oracle review gave PASS after revisions.
- `panel_experiment_report.md`: concise summary of the upgraded panel experiment.
- `panel_count_results_summary.csv`: full count forecasting results.
- `panel_alert_results_summary.csv`: full high-risk alert results.
- `panel_dataset_summary.json`: dataset summary.
- `figures/municipality_weekly_cases.png`: municipality-level time-series figure.
- `figures/forecast_skill_heatmap.png`: count forecast skill heatmap.
- `figures/alert_auprc_heatmap.png`: high-risk alert AUPRC heatmap.

WHAT TO REVISE IN THE ORIGINAL DOCX
1. Keep title unchanged.
2. Update the abstract so it reflects real results:
   - DKI Jakarta municipality-level panel, 2016-2025.
   - DKI W2 surveillance + NASA POWER weather.
   - Rolling-origin validation.
   - Persistence wins 1- and 2-week count forecasts.
   - MovingAvg4 and spatial Random Forest provide modest longer-horizon skill.
   - High-risk alert prediction achieves AUPRC 0.894-0.913.
   - Avoid claiming XGBoost/LSTM superiority.
3. Update keywords only if needed; keep dengue forecasting, early warning, time series, machine learning, meteorological variables. Add DKI Jakarta or public surveillance if appropriate.
4. In Introduction/Contributions, adjust claims to say the paper provides a leakage-resistant public-data benchmark and evaluates whether weather/spatial signals add predictive value beyond persistence.
5. Replace current Section IV with the full Section IV in `revised_ieee_sections_iv_vi.md`.
6. Add Section V Results and Discussion from `revised_ieee_sections_iv_vi.md`.
7. Add Section VI Conclusion from `revised_ieee_sections_iv_vi.md`.
8. Append references [23] and [24] exactly, then ensure numbering remains sequential.
9. Convert Markdown tables to IEEE-style tables. Do not leave pipe-table formatting in the DOCX.
10. Insert or reference the figures if page budget allows:
    - municipality weekly cases
    - forecast skill heatmap
    - alert AUPRC heatmap

SCIENTIFIC CONSTRAINTS
- Do not fabricate results.
- Do not claim weather causes dengue; only predictive association is evaluated.
- Do not claim operational deployment readiness.
- Do not claim XGBoost/LSTM is best. LSTM was not used in the final panel experiment.
- Keep the limitation about W2 week alignment: weather aggregation uses Jan 1 + 7(w-1) approximation because no downloadable official W2 calendar was available.
- Explain NASA POWER is gridded and municipality centroid weather is a regional proxy, not station-level measurement.
- Explain high-risk alert threshold is pooled 80th percentile across all six spatial units in the training fold.
- Explain high-risk test prevalence is 52.4%, 53.4%, 54.7%, and 57.3% for 1-, 2-, 4-, and 8-week horizons, so AUPRC is compared against no-skill prevalence.

KEY NUMBERS TO PRESERVE
Dataset:
- 6 spatial units: Jakarta Barat, Jakarta Pusat, Jakarta Selatan, Jakarta Timur, Jakarta Utara, Kab. Kep. Seribu.
- 3,180 municipality-week observations.
- 530 weekly time points.
- Municipality weekly case count range: 0-296, median 2.

Best count forecasting:
- 1 week: Persistence, MAE 8.36, RMSE 15.86, skill 0.000.
- 2 weeks: Persistence, MAE 10.12, RMSE 17.65, skill 0.000.
- 4 weeks: MovingAvg4, MAE 11.78, RMSE 20.32, skill 0.043.
- 8 weeks: Random Forest full spatial, MAE 12.80, RMSE 22.04, skill 0.091.

Best high-risk alert:
- 1 week: Random Forest classifier cases+weather, precision 0.820, recall 0.862, F1 0.840, AUPRC 0.913, no-skill AUPRC 0.524, AUROC 0.928, false alerts/fold 14.0.
- 2 weeks: MovingAvg4, precision 0.845, recall 0.811, F1 0.827, AUPRC 0.908, no-skill AUPRC 0.534, AUROC 0.917, false alerts/fold 10.7.
- 4 weeks: MovingAvg4, precision 0.853, recall 0.800, F1 0.824, AUPRC 0.894, no-skill AUPRC 0.547, AUROC 0.915, false alerts/fold 10.7.
- 8 weeks: MovingAvg4, precision 0.846, recall 0.763, F1 0.798, AUPRC 0.907, no-skill AUPRC 0.573, AUROC 0.912, false alerts/fold 11.3.

FINAL OUTPUT REQUEST
Return a revised DOCX-ready version of the paper in IEEE style. Keep the title and author block. Prioritize formatting consistency, scientific caution, and correct tables/references.
