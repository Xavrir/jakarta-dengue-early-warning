# Revision Checklist for `Dengue_Early_Warning_IEEE_with_Section_IV.docx`

Use this checklist when revising the original DOCX.

## Must keep
- Keep original title unchanged.
- Keep author block unless you intentionally need to update formatting.
- Keep IEEE-style tone and numbered references.

## Replace / add
- Replace current Section IV with the approved Section IV from `revised_ieee_sections_iv_vi.md`.
- Add Section V Results and Discussion.
- Add Section VI Conclusion.
- Add references [23] DKI Jakarta W2 surveillance and [24] NASA POWER Daily API.

## Must correct from the original draft
- Original Section IV was only a generic implementation plan; replace it with concrete dataset and model details.
- Do not keep claims about LSTM experiments unless clearly marked as methodology background; final experiment used persistence, moving average, seasonal naive, Ridge, Random Forest, XGBoost, Logistic, and Random Forest classifier.
- Do not claim weather-only features improve forecasting. Results show weather-only models are weak.
- Do not claim exact count prediction is operationally ready. Emphasize high-risk alert warning.

## Key limitations to include
- DKI W2 week alignment approximation: weather was aggregated using Jan 1 + 7(w-1) because no downloadable official W2 calendar was exposed.
- NASA POWER is gridded; municipality centroid weather is a proxy, not station-level BMKG observation.
- High-risk threshold is pooled p80 from training-fold historical municipality-week cases.
- Test prevalence is high; compare AUPRC against no-skill prevalence.

## Recommended figures
- `figures/municipality_weekly_cases.png`
- `figures/forecast_skill_heatmap.png`
- `figures/alert_auprc_heatmap.png`

## Oracle status
The scientific content in `revised_ieee_sections_iv_vi.md` received PASS from the oracle review. Remaining work is mainly DOCX/IEEE formatting and integration into the original paper.
