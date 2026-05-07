# Revised IEEE Sections IV--VI

## IV. Experimental Setup and Implementation

### A. Study Area and Dataset Construction

This experiment focuses on DKI Jakarta, Indonesia, using weekly dengue hemorrhagic fever (DHF/DBD) surveillance counts from the DKI Jakarta W2 public surveillance portal and meteorological variables from the NASA POWER Daily API [23], [24]. The surveillance query used disease code 03 (DHF) and case type penderita for reported W2 surveillance weeks 1--53 from 2016 to 2025. The spatial units are Jakarta Barat, Jakarta Pusat, Jakarta Selatan, Jakarta Timur, Jakarta Utara, and Kabupaten Kepulauan Seribu. This produces 3,180 municipality-week observations across 530 weekly time points. Municipality weekly case counts range from 0 to 296 cases, with a median of 2 cases.

Weather data were retrieved from NASA POWER using municipality centroid coordinates. The daily variables include corrected precipitation (PRECTOTCORR, mm/day), mean 2-meter temperature (T2M, degrees C), maximum and minimum 2-meter temperature (T2M_MAX and T2M_MIN, degrees C), 2-meter relative humidity (RH2M, percent), and 2-meter wind speed (WS2M, m/s). Daily records were aggregated to the same reported year-week index as the surveillance data using total rainfall, mean temperature, mean humidity, mean wind speed, and number of rainy days, where a rainy day is defined as PRECTOTCORR greater than 1 mm/day. No missing weather cells were observed after aggregation. Because NASA POWER is a gridded product, the centroid-derived municipality weather variables are interpreted as regional meteorological proxies rather than station-level observations. The DKI surveillance portal reports data by W2 surveillance week; in the implementation, week w was aligned as the seven-day block starting from January 1 plus 7(w-1) days. This date alignment was used only to aggregate daily weather covariates to the reported surveillance weeks; surveillance counts themselves were indexed by the portal-reported year-week pair. The approximation is documented as a limitation because the public portal does not expose a separate downloadable W2 calendar.

**TABLE III  
DATASET SUMMARY**

| Component | Description |
|---|---|
| Study area | DKI Jakarta, Indonesia |
| Spatial units | 6 municipalities/regencies |
| Temporal range | 2016--2025 |
| Temporal unit | Weekly surveillance period |
| Dengue source | DKI Jakarta W2 surveillance portal [23] |
| Weather source | NASA POWER Daily API [24] |
| Panel size | 3,180 municipality-week rows |
| Weather variables | Rainfall, temperature, humidity, wind speed |
| Forecast horizons | 1, 2, 4, and 8 weeks ahead |

### B. Feature Engineering

The supervised dataset was built separately for each forecast horizon `h in {1, 2, 4, 8}`. For each municipality and week `t`, the target is dengue cases at week `t+h`. Predictors include municipality-level case lags, DKI-wide case lags, rolling case averages, lagged weather variables, rolling weather summaries, seasonal encodings, and a neighboring-municipality pressure feature. Case lags were constructed at 1, 2, 3, 4, 8, 12, 26, and 52 weeks. Weather lags were constructed at 1, 2, 3, 4, 8, and 12 weeks. Rolling summaries used 2-, 4-, 8-, and 12-week windows. Calendar features include week number, month, and sine/cosine week-of-year encodings.

To test whether weather adds value beyond dengue autocorrelation, models were evaluated under four feature groups: case history only, weather only, case history plus weather, and a full spatial feature set. The full spatial set includes all case and weather features together with neighboring-municipality case pressure.

### C. Forecasting and Alert Tasks

Two tasks were evaluated. The first task is numerical count forecasting, where models predict future weekly dengue cases for each municipality. The second task is high-risk alert prediction, where a municipality-week is labeled high risk if its case count is greater than or equal to the pooled 80th percentile of historical municipality-week cases across all six spatial units in the training period of that fold. The threshold is recomputed inside each training fold to avoid information leakage; across horizons, the fold-specific thresholds ranged from 6 to 8 cases. In the held-out evaluation blocks, high-risk prevalence was 52.4%, 53.4%, 54.7%, and 57.3% for the 1-, 2-, 4-, and 8-week horizons, respectively. These prevalences are higher than 20% because the test blocks include higher-incidence periods than the historical training distribution; therefore, AUPRC is interpreted relative to the no-skill baseline prevalence for each horizon.

The count-forecasting benchmark includes persistence, 4-week moving average, seasonal naive, Ridge regression, Random Forest regression, and XGBoost regression. The high-risk alert benchmark includes thresholded count forecasts and direct classifiers using logistic regression, Random Forest classification, and XGBoost classification. For thresholded count forecasts, a predicted alert is produced when the predicted count exceeds the training-fold 80th-percentile threshold. For direct classifiers, precision, recall, and F1-score use a probability threshold of 0.5, while AUPRC and AUROC use continuous model scores. Persistence remains a required benchmark because short-term infectious disease forecasts can otherwise appear artificially strong when compared only with weak baselines.

### D. Rolling-Origin Evaluation

All experiments use direct multi-horizon rolling-origin validation with time-based splits. Separate supervised targets are built for 1-, 2-, 4-, and 8-week lead times, and predictions for week t+h use only case and weather information available at forecast origin week t. Each fold trains on the earliest contiguous weeks, tests on the next unseen held-out block containing 26 weekly observations per municipality, and then advances the origin forward by one year. The three held-out test blocks are 19 November 2022--7 May 2023, 12 November 2023--29 April 2024, and 4 November 2024--23 April 2025, yielding 468 municipality-week predictions per horizon across all folds. Model fitting, imputation, scaling, one-hot encoding, and high-risk threshold selection are performed using only the training portion of each fold. Spatial features use only same-week or lagged neighboring case information available at the forecast origin, not future case values. The evaluation reports average results across folds for all horizons.

For count forecasts, performance is measured using mean absolute error (MAE), root mean squared error (RMSE), and MAE skill relative to persistence:

Skill = 1 - MAE_model / MAE_persistence.

For alert prediction, performance is measured using precision, recall, F1-score, area under the precision-recall curve (AUPRC), area under the receiver operating characteristic curve (AUROC), and false alerts per test fold. Because the positive-class prevalence in the held-out blocks is high, the prevalence value is also reported as the no-skill AUPRC reference.

## V. Results and Discussion

### A. Count Forecasting Results

Table IV summarizes the best count-forecasting model at each horizon. Persistence is the strongest benchmark for 1- and 2-week forecasts, with MAE values of 8.36 and 10.12 cases, respectively. This indicates that recent dengue incidence is a strong short-term predictor at the municipality level. At longer horizons, however, the best model changes. The 4-week moving average achieves the lowest 4-week MAE with a 4.3% skill improvement over persistence, while Random Forest with the full spatial feature set achieves the lowest 8-week MAE with a 9.1% skill improvement.

**TABLE IV  
BEST COUNT-FORECASTING RESULTS BY HORIZON**

| Horizon | Best model | Feature set | MAE | RMSE | Skill vs. persistence |
|---:|---|---|---:|---:|---:|
| 1 week | Persistence | Baseline | 8.36 | 15.86 | 0.000 |
| 2 weeks | Persistence | Baseline | 10.12 | 17.65 | 0.000 |
| 4 weeks | MovingAvg4 | Baseline | 11.78 | 20.32 | 0.043 |
| 8 weeks | Random Forest | Full spatial | 12.80 | 22.04 | 0.091 |

The ablation results show that weather-only models perform substantially worse than case-history models across all horizons. For example, at the 8-week horizon, Random Forest using weather-only features obtains MAE 16.83, while Random Forest using case, weather, and spatial features obtains MAE 12.80. This predictive result suggests that weather signals alone are not sufficient for operational dengue forecasting in this dataset. Instead, the most useful forecasting information comes from recent incidence and spatially structured case dynamics, with weather features serving as supplementary predictors rather than dominant drivers.

### B. High-Risk Alert Results

Table V summarizes the best high-risk alert model at each horizon using AUPRC as the primary ranking metric. The 1-week alert task is best handled by Random Forest classification using case and weather features, achieving AUPRC 0.913, AUROC 0.928, precision 0.820, recall 0.862, and F1-score 0.840. For 2-, 4-, and 8-week alert tasks, the 4-week moving average baseline achieves the strongest AUPRC, with values between 0.894 and 0.908.

**TABLE V  
BEST HIGH-RISK ALERT RESULTS BY HORIZON**

| Horizon | Best model | Feature set | Precision | Recall | F1 | AUPRC | No-skill AUPRC | AUROC | False alerts/fold |
|---:|---|---|---:|---:|---:|---:|---:|---:|---:|
| 1 week | Random Forest classifier | Cases + weather | 0.820 | 0.862 | 0.840 | 0.913 | 0.524 | 0.928 | 14.0 |
| 2 weeks | MovingAvg4 | Baseline | 0.845 | 0.811 | 0.827 | 0.908 | 0.534 | 0.917 | 10.7 |
| 4 weeks | MovingAvg4 | Baseline | 0.853 | 0.800 | 0.824 | 0.894 | 0.547 | 0.915 | 10.7 |
| 8 weeks | MovingAvg4 | Baseline | 0.846 | 0.763 | 0.798 | 0.907 | 0.573 | 0.912 | 11.3 |

These results show that alert prediction is more operationally promising than exact count forecasting in this dataset. Although complex machine learning models do not consistently reduce count error at short horizons, high-risk weeks can still be detected with precision-recall performance above the no-skill prevalence baseline. This distinction is important for public health use because vector control and hospital preparedness often require identifying weeks of elevated risk rather than estimating the exact number of cases.

### C. Ablation Results

Table VI provides a compact ablation summary. For count forecasting, the 8-week horizon is shown because it is where spatial features provide the clearest improvement over persistence. For high-risk alert prediction, the 1-week horizon is shown because it is the most immediate operational warning task. Weather-only models are weaker than models using case history, while adding weather and spatial case context improves the best 8-week Random Forest count forecast.

**TABLE VI  
REPRESENTATIVE ABLATION SUMMARY**

| Feature group | Count model, 8 weeks | MAE | Skill vs. persistence | Alert model, 1 week | AUPRC |
|---|---|---:|---:|---|---:|
| Persistence baseline | Persistence | 14.08 | 0.000 | Persistence | 0.870 |
| Moving average baseline | MovingAvg4 | 13.26 | 0.058 | MovingAvg4 | 0.909 |
| Cases only | Random Forest | 13.07 | 0.071 | Random Forest classifier | 0.911 |
| Weather only | Random Forest | 16.83 | -0.196 | Random Forest classifier | 0.838 |
| Cases + weather | Random Forest | 12.83 | 0.089 | Random Forest classifier | 0.913 |
| Full spatial | Random Forest | 12.80 | 0.091 | Random Forest classifier | 0.904 |

### D. Discussion

The findings highlight a persistence barrier in dengue early-warning prediction for DKI Jakarta. In immediate 1- and 2-week forecasts, the latest observed dengue counts are difficult to outperform. This is expected in infectious disease surveillance because dengue incidence has strong short-term autocorrelation and weekly reporting continuity. As the forecast horizon increases, however, persistence becomes less reliable. The 8-week result shows that a spatial Random Forest model can provide modest positive skill, suggesting that municipality-level structure and neighboring case pressure become more informative for medium-term planning.

The ablation results also clarify the role of weather. Rainfall, temperature, humidity, and wind are epidemiologically relevant to mosquito ecology and transmission, but in this public-data setting they do not outperform incidence history when used alone. The practical interpretation is not that weather is irrelevant, but that weather features should be used together with surveillance history and spatial case context. This agrees with prior dengue forecasting reviews that emphasize careful temporal validation and local context rather than assuming that climate variables always improve predictive skill [3], [5], [16].

For operational use, the most defensible output of the current system is a high-risk alert, not an exact case-count forecast. The best alert models achieve AUPRC above 0.89 across all horizons, with F1-scores from 0.798 to 0.840. These results support further evaluation of public surveillance and meteorological data for warning-level decision support, while also showing that simple baselines must remain part of any evaluation.

## VI. Conclusion

This study evaluated dengue early-warning prediction for DKI Jakarta using weekly public surveillance data and NASA POWER weather signals. A municipality-level panel dataset was constructed from 2016 to 2025, covering six spatial units and 3,180 municipality-week observations. Under rolling-origin validation, persistence was the strongest model for 1- and 2-week count forecasts, while a 4-week moving average and a spatial Random Forest model provided modest positive skill at 4- and 8-week horizons. For high-risk alert prediction, the best models achieved AUPRC values from 0.894 to 0.913, indicating that alert-level warning is more reliable than exact count prediction.

The main contribution is a leakage-resistant, public-data dengue forecasting benchmark for DKI Jakarta that compares strong baselines, machine learning models, weather features, and spatial case dynamics. The results show that historical incidence remains the dominant predictor, weather-only models are insufficient, and spatial information can improve longer-horizon forecasting. Future work should align the surveillance data with an official epidemiological-week calendar, incorporate official outbreak thresholds, test population-normalized incidence, and evaluate additional environmental or intervention variables such as vector control, mobility, land use, and local BMKG station observations.

## Additional References to Append

[23] Dinas Kesehatan Provinsi DKI Jakarta, "PWS KLB (W2) dari PKM Kecamatan," Seksi Surveilans Epidemiologi dan Imunisasi, accessed May 7, 2026. [Online]. Available: https://surveilans-dinkes.jakarta.go.id/sarsbaru/pkm_pwskec.php

[24] NASA Langley Research Center, "Prediction Of Worldwide Energy Resources (POWER) Daily API," NASA POWER Project, accessed May 7, 2026. [Online]. Available: https://power.larc.nasa.gov/docs/services/api/temporal/daily/
