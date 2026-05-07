**Early Warning Prediction of Dengue Risk Using Weather Signals and
Historical Case Data: A Time-Series Machine Learning Study**

  ------------------------------------------------------------------------------------------
  Rizky Mirzaviandy Priambodo\  Wilson Christian\                Kevin Briando Saputra
  *Computer Science,\           *Computer Science,\              Rinaldy\
  School of Computer Science\   School of Computer Science\      *Computer Science,\
  Bina Nusantara University\    Bina Nusantara University\       School of Computer Science\
  *Jakarta, Indonesia 11480\    *Jakarta, Indonesia 11480\       Bina Nusantara University\
  rizky.priambodo@binus.ac.id   wilsonchristian002@binus.ac.id   *Jakarta, Indonesia 11480\
                                                                 kevin.rinaldy@binus.ac.id
  ----------------------------- -------------------------------- ---------------------------
  Said Achmad*\                 Maulin Nasari*\                  Aaron Kristellino Hidayat\
  Computer Science,\            Computer Science,\               *Cyber Security,\
  School of Computer Science\   School of Computer Science\      School of Computer Science\
  Bina Nusantara University\    Bina Nusantara University\       Bina Nusantara University\
  *Jakarta, Indonesia 11480\    *Jakarta, Indonesia 11480\       *Jakarta, Indonesia 11480\
  said.achmad@binus.edu         maulin.nasari@binus.edu          aaron.hidayat@binus.ac.id

  ------------------------------------------------------------------------------------------

***Abstract---***Dengue risk is strongly influenced by climate
variability and delayed weather effects \[1\], \[2\]. This study
proposes a time series machine learning framework for early warning of
dengue risk using weekly case history and lagged weather signals,
including temperature, rainfall, and humidity. The workflow converts
surveillance and meteorological data into supervised sequences,
evaluates direct forecasts at multiple lead times through rolling origin
backtesting, and compares tree based and recurrent models with classical
baselines. The design is guided by evidence that dengue forecasting
studies often vary in validation quality \[3\], that local climate
effects can be nonlinear and delayed \[5\], and that large scale Indian
Ocean temperature anomalies may extend forecasting lead time \[8\].
Model interpretation is included through feature attribution so that the
most influential weather lags can be translated into operational early
warning information.

***Keywords---*** dengue forecasting, early warning, time series,
machine learning, LSTM, XGBoost, meteorological variables

**[I. INTRODUCTION]{.smallcaps}**

Dengue remains a major public health burden in tropical and subtropical
regions, with rising reported cases and expanding geographic risk \[1\],
\[2\]. For health agencies, the practical problem is not only estimating
case numbers, but producing warning signals early enough to guide vector
control, clinical readiness, and resource allocation before transmission
accelerates.

Leung et al. \[3\] reviewed dengue outbreak prediction models and found
wide variation in predictors, validation design, and reporting quality.
Their review shows that forecasting performance can be overstated when
temporal order is not respected, making leakage resistant evaluation
essential for any operational early warning study.

Lowe et al. \[5\] showed that climate effects on dengue can be nonlinear
and delayed. In Barbados, drought, rainfall, and temperature influenced
risk across different lag periods, supporting the use of lagged weather
features rather than only same week meteorological values.

Chen et al. \[8\] extended this perspective beyond local weather by
showing that Indian Ocean temperature anomalies can predict long term
global dengue trends. This suggests that large scale climate signals may
add lead time when they are combined with local weather and historical
case dynamics.

Based on these findings, this paper defines a compact time series
machine learning framework that integrates lagged weather signals with
historical cases, evaluates direct forecasts for 1, 2, 4, and 8 week
horizons using rolling origin backtesting, and applies feature
attribution to identify the weather lags most relevant to dengue risk
\[3\], \[5\], \[8\].

**[II. LITERATURE REVIEW]{.smallcaps}**

Prior dengue forecasting research can be grouped into statistical
models, machine learning, deep learning, climate signal integration, and
interpretability. Across these groups, the central issue is not only
accuracy but whether evaluation respects temporal order and whether the
output can support public health action \[3\].

Statistical studies established climate lag effects through regression
and ARIMA variants. Hii et al. identified delayed climate effects on
dengue incidence in Singapore \[9\], Phung et al. compared climate-based
dengue prediction models in Can Tho City, Vietnam \[13\], and Lowe et
al. showed that seasonal climate forecasts can support dengue
forecasting in Brazil \[16\]. Their main limitation is reduced
flexibility for threshold effects and rapid operational updates.

Machine learning studies address nonlinear patterns more directly.
Random Forest, SVM, neural networks, ensemble methods, and support
vector regression have been evaluated for dengue prediction in Colombia,
Peru, and Indonesia \[10\], \[12\], \[17\]. These methods improve
predictive flexibility, but many studies still use short prediction
horizons or limited lag exploration.

Deep learning is useful when longer temporal dependence is important.
LSTM, attention-enhanced LSTM, and large-scale multivariate sequence
models can capture sequential structure in case and climate data \[11\],
\[14\], \[18\]. Recent work also integrates large scale climate
indicators such as ENSO, IOD, or Indian Ocean anomalies to increase lead
time beyond local weather alone \[8\], \[19\].

Recent studies are moving toward explainable early warning. Explainable
machine learning models, attention-based sequence models, and
interpretable tree-based tools show that lag attribution can make
forecasts more actionable \[7\], \[15\], \[20\]. The remaining gap is a
rigorous but practical pipeline that combines lagged weather features,
historical case momentum, multi horizon forecasting, rolling origin
validation, and interpretable outputs.

**III. METHODOLOGY**

*A. Research Framework*

This study uses weekly dengue case counts and weather observations to
forecast dengue burden at h = 1, 2, 4, and 8 weeks ahead. Each forecast
is trained directly for its own horizon, using lagged case counts,
lagged meteorological variables, rolling summaries, and seasonal
indicators. The workflow prioritizes data that health agencies and
weather services commonly collect, while optional climate indices can be
appended when available \[3\], \[8\], \[16\], \[19\].

Fig. 1 shows the operational flow from input data to risk outputs.

![](media/image1.png){width="3.08in" height="4.2in"}

Fig. 1. Proposed operational workflow for weekly dengue early warning.

*B. Data Sources and Temporal Alignment*

The core inputs are weekly dengue surveillance counts and weather
observations covering temperature, rainfall, and relative humidity
\[5\], \[6\], \[9\], \[13\]. Daily weather records are aggregated to
epidemiological weeks, then merged with case data after duplicate
removal, unit standardization, and timestamp checks. Optional ENSO or
Indian Ocean indicators can be added to support longer lead times \[8\],
\[19\].

Table I summarizes the inputs and derived predictors used by the
framework.

**TABLE I\
OPERATIONAL INPUTS AND DERIVED PREDICTORS**

  -----------------------------------------------------------------------
  **Source**         **Variables**                       **Role**
  ------------------ ----------------------------------- ----------------
  Surveillance       Weekly dengue cases; case lags 1 to Autoregressive
                     12 weeks; rolling case summaries    signal and
                                                         outbreak
                                                         momentum

  Weather            Temperature, rainfall, humidity;    Environmental
                     lags 1 to 12 weeks; moving averages transmission
                                                         drivers

  Calendar           Week of year; month; seasonal       Short term
                     indicators                          persistence and
                                                         annual
                                                         seasonality

  Climate\           ENSO or Indian Ocean anomaly        Extended lead
  (optional)         indices                             time context
  -----------------------------------------------------------------------

*C. Data Preprocessing and Feature Construction*

Preprocessing is performed separately inside each backtesting fold to
prevent leakage. Official zero case counts are preserved, genuinely
missing values are flagged, short weather gaps are filled with time
aware interpolation, and implausible sensor errors are corrected only
when they violate physical ranges.

Supervised features include case lags, weather lags from 1 to 12 weeks,
moving averages over 2, 4, and 8 weeks, cumulative rainfall, and week of
year encodings. For LSTM, input windows of 8, 12, and 16 weeks are
compared to select the most useful history length \[7\], \[11\].

The target is future weekly dengue incidence. Forecasts can be evaluated
as numeric counts and converted into low, medium, or high risk levels
using historical quantiles or local outbreak thresholds.

*D. Forecasting Models*

The benchmark set includes persistence, seasonal naive, autoregressive
models with exogenous variables, XGBoost, and LSTM. XGBoost is used for
nonlinear interactions among lagged variables \[21\], while LSTM is used
for longer sequence dependence \[6\], \[7\], \[11\].

For each horizon, model tuning is restricted to the training and
validation segments. XGBoost tuning covers tree depth, learning rate,
number of trees, subsampling, and column sampling. LSTM tuning covers
input window, hidden units, dropout, batch size, and learning rate.

*E. Backtesting and Hyperparameter Tuning*

Evaluation uses rolling origin backtesting with an expanding training
window. Each iteration trains on past weeks, validates on the next
block, tests on the next unseen segment, then moves the forecast origin
forward. This avoids the leakage created by random train test splits
\[3\], \[12\].

Lag selection, scaling, imputation, sequence construction, and
hyperparameter tuning are nested inside each origin. Final performance
is reported as the mean and dispersion of scores across origins and
horizons.

Table II lists the shared benchmarking settings.

**TABLE II\
MODEL DEVELOPMENT AND EVALUATION SETTINGS**

  ------------------------------------------------------------------------
  **Element**     **Configuration**       **Purpose**
  --------------- ----------------------- --------------------------------
  Horizons        1, 2, 4, and 8 weeks    Immediate and medium term action
                  ahead                   

  Validation      Rolling origin with     Leakage resistant testing
                  expanding training      
                  window                  

  Tuning          Nested time aware       Fair model selection
                  search inside training  
                  folds                   

  Models          Persistence, seasonal   Transparent benchmark and
                  naive, ARIMAX, XGBoost, nonlinear learning
                  and LSTM                

  Metrics         MAE, RMSE, sMAPE,       Numerical and operational
                  correlation, precision, assessment
                  recall, F1              
  ------------------------------------------------------------------------

*F. Evaluation Metrics and Early Warning Output*

Numeric accuracy is reported with MAE, RMSE, symmetric MAPE, and
correlation or R². When forecasts are converted to alert categories,
precision, recall, and F1 score are reported, with special attention to
high risk recall because missed outbreaks are costly \[15\].

Results are compared separately for 1, 2, 4, and 8 week horizons because
the best model for immediate warning may differ from the best model for
medium term planning.

*G. Model Interpretation and Reproducibility*

Interpretation focuses on which weather variables and lags drive high
risk forecasts. SHAP values are used for XGBoost, while lag ablation or
permutation importance is used for sequence models \[22\]. These outputs
help check whether influential lags match plausible dengue delay
patterns \[5\], \[6\], \[7\].

Reproducibility is supported by fixed preprocessing rules, documented
lag definitions, saved temporal splits, fixed random seeds, and
aggregated data only, so individual patient identifiers are not
required.

**[IV. EXPERIMENTAL SETUP AND IMPLEMENTATION]{.smallcaps}**

*A. Study Area and Dataset Construction*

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

*B. Feature Engineering*

The supervised dataset was built separately for each forecast horizon `h in {1, 2, 4, 8}`. For each municipality and week `t`, the target is dengue cases at week `t+h`. Predictors include municipality-level case lags, DKI-wide case lags, rolling case averages, lagged weather variables, rolling weather summaries, seasonal encodings, and a neighboring-municipality pressure feature. Case lags were constructed at 1, 2, 3, 4, 8, 12, 26, and 52 weeks. Weather lags were constructed at 1, 2, 3, 4, 8, and 12 weeks. Rolling summaries used 2-, 4-, 8-, and 12-week windows. Calendar features include week number, month, and sine/cosine week-of-year encodings.

To test whether weather adds value beyond dengue autocorrelation, models were evaluated under four feature groups: case history only, weather only, case history plus weather, and a full spatial feature set. The full spatial set includes all case and weather features together with neighboring-municipality case pressure.

*C. Forecasting and Alert Tasks*

Two tasks were evaluated. The first task is numerical count forecasting, where models predict future weekly dengue cases for each municipality. The second task is high-risk alert prediction, where a municipality-week is labeled high risk if its case count is greater than or equal to the pooled 80th percentile of historical municipality-week cases across all six spatial units in the training period of that fold. The threshold is recomputed inside each training fold to avoid information leakage; across horizons, the fold-specific thresholds ranged from 6 to 8 cases. In the held-out evaluation blocks, high-risk prevalence was 52.4%, 53.4%, 54.7%, and 57.3% for the 1-, 2-, 4-, and 8-week horizons, respectively. These prevalences are higher than 20% because the test blocks include higher-incidence periods than the historical training distribution; therefore, AUPRC is interpreted relative to the no-skill baseline prevalence for each horizon.

The count-forecasting benchmark includes persistence, 4-week moving average, seasonal naive, Ridge regression, Random Forest regression, and XGBoost regression. The high-risk alert benchmark includes thresholded count forecasts and direct classifiers using logistic regression, Random Forest classification, and XGBoost classification. For thresholded count forecasts, a predicted alert is produced when the predicted count exceeds the training-fold 80th-percentile threshold. For direct classifiers, precision, recall, and F1-score use a probability threshold of 0.5, while AUPRC and AUROC use continuous model scores. Persistence remains a required benchmark because short-term infectious disease forecasts can otherwise appear artificially strong when compared only with weak baselines.

*D. Rolling-Origin Evaluation*

All experiments use direct multi-horizon rolling-origin validation with time-based splits. Separate supervised targets are built for 1-, 2-, 4-, and 8-week lead times, and predictions for week t+h use only case and weather information available at forecast origin week t. Each fold trains on the earliest contiguous weeks, tests on the next unseen held-out block containing 26 weekly observations per municipality, and then advances the origin forward by one year. The three held-out test blocks are 19 November 2022--7 May 2023, 12 November 2023--29 April 2024, and 4 November 2024--23 April 2025, yielding 468 municipality-week predictions per horizon across all folds. Model fitting, imputation, scaling, one-hot encoding, and high-risk threshold selection are performed using only the training portion of each fold. Spatial features use only same-week or lagged neighboring case information available at the forecast origin, not future case values. The evaluation reports average results across folds for all horizons.

For count forecasts, performance is measured using mean absolute error (MAE), root mean squared error (RMSE), and MAE skill relative to persistence:

Skill = 1 - MAE_model / MAE_persistence.

For alert prediction, performance is measured using precision, recall, F1-score, area under the precision-recall curve (AUPRC), area under the receiver operating characteristic curve (AUROC), and false alerts per test fold. Because the positive-class prevalence in the held-out blocks is high, the prevalence value is also reported as the no-skill AUPRC reference.

**[V. RESULTS AND DISCUSSION]{.smallcaps}**

*A. Count Forecasting Results*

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

*B. High-Risk Alert Results*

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

*C. Ablation Results*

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

*D. Discussion*

The findings highlight a persistence barrier in dengue early-warning prediction for DKI Jakarta. In immediate 1- and 2-week forecasts, the latest observed dengue counts are difficult to outperform. This is expected in infectious disease surveillance because dengue incidence has strong short-term autocorrelation and weekly reporting continuity. As the forecast horizon increases, however, persistence becomes less reliable. The 8-week result shows that a spatial Random Forest model can provide modest positive skill, suggesting that municipality-level structure and neighboring case pressure become more informative for medium-term planning.

The ablation results also clarify the role of weather. Rainfall, temperature, humidity, and wind are epidemiologically relevant to mosquito ecology and transmission, but in this public-data setting they do not outperform incidence history when used alone. The practical interpretation is not that weather is irrelevant, but that weather features should be used together with surveillance history and spatial case context. This agrees with prior dengue forecasting reviews that emphasize careful temporal validation and local context rather than assuming that climate variables always improve predictive skill [3], [5], [16].

For operational use, the most defensible output of the current system is a high-risk alert, not an exact case-count forecast. The best alert models achieve AUPRC above 0.89 across all horizons, with F1-scores from 0.798 to 0.840. These results support further evaluation of public surveillance and meteorological data for warning-level decision support, while also showing that simple baselines must remain part of any evaluation.

**[VI. CONCLUSION]{.smallcaps}**

This study evaluated dengue early-warning prediction for DKI Jakarta using weekly public surveillance data and NASA POWER weather signals. A municipality-level panel dataset was constructed from 2016 to 2025, covering six spatial units and 3,180 municipality-week observations. Under rolling-origin validation, persistence was the strongest model for 1- and 2-week count forecasts, while a 4-week moving average and a spatial Random Forest model provided modest positive skill at 4- and 8-week horizons. For high-risk alert prediction, the best models achieved AUPRC values from 0.894 to 0.913, indicating that alert-level warning is more reliable than exact count prediction.

The main contribution is a leakage-resistant, public-data dengue forecasting benchmark for DKI Jakarta that compares strong baselines, machine learning models, weather features, and spatial case dynamics. The results show that historical incidence remains the dominant predictor, weather-only models are insufficient, and spatial information can improve longer-horizon forecasting. Future work should align the surveillance data with an official epidemiological-week calendar, incorporate official outbreak thresholds, test population-normalized incidence, and evaluate additional environmental or intervention variables such as vector control, mobility, land use, and local BMKG station observations.

**[REFERENCES]{.smallcaps}**

\[1\] World Health Organization, \"Dengue,\" Aug. 21, 2025. Accessed:
May 7, 2026. \[Online\]. Available:
https://www.who.int/news-room/fact-sheets/detail/dengue-and-severe-dengue

\[2\] World Health Organization, \"Dengue - Global situation,\" Disease
Outbreak News, May 30, 2024. Accessed: May 7, 2026. \[Online\].
Available:
https://www.who.int/emergencies/disease-outbreak-news/item/2024-DON518

\[3\] X. Y. Leung, R. M. Islam, M. Adhami, D. Ilic, L. McDonald, S.
Palawaththa, B. Diug, S. U. Munshi, and M. N. Karim, \"A systematic
review of dengue outbreak prediction models: Current scenario and future
directions,\" PLoS Negl. Trop. Dis., vol. 17, no. 2, p. e0010631, Feb.
2023, doi: 10.1371/journal.pntd.0010631.

\[4\] C. P. Simmons, J. J. Farrar, N. V. Chau, and B. Wills, \"Dengue,\"
N. Engl. J. Med., vol. 366, no. 15, pp. 1423-1432, Apr. 2012, doi:
10.1056/NEJMra1110265.

\[5\] R. Lowe et al., \"Nonlinear and delayed impacts of climate on
dengue risk in Barbados: A modelling study,\" PLoS Med., vol. 15, no. 7,
p. e1002613, Jul. 2018, doi: 10.1371/journal.pmed.1002613.

\[6\] X. Lu, S. Y. Teh, C. J. Tay, N. F. A. Kassim, P. S. Fam, and E.
Soewono, \"Application of multiple linear regression model and long
short-term memory with compartmental model to forecast dengue cases in
Selangor, Malaysia based on climate variables,\" Infect. Dis. Model.,
vol. 10, no. 1, pp. 240-256, Mar. 2025, doi: 10.1016/j.idm.2024.10.007.

\[7\] X. Chen and P. Moraga, \"Forecasting dengue across Brazil with
LSTM neural networks and SHAP-driven lagged climate and spatial
effects,\" BMC Public Health, vol. 25, art. no. 973, Mar. 2025, doi:
10.1186/s12889-025-22106-7.

\[8\] Y. Chen et al., \"Indian Ocean temperature anomalies predict
long-term global dengue trends,\" Science, vol. 384, no. 6696, pp.
639-646, May 2024, doi: 10.1126/science.adj4427.

\[9\] Y. L. Hii, J. Rocklov, N. Ng, C. S. Tang, F. Y. Pang, and R.
Sauerborn, \"Climate variability and increase in intensity and magnitude
of dengue incidence in Singapore,\" Glob. Health Action, vol. 2, Nov.
2009, doi: 10.3402/gha.v2i0.2036.

\[10\] N. Zhao et al., \"Machine learning and dengue forecasting:
Comparing random forests and artificial neural networks for predicting
dengue burden at national and sub-national scales in Colombia,\" PLoS
Negl. Trop. Dis., vol. 14, no. 9, p. e0008056, Sep. 2020, doi:
10.1371/journal.pntd.0008056.

\[11\] M. A. Majeed, H. Z. M. Shafri, Z. Zulkafli, and A. Wayayok, \"A
deep learning approach for dengue fever prediction in Malaysia using
LSTM with spatial attention,\" Int. J. Environ. Res. Public Health, vol.
20, no. 5, p. 4130, Feb. 2023, doi: 10.3390/ijerph20054130.

\[12\] A. L. Buczak, B. Baugher, L. J. Moniz, T. Bagley, S. M. Babin,
and E. Guven, \"Ensemble method for dengue prediction,\" PLoS ONE, vol.
13, no. 1, p. e0189988, Jan. 2018, doi: 10.1371/journal.pone.0189988.

\[13\] D. Phung, C. Huang, S. Rutherford, C. Chu, X. Wang, M. Nguyen, N.
H. Nguyen, and C. D. Manh, \"Identification of the prediction model for
dengue incidence in Can Tho city, a Mekong Delta area in Vietnam,\" Acta
Trop., vol. 141, pt. A, pp. 88-96, Jan. 2015, doi:
10.1016/j.actatropica.2014.10.005.

\[14\] V.-H. Nguyen et al., \"Deep learning models for forecasting
dengue fever based on climate data in Vietnam,\" PLoS Negl. Trop. Dis.,
vol. 16, no. 6, p. e0010509, Jun. 2022, doi:
10.1371/journal.pntd.0010509.

\[15\] R. Aleixo, F. Kon, R. Rocha, M. S. Camargo, and R. Y. de Camargo,
\"Predicting dengue outbreaks with explainable machine learning,\" in
Proc. 22nd IEEE/ACM Int. Symp. Cluster, Cloud and Internet Computing
(CCGrid), Taormina, Italy, May 2022, pp. 940-947, doi:
10.1109/CCGrid54584.2022.00114.

\[16\] R. Lowe, C. A. S. Coelho, C. Barcellos, M. S. Carvalho, R. D.
Catao, G. E. Coelho, W. M. Ramalho, and T. C. Bailey, \"Climate services
for dengue forecasting in Brazil,\" PLoS Negl. Trop. Dis., vol. 10, no.
9, p. e0004993, Sep. 2016, doi: 10.1371/journal.pntd.0004993.

\[17\] I. N. Tanawi, V. Vito, D. Sarwinda, H. Tasman, and G. F. Hertono,
\"Support vector regression for predicting the number of dengue
incidents in DKI Jakarta,\" Procedia Comput. Sci., vol. 179, pp.
747-753, 2021, doi: 10.1016/j.procs.2021.01.063.

\[18\] E. Mussumeci and F. Codeco Coelho, \"Large-scale multivariate
forecasting models for dengue - LSTM versus random forest regression,\"
Spat. Spatiotemporal Epidemiol., vol. 35, p. 100372, Nov. 2020, doi:
10.1016/j.sste.2020.100372.

\[19\] F. J. Colon-Gonzalez et al., \"Probabilistic seasonal dengue
forecasting in Vietnam: A modelling study using superensembles,\" PLoS
Med., vol. 18, no. 3, p. e1003542, Mar. 2021, doi:
10.1371/journal.pmed.1003542.

\[20\] M. S. Rahman, M. Amrin, and M. A. B. Shiddik, \"Dengue early
warning system and outbreak prediction tool in Bangladesh using
interpretable tree-based machine learning model,\" Health Sci. Rep.,
vol. 8, no. 5, p. e70726, May 2025, doi: 10.1002/hsr2.70726.

\[21\] T. Chen and C. Guestrin, \"XGBoost: A scalable tree boosting
system,\" in Proc. 22nd ACM SIGKDD Int. Conf. Knowledge Discovery and
Data Mining, San Francisco, CA, USA, Aug. 2016, pp. 785-794, doi:
10.1145/2939672.2939785.

\[22\] S. M. Lundberg and S.-I. Lee, \"A unified approach to
interpreting model predictions,\" in Proc. Adv. Neural Inf. Process.
Syst. 30, Long Beach, CA, USA, 2017, pp. 4765-4774.

[23] Dinas Kesehatan Provinsi DKI Jakarta, "PWS KLB (W2) dari PKM Kecamatan," Seksi Surveilans Epidemiologi dan Imunisasi, accessed May 7, 2026. [Online]. Available: https://surveilans-dinkes.jakarta.go.id/sarsbaru/pkm_pwskec.php

[24] NASA Langley Research Center, "Prediction Of Worldwide Energy Resources (POWER) Daily API," NASA POWER Project, accessed May 7, 2026. [Online]. Available: https://power.larc.nasa.gov/docs/services/api/temporal/daily/
