# Municipality-Level DKI Dengue Early-Warning Benchmark

## Dataset
- Spatial units: Jakarta Barat, Jakarta Pusat, Jakarta Selatan, Jakarta Timur, Jakarta Utara, Kab. Kep. Seribu.
- Panel rows: 3180 across 530 weeks.
- Municipality weekly case range: 0 to 296; median 2.
- Weather: NASA POWER by municipality centroid; rainfall, temperature, humidity, wind.

## Best count forecast by MAE
|   horizon_weeks | model        | feature_set   |   MAE_mean |   RMSE_mean |   MAE_skill_vs_persistence |
|----------------:|:-------------|:--------------|-----------:|------------:|---------------------------:|
|               1 | Persistence  | baseline      |    8.36111 |     15.8576 |                  0         |
|               2 | Persistence  | baseline      |   10.1197  |     17.6456 |                  0         |
|               4 | MovingAvg4   | baseline      |   11.7799  |     20.3194 |                  0.0432142 |
|               8 | RandomForest | full_spatial  |   12.8015  |     22.0429 |                  0.0907401 |

## Best high-risk alert by AUPRC
|   horizon_weeks | model           | feature_set   |   precision |   recall |       f1 |    auprc |    auroc |   false_alerts |
|----------------:|:----------------|:--------------|------------:|---------:|---------:|---------:|---------:|---------------:|
|               1 | RandomForestCls | cases_weather |    0.820196 | 0.862355 | 0.839564 | 0.912659 | 0.928302 |        14      |
|               2 | MovingAvg4      | baseline      |    0.845026 | 0.811217 | 0.826911 | 0.907731 | 0.916932 |        10.6667 |
|               4 | MovingAvg4      | baseline      |    0.853413 | 0.800067 | 0.824477 | 0.894059 | 0.915478 |        10.6667 |
|               8 | MovingAvg4      | baseline      |    0.845893 | 0.76308  | 0.798049 | 0.906547 | 0.911701 |        11.3333 |

## Key interpretation
The upgraded panel benchmark tests whether municipality-level spatial structure, NASA POWER weather, and historical case dynamics improve dengue early warning beyond persistence. Positive alert AUPRC for classifier models may support an operational warning narrative even when count MAE remains difficult to improve over persistence.