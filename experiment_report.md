# DKI Jakarta Dengue Early-Warning Experiment

## Dataset
- Dengue source: DKI Jakarta surveillance W2 portal (`https://surveilans-dinkes.jakarta.go.id/sarsbaru/pkm_pwskec.php`), disease code `03` / DHF, case type `penderita`.
- Weather source: NASA POWER daily point API at Jakarta coordinates (`lat=-6.2088`, `lon=106.8456`).
- Scraped weekly dengue rows: 530 total-week rows; 3180 city-week rows.
- Merged modeling rows before target trimming: 530.
- Weekly case range: 0 to 432; median 27.

## Best model by MAE
|   horizon_weeks | model       | feature_set   |   MAE_mean |   MAE_std |   RMSE_mean |   RMSE_std |   sMAPE_mean |   R2_mean |   MAE_skill_vs_persistence |
|----------------:|:------------|:--------------|-----------:|----------:|------------:|-----------:|-------------:|----------:|---------------------------:|
|               1 | Persistence | baseline      |    24.7418 |   16.0644 |     35.329  |    23.3863 |      34.6868 | -0.148419 |                          0 |
|               2 | Persistence | baseline      |    28.7747 |   19.3402 |     38.3074 |    26.4211 |      37.6208 | -0.352263 |                          0 |
|               4 | Persistence | baseline      |    35.3681 |   30.8289 |     44.8733 |    35.5551 |      41.697  | -0.589881 |                          0 |
|               8 | Persistence | baseline      |    42.8352 |   30.3633 |     56.1535 |    40.0295 |      51.8815 | -0.766389 |                          0 |

## Full model summary
|   horizon_weeks | model         | feature_set   |   MAE_mean |   MAE_std |   RMSE_mean |   RMSE_std |   sMAPE_mean |    R2_mean |   MAE_skill_vs_persistence |
|----------------:|:--------------|:--------------|-----------:|----------:|------------:|-----------:|-------------:|-----------:|---------------------------:|
|               1 | MovingAvg4    | baseline      |    29.1676 |   26.3401 |     36.4034 |    29.6464 |      34.5972 | -0.0766903 |                 -0.178881  |
|               1 | MovingAvg8    | baseline      |    32.5295 |   29.7064 |     39.5    |    33.5021 |      38.2716 | -0.216354  |                 -0.314762  |
|               1 | Persistence   | baseline      |    24.7418 |   16.0644 |     35.329  |    23.3863 |      34.6868 | -0.148419  |                  0         |
|               1 | RandomForest  | cases_only    |    40.4081 |   41.0981 |     50.2818 |    50.6679 |      44.5394 | -0.879224  |                 -0.633195  |
|               1 | RandomForest  | cases_weather |    47.3424 |   50.4889 |     56.2704 |    59.3399 |      52.6957 | -1.32301   |                 -0.913463  |
|               1 | RandomForest  | weather_only  |    60.4877 |   55.7479 |     69.179  |    61.1389 |      82.6542 | -2.99121   |                 -1.44476   |
|               1 | Ridge         | cases_only    |    28.2414 |   22.2021 |     35.2543 |    26.9432 |      34.3615 | -0.0335009 |                 -0.141449  |
|               1 | Ridge         | cases_weather |    29.5984 |   21.0997 |     36.8344 |    25.5141 |      41.052  | -0.240017  |                 -0.196294  |
|               1 | Ridge         | weather_only  |    53.817  |   49.8585 |     63.2451 |    56.9927 |      81.1617 | -2.30005   |                 -1.17515   |
|               1 | SeasonalNaive | baseline      |    68.9066 |   63.9523 |     80.6733 |    71.8979 |      83.4998 | -5.96136   |                 -1.78503   |
|               1 | XGBoost       | cases_only    |    47.6793 |   52.4187 |     56.378  |    60.9881 |      55.1366 | -1.24903   |                 -0.927077  |
|               1 | XGBoost       | cases_weather |    43.3331 |   46.6069 |     52.4891 |    55.9138 |      50.6668 | -0.913293  |                 -0.751416  |
|               1 | XGBoost       | weather_only  |    59.8618 |   51.0469 |     69.2728 |    56.9038 |      87.0704 | -3.23847   |                 -1.41946   |
|               2 | MovingAvg4    | baseline      |    31.6236 |   28.9475 |     39.4014 |    33.2212 |      37.4621 | -0.276132  |                 -0.0990071 |
|               2 | MovingAvg8    | baseline      |    35.568  |   33.8251 |     42.5299 |    37.2761 |      41.1381 | -0.421117  |                 -0.236085  |
|               2 | Persistence   | baseline      |    28.7747 |   19.3402 |     38.3074 |    26.4211 |      37.6208 | -0.352263  |                  0         |
|               2 | RandomForest  | cases_only    |    41.6869 |   38.46   |     51.8898 |    48.197  |      47.3701 | -1.118     |                 -0.448732  |
|               2 | RandomForest  | cases_weather |    48.0958 |   48.8345 |     56.7363 |    57.9111 |      54.352  | -1.49117   |                 -0.671459  |
|               2 | RandomForest  | weather_only  |    60.2242 |   54.7659 |     69.345  |    60.7025 |      82.0968 | -3.19933   |                 -1.09295   |
|               2 | Ridge         | cases_only    |    30.9912 |   26.048  |     38.3631 |    31.2247 |      37.5484 | -0.190118  |                 -0.0770292 |
|               2 | Ridge         | cases_weather |    32.3854 |   24.1662 |     40.4329 |    29.2771 |      45.3011 | -0.509282  |                 -0.12548   |
|               2 | Ridge         | weather_only  |    54.6135 |   48.9139 |     64.195  |    56.7278 |      81.8396 | -2.52253   |                 -0.897969  |
|               2 | SeasonalNaive | baseline      |    71.0275 |   62.5931 |     83.0637 |    71.4344 |      88.8388 | -6.73149   |                 -1.4684    |
|               2 | XGBoost       | cases_only    |    46.9995 |   48.675  |     57.5348 |    56.6463 |      54.3711 | -1.61143   |                 -0.633361  |
|               2 | XGBoost       | cases_weather |    46.0963 |   46.786  |     55.9086 |    55.9294 |      53.568  | -1.39704   |                 -0.601971  |
|               2 | XGBoost       | weather_only  |    59.8476 |   51.8443 |     69.3667 |    57.6897 |      84.9652 | -3.40552   |                 -1.07987   |
|               4 | MovingAvg4    | baseline      |    35.8379 |   31.5389 |     45.0731 |    38      |      42.4457 | -0.56038   |                 -0.0132826 |
|               4 | MovingAvg8    | baseline      |    41.546  |   40.1412 |     49.0331 |    44.1382 |      46.8569 | -0.728189  |                 -0.174674  |
|               4 | Persistence   | baseline      |    35.3681 |   30.8289 |     44.8733 |    35.5551 |      41.697  | -0.589881  |                  0         |
|               4 | RandomForest  | cases_only    |    43.1905 |   36.3464 |     54.2486 |    44.648  |      50.358  | -1.3489    |                 -0.221169  |
|               4 | RandomForest  | cases_weather |    48.3739 |   44.4573 |     58.9409 |    54.8585 |      55.4359 | -1.5358    |                 -0.367725  |
|               4 | RandomForest  | weather_only  |    62.1541 |   54.3748 |     71.4892 |    62.5636 |      84.7093 | -3.25472   |                 -0.757347  |
|               4 | Ridge         | cases_only    |    37.3918 |   33.0952 |     45.7795 |    38.8087 |      44.978  | -0.580689  |                 -0.0572174 |
|               4 | Ridge         | cases_weather |    39.2043 |   30.0566 |     47.7511 |    36.2067 |      54.2449 | -0.880403  |                 -0.108464  |
|               4 | Ridge         | weather_only  |    55.5168 |   48.4915 |     65.4658 |    57.7688 |      79.4814 | -2.44107   |                 -0.569683  |
|               4 | SeasonalNaive | baseline      |    68.9396 |   60.5311 |     82.3776 |    70.6594 |      86.1652 | -6.67189   |                 -0.9492    |
|               4 | XGBoost       | cases_only    |    48.203  |   39.451  |     60.1854 |    48.9251 |      57.2343 | -1.91571   |                 -0.362894  |
|               4 | XGBoost       | cases_weather |    47.5791 |   41.709  |     57.2553 |    51.9363 |      58.0634 | -1.36566   |                 -0.345254  |
|               4 | XGBoost       | weather_only  |    62.4622 |   51.7655 |     72.4566 |    59.9688 |      88.9706 | -3.55067   |                 -0.766058  |
|               8 | MovingAvg4    | baseline      |    48.8736 |   42.928  |     59.9484 |    49.0518 |      53.5029 | -0.77582   |                 -0.14097   |
|               8 | MovingAvg8    | baseline      |    52.0446 |   48.7846 |     61.766  |    53.3394 |      55.9307 | -0.800381  |                 -0.214998  |
|               8 | Persistence   | baseline      |    42.8352 |   30.3633 |     56.1535 |    40.0295 |      51.8815 | -0.766389  |                  0         |
|               8 | RandomForest  | cases_only    |    60.9921 |   43.9201 |     72.8378 |    50.844  |      67.661  | -2.46263   |                 -0.423879  |
|               8 | RandomForest  | cases_weather |    53.9369 |   38.2183 |     65.1735 |    43.7564 |      61.1957 | -1.76403   |                 -0.259173  |
|               8 | RandomForest  | weather_only  |    61.1109 |   46.045  |     73.9915 |    54.7092 |      82.6611 | -2.55437   |                 -0.426653  |
|               8 | Ridge         | cases_only    |    52.8573 |   51.2204 |     64.3376 |    56.5848 |      57.9322 | -0.930014  |                 -0.233971  |
|               8 | Ridge         | cases_weather |    52.7458 |   41.2732 |     62.5297 |    45.6031 |      73.7081 | -1.28954   |                 -0.231366  |
|               8 | Ridge         | weather_only  |    55.6537 |   41.8453 |     68.1708 |    50.5651 |      79.7535 | -1.94433   |                 -0.299253  |
|               8 | SeasonalNaive | baseline      |    70.5934 |   53.3927 |     85.8134 |    64.9803 |      88.0923 | -5.31161   |                 -0.648025  |
|               8 | XGBoost       | cases_only    |    65.568  |   50.5564 |     77.8124 |    56.9774 |      72.6089 | -2.63165   |                 -0.530705  |
|               8 | XGBoost       | cases_weather |    51.0238 |   37.1423 |     61.7899 |    42.4695 |      64.0609 | -1.2636    |                 -0.191167  |
|               8 | XGBoost       | weather_only  |    62.0646 |   43.5231 |     74.4454 |    51.5694 |      86.837  | -2.73555   |                 -0.448918  |

## High-risk alert recall
|   horizon_weeks | model         | feature_set   |   precision_mean |   recall_mean |   f1_mean |
|----------------:|:--------------|:--------------|-----------------:|--------------:|----------:|
|               1 | MovingAvg4    | baseline      |         0.803232 |      0.851892 |  0.824933 |
|               1 | MovingAvg8    | baseline      |         0.77128  |      0.80284  |  0.782871 |
|               1 | Persistence   | baseline      |         0.808503 |      0.790786 |  0.798758 |
|               1 | RandomForest  | cases_only    |         0.888514 |      0.804273 |  0.810095 |
|               1 | RandomForest  | cases_weather |         0.894389 |      0.790667 |  0.803972 |
|               1 | RandomForest  | weather_only  |         0.461905 |      0.194401 |  0.253584 |
|               1 | Ridge         | cases_only    |         0.882179 |      0.804273 |  0.825042 |
|               1 | Ridge         | cases_weather |         0.922571 |      0.749135 |  0.801396 |
|               1 | Ridge         | weather_only  |         0.834286 |      0.447745 |  0.501998 |
|               1 | SeasonalNaive | baseline      |         0.602241 |      0.407713 |  0.44302  |
|               1 | XGBoost       | cases_only    |         0.81139  |      0.741616 |  0.758613 |
|               1 | XGBoost       | cases_weather |         0.908102 |      0.752238 |  0.791992 |
|               1 | XGBoost       | weather_only  |         0.397959 |      0.212193 |  0.255551 |
|               2 | MovingAvg4    | baseline      |         0.762416 |      0.802453 |  0.77957  |
|               2 | MovingAvg8    | baseline      |         0.738967 |      0.759307 |  0.744428 |
|               2 | Persistence   | baseline      |         0.831066 |      0.816203 |  0.822771 |
|               2 | RandomForest  | cases_only    |         0.833752 |      0.776479 |  0.786097 |
|               2 | RandomForest  | cases_weather |         0.838442 |      0.731097 |  0.76574  |
|               2 | RandomForest  | weather_only  |         0.56044  |      0.231633 |  0.292241 |
|               2 | Ridge         | cases_only    |         0.838967 |      0.765626 |  0.79051  |
|               2 | Ridge         | cases_weather |         0.77591  |      0.670975 |  0.710109 |
|               2 | Ridge         | weather_only  |         0.613095 |      0.422597 |  0.463492 |
|               2 | SeasonalNaive | baseline      |         0.646218 |      0.402015 |  0.455843 |
|               2 | XGBoost       | cases_only    |         0.810941 |      0.743743 |  0.757558 |
|               2 | XGBoost       | cases_weather |         0.777596 |      0.67417  |  0.701926 |
|               2 | XGBoost       | weather_only  |         0.561224 |      0.238435 |  0.29347  |
|               4 | MovingAvg4    | baseline      |         0.729299 |      0.7718   |  0.74444  |
|               4 | MovingAvg8    | baseline      |         0.702686 |      0.717996 |  0.702096 |
|               4 | Persistence   | baseline      |         0.778005 |      0.758813 |  0.764453 |
|               4 | RandomForest  | cases_only    |         0.871614 |      0.719852 |  0.759964 |
|               4 | RandomForest  | cases_weather |         0.880861 |      0.747752 |  0.775785 |
|               4 | RandomForest  | weather_only  |         0.558442 |      0.231364 |  0.307448 |
|               4 | Ridge         | cases_only    |         0.81943  |      0.698825 |  0.742032 |
|               4 | Ridge         | cases_weather |         0.881493 |      0.631416 |  0.706899 |
|               4 | Ridge         | weather_only  |         0.557823 |      0.385995 |  0.426221 |
|               4 | SeasonalNaive | baseline      |         0.678431 |      0.418867 |  0.466539 |
|               4 | XGBoost       | cases_only    |         0.804679 |      0.649113 |  0.679345 |
|               4 | XGBoost       | cases_weather |         0.773571 |      0.615099 |  0.653532 |
|               4 | XGBoost       | weather_only  |         0.547619 |      0.196399 |  0.256829 |
|               8 | MovingAvg4    | baseline      |         0.681269 |      0.719925 |  0.69386  |
|               8 | MovingAvg8    | baseline      |         0.680403 |      0.700501 |  0.681237 |
|               8 | Persistence   | baseline      |         0.728345 |      0.687081 |  0.699364 |
|               8 | RandomForest  | cases_only    |         0.75     |      0.434569 |  0.474666 |
|               8 | RandomForest  | cases_weather |         0.70802  |      0.473969 |  0.515641 |
|               8 | RandomForest  | weather_only  |         0.542857 |      0.235431 |  0.306606 |
|               8 | Ridge         | cases_only    |         0.683157 |      0.568074 |  0.603592 |
|               8 | Ridge         | cases_weather |         0.779275 |      0.460808 |  0.534716 |
|               8 | Ridge         | weather_only  |         0.616883 |      0.385656 |  0.444913 |
|               8 | SeasonalNaive | baseline      |         0.716527 |      0.399417 |  0.456606 |
|               8 | XGBoost       | cases_only    |         0.764652 |      0.439496 |  0.47933  |
|               8 | XGBoost       | cases_weather |         0.588435 |      0.458333 |  0.498557 |
|               8 | XGBoost       | weather_only  |         0.537815 |      0.252914 |  0.316858 |

## Paper interpretation note
Use these outputs as preliminary empirical results. The DKI portal is an HTML surveillance table, so archive the raw HTML/CSV snapshot with the paper for reproducibility. NASA POWER is fully API-reproducible.