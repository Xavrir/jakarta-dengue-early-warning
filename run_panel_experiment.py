from __future__ import annotations

import io
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import requests
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import average_precision_score, f1_score, mean_absolute_error, mean_squared_error, precision_score, recall_score, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

try:
    from xgboost import XGBClassifier, XGBRegressor
except Exception:
    XGBClassifier = None
    XGBRegressor = None


BASE = Path(__file__).resolve().parent
OUT = BASE / "panel_outputs"
RAW = OUT / "raw"
FIG = OUT / "figures"
RAW.mkdir(parents=True, exist_ok=True)
FIG.mkdir(parents=True, exist_ok=True)

CITY_COORDS = {
    "Jakarta Pusat": (-6.1865, 106.8341),
    "Jakarta Utara": (-6.1384, 106.8639),
    "Jakarta Barat": (-6.1683, 106.7588),
    "Jakarta Selatan": (-6.2615, 106.8106),
    "Jakarta Timur": (-6.2250, 106.9004),
    "Kab. Kep. Seribu": (-5.7985, 106.5072),
}
HORIZONS = [1, 2, 4, 8]
CALENDAR = ["week", "month", "week_sin", "week_cos", "city"]


def load_city_cases() -> pd.DataFrame:
    path = BASE / "dki_dengue_weekly_city_2016_2025.csv"
    if not path.exists():
        raise FileNotFoundError("Run run_experiment.py first to scrape DKI city-week cases")
    df = pd.read_csv(path, parse_dates=["week_start"])
    return df[df["city"].isin(CITY_COORDS)].copy()


def fetch_weather(city: str, lat: float, lon: float) -> pd.DataFrame:
    safe = city.replace(" ", "_").replace(".", "")
    raw_path = RAW / f"nasa_power_{safe}_daily.csv"
    if raw_path.exists():
        text = raw_path.read_text(encoding="utf-8")
    else:
        url = (
            "https://power.larc.nasa.gov/api/temporal/daily/point"
            "?parameters=PRECTOTCORR,T2M,T2M_MAX,T2M_MIN,RH2M,WS2M"
            f"&community=AG&longitude={lon}&latitude={lat}&start=20160101&end=20260107&format=CSV"
        )
        response = requests.get(url, timeout=120)
        response.raise_for_status()
        text = response.text
        raw_path.write_text(text, encoding="utf-8")
    lines = text.splitlines()
    start = next(i for i, line in enumerate(lines) if line.startswith("YEAR,"))
    daily = pd.read_csv(io.StringIO("\n".join(lines[start:]))).replace(-999, np.nan)
    daily["date"] = pd.to_datetime(daily["YEAR"].astype(str) + daily["DOY"].astype(str), format="%Y%j")
    daily["year"] = daily["date"].dt.year
    daily["week"] = ((daily["date"] - pd.to_datetime(daily["year"].astype(str) + "-01-01")).dt.days // 7) + 1
    weekly = daily.groupby(["year", "week"], as_index=False).agg(
        rain_mm=("PRECTOTCORR", "sum"),
        temp_c=("T2M", "mean"),
        temp_max_c=("T2M_MAX", "mean"),
        temp_min_c=("T2M_MIN", "mean"),
        humidity_pct=("RH2M", "mean"),
        wind_ms=("WS2M", "mean"),
        rain_days=("PRECTOTCORR", lambda x: int((x > 1).sum())),
    )
    weekly["city"] = city
    weekly["week_start"] = pd.to_datetime(weekly["year"].astype(str) + "-01-01") + pd.to_timedelta((weekly["week"] - 1) * 7, unit="D")
    return weekly


def make_panel() -> pd.DataFrame:
    cases = load_city_cases()
    weather = pd.concat([fetch_weather(city, lat, lon) for city, (lat, lon) in CITY_COORDS.items()], ignore_index=True)
    weather.to_csv(OUT / "nasa_power_municipality_weekly_2016_2026.csv", index=False)
    dki_total = cases.groupby("week_start", as_index=False)["cases"].sum().rename(columns={"cases": "dki_total_cases"})
    df = cases.merge(weather.drop(columns=["year", "week"]), on=["city", "week_start"], how="left")
    df = df.merge(dki_total, on="week_start", how="left")
    df = df.sort_values(["city", "week_start"]).reset_index(drop=True)
    df["month"] = df["week_start"].dt.month
    df["week_sin"] = np.sin(2 * np.pi * df["week"] / 53)
    df["week_cos"] = np.cos(2 * np.pi * df["week"] / 53)

    for group_col, prefix_col in [("city", "cases"), (None, "dki_total_cases")]:
        grouped = df.groupby(group_col)[prefix_col] if group_col else df[prefix_col]
        for lag in [1, 2, 3, 4, 8, 12, 26, 52]:
            df[f"{prefix_col}_lag_{lag}"] = grouped.shift(lag) if group_col else df[prefix_col].shift(lag)
        for window in [2, 4, 8, 12]:
            df[f"{prefix_col}_roll_{window}"] = grouped.shift(1).rolling(window).mean().reset_index(level=0, drop=True) if group_col else df[prefix_col].shift(1).rolling(window).mean()

    for col in ["rain_mm", "temp_c", "temp_max_c", "temp_min_c", "humidity_pct", "wind_ms", "rain_days"]:
        g = df.groupby("city")[col]
        for lag in [1, 2, 3, 4, 8, 12]:
            df[f"{col}_lag_{lag}"] = g.shift(lag)
        for window in [2, 4, 8, 12]:
            agg = g.shift(1).rolling(window)
            df[f"{col}_roll_{window}"] = (agg.sum() if col in ["rain_mm", "rain_days"] else agg.mean()).reset_index(level=0, drop=True)

    # Same-week cross-city outbreak pressure available at forecast origin.
    city_counts = df.pivot(index="week_start", columns="city", values="cases")
    other_city = city_counts.sum(axis=1).to_frame("all_cases").join(city_counts)
    for city in city_counts.columns:
        other_city[city] = other_city["all_cases"] - other_city[city]
    other_long = other_city.drop(columns="all_cases").stack().rename("neighbor_cases_same_week").reset_index()
    other_long.columns = ["week_start", "city", "neighbor_cases_same_week"]
    df = df.merge(other_long, on=["week_start", "city"], how="left")
    for lag in [1, 2, 4, 8]:
        df[f"neighbor_cases_lag_{lag}"] = df.groupby("city")["neighbor_cases_same_week"].shift(lag)

    for h in HORIZONS:
        df[f"target_h{h}"] = df.groupby("city")["cases"].shift(-h)
    df.to_csv(OUT / "panel_weekly_features.csv", index=False)
    return df


def folds_by_time(dates: pd.Series, initial_weeks=260, val_weeks=52, test_weeks=26, step=52):
    uniq = np.array(sorted(dates.unique()))
    folds = []
    origin = initial_weeks
    while origin + val_weeks + test_weeks <= len(uniq):
        train_dates = uniq[: origin + val_weeks]
        test_dates = uniq[origin + val_weeks : origin + val_weeks + test_weeks]
        folds.append((train_dates, test_dates))
        origin += step
    return folds


def reg_metrics(y, pred):
    return {"MAE": mean_absolute_error(y, pred), "RMSE": float(np.sqrt(mean_squared_error(y, pred)))}


def preprocessor(cols: list[str]) -> ColumnTransformer:
    cat = ["city"] if "city" in cols else []
    num = [c for c in cols if c not in cat]
    return ColumnTransformer([
        ("num", Pipeline([("imp", SimpleImputer()), ("scale", StandardScaler())]), num),
        ("cat", OneHotEncoder(handle_unknown="ignore"), cat),
    ])


def evaluate(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    all_features = [c for c in df.columns if any(x in c for x in ["_lag_", "_roll_"]) or c in CALENDAR]
    feature_sets = {
        "cases_only": [c for c in all_features if "cases" in c] + CALENDAR,
        "weather_only": [c for c in all_features if any(k in c for k in ["rain_mm", "temp", "humidity", "wind", "rain_days"])] + CALENDAR,
        "cases_weather": all_features,
        "full_spatial": all_features + ["neighbor_cases_same_week"],
    }
    feature_sets = {k: list(dict.fromkeys(v)) for k, v in feature_sets.items()}
    rows, pred_rows, alert_rows = [], [], []

    for h in HORIZONS:
        target = f"target_h{h}"
        data = df.dropna(subset=[target, "cases_lag_52", "rain_mm_lag_12"]).copy()
        folds = folds_by_time(data["week_start"])
        for fold_id, (train_dates, test_dates) in enumerate(folds, 1):
            train = data[data["week_start"].isin(train_dates)]
            test = data[data["week_start"].isin(test_dates)]
            y_train, y_test = train[target], test[target]
            threshold = float(train["cases"].quantile(0.8))
            y_alert = (y_test >= threshold).astype(int)

            baselines = {
                "Persistence": test["cases"].to_numpy(),
                "MovingAvg4": test["cases_roll_4"].fillna(train["cases"].median()).to_numpy(),
                "SeasonalNaive": test["cases_lag_52"].fillna(train["cases"].median()).to_numpy(),
            }
            for name, pred in baselines.items():
                m = reg_metrics(y_test, pred)
                pred_alert = (pred >= threshold).astype(int)
                rows.append({"task": "count", "horizon_weeks": h, "fold": fold_id, "model": name, "feature_set": "baseline", **m})
                alert_rows.append(alert_metrics(h, fold_id, name, "baseline", y_alert, pred_alert, pred, y_test, threshold))
                pred_rows += pack_preds(h, fold_id, name, "baseline", test, y_test, pred, threshold)

            reg_specs = {
                "Ridge": lambda cols: Pipeline([("prep", preprocessor(cols)), ("model", Ridge(alpha=10.0))]),
                "RandomForest": lambda cols: Pipeline([("prep", preprocessor(cols)), ("model", RandomForestRegressor(n_estimators=80, min_samples_leaf=5, random_state=42, n_jobs=-1))]),
            }
            clf_specs = {
                "Logistic": lambda cols: Pipeline([("prep", preprocessor(cols)), ("model", LogisticRegression(max_iter=1000, class_weight="balanced"))]),
                "RandomForestCls": lambda cols: Pipeline([("prep", preprocessor(cols)), ("model", RandomForestClassifier(n_estimators=80, min_samples_leaf=5, class_weight="balanced", random_state=42, n_jobs=-1))]),
            }
            if XGBRegressor:
                reg_specs["XGBoost"] = lambda cols: Pipeline([("prep", preprocessor(cols)), ("model", XGBRegressor(n_estimators=90, max_depth=3, learning_rate=0.05, subsample=0.85, colsample_bytree=0.85, reg_lambda=3.0, objective="reg:squarederror", random_state=42, n_jobs=2))])

            for fs, cols in feature_sets.items():
                for name, factory in reg_specs.items():
                    model = factory(cols)
                    model.fit(train[cols], y_train)
                    pred = np.maximum(0, model.predict(test[cols]))
                    rows.append({"task": "count", "horizon_weeks": h, "fold": fold_id, "model": name, "feature_set": fs, **reg_metrics(y_test, pred)})
                    alert_rows.append(alert_metrics(h, fold_id, name, fs, y_alert, (pred >= threshold).astype(int), pred, y_test, threshold))
                    pred_rows += pack_preds(h, fold_id, name, fs, test, y_test, pred, threshold)
                y_train_alert = (y_train >= threshold).astype(int)
                for name, factory in clf_specs.items():
                    model = factory(cols)
                    model.fit(train[cols], y_train_alert)
                    if hasattr(model[-1], "predict_proba"):
                        score = model.predict_proba(test[cols])[:, 1]
                    else:
                        score = model.decision_function(test[cols])
                    pred_alert = (score >= 0.5).astype(int)
                    alert_rows.append(alert_metrics(h, fold_id, name, fs, y_alert, pred_alert, score, y_test, threshold))

    result = pd.DataFrame(rows)
    summary = result.groupby(["horizon_weeks", "model", "feature_set"], as_index=False).agg(MAE_mean=("MAE", "mean"), RMSE_mean=("RMSE", "mean"))
    base = summary[(summary["model"] == "Persistence") & (summary["feature_set"] == "baseline")].set_index("horizon_weeks")["MAE_mean"]
    summary["MAE_skill_vs_persistence"] = summary.apply(lambda r: 1 - r["MAE_mean"] / base.loc[r["horizon_weeks"]], axis=1)
    alerts = pd.DataFrame(alert_rows)
    alert_summary = alerts.groupby(["horizon_weeks", "model", "feature_set"], as_index=False).agg(precision=("precision", "mean"), recall=("recall", "mean"), f1=("f1", "mean"), auprc=("auprc", "mean"), auroc=("auroc", "mean"), false_alerts=("false_alerts", "mean"))
    preds = pd.DataFrame(pred_rows)
    result.to_csv(OUT / "panel_count_results_by_fold.csv", index=False)
    summary.to_csv(OUT / "panel_count_results_summary.csv", index=False)
    alerts.to_csv(OUT / "panel_alert_results_by_fold.csv", index=False)
    alert_summary.to_csv(OUT / "panel_alert_results_summary.csv", index=False)
    preds.to_csv(OUT / "panel_predictions.csv", index=False)
    return summary, alert_summary, preds


def alert_metrics(h, fold, model, fs, y_true, pred_label, score, y_count, threshold):
    false_alerts = int(((pred_label == 1) & (y_true == 0)).sum())
    out = {
        "horizon_weeks": h,
        "fold": fold,
        "model": model,
        "feature_set": fs,
        "threshold_p80": threshold,
        "precision": precision_score(y_true, pred_label, zero_division=0),
        "recall": recall_score(y_true, pred_label, zero_division=0),
        "f1": f1_score(y_true, pred_label, zero_division=0),
        "false_alerts": false_alerts,
    }
    out["auprc"] = average_precision_score(y_true, score) if len(np.unique(y_true)) > 1 else np.nan
    out["auroc"] = roc_auc_score(y_true, score) if len(np.unique(y_true)) > 1 else np.nan
    return out


def pack_preds(h, fold, model, fs, test, y, pred, threshold):
    return [
        {"horizon_weeks": h, "fold": fold, "model": model, "feature_set": fs, "city": city, "week_start": date, "actual": actual, "predicted": p, "threshold_p80": threshold}
        for city, date, actual, p in zip(test["city"], test["week_start"], y, pred)
    ]


def plot_outputs(df: pd.DataFrame, count_summary: pd.DataFrame, alert_summary: pd.DataFrame, preds: pd.DataFrame) -> None:
    plt.figure(figsize=(11, 5))
    for city, g in df.groupby("city"):
        plt.plot(g["week_start"], g["cases"], linewidth=1, label=city)
    plt.title("Weekly DHF Cases by DKI Jakarta Municipality")
    plt.xlabel("Week")
    plt.ylabel("Cases")
    plt.legend(ncol=2, fontsize=8)
    plt.tight_layout()
    plt.savefig(FIG / "municipality_weekly_cases.png", dpi=220)
    plt.close()

    pivot = count_summary.pivot_table(index="model", columns="horizon_weeks", values="MAE_skill_vs_persistence", aggfunc="max")
    plt.figure(figsize=(9, 5))
    plt.imshow(pivot.fillna(0), cmap="RdYlGn", aspect="auto", vmin=-1, vmax=0.2)
    plt.colorbar(label="Best MAE skill vs persistence")
    plt.xticks(range(len(pivot.columns)), pivot.columns)
    plt.yticks(range(len(pivot.index)), pivot.index)
    plt.xlabel("Forecast horizon (weeks)")
    plt.title("Forecast Skill Heatmap")
    plt.tight_layout()
    plt.savefig(FIG / "forecast_skill_heatmap.png", dpi=220)
    plt.close()

    alert_pivot = alert_summary.pivot_table(index="model", columns="horizon_weeks", values="auprc", aggfunc="max")
    plt.figure(figsize=(9, 5))
    plt.imshow(alert_pivot.fillna(0), cmap="viridis", aspect="auto")
    plt.colorbar(label="Best AUPRC")
    plt.xticks(range(len(alert_pivot.columns)), alert_pivot.columns)
    plt.yticks(range(len(alert_pivot.index)), alert_pivot.index)
    plt.xlabel("Forecast horizon (weeks)")
    plt.title("High-Risk Alert AUPRC Heatmap")
    plt.tight_layout()
    plt.savefig(FIG / "alert_auprc_heatmap.png", dpi=220)
    plt.close()


def report(df: pd.DataFrame, count_summary: pd.DataFrame, alert_summary: pd.DataFrame) -> None:
    best_count = count_summary.sort_values(["horizon_weeks", "MAE_mean"]).groupby("horizon_weeks").head(1)
    best_alert = alert_summary.sort_values(["horizon_weeks", "auprc"], ascending=[True, False]).groupby("horizon_weeks").head(1)
    summary = {
        "spatial_units": sorted(df["city"].unique()),
        "rows": int(len(df)),
        "weeks": int(df["week_start"].nunique()),
        "case_min": float(df["cases"].min()),
        "case_median": float(df["cases"].median()),
        "case_max": float(df["cases"].max()),
    }
    (OUT / "panel_dataset_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    lines = [
        "# Municipality-Level DKI Dengue Early-Warning Benchmark",
        "",
        "## Dataset",
        f"- Spatial units: {', '.join(summary['spatial_units'])}.",
        f"- Panel rows: {summary['rows']} across {summary['weeks']} weeks.",
        f"- Municipality weekly case range: {summary['case_min']:.0f} to {summary['case_max']:.0f}; median {summary['case_median']:.0f}.",
        "- Weather: NASA POWER by municipality centroid; rainfall, temperature, humidity, wind.",
        "",
        "## Best count forecast by MAE",
        best_count.to_markdown(index=False),
        "",
        "## Best high-risk alert by AUPRC",
        best_alert.to_markdown(index=False),
        "",
        "## Key interpretation",
        "The upgraded panel benchmark tests whether municipality-level spatial structure, NASA POWER weather, and historical case dynamics improve dengue early warning beyond persistence. Positive alert AUPRC for classifier models may support an operational warning narrative even when count MAE remains difficult to improve over persistence.",
    ]
    (OUT / "panel_experiment_report.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    df = make_panel()
    count_summary, alert_summary, preds = evaluate(df)
    plot_outputs(df, count_summary, alert_summary, preds)
    report(df, count_summary, alert_summary)
    print("Wrote panel outputs to", OUT)
    print("Best count models:")
    print(count_summary.sort_values(["horizon_weeks", "MAE_mean"]).groupby("horizon_weeks").head(1).to_string(index=False))
    print("Best alert models:")
    print(alert_summary.sort_values(["horizon_weeks", "auprc"], ascending=[True, False]).groupby("horizon_weeks").head(1).to_string(index=False))


if __name__ == "__main__":
    main()
