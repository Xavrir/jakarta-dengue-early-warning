from __future__ import annotations

import io
import json
import math
import re
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import requests
from bs4 import BeautifulSoup
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

try:
    from xgboost import XGBRegressor
except Exception:  # pragma: no cover - optional dependency
    XGBRegressor = None


OUT = Path(__file__).resolve().parent
RAW = OUT / "raw"
FIG = OUT / "figures"
RAW.mkdir(exist_ok=True)
FIG.mkdir(exist_ok=True)

DKI_URL = "https://surveilans-dinkes.jakarta.go.id/sarsbaru/pkm_pwskec.php"
YEARS = range(2016, 2026)
MAX_WEEK = 53


def numeric(text: str) -> float:
    text = text.strip().replace(".", "").replace(",", ".")
    if not text or text == "-":
        return np.nan
    return float(text)


def scrape_dki_weekly() -> tuple[pd.DataFrame, pd.DataFrame]:
    session = requests.Session()
    rows_total: list[dict] = []
    rows_city: list[dict] = []

    for year in YEARS:
        payload = {
            "kab": "0",
            "penyakit": "03",  # DHF / Demam Berdarah Dengue in W2 portal
            "jkasus": "p",  # penderita/cases
            "mpar1": "1",
            "mpar2": str(MAX_WEEK),
            "mpar3": str(year),
            "tbl_proses": "P R O S E S",
        }
        response = session.post(DKI_URL, data=payload, timeout=60)
        response.raise_for_status()
        (RAW / f"dki_dhf_weekly_{year}.html").write_text(response.text, encoding="utf-8")

        soup = BeautifulSoup(response.text, "html.parser")
        tables = soup.find_all("table")
        if len(tables) < 2:
            raise RuntimeError(f"No result table for {year}")
        table = tables[-1]
        parsed = []
        for tr in table.find_all("tr"):
            cells = [c.get_text(" ", strip=True) for c in tr.find_all(["th", "td"])]
            if cells:
                parsed.append(cells)
        header = parsed[0]
        weeks = [int(x) for x in header[2:] if x.isdigit()]
        for cells in parsed[1:]:
            name = cells[1] if len(cells) > 1 else ""
            values = cells[2 : 2 + len(weeks)]
            if "T O T A L" in name.upper():
                for week, value in zip(weeks, values):
                    rows_total.append({"year": year, "week": week, "cases": numeric(value)})
            elif name:
                city = re.sub(r"^\d+\.\s*", "", name).strip()
                for week, value in zip(weeks, values):
                    rows_city.append({"year": year, "week": week, "city": city, "cases": numeric(value)})

    total = pd.DataFrame(rows_total).dropna(subset=["cases"])
    total["week_start"] = pd.to_datetime(total["year"].astype(str) + "-01-01") + pd.to_timedelta(
        (total["week"] - 1) * 7, unit="D"
    )
    total = total.sort_values("week_start").drop_duplicates("week_start")

    city = pd.DataFrame(rows_city).dropna(subset=["cases"])
    city["week_start"] = pd.to_datetime(city["year"].astype(str) + "-01-01") + pd.to_timedelta(
        (city["week"] - 1) * 7, unit="D"
    )
    city = city.sort_values(["week_start", "city"])
    total.to_csv(OUT / "dki_dengue_weekly_total_2016_2025.csv", index=False)
    city.to_csv(OUT / "dki_dengue_weekly_city_2016_2025.csv", index=False)
    return total, city


def fetch_nasa_weather(start: str = "20160101", end: str = "20260107") -> pd.DataFrame:
    url = (
        "https://power.larc.nasa.gov/api/temporal/daily/point"
        "?parameters=PRECTOTCORR,T2M,RH2M"
        "&community=AG&longitude=106.8456&latitude=-6.2088"
        f"&start={start}&end={end}&format=CSV"
    )
    response = requests.get(url, timeout=120)
    response.raise_for_status()
    (RAW / "nasa_power_jakarta_daily_2016_2026.csv").write_text(response.text, encoding="utf-8")

    lines = response.text.splitlines()
    start_idx = next(i for i, line in enumerate(lines) if line.startswith("YEAR,"))
    daily = pd.read_csv(io.StringIO("\n".join(lines[start_idx:])))
    daily = daily.replace(-999, np.nan)
    daily["date"] = pd.to_datetime(daily["YEAR"].astype(str) + daily["DOY"].astype(str), format="%Y%j")
    daily["year"] = daily["date"].dt.year
    daily["week"] = ((daily["date"] - pd.to_datetime(daily["year"].astype(str) + "-01-01")).dt.days // 7) + 1
    weekly = (
        daily.groupby(["year", "week"], as_index=False)
        .agg(rain_mm=("PRECTOTCORR", "sum"), temp_c=("T2M", "mean"), humidity_pct=("RH2M", "mean"), rain_days=("PRECTOTCORR", lambda x: (x > 1).sum()))
    )
    weekly["week_start"] = pd.to_datetime(weekly["year"].astype(str) + "-01-01") + pd.to_timedelta(
        (weekly["week"] - 1) * 7, unit="D"
    )
    weekly.to_csv(OUT / "nasa_power_jakarta_weekly_2016_2026.csv", index=False)
    return weekly


def make_dataset(cases: pd.DataFrame, weather: pd.DataFrame) -> pd.DataFrame:
    df = cases[["week_start", "year", "week", "cases"]].merge(
        weather[["week_start", "rain_mm", "temp_c", "humidity_pct", "rain_days"]], on="week_start", how="left"
    )
    df = df.sort_values("week_start").reset_index(drop=True)
    df["month"] = df["week_start"].dt.month
    df["week_sin"] = np.sin(2 * np.pi * df["week"] / 53)
    df["week_cos"] = np.cos(2 * np.pi * df["week"] / 53)

    for lag in range(1, 13):
        for col in ["cases", "rain_mm", "temp_c", "humidity_pct", "rain_days"]:
            df[f"{col}_lag_{lag}"] = df[col].shift(lag)
    for window in [2, 4, 8, 12]:
        df[f"cases_roll_{window}"] = df["cases"].shift(1).rolling(window).mean()
        df[f"rain_roll_{window}"] = df["rain_mm"].shift(1).rolling(window).sum()
        df[f"temp_roll_{window}"] = df["temp_c"].shift(1).rolling(window).mean()
        df[f"humidity_roll_{window}"] = df["humidity_pct"].shift(1).rolling(window).mean()
    for h in [1, 2, 4, 8]:
        df[f"target_h{h}"] = df["cases"].shift(-h)
    df.to_csv(OUT / "merged_weekly_features.csv", index=False)
    return df


def smape(y_true, y_pred) -> float:
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    denom = (np.abs(y_true) + np.abs(y_pred)) / 2
    mask = denom > 0
    return float(np.mean(np.abs(y_true[mask] - y_pred[mask]) / denom[mask]) * 100)


def metrics(y, pred) -> dict:
    return {
        "MAE": mean_absolute_error(y, pred),
        "RMSE": math.sqrt(mean_squared_error(y, pred)),
        "sMAPE": smape(y, pred),
        "R2": r2_score(y, pred) if len(y) > 1 else np.nan,
    }


def fold_indices(n: int, initial_train=260, val_size=52, test_size=26, step=26):
    folds = []
    origin = initial_train
    while origin + val_size + test_size <= n:
        train = np.arange(0, origin)
        val = np.arange(origin, origin + val_size)
        test = np.arange(origin + val_size, origin + val_size + test_size)
        folds.append((train, val, test))
        origin += step
    return folds


def train_eval(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    horizons = [1, 2, 4, 8]
    all_feature_cols = [
        c
        for c in df.columns
        if any(tag in c for tag in ["_lag_", "_roll_"]) or c in ["week", "month", "week_sin", "week_cos"]
    ]
    calendar_cols = ["week", "month", "week_sin", "week_cos"]
    feature_sets = {
        "cases_only": [c for c in all_feature_cols if "cases" in c] + calendar_cols,
        "weather_only": [c for c in all_feature_cols if any(k in c for k in ["rain_mm", "temp_c", "humidity_pct", "rain_days"])] + calendar_cols,
        "cases_weather": all_feature_cols,
    }
    feature_sets = {k: list(dict.fromkeys(v)) for k, v in feature_sets.items()}
    rows = []
    predictions = []

    for h in horizons:
        target = f"target_h{h}"
        data = df.dropna(subset=[target]).reset_index(drop=True)
        data = data.dropna(subset=["cases_lag_12", "rain_mm_lag_12", "humidity_pct_lag_12"]).reset_index(drop=True)
        folds = fold_indices(len(data))
        if not folds:
            raise RuntimeError(f"Not enough data for horizon {h}: {len(data)} rows")

        learned_models = {
            "Ridge": Pipeline([("imputer", SimpleImputer()), ("scaler", StandardScaler()), ("model", Ridge(alpha=10.0))]),
            "RandomForest": Pipeline([
                ("imputer", SimpleImputer()),
                ("model", RandomForestRegressor(n_estimators=300, min_samples_leaf=4, random_state=42, n_jobs=-1)),
            ]),
        }
        if XGBRegressor is not None:
            learned_models["XGBoost"] = Pipeline([
                ("imputer", SimpleImputer()),
                (
                    "model",
                    XGBRegressor(
                        n_estimators=350,
                        max_depth=3,
                        learning_rate=0.04,
                        subsample=0.8,
                        colsample_bytree=0.8,
                        reg_lambda=2.0,
                        objective="reg:squarederror",
                        random_state=42,
                    ),
                ),
            ])

        for fold_id, (train_idx, val_idx, test_idx) in enumerate(folds, start=1):
            train_idx = np.concatenate([train_idx, val_idx])  # fixed config; refit on train+val before test
            y_train = data.loc[train_idx, target]
            y_test = data.loc[test_idx, target]

            baseline_preds = {
                "Persistence": data.loc[test_idx, "cases"].to_numpy(),
                "SeasonalNaive": data["cases"].shift(52).loc[test_idx].fillna(data.loc[train_idx, "cases"].median()).to_numpy(),
                "MovingAvg4": data.loc[test_idx, "cases_roll_4"].fillna(data.loc[train_idx, "cases"].median()).to_numpy(),
                "MovingAvg8": data.loc[test_idx, "cases_roll_8"].fillna(data.loc[train_idx, "cases"].median()).to_numpy(),
            }
            threshold_p50 = float(data.loc[train_idx, "cases"].quantile(0.5))
            threshold_p80 = float(data.loc[train_idx, "cases"].quantile(0.8))

            for model_name, pred in baseline_preds.items():
                m = metrics(y_test, pred)
                rows.append({"horizon_weeks": h, "fold": fold_id, "model": model_name, "feature_set": "baseline", **m})
                for date, actual, p in zip(data.loc[test_idx, "week_start"], y_test, pred):
                    predictions.append({"horizon_weeks": h, "fold": fold_id, "model": model_name, "feature_set": "baseline", "week_start": date, "actual": actual, "predicted": p, "threshold_p50": threshold_p50, "threshold_p80": threshold_p80})

            for feature_set, cols in feature_sets.items():
                X_train = data.loc[train_idx, cols]
                X_test = data.loc[test_idx, cols]
                for model_name, model in learned_models.items():
                    model.fit(X_train, y_train)
                    pred = np.maximum(0, model.predict(X_test))
                    m = metrics(y_test, pred)
                    rows.append({"horizon_weeks": h, "fold": fold_id, "model": model_name, "feature_set": feature_set, **m})
                    for date, actual, p in zip(data.loc[test_idx, "week_start"], y_test, pred):
                        predictions.append({"horizon_weeks": h, "fold": fold_id, "model": model_name, "feature_set": feature_set, "week_start": date, "actual": actual, "predicted": p, "threshold_p50": threshold_p50, "threshold_p80": threshold_p80})

    results = pd.DataFrame(rows)
    preds = pd.DataFrame(predictions)
    results.to_csv(OUT / "model_results_by_fold.csv", index=False)
    summary = results.groupby(["horizon_weeks", "model", "feature_set"], as_index=False).agg(
        MAE_mean=("MAE", "mean"), MAE_std=("MAE", "std"), RMSE_mean=("RMSE", "mean"), RMSE_std=("RMSE", "std"), sMAPE_mean=("sMAPE", "mean"), R2_mean=("R2", "mean")
    )
    persistence_mae = summary[(summary["model"] == "Persistence") & (summary["feature_set"] == "baseline")].set_index("horizon_weeks")["MAE_mean"]
    summary["MAE_skill_vs_persistence"] = summary.apply(lambda r: 1 - r["MAE_mean"] / persistence_mae.loc[r["horizon_weeks"]], axis=1)
    summary.to_csv(OUT / "model_results_summary.csv", index=False)
    preds.to_csv(OUT / "model_predictions.csv", index=False)
    return summary, preds


def alert_eval(preds: pd.DataFrame, df: pd.DataFrame) -> pd.DataFrame:
    def label(x, low_med, med_high):
        if x >= med_high:
            return "high"
        if x >= low_med:
            return "medium"
        return "low"

    rows = []
    for (h, model, feature_set, fold), g in preds.groupby(["horizon_weeks", "model", "feature_set", "fold"]):
        low_med = float(g["threshold_p50"].iloc[0])
        med_high = float(g["threshold_p80"].iloc[0])
        y_true = g["actual"].map(lambda x: label(x, low_med, med_high))
        y_pred = g["predicted"].map(lambda x: label(x, low_med, med_high))
        for cls in ["low", "medium", "high"]:
            tp = int(((y_true == cls) & (y_pred == cls)).sum())
            fp = int(((y_true != cls) & (y_pred == cls)).sum())
            fn = int(((y_true == cls) & (y_pred != cls)).sum())
            precision = tp / (tp + fp) if tp + fp else 0.0
            recall = tp / (tp + fn) if tp + fn else 0.0
            f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
            rows.append({"horizon_weeks": h, "fold": fold, "model": model, "feature_set": feature_set, "class": cls, "precision": precision, "recall": recall, "f1": f1, "threshold_p50": low_med, "threshold_p80": med_high})
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "alert_classification_summary.csv", index=False)
    return out


def plot_outputs(df: pd.DataFrame, summary: pd.DataFrame, preds: pd.DataFrame) -> None:
    plt.figure(figsize=(11, 4))
    plt.plot(df["week_start"], df["cases"], color="#b91c1c", linewidth=1.4)
    plt.title("Weekly Dengue Cases in DKI Jakarta (DHF/W2 Portal)")
    plt.xlabel("Week")
    plt.ylabel("Cases")
    plt.tight_layout()
    plt.savefig(FIG / "dki_dengue_weekly_cases.png", dpi=200)
    plt.close()

    fig, ax = plt.subplots(3, 1, figsize=(11, 7), sharex=True)
    ax[0].plot(df["week_start"], df["rain_mm"], color="#2563eb")
    ax[0].set_ylabel("Rain mm/week")
    ax[1].plot(df["week_start"], df["temp_c"], color="#dc2626")
    ax[1].set_ylabel("Temp °C")
    ax[2].plot(df["week_start"], df["humidity_pct"], color="#059669")
    ax[2].set_ylabel("Humidity %")
    ax[2].set_xlabel("Week")
    fig.suptitle("NASA POWER Weekly Weather for Jakarta")
    fig.tight_layout()
    fig.savefig(FIG / "nasa_power_weekly_weather.png", dpi=200)
    plt.close(fig)

    best = summary.sort_values(["horizon_weeks", "MAE_mean"]).groupby("horizon_weeks").head(1)
    for _, row in best.iterrows():
        h = int(row["horizon_weeks"])
        model = row["model"]
        feature_set = row["feature_set"]
        g = preds[(preds["horizon_weeks"] == h) & (preds["model"] == model) & (preds["feature_set"] == feature_set)].sort_values("week_start")
        plt.figure(figsize=(11, 4))
        plt.plot(g["week_start"], g["actual"], label="Actual", color="#111827")
        plt.plot(g["week_start"], g["predicted"], label=f"Predicted ({model}, {feature_set})", color="#f97316")
        plt.title(f"Actual vs Predicted Dengue Cases, {h}-Week Horizon")
        plt.xlabel("Test week")
        plt.ylabel("Cases")
        plt.legend()
        plt.tight_layout()
        plt.savefig(FIG / f"actual_vs_predicted_h{h}_{model}_{feature_set}.png", dpi=200)
        plt.close()


def write_report(cases: pd.DataFrame, city: pd.DataFrame, weather: pd.DataFrame, merged: pd.DataFrame, summary: pd.DataFrame, alerts: pd.DataFrame) -> None:
    best = summary.sort_values(["horizon_weeks", "MAE_mean"]).groupby("horizon_weeks").head(1)
    high_alerts = (
        alerts[alerts["class"] == "high"]
        .groupby(["horizon_weeks", "model", "feature_set"], as_index=False)
        .agg(precision_mean=("precision", "mean"), recall_mean=("recall", "mean"), f1_mean=("f1", "mean"))
    )
    dataset_summary = {
        "dengue_source": DKI_URL,
        "weather_source": "NASA POWER daily point API, Jakarta -6.2088, 106.8456",
        "years": f"{min(YEARS)}-{max(YEARS)}",
        "weeks_scraped": int(len(cases)),
        "city_week_rows": int(len(city)),
        "merged_rows": int(len(merged)),
        "case_min": float(cases["cases"].min()),
        "case_median": float(cases["cases"].median()),
        "case_max": float(cases["cases"].max()),
        "weather_missing_cells": int(weather[["rain_mm", "temp_c", "humidity_pct"]].isna().sum().sum()),
    }
    (OUT / "dataset_summary.json").write_text(json.dumps(dataset_summary, indent=2), encoding="utf-8")

    lines = [
        "# DKI Jakarta Dengue Early-Warning Experiment",
        "",
        "## Dataset",
        f"- Dengue source: DKI Jakarta surveillance W2 portal (`{DKI_URL}`), disease code `03` / DHF, case type `penderita`.",
        "- Weather source: NASA POWER daily point API at Jakarta coordinates (`lat=-6.2088`, `lon=106.8456`).",
        f"- Scraped weekly dengue rows: {len(cases)} total-week rows; {len(city)} city-week rows.",
        f"- Merged modeling rows before target trimming: {len(merged)}.",
        f"- Weekly case range: {cases['cases'].min():.0f} to {cases['cases'].max():.0f}; median {cases['cases'].median():.0f}.",
        "",
        "## Best model by MAE",
        best.to_markdown(index=False),
        "",
        "## Full model summary",
        summary.to_markdown(index=False),
        "",
        "## High-risk alert recall",
        high_alerts.sort_values(["horizon_weeks", "model", "feature_set"]).to_markdown(index=False),
        "",
        "## Paper interpretation note",
        "Use these outputs as preliminary empirical results. The DKI portal is an HTML surveillance table, so archive the raw HTML/CSV snapshot with the paper for reproducibility. NASA POWER is fully API-reproducible.",
    ]
    (OUT / "experiment_report.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    cases, city = scrape_dki_weekly()
    weather = fetch_nasa_weather()
    merged = make_dataset(cases, weather)
    summary, preds = train_eval(merged)
    alerts = alert_eval(preds, merged)
    plot_outputs(merged, summary, preds)
    write_report(cases, city, weather, merged, summary, alerts)
    print(f"Wrote outputs to {OUT}")
    print(summary.sort_values(["horizon_weeks", "MAE_mean"]).groupby("horizon_weeks").head(1).to_string(index=False))


if __name__ == "__main__":
    main()
