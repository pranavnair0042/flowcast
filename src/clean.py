# src/clean.py
import json
import os
import logging
import numpy as np
import pandas as pd
from ingest import load_raw_tables

logger = logging.getLogger("flowcast.clean")

WEATHER_MAP = {
    "clear": "Clear",
    "cloudy": "Cloudy",
    "overcast": "Cloudy",
    "rain": "Rain",
    "rainy": "Rain",
    "fog": "Fog",
    "foggy": "Fog",
}

def _derive_congestion(volume: pd.Series, capacity: pd.Series) -> pd.Series:
    vc = volume / (capacity / 2.0)
    return pd.Series(
        np.select(
            [vc < 0.50, vc < 0.80, vc < 1.00],
            ["Free-flow", "Moderate", "Heavy"],
            default="Severe",
        ),
        index=volume.index,
    )

def clean_and_merge(raw_dir: str = "data/raw") -> pd.DataFrame:
    traffic, weather, cal, report = load_raw_tables(raw_dir)
    os.makedirs("data/interim", exist_ok=True)
    os.makedirs("reports", exist_ok=True)

    # --- 1. Clean Weather ---
    weather["weather_condition"] = (
        weather["weather_condition"].astype(str).str.strip().str.lower().map(WEATHER_MAP).fillna("Clear")
    )
    weather = weather.sort_values(["station_id", "timestamp"]).drop_duplicates(subset=["station_id", "timestamp"])
    for col in ["temperature", "visibility", "rainfall"]:
        nulls_before = int(weather[col].isna().sum())
        weather[col] = weather.groupby("station_id")[col].transform(lambda s: s.interpolate(method="linear").ffill().bfill())
        report[f"weather_{col}_imputed"] = nulls_before
    weather["hour_ts"] = weather["timestamp"].dt.floor("h")

    # --- 2. Clean Calendar ---
    cal["date_key"] = cal["date_parsed"].dt.normalize()
    cal["holiday_name"] = cal["holiday_name"].fillna("None")
    cal["event_name"] = cal["event_name"].fillna("None")
    cal = cal.drop_duplicates(subset=["date_key"])

    # --- 3. Deduplicate Traffic (keep most complete record per road_id + timestamp) ---
    traffic["_non_nulls"] = traffic.notna().sum(axis=1)
    traffic = traffic.sort_values(["road_id", "timestamp", "_non_nulls"], ascending=[True, True, False])
    before_dedup = len(traffic)
    traffic = traffic.drop_duplicates(subset=["road_id", "timestamp"], keep="first").drop(columns=["_non_nulls"])
    report["traffic_duplicates_removed"] = before_dedup - len(traffic)

    # --- 4. Rule-Based Outlier Detection (nullify physically impossible values before imputation) ---
    neg_vol = traffic["traffic_volume"] < 0
    high_spd = (traffic["avg_speed"] < 0) | (traffic["avg_speed"] > 200)
    bad_occ = (traffic["occupancy"] < 0) | (traffic["occupancy"] > 100)

    report["outliers_negative_volume"] = int(neg_vol.sum())
    report["outliers_speed_gt_200"] = int(high_spd.sum())
    report["outliers_occupancy_gt_100"] = int(bad_occ.sum())

    traffic.loc[neg_vol, "traffic_volume"] = np.nan
    traffic.loc[high_spd, "avg_speed"] = np.nan
    traffic.loc[bad_occ, "occupancy"] = np.nan

    # --- 5. Missing-Value Imputation (time interpolation -> segment + time-of-day median) ---
    traffic = traffic.sort_values(["road_id", "timestamp"]).reset_index(drop=True)
    traffic["time_slot"] = traffic["timestamp"].dt.strftime("%H:%M")

    for col in ["traffic_volume", "avg_speed", "occupancy"]:
        report[f"traffic_{col}_imputed"] = int(traffic[col].isna().sum())
        traffic[col] = traffic.groupby("road_id")[col].transform(
            lambda s: s.interpolate(method="linear", limit=4)
        )
        slot_medians = traffic.groupby(["road_id", "time_slot"])[col].transform("median")
        traffic[col] = traffic[col].fillna(slot_medians).fillna(traffic[col].median())

    # --- 6. Derive Missing Congestion Level ---
    missing_cong = traffic["congestion_level"].isna()
    report["congestion_derived_rows"] = int(missing_cong.sum())
    traffic.loc[missing_cong, "congestion_level"] = _derive_congestion(
        traffic.loc[missing_cong, "traffic_volume"],
        traffic.loc[missing_cong, "road_capacity"],
    )

    # --- 7. Parse Nested JSON vehicle_type_dist ---
    parsed_veh = traffic["vehicle_type_dist"].apply(lambda x: json.loads(x) if isinstance(x, str) else {})
    veh_df = pd.json_normalize(parsed_veh).fillna(0.0)
    veh_df.columns = [f"share_{c}" for c in veh_df.columns]
    traffic = pd.concat([traffic.drop(columns=["vehicle_type_dist"]), veh_df], axis=1)

    # --- 8. Temporal Alignment & Merge ---
    traffic["hour_ts"] = traffic["timestamp"].dt.floor("h")
    traffic["date_key"] = traffic["timestamp"].dt.normalize()

    merged = traffic.merge(
        weather[["station_id", "hour_ts", "weather_condition", "temperature", "rainfall", "visibility"]],
        left_on=["weather_station_id", "hour_ts"],
        right_on=["station_id", "hour_ts"],
        how="left",
    ).drop(columns=["station_id", "weather_station_id", "hour_ts"])

    merged = merged.merge(
        cal[["date_key", "public_holiday", "event_flag", "roadwork_flag"]],
        on="date_key",
        how="left",
    ).drop(columns=["date_key", "time_slot"])

    # Binary accident risk target
    merged["accident_risk_target"] = (merged["accident_count"] > 0).astype(int)

    # Final validation check
    critical_cols = ["traffic_volume", "avg_speed", "occupancy", "congestion_level", "travel_time", "temperature", "rainfall"]
    assert merged[critical_cols].isna().sum().sum() == 0, "Nulls remain in critical modelling columns!"

    # Save cleaned dataset
    out_path = "data/interim/merged_clean.parquet"
    merged.to_parquet(out_path, index=False)
    report["final_row_count"] = len(merged)

    # Write Data-Quality Report
    _write_dq_report(report, "reports/data_quality.md")
    logger.info(f"Cleaning complete! Saved {len(merged):,} rows to {out_path} and report to reports/data_quality.md")
    return merged

def _write_dq_report(report: dict, path: str) -> None:
    lines = [
        "# FlowCast Data Quality Report",
        "",
        "## 1. Raw Table Counts",
        f"- `traffic_sensor_log.csv`: {report['raw_counts']['traffic']:,} rows",
        f"- `weather_observations.csv`: {report['raw_counts']['weather']:,} rows",
        f"- `calendar_events.csv`: {report['raw_counts']['calendar']:,} rows",
        "",
        "## 2. Cleaning & Repair Summary",
        f"- Duplicate traffic rows removed: **{report['traffic_duplicates_removed']:,}**",
        f"- Negative `traffic_volume` outliers repaired: **{report['outliers_negative_volume']:,}**",
        f"- `avg_speed > 200` outliers repaired: **{report['outliers_speed_gt_200']:,}**",
        f"- `occupancy > 100` outliers repaired: **{report['outliers_occupancy_gt_100']:,}**",
        f"- `traffic_volume` nulls imputed: **{report['traffic_traffic_volume_imputed']:,}**",
        f"- `avg_speed` nulls imputed: **{report['traffic_avg_speed_imputed']:,}**",
        f"- `occupancy` nulls imputed: **{report['traffic_occupancy_imputed']:,}**",
        f"- Blank `congestion_level` rows derived via V/C ratio: **{report['congestion_derived_rows']:,}**",
        f"- Weather `temperature` nulls imputed: **{report['weather_temperature_imputed']:,}**",
        f"- Weather `visibility` nulls imputed: **{report['weather_visibility_imputed']:,}**",
        "",
        f"## 3. Final Merged Dataset",
        f"- Total analysis-ready rows: **{report['final_row_count']:,}** (0 nulls in modelling columns)",
    ]
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))

if __name__ == "__main__":
    clean_and_merge()