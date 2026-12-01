# src/ingest.py
import os
import logging
import pandas as pd

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
logger = logging.getLogger("flowcast.ingest")

EXPECTED_SCHEMAS = {
    "calendar": ["date", "public_holiday", "holiday_name", "event_flag", "event_name", "roadwork_flag"],
    "weather": ["station_id", "date", "time", "weather_condition", "temperature", "rainfall", "visibility"],
    "traffic": [
        "road_id", "road_name", "latitude", "longitude", "weather_station_id",
        "date", "time", "traffic_volume", "vehicle_count", "vehicle_type_dist",
        "avg_speed", "occupancy", "congestion_level", "travel_time",
        "accident_count", "signal_timing", "road_capacity",
    ],
}

def _validate_columns(df: pd.DataFrame, table_name: str) -> None:
    missing = set(EXPECTED_SCHEMAS[table_name]) - set(df.columns)
    if missing:
        raise ValueError(f"[{table_name}] Missing required columns: {missing}")

def _quarantine_invalid(df: pd.DataFrame, invalid_mask: pd.Series, table_name: str, reason: str, report: dict) -> pd.DataFrame:
    n_bad = int(invalid_mask.sum())
    if n_bad > 0:
        os.makedirs("data/interim/quarantine", exist_ok=True)
        bad_path = f"data/interim/quarantine/{table_name}_{reason}.csv"
        df[invalid_mask].to_csv(bad_path, index=False)
        logger.warning(f"[{table_name}] Quarantined {n_bad} rows ({reason}) -> {bad_path}")
    report.setdefault("quarantined", {})[f"{table_name}_{reason}"] = n_bad
    return df[~invalid_mask].copy()

def load_raw_tables(raw_dir: str = "data/raw") -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict]:
    report = {"raw_counts": {}, "quarantined": {}}

    # 1. Calendar Events (YYYY-MM-DD)
    cal = pd.read_csv(os.path.join(raw_dir, "calendar_events.csv"))
    _validate_columns(cal, "calendar")
    report["raw_counts"]["calendar"] = len(cal)
    cal["date_parsed"] = pd.to_datetime(cal["date"], format="%Y-%m-%d", errors="coerce")
    cal = _quarantine_invalid(cal, cal["date_parsed"].isna(), "calendar", "bad_date", report)
    logger.info(f"[calendar] Loaded {len(cal):,} valid rows.")

    # 2. Weather Observations (DD/MM/YYYY + HH:MM)
    weather = pd.read_csv(os.path.join(raw_dir, "weather_observations.csv"))
    _validate_columns(weather, "weather")
    report["raw_counts"]["weather"] = len(weather)
    weather["timestamp"] = pd.to_datetime(
        weather["date"].astype(str) + " " + weather["time"].astype(str),
        format="%d/%m/%Y %H:%M",
        errors="coerce",
    )
    bad_w = weather["timestamp"].isna() | weather["station_id"].isna()
    weather = _quarantine_invalid(weather, bad_w, "weather", "bad_key_or_ts", report)
    logger.info(f"[weather] Loaded {len(weather):,} valid rows.")

    # 3. Traffic Sensor Log (YYYY-MM-DD + HH:MM)
    traffic = pd.read_csv(os.path.join(raw_dir, "traffic_sensor_log.csv"))
    _validate_columns(traffic, "traffic")
    report["raw_counts"]["traffic"] = len(traffic)
    traffic["timestamp"] = pd.to_datetime(
        traffic["date"].astype(str) + " " + traffic["time"].astype(str),
        format="%Y-%m-%d %H:%M",
        errors="coerce",
    )
    bad_t = traffic["timestamp"].isna() | traffic["road_id"].isna() | traffic["weather_station_id"].isna()
    traffic = _quarantine_invalid(traffic, bad_t, "traffic", "bad_key_or_ts", report)
    logger.info(f"[traffic] Loaded {len(traffic):,} valid rows.")

    return traffic, weather, cal, report

if __name__ == "__main__":
    load_raw_tables()