# src/features.py
import os
import logging
import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
logger = logging.getLogger("flowcast.features")

CONGESTION_ORDINAL = {"Free-flow": 0, "Moderate": 1, "Heavy": 2, "Severe": 3}

def _build_gps_adjacency(df: pd.DataFrame, sigma_deg: float = 0.03) -> pd.DataFrame:
    """Compute Gaussian-weighted spatial adjacency matrix from segment GPS coordinates."""
    coords_df = df[["road_id", "latitude", "longitude"]].drop_duplicates("road_id").sort_values("road_id")
    coords = coords_df[["latitude", "longitude"]].values
    dist_matrix = cdist(coords, coords, metric="euclidean")
    weights = np.exp(-(dist_matrix ** 2) / (2 * sigma_deg ** 2))
    np.fill_diagonal(weights, 0.0)
    row_sums = weights.sum(axis=1, keepdims=True)
    weights = np.divide(weights, row_sums, out=np.zeros_like(weights), where=row_sums != 0)
    return pd.DataFrame(weights, index=coords_df["road_id"], columns=coords_df["road_id"])

def build_features(
    input_path: str = "data/interim/merged_clean.parquet",
    output_path: str = "data/processed/features_v1.parquet",
) -> pd.DataFrame:
    df = pd.read_parquet(input_path)
    df = df.sort_values(["road_id", "timestamp"]).reset_index(drop=True)
    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    # 1. Temporal cyclical encodings (30-min grain -> 48 slots/day)
    slot_of_day = df["timestamp"].dt.hour * 2 + (df["timestamp"].dt.minute // 30)
    dow = df["timestamp"].dt.day_of_week
    df["slot_sin"] = np.sin(2 * np.pi * slot_of_day / 48.0)
    df["slot_cos"] = np.cos(2 * np.pi * slot_of_day / 48.0)
    df["dow_sin"] = np.sin(2 * np.pi * dow / 7.0)
    df["dow_cos"] = np.cos(2 * np.pi * dow / 7.0)
    df["is_weekend"] = (dow >= 5).astype(int)
    df["is_peak"] = df["timestamp"].dt.hour.isin([7, 8, 9, 10, 17, 18, 19, 20]).astype(int)

    # 2. Leakage-free lag & rolling features (30-min grain: t-1, t-2, t-48 = same slot yesterday)
    df["congestion_target"] = df["congestion_level"].map(CONGESTION_ORDINAL).astype(int)
    df["vc_target"] = df["traffic_volume"] / (df["road_capacity"] / 2.0)
    df["road_code"] = df["road_id"].astype("category").cat.codes
    df["slot_num"] = df["timestamp"].dt.hour * 2 + (df["timestamp"].dt.minute // 30)

    grp = df.groupby("road_id")

    # --- ADD THESE CONGESTION & WEEKLY LAGGED FEATURES HERE ---
    df["congestion_lag1"] = grp["congestion_target"].shift(1)
    df["congestion_lag48"] = grp["congestion_target"].shift(48)
    df["accident_roll48_sum"] = grp["accident_count"].transform(
        lambda s: s.shift(1).rolling(48, min_periods=1).sum()
    )
    df["vc_lag1"] = grp["vc_target"].shift(1)
    df["vc_lag2"] = grp["vc_target"].shift(2)
    df["vc_lag48"] = grp["vc_target"].shift(48)
    df["vc_lag336"] = grp["vc_target"].shift(336)
    df["vc_roll4_mean"] = grp["vc_target"].transform(lambda s: s.shift(1).rolling(4).mean())
    df["vc_roll8_mean"] = grp["vc_target"].transform(lambda s: s.shift(1).rolling(8).mean())
    df["vc_diff_1"] = df["vc_lag1"] - df["vc_lag2"]
    df["signal_timing_lag1"] = grp["signal_timing"].shift(1)
    # ------------------------------------------------------------

    for col in ["traffic_volume", "avg_speed", "occupancy", "travel_time"]:
        df[f"{col}_lag1"] = grp[col].shift(1)
        df[f"{col}_lag2"] = grp[col].shift(2)
        df[f"{col}_lag48"] = grp[col].shift(48)
        df[f"{col}_roll4_mean"] = grp[col].transform(lambda s: s.shift(1).rolling(4).mean())
        df[f"{col}_roll4_std"] = grp[col].transform(lambda s: s.shift(1).rolling(4).std())
        df[f"{col}_roll8_mean"] = grp[col].transform(lambda s: s.shift(1).rolling(8).mean())
        df[f"{col}_roll8_std"] = grp[col].transform(lambda s: s.shift(1).rolling(8).std())

    # 3. Capacity features (strictly using lagged volume to prevent target leakage)
    half_hr_cap = df["road_capacity"] / 2.0
    df["vc_ratio_lag1"] = df["traffic_volume_lag1"] / half_hr_cap
    df["capacity_headroom_lag1"] = half_hr_cap - df["traffic_volume_lag1"]

    # 4. Weather flags & one-hot encoding
    df["is_rain"] = (df["rainfall"] > 0).astype(int)
    df["low_visibility"] = (df["visibility"] < 2000).astype(int)
    weather_dummies = pd.get_dummies(df["weather_condition"], prefix="weather", dtype=int)
    df = pd.concat([df, weather_dummies], axis=1)

    # 5. Calendar interactions
    df["holiday_x_peak"] = df["public_holiday"] * df["is_peak"]

    # 6. Spatial GPS Euclidean adjacency spillback (ffill/bfill prevents NaN propagation across roads)
    adj_df = _build_gps_adjacency(df)
    vol_pivot = df.pivot(index="timestamp", columns="road_id", values="traffic_volume").ffill().bfill().shift(1)
    spillback_pivot = vol_pivot.dot(adj_df.T)
    spillback_long = spillback_pivot.reset_index().melt(
        id_vars="timestamp", var_name="road_id", value_name="spatial_spillback_vol"
    )
    df = df.merge(spillback_long, on=["timestamp", "road_id"], how="left")

    # Drop only the initial 48-step lag warm-up rows per road (~1,200 rows)
    before_drop = len(df)
    df = df.dropna().reset_index(drop=True)
    logger.info(
        f"Feature engineering complete: {len(df):,} rows "
        f"(dropped {before_drop - len(df):,} lag warm-up rows), {df.shape[1]} columns."
    )
    df.to_parquet(output_path, index=False)
    return df

if __name__ == "__main__":
    build_features()