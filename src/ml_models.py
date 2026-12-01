# src/ml_models.py
import json
import os
import logging
from datetime import datetime
import joblib
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import f1_score, mean_absolute_error, mean_squared_error, r2_score, roc_auc_score
from sklearn.preprocessing import MinMaxScaler, StandardScaler
from sklearn.metrics import classification_report
from sklearn.utils.class_weight import compute_sample_weight
from sklearn.svm import LinearSVC
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
import xgboost as xgb

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
logger = logging.getLogger("flowcast.ml")

BOUNDED_FEATURES = [
    "occupancy_lag1", "occupancy_lag2", "occupancy_lag48", "occupancy_roll4_mean", "occupancy_roll8_mean",
    "visibility", "share_2W", "share_Car", "share_LCV", "share_HCV",
    "slot_sin", "slot_cos", "dow_sin", "dow_cos",
    "is_weekend", "is_peak", "is_rain", "low_visibility",
    "public_holiday", "event_flag", "roadwork_flag", "holiday_x_peak",
]

UNBOUNDED_FEATURES = [
    "traffic_volume_lag1", "traffic_volume_lag2", "traffic_volume_lag48",
    "traffic_volume_roll4_mean", "traffic_volume_roll4_std",
    "traffic_volume_roll8_mean", "traffic_volume_roll8_std",
    "avg_speed_lag1", "avg_speed_lag2", "avg_speed_lag48",
    "avg_speed_roll4_mean", "avg_speed_roll4_std",
    "avg_speed_roll8_mean", "avg_speed_roll8_std",
    "travel_time_lag1", "travel_time_lag2", "travel_time_lag48",
    "travel_time_roll4_mean", "travel_time_roll8_mean",
    "vc_ratio_lag1", "capacity_headroom_lag1", "spatial_spillback_vol",
    "temperature", "rainfall", "signal_timing", "road_capacity",
    "congestion_lag1", "congestion_lag48", "accident_roll48_sum",
    "vc_lag1", "vc_lag2", "vc_lag48", "vc_lag336",
    "vc_roll4_mean", "vc_roll8_mean", "vc_diff_1", "signal_timing_lag1",
    "slot_num", "slot_vc_mean", "slot_vc_std", "vc_anomaly_lag1",
]

class NumPyLinearRegression:
    """From-scratch Linear Regression trained via Batch Gradient Descent (MSE loss)."""
    def __init__(self, lr: float = 0.005, n_iters: int = 600):
        self.lr = lr
        self.n_iters = n_iters
        self.weights = None
        self.bias = 0.0
        self.loss_history = []

    def fit(self, X: np.ndarray, y: np.ndarray):
        n_samples, n_features = X.shape
        self.weights = np.zeros(n_features, dtype=np.float64)
        self.bias = 0.0
        y_arr = np.asarray(y, dtype=np.float64)
        for _ in range(self.n_iters):
            y_pred = X @ self.weights + self.bias
            error = y_pred - y_arr
            loss = float(np.mean(error ** 2))
            if not np.isfinite(loss):
                break
            self.loss_history.append(loss)
            dw = np.clip((2.0 / n_samples) * (X.T @ error), -50.0, 50.0)
            db = float(np.clip((2.0 / n_samples) * np.sum(error), -50.0, 50.0))
            self.weights -= self.lr * dw
            self.bias -= self.lr * db
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        return X @ self.weights + self.bias

def _mape(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    mask = y_true > 1.0
    return float(np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])) * 100.0)

def _eval_regression(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    return {
        "RMSE": round(float(np.sqrt(mean_squared_error(y_true, y_pred))), 3),
        "MAE": round(float(mean_absolute_error(y_true, y_pred)), 3),
        "MAPE_%": round(_mape(y_true, y_pred), 2),
        "R2": round(float(r2_score(y_true, y_pred)), 4),
    }

def tune_congestion_models(X_train, X_val, X_test, train_df, val_df, test_df):
    y_tr = train_df["congestion_target"].values
    y_va = val_df["congestion_target"].values
    y_te = test_df["congestion_target"].values

    raw_weights = compute_sample_weight("balanced", y_tr)
    mild_weights = np.power(raw_weights, 0.5)

    xgb_clf = xgb.XGBClassifier(
        n_estimators=400,
        max_depth=6,
        learning_rate=0.03,
        subsample=0.8,
        colsample_bytree=0.8,
        min_child_weight=5,
        reg_lambda=2.0,
        random_state=42,
        n_jobs=-1,
        early_stopping_rounds=25,
    )
    xgb_clf.fit(
        X_train, y_tr,
        sample_weight=mild_weights,
        eval_set=[(X_val, y_va)],
        verbose=False,
    )

    probs_va = xgb_clf.predict_proba(X_val)
    probs_te = xgb_clf.predict_proba(X_test)

    best_w = np.ones(4)
    best_val_f1_clf = f1_score(y_va, np.argmax(probs_va, axis=1), average="macro")
    for w1 in np.linspace(0.9, 1.3, 5):
        for w2 in np.linspace(1.0, 1.8, 5):
            for w3 in np.linspace(1.0, 2.0, 6):
                w = np.array([1.0, w1, w2, w3])
                score = f1_score(y_va, np.argmax(probs_va * w, axis=1), average="macro")
                if score > best_val_f1_clf:
                    best_val_f1_clf = score
                    best_w = w

    test_f1_clf = f1_score(y_te, np.argmax(probs_te * best_w, axis=1), average="macro")
    logger.info(
        f"[Strategy A] Tuned XGB Clf | Val F1={best_val_f1_clf:.4f} | "
        f"Test Macro-F1={test_f1_clf:.4f} | weights={best_w.round(2)}"
    )

    vc_tr = train_df["vc_target"].values
    vc_va = val_df["vc_target"].values

    xgb_vc = xgb.XGBRegressor(
        n_estimators=500,
        max_depth=6,
        learning_rate=0.03,
        subsample=0.8,
        colsample_bytree=0.8,
        min_child_weight=5,
        reg_lambda=2.0,
        random_state=42,
        n_jobs=-1,
        early_stopping_rounds=25,
    )
    xgb_vc.fit(X_train, vc_tr, eval_set=[(X_val, vc_va)], verbose=False)

    pred_vc_va = xgb_vc.predict(X_val)
    pred_vc_te = xgb_vc.predict(X_test)

    best_t = (0.50, 0.80, 1.00)
    best_val_f1_reg = f1_score(y_va, np.digitize(pred_vc_va, best_t), average="macro")
    for t0 in np.linspace(0.47, 0.52, 6):
        for t1 in np.linspace(0.75, 0.82, 8):
            for t2 in np.linspace(0.94, 1.01, 8):
                score = f1_score(y_va, np.digitize(pred_vc_va, [t0, t1, t2]), average="macro")
                if score > best_val_f1_reg:
                    best_val_f1_reg = score
                    best_t = (t0, t1, t2)

    test_preds_reg = np.digitize(pred_vc_te, best_t)
    test_f1_reg = f1_score(y_te, test_preds_reg, average="macro")
    logger.info(
        f"[Strategy B] V/C Reg -> Banding | Val F1={best_val_f1_reg:.4f} | "
        f"Test Macro-F1={test_f1_reg:.4f} | thresholds={[round(x, 3) for x in best_t]}"
    )
    logger.info("\n" + classification_report(y_te, test_preds_reg, target_names=["Free-flow", "Moderate", "Heavy", "Severe"]))

    return xgb_clf, best_w, xgb_vc, best_t

def train_classical_models(data_path: str = "data/processed/features_v1.parquet"):
    os.makedirs("models", exist_ok=True)
    os.makedirs("reports", exist_ok=True)

    df = pd.read_parquet(data_path).sort_values("timestamp").reset_index(drop=True)
    weather_cols = [c for c in df.columns if c.startswith("weather_") and c != "weather_condition"]
    bounded = [c for c in BOUNDED_FEATURES if c in df.columns] + weather_cols
    unbounded = [c for c in UNBOUNDED_FEATURES if c in df.columns]
    feature_cols = unbounded + bounded

    # Strict chronological 70% / 15% / 15% split
    unique_ts = np.sort(df["timestamp"].unique())
    t_train = unique_ts[int(len(unique_ts) * 0.70)]
    t_val = unique_ts[int(len(unique_ts) * 0.85)]

    train_df = df[df["timestamp"] <= t_train]
    val_df = df[(df["timestamp"] > t_train) & (df["timestamp"] <= t_val)]
    test_df = df[df["timestamp"] > t_val]

    # Fit historical V/C profile on TRAIN split only (zero leakage)
    profile = train_df.groupby(["road_id", "is_weekend", "slot_num"])["vc_target"].agg(
        slot_vc_mean="mean", slot_vc_std="std"
    ).reset_index()

    for split_df in (train_df, val_df, test_df):
        m = split_df.merge(profile, on=["road_id", "is_weekend", "slot_num"], how="left")
        split_df["slot_vc_mean"] = m["slot_vc_mean"].fillna(train_df["vc_target"].mean()).values
        split_df["slot_vc_std"] = m["slot_vc_std"].fillna(train_df["vc_target"].std()).values
        split_df["vc_anomaly_lag1"] = split_df["vc_lag1"] - split_df["slot_vc_mean"]

    # Fit scalers on training split ONLY
    preprocessor = ColumnTransformer([
        ("std", StandardScaler(), unbounded),
        ("minmax", MinMaxScaler(), bounded),
    ])
    X_train = preprocessor.fit_transform(train_df[feature_cols])
    X_val = preprocessor.transform(val_df[feature_cols])
    X_test = preprocessor.transform(test_df[feature_cols])
    joblib.dump({"preprocessor": preprocessor, "feature_cols": feature_cols}, "models/scaler_bundle.joblib")

    scoreboard = []

    # ==========================================================
    # 1. VOLUME REGRESSION (Primary Target: MAPE <= 12%)
    # ==========================================================
    y_tr_vol, y_te_vol = train_df["traffic_volume"].values, test_df["traffic_volume"].values
    vol_models = {
        "NumPy_LinearReg_Scratch": NumPyLinearRegression(lr=0.05, n_iters=500),
        "Sklearn_LinearReg": LinearRegression(),
        "DecisionTree_Reg": DecisionTreeRegressor(max_depth=10, random_state=42),
        "RandomForest_Reg": RandomForestRegressor(n_estimators=80, max_depth=12, n_jobs=-1, random_state=42),
        "XGBoost_Reg": xgb.XGBRegressor(n_estimators=200, max_depth=6, learning_rate=0.05, subsample=0.8, random_state=42, n_jobs=-1),
    }
    for name, model in vol_models.items():
        logger.info(f"Training Volume model: {name}")
        model.fit(X_train, y_tr_vol)
        metrics = _eval_regression(y_te_vol, model.predict(X_test))
        scoreboard.append({"Target": "traffic_volume", "Model": name, **metrics})

    # 90% Uncertainty Envelopes (q05, q50, q95) via XGBoost Quantile Regression
    xgb_quantiles = {}
    for q_name, alpha in [("q05", 0.05), ("q50", 0.50), ("q95", 0.95)]:
        qm = xgb.XGBRegressor(
            objective="reg:quantileerror", quantile_alpha=alpha,
            n_estimators=150, max_depth=6, learning_rate=0.05, random_state=42, n_jobs=-1,
        )
        qm.fit(X_train, y_tr_vol)
        xgb_quantiles[q_name] = qm

    # ==========================================================
    # 2. TRAVEL TIME REGRESSION
    # ==========================================================
    y_tr_tt, y_te_tt = train_df["travel_time"].values, test_df["travel_time"].values
    xgb_tt = xgb.XGBRegressor(n_estimators=150, max_depth=6, learning_rate=0.05, random_state=42, n_jobs=-1)
    xgb_tt.fit(X_train, y_tr_tt)
    scoreboard.append({"Target": "travel_time", "Model": "XGBoost_Reg", **_eval_regression(y_te_tt, xgb_tt.predict(X_test))})

    # ==========================================================
    # 3. CONGESTION CLASSIFICATION (4-class, Macro-F1 >= 0.80)
    # ==========================================================
    y_tr_cg, y_te_cg = train_df["congestion_target"].values, test_df["congestion_target"].values
    cong_models = {
        "DecisionTree_Clf": DecisionTreeClassifier(max_depth=10, random_state=42),
        "RandomForest_Clf": RandomForestClassifier(n_estimators=80, max_depth=12, n_jobs=-1, random_state=42),
        "SVM_Linear_Clf": CalibratedClassifierCV(LinearSVC(dual=False, max_iter=2000, random_state=42), cv=3),
        "XGBoost_Clf": xgb.XGBClassifier(n_estimators=200, max_depth=6, learning_rate=0.05, random_state=42, n_jobs=-1),
    }
    for name, model in cong_models.items():
        logger.info(f"Training Congestion model: {name}")
        model.fit(X_train, y_tr_cg)
        f1 = round(float(f1_score(y_te_cg, model.predict(X_test), average="macro")), 4)
        scoreboard.append({"Target": "congestion_level", "Model": name, "Macro_F1": f1})
        # --- ADD THIS CALL AT THE END OF SECTION 3 ---
    xgb_clf_tuned, best_w, xgb_vc_reg, best_vc_thresh = tune_congestion_models(
        X_train, X_val, X_test, train_df, val_df, test_df
    )
    f1_tuned = round(
        float(
            f1_score(
                test_df["congestion_target"].values,
                np.argmax(xgb_clf_tuned.predict_proba(X_test) * best_w, axis=1),
                average="macro",
            )
        ),
        4,
    )
    scoreboard.append({"Target": "congestion_level", "Model": "XGBoost_Clf_Tuned", "Macro_F1": f1_tuned})
    f1_vc_tuned = round(
        float(
            f1_score(
                test_df["congestion_target"].values,
                np.digitize(xgb_vc_reg.predict(X_test), best_vc_thresh),
                average="macro",
            )
        ),
        4,
    )
    scoreboard.append({
        "Target": "congestion_level",
        "Model": "XGBoost_VC_Threshold_Tuned",
        "Macro_F1": f1_vc_tuned,
    })
        

    # ==========================================================
    # 4. ACCIDENT RISK CLASSIFICATION (Binary, ROC-AUC >= 0.75)
    # ==========================================================
    y_tr_acc, y_te_acc = train_df["accident_risk_target"].values, test_df["accident_risk_target"].values
    pos_weight = float((y_tr_acc == 0).sum() / max((y_tr_acc == 1).sum(), 1))
    acc_models = {
        "RandomForest_Risk": RandomForestClassifier(n_estimators=80, max_depth=10, class_weight="balanced", n_jobs=-1, random_state=42),
        "SVM_Linear_Risk": CalibratedClassifierCV(LinearSVC(dual=False, class_weight="balanced", max_iter=2000, random_state=42), cv=3),
        "XGBoost_Risk": xgb.XGBClassifier(n_estimators=150, max_depth=5, learning_rate=0.05, scale_pos_weight=pos_weight, random_state=42, n_jobs=-1),
    }
    for name, model in acc_models.items():
        logger.info(f"Training Accident Risk model: {name}")
        model.fit(X_train, y_tr_acc)
        probs = model.predict_proba(X_test)[:, 1]
        auc = round(float(roc_auc_score(y_te_acc, probs)), 4)
        scoreboard.append({"Target": "accident_risk", "Model": name, "ROC_AUC": auc})

    # Save winners, scoreboard, and model card
    joblib.dump({
        "volume_point": vol_models["XGBoost_Reg"],
        "volume_quantiles": xgb_quantiles,
        "travel_time": xgb_tt,
        "congestion": cong_models["XGBoost_Clf"],
        "accident_risk": acc_models["XGBoost_Risk"],
    }, "models/classical_winners.joblib")

    sb_df = pd.DataFrame(scoreboard)
    sb_df.to_csv("reports/classical_scoreboard.csv", index=False)

    model_card = {
        "version": "1.0",
        "trained_at": datetime.utcnow().isoformat(),
        "train_window": [str(train_df["timestamp"].min()), str(train_df["timestamp"].max())],
        "test_window": [str(test_df["timestamp"].min()), str(test_df["timestamp"].max())],
        "n_features": len(feature_cols),
        "feature_cols": feature_cols,
        "scoreboard": scoreboard,
    }
    with open("models/classical_model_card.json", "w", encoding="utf-8") as f:
        json.dump(model_card, f, indent=2)

    logger.info("Classical ML training complete! Scoreboard:\n" + sb_df.to_string(index=False))

if __name__ == "__main__":
    train_classical_models()