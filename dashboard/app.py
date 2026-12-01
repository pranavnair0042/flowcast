# dashboard/app.py
import json
import os
import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

st.set_page_config(
    page_title="FlowCast | Northline Corridor Intelligence",
    page_icon="🚦",
    layout="wide",
)

CONGESTION_LABELS = {0: "Free-flow", 1: "Moderate", 2: "Heavy", 3: "Severe"}
SEVERITY_COLORS = {
    "Free-flow": "#2ecc71",
    "Moderate": "#f1c40f",
    "Heavy": "#e67e22",
    "Severe": "#e74c3c",
}

@st.cache_data
def load_dataset(path: str = "data/processed/features_v1.parquet") -> pd.DataFrame:
    df = pd.read_parquet(path).sort_values(["road_id", "timestamp"]).reset_index(drop=True)
    return df

@st.cache_resource
def load_models():
    scaler_bundle = joblib.load("models/scaler_bundle.joblib")
    winners = joblib.load("models/classical_winners.joblib")
    return scaler_bundle["preprocessor"], scaler_bundle["feature_cols"], winners

@st.cache_data
def load_benchmarks() -> pd.DataFrame:
    if os.path.exists("reports/dl_vs_ml_benchmark.csv"):
        return pd.read_csv("reports/dl_vs_ml_benchmark.csv")
    return pd.read_csv("reports/classical_scoreboard.csv")

@st.cache_data
def compute_test_predictions(_df: pd.DataFrame, _preprocessor, feature_cols: list[str], _winners: dict) -> pd.DataFrame:
    """Compute real model predictions on the held-out chronological test window (last 15%)."""
    unique_ts = np.sort(_df["timestamp"].unique())
    t_val = unique_ts[int(len(unique_ts) * 0.85)]
    test_df = _df[_df["timestamp"] > t_val].copy()

    X_test = _preprocessor.transform(test_df[feature_cols])
    test_df["pred_volume"] = _winners["volume_point"].predict(X_test)
    test_df["pred_vol_p05"] = _winners["volume_quantiles"]["q05"].predict(X_test)
    test_df["pred_vol_p50"] = _winners["volume_quantiles"]["q50"].predict(X_test)
    test_df["pred_vol_p95"] = _winners["volume_quantiles"]["q95"].predict(X_test)
    test_df["pred_travel_time"] = _winners["travel_time"].predict(X_test)
    test_df["pred_cong_id"] = _winners["congestion"].predict(X_test)
    test_df["pred_congestion"] = test_df["pred_cong_id"].map(CONGESTION_LABELS)
    test_df["pred_accident_risk"] = _winners["accident_risk"].predict_proba(X_test)[:, 1]
    return test_df

# --- Load Artifacts ---
try:
    df = load_dataset()
    preprocessor, feature_cols, winners = load_models()
    bench_df = load_benchmarks()
    test_preds = compute_test_predictions(df, preprocessor, feature_cols, winners)
except Exception as e:
    st.error(f"Missing pipeline artifacts. Run `clean.py`, `features.py`, and `ml_models.py` first.\n\nError: {e}")
    st.stop()

# --- Sidebar Navigation (Flat: <= 2 clicks to any view) ---
st.sidebar.title("🚦 FlowCast v1.0")
st.sidebar.caption("Northline Corridor · 25 Segments · 30-min Grain")

VIEWS = [
    "1. Live Prediction",
    "2. Historical Trends",
    "3. Congestion Heatmap",
    "4. Road Comparison",
    "5. Model Performance",
    "6. Feature Importance",
    "7. Forecast Visualisation",
    "8. Prediction Confidence",
    "9. Weather vs. Traffic",
    "Tools: Upload, Simulator & Reports",
]
selected_view = st.sidebar.radio("Operations Views", VIEWS)

roads = sorted(df["road_id"].unique())
selected_road = st.sidebar.selectbox("Focus Segment", roads)
road_name = df.loc[df["road_id"] == selected_road, "road_name"].iloc[0]
st.sidebar.info(f"**{selected_road}** — {road_name}")

# ==============================================================================
# VIEW 1: LIVE PREDICTION (All 4 targets + 90% confidence + Accident Risk Rank)
# ==============================================================================
if selected_view == VIEWS[0]:
    st.title("Live Near-Term Corridor Predictions")
    latest_ts = test_preds["timestamp"].max()
    latest = test_preds[test_preds["timestamp"] == latest_ts].copy()
    st.caption(f"Forecast Window: **{latest_ts}** (Next 30-minute horizon across 25 Northline segments)")

    seg_row = latest[latest["road_id"] == selected_road].iloc[0]
    c1, c2, c3, c4 = st.columns(4)
    c1.metric(
        "Predicted Volume",
        f"{seg_row['pred_volume']:.0f} veh",
        f"90% CI: [{seg_row['pred_vol_p05']:.0f}, {seg_row['pred_vol_p95']:.0f}]",
    )
    c2.metric("Predicted Congestion", seg_row["pred_congestion"])
    c3.metric("Predicted Travel Time", f"{seg_row['pred_travel_time']:.2f} min")
    c4.metric("Accident Risk Score", f"{seg_row['pred_accident_risk'] * 100:.1f}%")

    col_left, col_right = st.columns([1.3, 1])
    with col_left:
        st.subheader("Corridor Spatial Risk & Volume Map")
        fig_map = px.scatter(
            latest,
            x="longitude",
            y="latitude",
            size="pred_volume",
            color="pred_congestion",
            color_discrete_map=SEVERITY_COLORS,
            hover_name="road_name",
            hover_data={"road_id": True, "pred_volume": ":.0f", "pred_travel_time": ":.2f", "pred_accident_risk": ":.3f"},
            height=450,
        )
        st.plotly_chart(fig_map, use_container_width=True)

    with col_right:
        st.subheader("Prioritised Incident Response Queue")
        risk_table = (
            latest[["road_id", "road_name", "pred_congestion", "pred_volume", "pred_accident_risk"]]
            .sort_values("pred_accident_risk", ascending=False)
            .head(10)
        )
        risk_table["pred_accident_risk"] = (risk_table["pred_accident_risk"] * 100).round(2).astype(str) + "%"
        st.dataframe(risk_table, use_container_width=True, hide_index=True)

# ==============================================================================
# VIEW 2: HISTORICAL TRENDS
# ==============================================================================
elif selected_view == VIEWS[1]:
    st.title(f"Historical Trends — {selected_road} ({road_name})")
    rdf = df[df["road_id"] == selected_road].copy()
    rdf["hour"] = rdf["timestamp"].dt.hour

    days_back = st.slider("Window to display (days)", 7, 90, 21)
    recent = rdf.tail(days_back * 48)

    fig_ts = px.line(
        recent, x="timestamp", y=["traffic_volume", "avg_speed"],
        title=f"Observed Volume & Speed (Last {days_back} Days)",
    )
    st.plotly_chart(fig_ts, use_container_width=True)

    hourly = rdf.groupby(["hour", "is_weekend"])["traffic_volume"].mean().reset_index()
    hourly["Day Type"] = hourly["is_weekend"].map({0: "Weekday", 1: "Weekend"})
    fig_peak = px.line(
        hourly, x="hour", y="traffic_volume", color="Day Type", markers=True,
        title="Average Diurnal Peak-Hour Profile (Weekday vs. Weekend)",
        labels={"hour": "Hour of Day", "traffic_volume": "Mean 30-min Volume"},
    )
    st.plotly_chart(fig_peak, use_container_width=True)

# ==============================================================================
# VIEW 3: CONGESTION HEATMAP
# ==============================================================================
elif selected_view == VIEWS[2]:
    st.title("Corridor Congestion Heatmap (Segment × Hour of Day)")
    day_filter = st.radio("Filter by Day Type", ["All Days", "Weekdays Only", "Weekends Only"], horizontal=True)
    hdf = df.copy()
    if day_filter == "Weekdays Only":
        hdf = hdf[hdf["is_weekend"] == 0]
    elif day_filter == "Weekends Only":
        hdf = hdf[hdf["is_weekend"] == 1]

    hdf["hour"] = hdf["timestamp"].dt.hour
    piv = hdf.pivot_table(index="road_id", columns="hour", values="congestion_target", aggfunc="mean")
    fig_hm = px.imshow(
        piv,
        color_continuous_scale=["#2ecc71", "#f1c40f", "#e67e22", "#e74c3c"],
        zmin=0, zmax=3,
        aspect="auto",
        labels=dict(x="Hour of Day", y="Road Segment", color="Avg Severity (0–3)"),
        height=650,
    )
    st.plotly_chart(fig_hm, use_container_width=True)

# ==============================================================================
# VIEW 4: ROAD COMPARISON
# ==============================================================================
elif selected_view == VIEWS[3]:
    st.title("Road Segment Side-by-Side Comparison")
    selected_compare = st.multiselect("Select segments to compare", roads, default=roads[:5])
    if not selected_compare:
        st.warning("Select at least one road segment.")
    else:
        comp_df = df[df["road_id"].isin(selected_compare)]
        summary = comp_df.groupby(["road_id", "road_name"]).agg(
            Mean_Volume=("traffic_volume", "mean"),
            Mean_Speed_kmh=("avg_speed", "mean"),
            Speed_Std=("avg_speed", "std"),
            Mean_Travel_Time=("travel_time", "mean"),
            Severe_Share_Pct=("congestion_target", lambda s: (s == 3).mean() * 100),
            Total_Accidents=("accident_count", "sum"),
        ).reset_index()

        c1, c2 = st.columns(2)
        c1.plotly_chart(px.bar(summary, x="road_id", y="Mean_Volume", color="road_id", title="Average 30-min Volume"), use_container_width=True)
        c2.plotly_chart(px.bar(summary, x="road_id", y="Mean_Speed_kmh", error_y="Speed_Std", color="road_id", title="Average Speed & Reliability (±1 SD)"), use_container_width=True)
        st.dataframe(summary.round(2), use_container_width=True, hide_index=True)

# ==============================================================================
# VIEW 5: MODEL PERFORMANCE (Classical vs. Deep Benchmark + Loss Curves)
# ==============================================================================
elif selected_view == VIEWS[4]:
    st.title("Model Performance & Classical vs. Deep Benchmark")
    st.dataframe(bench_df, use_container_width=True, hide_index=True)

    vol_bench = bench_df[bench_df["Target"] == "traffic_volume"].dropna(subset=["RMSE"])
    if not vol_bench.empty:
        fig_b = px.bar(
            vol_bench.sort_values("RMSE"), x="Model", y="RMSE", color="MAPE_%",
            title="Volume Regression Benchmark (Lower RMSE is Better)",
            text_auto=".2f",
        )
        st.plotly_chart(fig_b, use_container_width=True)

    if os.path.exists("models/dl_model_card.json"):
        with open("models/dl_model_card.json", "r", encoding="utf-8") as f:
            dl_card = json.load(f)
        hist = pd.DataFrame(dl_card.get("loss_history", []))
        if not hist.empty:
            st.subheader("PyTorch Multi-Task GRU Training & Validation Loss")
            st.plotly_chart(px.line(hist, x="epoch", y=["train_loss", "val_loss"], markers=True), use_container_width=True)

    if os.path.exists("reports/data_quality.md"):
        with st.expander("View Data-Quality Report (reports/data_quality.md)"):
            with open("reports/data_quality.md", "r", encoding="utf-8") as f:
                st.markdown(f.read())

# ==============================================================================
# VIEW 6: FEATURE IMPORTANCE
# ==============================================================================
elif selected_view == VIEWS[5]:
    st.title("Feature Importance & Model Explainability")
    target_choice = st.selectbox("Select XGBoost Target Model", ["Volume (Regression)", "Congestion (Classification)", "Accident Risk (Classification)"])
    model_map = {
        "Volume (Regression)": winners["volume_point"],
        "Congestion (Classification)": winners["congestion"],
        "Accident Risk (Classification)": winners["accident_risk"],
    }
    imp = pd.DataFrame({
        "Feature": feature_cols,
        "Importance": model_map[target_choice].feature_importances_,
    }).sort_values("Importance", ascending=False).head(20)

    fig_imp = px.bar(
        imp.iloc[::-1], x="Importance", y="Feature", orientation="h",
        title=f"Top 20 Feature Drivers — {target_choice}",
        height=600,
    )
    st.plotly_chart(fig_imp, use_container_width=True)

# ==============================================================================
# VIEW 7: FORECAST VISUALISATION (Predicted vs. Actual on Held-Out Test Set)
# ==============================================================================
elif selected_view == VIEWS[6]:
    st.title(f"Forecast Visualisation (Predicted vs. Actual) — {selected_road}")
    seg_test = test_preds[test_preds["road_id"] == selected_road].tail(336)  # Last 7 days of test set

    fig_f = go.Figure([
        go.Scatter(x=seg_test["timestamp"], y=seg_test["traffic_volume"], name="Actual Volume", line=dict(color="black", width=1.8)),
        go.Scatter(x=seg_test["timestamp"], y=seg_test["pred_volume"], name="Predicted Volume (XGBoost)", line=dict(color="#2980b9", dash="dot")),
    ])
    fig_f.update_layout(title="Held-Out Test Window: Actual vs. Predicted Volume", xaxis_title="Timestamp", yaxis_title="Vehicles / 30 min")
    st.plotly_chart(fig_f, use_container_width=True)

    seg_test["residual"] = seg_test["traffic_volume"] - seg_test["pred_volume"]
    st.plotly_chart(px.histogram(seg_test, x="residual", nbins=40, title="Residual Error Distribution (Actual − Predicted)"), use_container_width=True)

# ==============================================================================
# VIEW 8: PREDICTION CONFIDENCE (90% Uncertainty Envelopes)
# ==============================================================================
elif selected_view == VIEWS[7]:
    st.title(f"90% Prediction Confidence Envelope — {selected_road}")
    seg_test = test_preds[test_preds["road_id"] == selected_road].tail(240)  # Last 5 days

    coverage = ((seg_test["traffic_volume"] >= seg_test["pred_vol_p05"]) & (seg_test["traffic_volume"] <= seg_test["pred_vol_p95"])).mean() * 100
    st.metric("Empirical 90% Band Coverage (Test Window)", f"{coverage:.1f}%")

    fig_ci = go.Figure([
        go.Scatter(x=seg_test["timestamp"], y=seg_test["pred_vol_p95"], line=dict(width=0), showlegend=False),
        go.Scatter(
            x=seg_test["timestamp"], y=seg_test["pred_vol_p05"],
            fill="tonexty", fillcolor="rgba(41, 128, 185, 0.22)", line=dict(width=0),
            name="90% Confidence Band (p05–p95)",
        ),
        go.Scatter(x=seg_test["timestamp"], y=seg_test["pred_vol_p50"], line=dict(color="#2980b9"), name="Median Forecast (p50)"),
        go.Scatter(x=seg_test["timestamp"], y=seg_test["traffic_volume"], line=dict(color="black", width=1.4), name="Actual Volume"),
    ])
    fig_ci.update_layout(xaxis_title="Timestamp", yaxis_title="Vehicles / 30 min")
    st.plotly_chart(fig_ci, use_container_width=True)

# ==============================================================================
# VIEW 9: WEATHER VS. TRAFFIC
# ==============================================================================
elif selected_view == VIEWS[8]:
    st.title("Weather Impact vs. Corridor Traffic")
    w_summary = df.groupby("weather_condition").agg(
        Mean_Volume=("traffic_volume", "mean"),
        Mean_Speed=("avg_speed", "mean"),
        Accident_Rate_Pct=("accident_risk_target", lambda s: s.mean() * 100),
        Observations=("traffic_volume", "count"),
    ).reset_index()

    c1, c2 = st.columns(2)
    c1.plotly_chart(px.box(df.sample(min(15000, len(df)), random_state=42), x="weather_condition", y="avg_speed", color="weather_condition", title="Speed Distribution by Weather Condition"), use_container_width=True)
    c2.plotly_chart(px.bar(w_summary, x="weather_condition", y="Accident_Rate_Pct", color="weather_condition", title="Incident Rate (%) by Weather Condition"), use_container_width=True)
    st.dataframe(w_summary.round(2), use_container_width=True, hide_index=True)

# ==============================================================================
# SUPPORTING MODULES: UPLOAD, WHAT-IF SIMULATOR & REPORT EXPORT
# ==============================================================================
else:
    st.title("Operational Tools: What-If Simulator, Data Upload & Reports")
    tab1, tab2, tab3 = st.tabs(["Interactive What-If Stress Simulator", "Upload & Predict Batch File", "Export Insights Report"])

    with tab1:
        st.subheader(f"Environmental Stress Test — {selected_road}")
        base_row = test_preds[test_preds["road_id"] == selected_road].iloc[-1][feature_cols].copy()
        c1, c2, c3 = st.columns(3)
        rain_sim = c1.slider("Rainfall (mm/h)", 0.0, 30.0, float(base_row["rainfall"]))
        vis_sim = c2.slider("Visibility (m)", 100.0, 10000.0, float(base_row["visibility"]))
        spill_mult = c3.slider("Neighbor Spillback Multiplier", 0.5, 2.0, 1.0)
        roadwork_sim = st.checkbox("Active Roadworks", value=bool(base_row["roadwork_flag"]))

        sim_df = pd.DataFrame([base_row])
        sim_df["rainfall"] = rain_sim
        sim_df["is_rain"] = int(rain_sim > 0)
        sim_df["visibility"] = vis_sim
        sim_df["low_visibility"] = int(vis_sim < 2000)
        sim_df["spatial_spillback_vol"] *= spill_mult
        sim_df["roadwork_flag"] = int(roadwork_sim)

        X_sim = preprocessor.transform(sim_df[feature_cols])
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Simulated Volume", f"{winners['volume_point'].predict(X_sim)[0]:.0f} veh")
        m2.metric("90% Envelope", f"[{winners['volume_quantiles']['q05'].predict(X_sim)[0]:.0f}, {winners['volume_quantiles']['q95'].predict(X_sim)[0]:.0f}]")
        m3.metric("Simulated Travel Time", f"{winners['travel_time'].predict(X_sim)[0]:.2f} min")
        m4.metric("Simulated Accident Risk", f"{winners['accident_risk'].predict_proba(X_sim)[0, 1] * 100:.1f}%")

    with tab2:
        st.subheader("Upload Feature-Ready CSV or Parquet for Batch Scoring")
        uploaded = st.file_uploader("Upload CSV or Parquet containing engineered feature columns", type=["csv", "parquet"])
        if uploaded is not None:
            up_df = pd.read_csv(uploaded) if uploaded.name.endswith(".csv") else pd.read_parquet(uploaded)
            missing_cols = set(feature_cols) - set(up_df.columns)
            if missing_cols:
                st.error(f"Uploaded file is missing required feature columns: {sorted(list(missing_cols))[:10]}...")
            else:
                X_up = preprocessor.transform(up_df[feature_cols])
                up_df["pred_volume"] = winners["volume_point"].predict(X_up)
                up_df["pred_travel_time"] = winners["travel_time"].predict(X_up)
                up_df["pred_congestion"] = pd.Series(winners["congestion"].predict(X_up)).map(CONGESTION_LABELS)
                up_df["pred_accident_risk"] = winners["accident_risk"].predict_proba(X_up)[:, 1]
                st.success(f"Scored {len(up_df):,} rows.")
                st.dataframe(up_df.head(50), use_container_width=True)
                st.download_button("Download Scored Predictions (CSV)", up_df.to_csv(index=False), "flowcast_batch_predictions.csv", "text/csv")

    with tab3:
        st.subheader("Export Corridor Insights Report")
        min_d, max_d = test_preds["timestamp"].min().date(), test_preds["timestamp"].max().date()
        date_range = st.date_input("Select Test Date Range", value=(min_d, max_d), min_value=min_d, max_value=max_d)
        if len(date_range) == 2:
            mask = (test_preds["timestamp"].dt.date >= date_range[0]) & (test_preds["timestamp"].dt.date <= date_range[1])
            sub = test_preds[mask]
            report_md = f"""# FlowCast Northline Corridor Insights Report
- **Period:** {date_range[0]} to {date_range[1]}
- **Records Analysed:** {len(sub):,}
- **Average Predicted Volume:** {sub['pred_volume'].mean():.1f} veh / 30 min
- **Average Predicted Travel Time:** {sub['pred_travel_time'].mean():.2f} min
- **Severe Congestion Share:** {(sub['pred_congestion'] == 'Severe').mean() * 100:.2f}%
- **Highest Risk Segment:** {sub.groupby('road_id')['pred_accident_risk'].mean().idxmax()}
"""
            st.markdown(report_md)
            st.download_button("Download Report (Markdown)", report_md, "flowcast_insights_report.md", "text/markdown")