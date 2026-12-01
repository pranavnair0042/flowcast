# FlowCast — Smart Traffic Flow Prediction System

End-to-end urban traffic intelligence pipeline for the 25-segment **Northline Corridor** at a **30-minute time-series grain**, covering data validation and cleaning, leakage-free spatiotemporal feature engineering, classical ML models (including a from-scratch NumPy gradient descent linear regressor), a multi-task PyTorch GRU sequence model, and a 9-view Streamlit operations dashboard.

## Project Structure

```text
flowcast/
├── dashboard/
│   └── app.py                  # 9-view Streamlit operations dashboard + tools
├── models/
│   ├── classical_model_card.json
│   └── dl_model_card.json
├── reports/
│   ├── classical_scoreboard.csv
│   ├── data_quality.md
│   └── dl_vs_ml_benchmark.csv
├── src/
│   ├── ingest.py               # Input schema & source validation
│   ├── clean.py                # Cleaning, deduplication, imputation & merging
│   ├── features.py             # Leakage-free lags, rolling stats & spatial spillback
│   ├── ml_models.py            # Classical ML training, tuning & benchmarking
│   └── dl_model.py             # Sliding-window multi-task PyTorch GRU (N = 12)
├── .gitignore
├── README.md
└── requirements.txt