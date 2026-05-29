# Fraud Detection Pipeline

An end-to-end machine learning pipeline for real-time fraud detection, featuring ensemble ML models (Isolation Forest + XGBoost) and a streaming data ingestion system.

> **Note:** This project is actively in development. The core ML pipeline is implemented — additional components (API layer, streaming infrastructure, frontend dashboard) are planned.

## Current Implementation

### ML Pipeline

```
Transaction Generator ──> Feature Engineering ──> Isolation Forest ──┐
                                                        ┌──┤ Ensemble Prediction
                                                        │   │
                                                     XGBoost ──────┘
```

| Component | Description |
|---|---|
| **Data Ingestion** | Synthetic transaction generator with configurable fraud patterns + PaySim dataset loader |
| **Feature Engineering** | 12 features: velocity, geo-anomaly, device fingerprint, time-based, amount-based, channel frequency |
| **Isolation Forest** | Unsupervised anomaly detection for outlier identification |
| **XGBoost** | Supervised gradient-boosted classifier with early stopping and class weighting |
| **Ensemble** | Weighted voting (0.35 IF + 0.65 XGB) with risk scoring (0-99) |

### Project Structure

```
├── backend/
│   ├── pipeline/
│   │   ├── data_ingestion.py       # Transaction generator + PaySim loader
│   │   └── feature_engineering.py  # 12 feature extractors
│   ├── models/
│   │   ├── isolation_forest.py     # scikit-learn Isolation Forest wrapper
│   │   ├── xgboost_model.py        # XGBoost classifier wrapper
│   │   ├── ensemble.py             # Weighted ensemble predictor
│   │   └── artifacts/              # Trained model files (generated)
│   ├── config.py                   # Central configuration
│   └── requirements.txt            # Python dependencies
├── notebooks/
│   └── 03_model_training.py        # Model training notebook (Jupytext)
└── README.md
```

### Feature Set

| Feature | Description |
|---|---|
| `transaction_amount` | Transaction value |
| `velocity_1h` | Number of transactions in last hour |
| `merchant_risk_score` | Historical risk score per merchant |
| `geo_anomaly_score` | Geographic inconsistency flag |
| `device_fingerprint_match` | Device identity match |
| `time_since_last_txn` | Time elapsed since last user transaction |
| `amount_vs_avg_30d` | Current amount vs 30-day user average |
| `channel_frequency_score` | Transaction channel usage pattern |
| `hour_of_day` | Transaction hour (0-23) |
| `day_of_week` | Transaction day (0-6) |
| `is_high_amount` | Flag for amounts > 3x user average |
| `is_cross_border` | Cross-border transaction flag |

## Quick Start

```bash
# Install dependencies
cd backend
pip install -r requirements.txt

# Run training
cd ..
python -c "
from backend.models.isolation_forest import IsolationForestDetector
from backend.models.xgboost_model import XGBoostFraudDetector
from backend.pipeline.data_ingestion import TransactionProducer
from backend.pipeline.feature_engineering import FeatureEngineer

# Generate sample data
producer = TransactionProducer()
txns = [producer.generate_transaction() for _ in range(5000)]

# Feature engineering
engineer = FeatureEngineer()
features_df = engineer.prepare_features(txns)

# Train models
iso = IsolationForestDetector().train(features_df)
xgb = XGBoostFraudDetector().train(features_df, features_df['is_fraud'])
"
```

## Dependencies

- Python 3.12+
- `numpy`, `pandas`, `scikit-learn`, `xgboost`
- `matplotlib`, `seaborn` (notebooks)
- `joblib` (model persistence)
- `fastapi`, `uvicorn` (API — planned)

## Roadmap

- [ ] FastAPI REST API with prediction endpoints
- [ ] Kafka streaming ingestion
- [ ] LSTM sequence model
- [ ] PostgreSQL/Redis/MongoDB storage layer
- [ ] React dashboard with real-time visualization
- [ ] Docker Compose for full stack
- [ ] Prometheus monitoring & alerting

## Contributors

- **Muhammad Taha Naeem** ([@mtahanaeem](https://github.com/mtahanaeem))
