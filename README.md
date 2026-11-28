# ⚡ Energy Forecasting System

![Python](https://img.shields.io/badge/Python-3.11+-blue?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2.1+-EE4C2C?logo=pytorch&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.3+-F7931E?logo=scikit-learn&logoColor=white)
![LightGBM](https://img.shields.io/badge/LightGBM-4.0+-green)
![XGBoost](https://img.shields.io/badge/XGBoost-2.0+-orange)
![License](https://img.shields.io/badge/License-MIT-green.svg)
![CI](https://github.com/alirezahs81/energy-forecasting/workflows/CI/badge.svg)

An end-to-end **production-grade** Machine Learning system for multi-horizon energy consumption forecasting. Built with a clean, modular, **leakage-free** architecture featuring honest cross-validated model selection across 8+ models (classical, ML, and deep learning), full preprocessing pipeline persistence, comprehensive evaluation, and complete MLOps pipeline with monitoring, alerting, and automated retraining.

---

## 🎯 Key Features

### 🧠 **Model Zoo (8+ Models)**
| Category | Models |
|----------|--------|
| **Classical** | Prophet, ARIMA/SARIMA |
| **Gradient Boosting** | LightGBM, XGBoost, CatBoost |
| **Deep Learning** | LSTM, N-BEATS, Temporal Fusion Transformer (TFT) |
| **Ensemble** | Weighted Average, Stacking, Dynamic Weighting |

### 📊 **Multi-Horizon Forecasting**
- **Short-term**: 1h, 6h, 24h (operational)
- **Medium-term**: 168h (1 week), 720h (1 month)
- **Long-term**: 2160h (3 months)

### 🔬 **Methodology Highlights**
- **Leakage-free preprocessing**: ColumnTransformer fitted on training split only
- **Honest model selection**: 5-fold walk-forward CV on training data; test set never used for selection
- **Pipeline persistence**: Full preprocessing + model saved as single artifact
- **Reproducible**: Fixed random seed (42) throughout
- **Comprehensive evaluation**: MAE, MSE, RMSE, MAPE, sMAPE, R², MASE + residual analysis
- **Prediction intervals**: Quantile regression (TFT), Monte Carlo dropout (LSTM), conformal prediction

### 🚀 **Production-Ready MLOps**
- **Experiment tracking**: MLflow with model registry
- **Model serving**: FastAPI with batch/single prediction, caching, rate limiting
- **Monitoring**: Prometheus metrics + Grafana dashboards
- **Alerting**: Alertmanager with Slack/Email/PagerDuty
- **Drift detection**: PSI, KS-test, Jensen-Shannon divergence
- **Automated retraining**: Weekly scheduled + drift-triggered
- **CI/CD**: GitHub Actions with linting, testing, security scanning, Docker builds

---

## 📂 Project Structure

```
energy-forecasting/
├── .github/workflows/       # CI/CD pipelines
├── configs/                 # YAML configuration files
├── data/
│   ├── raw/                 # Raw UCI dataset
│   ├── processed/           # Processed train/val/test splits
│   └── external/            # Weather data cache
├── docker/                  # Dockerfiles & docker-compose
├── docs/                    # Documentation
├── monitoring/
│   ├── grafana/dashboards/  # Pre-built dashboards
│   ├── prometheus/          # Prometheus config & alerts
│   └── alertmanager/        # Alert routing config
├── notebooks/               # Jupyter notebooks for EDA
├── scripts/                 # CLI entry points
│   ├── download_data.py     # Download UCI dataset
│   ├── fetch_weather.py     # Fetch Open-Meteo weather
│   ├── train.py             # Training pipeline
│   ├── evaluate.py          # Model evaluation
│   ├── serve.py             # Start API server
│   ├── retrain.py           # Retraining pipeline
│   └── backtest.py          # Walk-forward backtesting
├── src/energy_forecasting/  # Main package
│   ├── config.py            # Configuration management
│   ├── data/                # Data loading, weather, features, preprocessing
│   ├── models/              # All model implementations
│   │   ├── classical/       # Prophet, ARIMA
│   │   ├── ml/              # LightGBM, XGBoost, CatBoost
│   │   ├── dl/              # LSTM, N-BEATS, TFT
│   │   └── ensemble/        # Weighted, Stacking, Dynamic
│   ├── training/            # Trainer, CV, Hyperopt
│   ├── evaluation/          # Metrics, Backtesting, Drift
│   ├── serving/             # FastAPI, schemas, middleware
│   ├── monitoring/          # Prometheus metrics, exporters
│   └── utils/               # Logging, helpers, decorators
├── tests/                   # Unit & integration tests
├── configs/base.yaml        # Main configuration
├── requirements.txt         # Core dependencies
├── requirements-dev.txt     # Dev dependencies
├── pyproject.toml           # Package metadata
├── docker-compose.yml       # Full stack deployment
├── Makefile                 # Common commands
└── README.md
```

---

## 🚀 Quick Start

### 1. Clone & Install
```bash
git clone https://github.com/alirezahs81/energy-forecasting.git
cd energy-forecasting

# Create virtual environment
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
pip install -r requirements-dev.txt
```

### 2. Download Data
```bash
# Download UCI Household Power Consumption dataset
python scripts/download_data.py --output-dir data/raw

# Fetch matching weather data
python scripts/fetch_weather.py --data-path data/raw/household_power_consumption.txt --output-dir data/external
```

### 3. Train Models
```bash
# Train all models with default config
python scripts/train.py --config configs/base.yaml --output-dir models/registry

# Train specific models
python scripts/train.py --models lightgbm xgboost catboost --ensemble
```

### 4. Evaluate
```bash
# Evaluate on test set
python scripts/evaluate.py --model-dir models/registry --output-dir reports/evaluation

# Run backtesting
python scripts/backtest.py --model-dir models/registry --output-dir reports/backtest --plots
```

### 5. Serve API
```bash
# Start FastAPI server
python scripts/serve.py --model-dir models/registry --host 0.0.0.0 --port 8000

# Or with Docker
docker-compose up -d api
```

### 6. Test Predictions
```bash
# Single prediction
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{
    "model": "ensemble",
    "features": {
      "hour": 14, "day_of_week": 2, "month": 6,
      "temp_celsius": 22.5, "humidity_pct": 65,
      "Global_active_power_lag_1": 2.3,
      "Global_active_power_lag_24": 1.8
    },
    "horizon": 24,
    "include_intervals": true
  }'
```

---

## ⚙️ Configuration

All settings in `configs/base.yaml`:

```yaml
# Data
data:
  target_column: "Global_active_power"
  resample_freq: "1H"
  horizons: [1, 6, 24, 168, 720, 2160]
  weather:
    enabled: true
    latitude: 48.8566
    longitude: 2.3522

# Models (enable/disable)
models:
  classical:
    prophet: {enabled: true, ...}
    arima: {enabled: true, ...}
  ml:
    lightgbm: {enabled: true, n_estimators: 2000, ...}
    xgboost: {enabled: true, n_estimators: 2000, ...}
    catboost: {enabled: true, iterations: 2000, ...}
  dl:
    lstm: {enabled: true, hidden_size: 128, epochs: 100, ...}
    nbeats: {enabled: true, num_stacks: 10, ...}
    tft: {enabled: true, hidden_size: 160, ...}

# Training
training:
  cv:
    method: "walk_forward"
    n_splits: 5
    test_size: 168
  hyperopt:
    enabled: false
    n_trials: 50

# Serving
serving:
  host: "0.0.0.0"
  port: 8000
  workers: 4

# Monitoring
monitoring:
  prometheus: {enabled: true, port: 9090}
  grafana: {enabled: true, port: 3000}
  alertmanager: {enabled: true, port: 9093}
  drift:
    enabled: true
    method: "psi"
    threshold: 0.1

# Retraining
retraining:
  enabled: true
  schedule: "0 2 * * 0"  # Weekly Sunday 2AM
```

---

## 🐳 Docker Deployment

### Full Stack (API + MLflow + Redis + Monitoring)
```bash
# Start everything
docker-compose up -d

# With monitoring stack
docker-compose -f docker/docker-compose.yml -f docker/docker-compose.monitoring.yml up -d

# View logs
docker-compose logs -f api
```

### Training Container (GPU)
```bash
# Run training with GPU
docker-compose --profile training run --rm trainer \
  python scripts/train.py --config configs/base.yaml
```

### Production Deployment
```bash
# Build images
docker build -f docker/Dockerfile.serve -t energy-forecasting-api .
docker build -f docker/Dockerfile.train -t energy-forecasting-trainer .

# Push to registry
docker push your-registry/energy-forecasting-api:latest
```

---

## 📈 Monitoring & Alerting

### Grafana Dashboards (pre-configured)
- **Energy Forecasting - Model Performance**: MAE, RMSE, MAPE, R² by model/horizon
- **Model Performance & API Health**: Latency, error rate, throughput, cache hit rate
- **System Health**: CPU, Memory, Disk, GPU, Container metrics

### Prometheus Metrics
```prometheus
# Model metrics
energy_forecasting_model_mae{model,horizon,dataset}
energy_forecasting_model_rmse{model,horizon,dataset}
energy_forecasting_model_r2{model,horizon,dataset}

# API metrics
energy_forecasting_prediction_latency_seconds{model}
energy_forecasting_predictions_total{model,status}
energy_forecasting_active_models

# Drift metrics
energy_forecasting_data_drift_score{detector,feature}
energy_forecasting_data_drift_detected{detector,feature}

# System metrics
energy_forecasting_system_cpu_percent
energy_forecasting_system_memory_bytes
energy_forecasting_gpu_utilization_percent{device}
```

### Alert Rules
- **Critical**: API down, high error rate, no models loaded
- **Warning**: High latency, model degradation, data drift detected
- **Info**: Retraining triggered, container restarts

---

## 🔄 Automated Retraining

```bash
# Manual retrain
python scripts/retrain.py --force

# Check if retrain needed
python scripts/retrain.py --check-only

# Retrain specific models
python scripts/retrain.py --force --models lightgbm xgboost catboost
```

**Schedule**: Weekly (Sunday 2 AM UTC) via GitHub Actions  
**Triggers**: Schedule + Performance drift (PSI > 0.1, MAE increase > 2σ)

---

## 🧪 Testing

```bash
# Run all tests
pytest tests/ -v

# With coverage
pytest tests/ --cov=energy_forecasting --cov-report=html

# Run specific test types
pytest tests/unit -v
pytest tests/integration -v
```

---

## 📝 Development

```bash
# Install pre-commit hooks
pre-commit install

# Run linting
ruff check src/ scripts/
black --check src/ scripts/
mypy src/

# Format code
ruff check --fix src/ scripts/
black src/ scripts/
isort src/ scripts/
```

---

## 📚 Documentation

- [Architecture](docs/architecture.md)
- [API Reference](docs/api.md)
- [Deployment Guide](docs/deployment.md)
- [Monitoring Guide](docs/monitoring.md)

---

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Run tests and linting
5. Submit a Pull Request

---

## 📄 License

MIT License - see [LICENSE](LICENSE) for details.

---

## 🙏 Acknowledgments

- **UCI Machine Learning Repository** for the Household Power Consumption dataset
- **Open-Meteo** for free weather API
- **Facebook Prophet**, **N-BEATS**, **TFT** authors for excellent forecasting libraries
- **scikit-learn**, **LightGBM**, **XGBoost**, **CatBoost**, **PyTorch** communities

---

## 📞 Support

- **Issues**: [GitHub Issues](https://github.com/alirezahs81/energy-forecasting/issues)
- **Discussions**: [GitHub Discussions](https://github.com/alirezahs81/energy-forecasting/discussions)
- **Email**: alirezahs81@gmail.com

---

**Built with ❤️ for production-grade energy forecasting**