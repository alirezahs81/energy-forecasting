# Architecture Overview

## System Architecture

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                        Energy Forecasting System                            │
├─────────────────────────────────────────────────────────────────────────────┤
│                                                                             │
│  ┌──────────────┐    ┌──────────────┐    ┌──────────────┐                 │
│  │   Data       │    │  Features    │    │  Models      │                 │
│  │   Layer      │───▶│  Engineering │───▶│  (8+ models) │                 │
│  └──────────────┘    └──────────────┘    └──────┬───────┘                 │
│                                                  │                         │
│  ┌──────────────┐    ┌──────────────┐           │                         │
│  │  Monitoring  │◀───│   Serving    │◀──────────┘                         │
│  │  (Prometheus,│    │  (FastAPI)   │                                       │
│  │   Grafana)   │    └──────────────┘                                       │
│  └──────────────┘                                                          │
│                                                                             │
└─────────────────────────────────────────────────────────────────────────────┘
```

## Component Overview

### 1. Data Layer (`src/energy_forecasting/data/`)
- **Loader**: UCI Household Power Consumption dataset loading
- **Weather**: Open-Meteo API integration with caching
- **Features**: Calendar, lag, rolling, expanding, weather interaction features
- **Preprocessing**: Scaling, sequence creation for DL models
- **Split**: Walk-forward cross-validation for time series

### 2. Models (`src/energy_forecasting/models/`)
- **Classical**: Prophet, ARIMA/SARIMA
- **ML**: LightGBM, XGBoost, CatBoost
- **Deep Learning**: LSTM, N-BEATS, Temporal Fusion Transformer
- **Ensemble**: Weighted Average, Stacking, Dynamic Weighting

### 3. Training (`src/energy_forecasting/training/`)
- **Trainer**: Orchestrates training with MLflow tracking
- **CV**: Walk-forward cross-validation
- **Hyperopt**: Optuna-based hyperparameter optimization

### 4. Evaluation (`src/energy_forecasting/evaluation/`)
- **Metrics**: MAE, RMSE, MAPE, R², MASE, DM test
- **Backtest**: Walk-forward backtesting
- **Drift**: PSI, KS-test, Jensen-Shannon divergence

### 5. Serving (`src/energy_forecasting/serving/`)
- **API**: FastAPI with Pydantic schemas
- **Middleware**: Logging, rate limiting, CORS
- **Schemas**: Request/Response validation

### 6. Monitoring (`src/energy_forecasting/monitoring/`)
- **Metrics**: Prometheus metrics collection
- **Exporters**: System, model, data quality metrics
- **Dashboards**: Pre-built Grafana dashboards

## Data Flow

```
Raw Data (UCI) ──▶ Loader ──▶ Resample (1H) ──▶ Time Split (Train/Val/Test)
                                                      │
                    ┌─────────────────────────────────┘
                    ▼
            Weather Fetcher (Open-Meteo)
                    │
                    ▼
            Feature Engineering
            (Calendar + Lag + Rolling + Weather)
                    │
                    ▼
            Preprocessing (Scaling)
                    │
                    ▼
        ┌───────────┼───────────┐
        ▼           ▼           ▼
    Classical     ML           Deep Learning
    (Prophet,     (LGBM,       (LSTM,
     ARIMA)       XGB,         N-BEATS,
                  CatBoost)     TFT)
        │           │           │
        └───────────┼───────────┘
                    ▼
              Ensemble
        (Weighted, Stacking,
         Dynamic)
                    │
                    ▼
              Evaluation
        (Metrics, Backtest,
         Drift Detection)
                    │
                    ▼
              Model Registry
                    │
                    ▼
              Serving (FastAPI)
                    │
                    ▼
              Monitoring
        (Prometheus, Grafana,
         Alertmanager)
```

## Design Principles

1. **Leakage-Free**: All preprocessing fitted on training data only
2. **Honest Evaluation**: Walk-forward CV, test set never used for selection
3. **Reproducibility**: Fixed random seeds, versioned configs
4. **Modularity**: Each component independently testable
5. **Production-Ready**: Logging, monitoring, alerting built-in
6. **Extensibility**: Easy to add new models, features, metrics

## Configuration Management

All configuration via YAML files in `configs/`:
- `base.yaml`: Main configuration
- `model_*.yaml`: Model-specific overrides
- `ensemble.yaml`: Ensemble settings

Environment variables override config values for deployment flexibility.

## Deployment Architecture

```
                    ┌─────────────────┐
                    │   GitHub        │
                    │   Actions       │
                    └────────┬────────┘
                             │
              ┌──────────────┼──────────────┐
              ▼              ▼              ▼
        ┌───────────┐  ┌───────────┐  ┌───────────┐
        │   Lint    │  │   Test    │  │  Security │
        └─────┬─────┘  └─────┬─────┘  └─────┬─────┘
              │              │              │
              └──────────────┼──────────────┘
                             ▼
                    ┌─────────────────┐
                    │  Docker Build   │
                    │  (Multi-stage)  │
                    └────────┬────────┘
                             │
              ┌──────────────┼──────────────┐
              ▼              ▼              ▼
        ┌───────────┐  ┌───────────┐  ┌───────────┐
        │  Staging  │  │  Prod     │  │  Monitoring│
        │  Deploy   │  │  Deploy   │  │  Stack    │
        └───────────┘  └───────────┘  └───────────┘
```

## Scalability Considerations

- **Horizontal scaling**: Stateless API servers behind load balancer
- **Model serving**: Batch prediction support, caching layer (Redis)
- **Training**: Distributed training support via Ray (future)
- **Data**: Partitioned by time, incremental loading
- **Monitoring**: Prometheus federation for multi-cluster