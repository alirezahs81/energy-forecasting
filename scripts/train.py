#!/usr/bin/env python
"""
Train energy forecasting models.
"""
import os
import sys
import logging
import argparse
from pathlib import Path
from datetime import datetime
import json

import numpy as np
import pandas as pd

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from energy_forecasting.config import get_config, ConfigManager
from energy_forecasting.utils.logging import setup_logging
from energy_forecasting.data.loader import UCIHouseholdLoader
from energy_forecasting.data.weather import WeatherFetcher
from energy_forecasting.data.features import FeatureEngineer
from energy_forecasting.data.preprocessing import create_preprocessors
from energy_forecasting.data.split import WalkForwardSplitter
from energy_forecasting.models.classical import (
    ProphetForecaster, ARIMAForecaster
)
from energy_forecasting.models.ml import (
    LightGBMForecaster, XGBoostForecaster, CatBoostForecaster
)
from energy_forecasting.models.dl import (
    LSTMForecaster, NBeatsForecaster, TFTForecaster
)
from energy_forecasting.models.ensemble import (
    WeightedAverageEnsemble, StackingEnsemble
)
from energy_forecasting.training.trainer import ModelTrainer, train_pipeline
from energy_forecasting.evaluation.metrics import evaluate_predictions
from energy_forecasting.evaluation.backtest import run_backtest

logger = logging.getLogger(__name__)


def load_and_prepare_data(config) -> tuple:
    """Load and prepare all data."""
    logger.info("Loading energy data...")
    
    # Load energy data
    loader = UCIHouseholdLoader(config.data)
    train_df, val_df, test_df = loader.run_pipeline()
    
    logger.info(f"Train: {len(train_df)}, Val: {len(val_df)}, Test: {len(test_df)}")
    
    # Fetch weather
    logger.info("Fetching weather data...")
    fetcher = WeatherFetcher(config.data.weather)
    
    weather = fetcher.fetch_for_data_range(
        pd.DatetimeIndex.union(train_df.index, val_df.index).union(test_df.index)
    )
    
    weather_splits = {
        'train': fetcher.align_with_data(weather, train_df),
        'val': fetcher.align_with_data(weather, val_df),
        'test': fetcher.align_with_data(weather, test_df),
    }
    
    # Feature engineering
    logger.info("Creating features...")
    engineer = FeatureEngineer(config.data.features)
    target_col = config.data.target_column
    
    train_feat = engineer.create_features(train_df, target_col, weather_splits['train'])
    val_feat = engineer.create_features(val_df, target_col, weather_splits['val'])
    test_feat = engineer.create_features(test_df, target_col, weather_splits['test'])
    
    # Get feature columns
    feature_cols = engineer.get_feature_columns(train_feat, target_col)
    logger.info(f"Number of features: {len(feature_cols)}")
    
    return train_feat, val_feat, test_feat, feature_cols, target_col


def create_models(config, feature_cols) -> dict:
    """Create all models to train."""
    models = {}
    
    # Classical
    if config.models.classical.get('prophet', {}).get('enabled', True):
        models['prophet'] = ProphetForecaster(
            horizon=config.data.horizons[0],  # Will be overridden for multi-horizon
            config=config.models.classical.get('prophet', {})
        )
    
    if config.models.classical.get('arima', {}).get('enabled', True):
        models['arima'] = ARIMAForecaster(
            horizon=config.data.horizons[0],
            config=config.models.classical.get('arima', {})
        )
    
    # ML
    ml_config = config.models.ml
    
    if ml_config.get('lightgbm', {}).get('enabled', True):
        models['lightgbm'] = LightGBMForecaster(
            horizon=config.data.horizons[0],
            config=ml_config.get('lightgbm', {})
        )
    
    if ml_config.get('xgboost', {}).get('enabled', True):
        models['xgboost'] = XGBoostForecaster(
            horizon=config.data.horizons[0],
            config=ml_config.get('xgboost', {})
        )
    
    if ml_config.get('catboost', {}).get('enabled', True):
        models['catboost'] = CatBoostForecaster(
            horizon=config.data.horizons[0],
            config=ml_config.get('catboost', {})
        )
    
    # DL
    dl_config = config.models.dl
    
    if dl_config.get('lstm', {}).get('enabled', True):
        models['lstm'] = LSTMForecaster(
            horizon=config.data.horizons[0],
            config=dl_config.get('lstm', {})
        )
    
    if dl_config.get('nbeats', {}).get('enabled', True):
        models['nbeats'] = NBeatsForecaster(
            horizon=config.data.horizons[0],
            config=dl_config.get('nbeats', {})
        )
    
    if dl_config.get('tft', {}).get('enabled', True):
        models['tft'] = TFTForecaster(
            horizon=config.data.horizons[0],
            config=dl_config.get('tft', {})
        )
    
    logger.info(f"Created {len(models)} models: {list(models.keys())}")
    return models


def train_single_horizon(
    models: dict,
    train_feat: pd.DataFrame,
    val_feat: pd.DataFrame,
    test_feat: pd.DataFrame,
    feature_cols: list,
    target_col: str,
    config,
    output_dir: Path
) -> dict:
    """Train models for a single horizon (default)."""
    logger.info("Training models...")
    
    # Prepare data
    X_train = train_feat[feature_cols].values
    y_train = train_feat[target_col].values
    X_val = val_feat[feature_cols].values
    y_val = val_feat[target_col].values
    X_test = test_feat[feature_cols].values
    y_test = test_feat[target_col].values
    
    # Train
    trainer = ModelTrainer(config.training)
    results = trainer.train_multiple_models(
        models, X_train, y_train, X_val, y_val, X_test, y_test,
        run_cv=config.training.cv.get('enabled', False)
    )
    
    # Save results
    save_training_results(results, output_dir)
    
    # Save models
    save_models(results, output_dir)
    
    return results


def save_training_results(results: dict, output_dir: Path):
    """Save training results to JSON."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    summary = {}
    for name, result in results.items():
        if result.get('status') == 'success':
            summary[name] = {
                'val_metrics': result.get('val_metrics', {}),
                'test_metrics': result.get('test_metrics', {}),
                'cv_metrics': result.get('cv_metrics', {}),
                'training_time': result.get('training_time', 0),
            }
        else:
            summary[name] = {'status': 'failed', 'error': result.get('error')}
    
    # Save summary
    with open(output_dir / "training_summary.json", 'w') as f:
        json.dump(summary, f, indent=2, default=str)
    
    # Save detailed results
    with open(output_dir / "training_results.json", 'w') as f:
        json.dump({
            k: {kk: vv for kk, vv in v.items() if kk != 'model'}
            for k, v in results.items()
        }, f, indent=2, default=str)
    
    logger.info(f"Training results saved to {output_dir}")


def save_models(results: dict, output_dir: Path):
    """Save trained models."""
    models_dir = output_dir / "models"
    models_dir.mkdir(parents=True, exist_ok=True)
    
    for name, result in results.items():
        if result.get('status') == 'success':
            model = result['model']
            model_path = models_dir / f"{name}.joblib"
            try:
                model.save(model_path)
                logger.info(f"Saved model {name} to {model_path}")
            except Exception as e:
                logger.warning(f"Failed to save model {name}: {e}")


def create_ensemble(
    results: dict,
    X_val: np.ndarray,
    y_val: np.ndarray,
    config
) -> dict:
    """Create ensemble from trained models."""
    logger.info("Creating ensemble...")
    
    # Get successful models
    base_models = {}
    for name, result in results.items():
        if result.get('status') == 'success':
            base_models[name] = result['model']
    
    if len(base_models) < 2:
        logger.warning("Not enough models for ensemble")
        return {}
    
    # Weighted average ensemble
    weighted_ensemble = WeightedAverageEnsemble(
        name="weighted_ensemble",
        config=config.ensemble
    )
    for name, model in base_models.items():
        weighted_ensemble.add_model(model)
    
    # Fit ensemble (optimizes weights)
    weighted_ensemble.fit(X_val, y_val)
    
    # Stacking ensemble
    stacking_ensemble = StackingEnsemble(
        name="stacking_ensemble",
        config=config.ensemble.get('stacking', {})
    )
    for name, model in base_models.items():
        stacking_ensemble.add_model(model)
    
    stacking_ensemble.fit(X_val, y_val)
    
    return {
        'weighted_ensemble': weighted_ensemble,
        'stacking_ensemble': stacking_ensemble,
    }


def evaluate_ensemble(
    ensembles: dict,
    X_test: np.ndarray,
    y_test: np.ndarray
) -> dict:
    """Evaluate ensemble models."""
    results = {}
    
    for name, ensemble in ensembles.items():
        try:
            y_pred = ensemble.predict(X_test)
            metrics = evaluate_predictions(y_test, y_pred)
            results[name] = metrics
            logger.info(f"{name} test metrics: {metrics}")
        except Exception as e:
            logger.error(f"Ensemble {name} evaluation failed: {e}")
            results[name] = {'error': str(e)}
    
    return results


def run_backtesting(
    models: dict,
    train_feat: pd.DataFrame,
    val_feat: pd.DataFrame,
    test_feat: pd.DataFrame,
    feature_cols: list,
    target_col: str,
    config
):
    """Run backtesting for models."""
    logger.info("Running backtesting...")
    
    # Combine all data
    all_feat = pd.concat([train_feat, val_feat, test_feat]).sort_index()
    
    X = all_feat[feature_cols].values
    y = all_feat[target_col].values
    
    # Run backtest
    backtest_results = run_backtest(
        models=models,
        X=X,
        y=y,
        initial_train_size=len(train_feat),
        step_size=config.data.horizons[0],  # Use shortest horizon as step
        forecast_horizon=config.data.horizons[0],
        metrics=config.evaluation.metrics,
        n_jobs=1,
        verbose=True
    )
    
    return backtest_results


def main():
    parser = argparse.ArgumentParser(description="Train energy forecasting models")
    parser.add_argument(
        "--config", "-c",
        default="configs/base.yaml",
        help="Config file path"
    )
    parser.add_argument(
        "--output-dir", "-o",
        default="models/registry",
        help="Output directory for models and results"
    )
    parser.add_argument(
        "--models", "-m",
        nargs="+",
        help="Specific models to train (default: all)"
    )
    parser.add_argument(
        "--horizon", "-H",
        type=int,
        help="Specific horizon to train (default: all from config)"
    )
    parser.add_argument(
        "--ensemble", "-e",
        action="store_true",
        help="Create ensemble models"
    )
    parser.add_argument(
        "--backtest", "-b",
        action="store_true",
        help="Run backtesting"
    )
    parser.add_argument(
        "--log-level", "-l",
        default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        help="Log level"
    )
    parser.add_argument(
        "--device", "-d",
        default="auto",
        choices=["auto", "cpu", "cuda", "mps"],
        help="Device for training"
    )
    
    args = parser.parse_args()
    
    # Load config
    os.environ["CONFIG_PATH"] = args.config
    config = ConfigManager().config
    
    # Override device
    if args.device != "auto":
        config.training.device = args.device
    
    setup_logging(level=args.log_level)
    
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    logger.info(f"Starting training with config: {args.config}")
    logger.info(f"Output directory: {output_dir}")
    
    # Load and prepare data
    train_feat, val_feat, test_feat, feature_cols, target_col = load_and_prepare_data(config)
    
    # Create models
    models = create_models(config, feature_cols)
    
    # Filter models if specified
    if args.models:
        models = {k: v for k, v in models.items() if k in args.models}
        logger.info(f"Training selected models: {list(models.keys())}")
    
    # Train
    results = train_single_horizon(
        models, train_feat, val_feat, test_feat,
        feature_cols, target_col, config, output_dir
    )
    
    # Ensemble
    if args.ensemble:
        X_val = val_feat[feature_cols].values
        y_val = val_feat[target_col].values
        
        ensembles = create_ensemble(results, X_val, y_val, config)
        
        # Evaluate ensembles
        X_test = test_feat[feature_cols].values
        y_test = test_feat[target_col].values
        
        ensemble_results = evaluate_ensemble(ensembles, X_test, y_test)
        
        # Save ensemble results
        with open(output_dir / "ensemble_results.json", 'w') as f:
            json.dump(ensemble_results, f, indent=2, default=str)
        
        # Save ensemble models
        for name, ensemble in ensembles.items():
            ensemble.save(output_dir / "models" / f"{name}.joblib")
    
    # Backtesting
    if args.backtest:
        backtest_results = run_backtesting(
            models, train_feat, val_feat, test_feat,
            feature_cols, target_col, config
        )
        
        # Save backtest results
        for name, df in backtest_results.items():
            if not df.empty:
                df.to_csv(output_dir / f"backtest_{name}.csv", index=False)
    
    logger.info("Training completed!")


if __name__ == "__main__":
    main()