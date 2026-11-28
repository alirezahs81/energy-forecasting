#!/usr/bin/env python
"""
Retrain energy forecasting models with new data.
"""
import os
import sys
import logging
import argparse
from pathlib import Path
from datetime import datetime, timedelta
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
from energy_forecasting.training.trainer import ModelTrainer
from energy_forecasting.evaluation.metrics import evaluate_predictions
from energy_forecasting.evaluation.drift import (
    PSIDriftDetector, ModelPerformanceDriftDetector, check_all_drift
)

logger = logging.getLogger(__name__)


class ModelRetrainer:
    """Handle model retraining pipeline."""
    
    def __init__(self, config, model_dir: Path, output_dir: Path):
        self.config = config
        self.model_dir = Path(model_dir)
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        self.trainer = ModelTrainer(config.training)
        self.performance_detector = ModelPerformanceDriftDetector(
            metric='mae',
            window_size=config.retraining.pipeline.get('drift_window', 168),
            threshold_std=config.retraining.trigger.get('drift_threshold', 2.0)
        )
    
    def load_existing_models(self) -> dict:
        """Load existing models from registry."""
        import joblib
        
        models = {}
        for model_file in self.model_dir.glob("*.joblib"):
            name = model_file.stem
            try:
                model = joblib.load(model_file)
                models[name] = model
                logger.info(f"Loaded existing model: {name}")
            except Exception as e:
                logger.warning(f"Failed to load {name}: {e}")
        
        return models
    
    def check_retrain_needed(self, models: dict, X_val: np.ndarray, y_val: np.ndarray) -> dict:
        """Check if retraining is needed based on drift or schedule."""
        results = {
            'retrain_needed': False,
            'reasons': [],
            'drift_checks': {},
            'performance_checks': {}
        }
        
        # Data drift check
        logger.info("Checking for data drift...")
        # This would compare recent data with training data
        # For now, we'll use performance-based check
        
        # Performance drift check
        for name, model in models.items():
            try:
                y_pred = model.predict(X_val)
                metrics = evaluate_predictions(y_val, y_pred)
                
                drift_result = self.performance_detector.update(y_val, y_pred)
                results['performance_checks'][name] = drift_result
                
                if drift_result.get('drift_detected', False):
                    results['retrain_needed'] = True
                    results['reasons'].append(f"Performance drift detected for {name}")
                    
            except Exception as e:
                logger.warning(f"Performance check failed for {name}: {e}")
        
        # Check schedule
        # This would check last retrain time
        # For now, always allow retrain if forced
        
        return results
    
    def run_retrain_pipeline(
        self,
        models_to_retrain: list = None,
        force: bool = False,
        incremental: bool = False
    ) -> dict:
        """Run the full retraining pipeline."""
        logger.info("Starting retraining pipeline...")
        
        # Load existing models
        existing_models = self.load_existing_models()
        
        if not existing_models:
            logger.warning("No existing models found. Running full training.")
            force = True
        
        # Load new data
        logger.info("Loading latest data...")
        loader = UCIHouseholdLoader(self.config.data)
        
        # Get all available data
        train_df, val_df, test_df = loader.run_pipeline()
        
        # Fetch weather
        fetcher = WeatherFetcher(self.config.data.weather)
        weather = fetcher.fetch_for_data_range(
            pd.DatetimeIndex.union(train_df.index, val_df.index).union(test_df.index)
        )
        
        weather_splits = {
            'train': fetcher.align_with_data(weather, train_df),
            'val': fetcher.align_with_data(weather, val_df),
            'test': fetcher.align_with_data(weather, test_df),
        }
        
        # Feature engineering
        engineer = FeatureEngineer(self.config.data.features)
        target_col = self.config.data.target_column
        
        train_feat = engineer.create_features(train_df, target_col, weather_splits['train'])
        val_feat = engineer.create_features(val_df, target_col, weather_splits['val'])
        test_feat = engineer.create_features(test_df, target_col, weather_splits['test'])
        
        feature_cols = engineer.get_feature_columns(train_feat, target_col)
        
        # Prepare data
        X_train = train_feat[feature_cols].values
        y_train = train_feat[target_col].values
        X_val = val_feat[feature_cols].values
        y_val = val_feat[target_col].values
        X_test = test_feat[feature_cols].values
        y_test = test_feat[target_col].values
        
        # Check if retrain needed
        if not force:
            drift_check = self.check_retrain_needed(existing_models, X_val, y_val)
            
            if not drift_check['retrain_needed']:
                logger.info("No retraining needed based on drift checks")
                return {
                    'status': 'skipped',
                    'reason': 'No drift detected',
                    'drift_check': drift_check
                }
            else:
                logger.info(f"Retraining triggered: {drift_check['reasons']}")
        
        # Determine models to retrain
        if models_to_retrain is None:
            # Retrain all model types
            models_to_retrain = list(existing_models.keys())
        
        # Create fresh models for retraining
        new_models = self._create_fresh_models(existing_models)
        
        # Filter to requested models
        new_models = {k: v for k, v in new_models.items() if k in models_to_retrain}
        
        logger.info(f"Retraining models: {list(new_models.keys())}")
        
        # Train
        results = self.trainer.train_multiple_models(
            new_models, X_train, y_train, X_val, y_val, X_test, y_test,
            run_cv=self.config.training.cv.get('enabled', False)
        )
        
        # Save models
        self._save_models(results)
        
        # Save retraining metadata
        metadata = {
            'retrained_at': datetime.now().isoformat(),
            'models_retrained': list(results.keys()),
            'train_samples': len(X_train),
            'val_samples': len(X_val),
            'test_samples': len(X_test),
            'forced': force,
            'incremental': incremental,
        }
        
        with open(self.output_dir / "retrain_metadata.json", 'w') as f:
            json.dump(metadata, f, indent=2, default=str)
        
        # Evaluate improvements
        improvements = self._evaluate_improvements(
            existing_models, results, X_test, y_test
        )
        
        return {
            'status': 'completed',
            'metadata': metadata,
            'results': {k: {kk: vv for kk, vv in v.items() if kk != 'model'} 
                       for k, v in results.items()},
            'improvements': improvements
        }
    
    def _create_fresh_models(self, existing_models: dict) -> dict:
        """Create fresh model instances with same configs."""
        # This is simplified - in practice, you'd store model configs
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
        
        models = {}
        model_configs = self.config.models
        
        # Classical
        if 'prophet' in existing_models:
            models['prophet'] = ProphetForecaster(
                horizon=self.config.data.horizons[0],
                config=model_configs.classical.get('prophet', {})
            )
        
        if 'arima' in existing_models:
            models['arima'] = ARIMAForecaster(
                horizon=self.config.data.horizons[0],
                config=model_configs.classical.get('arima', {})
            )
        
        # ML
        ml_config = model_configs.ml
        
        if 'lightgbm' in existing_models:
            models['lightgbm'] = LightGBMForecaster(
                horizon=self.config.data.horizons[0],
                config=ml_config.get('lightgbm', {})
            )
        
        if 'xgboost' in existing_models:
            models['xgboost'] = XGBoostForecaster(
                horizon=self.config.data.horizons[0],
                config=ml_config.get('xgboost', {})
            )
        
        if 'catboost' in existing_models:
            models['catboost'] = CatBoostForecaster(
                horizon=self.config.data.horizons[0],
                config=ml_config.get('catboost', {})
            )
        
        # DL
        dl_config = model_configs.dl
        
        if 'lstm' in existing_models:
            models['lstm'] = LSTMForecaster(
                horizon=self.config.data.horizons[0],
                config=dl_config.get('lstm', {})
            )
        
        if 'nbeats' in existing_models:
            models['nbeats'] = NBeatsForecaster(
                horizon=self.config.data.horizons[0],
                config=dl_config.get('nbeats', {})
            )
        
        if 'tft' in existing_models:
            models['tft'] = TFTForecaster(
                horizon=self.config.data.horizons[0],
                config=dl_config.get('tft', {})
            )
        
        return models
    
    def _save_models(self, results: dict):
        """Save trained models."""
        models_dir = self.output_dir / "models"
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
    
    def _evaluate_improvements(
        self,
        old_models: dict,
        new_results: dict,
        X_test: np.ndarray,
        y_test: np.ndarray
    ) -> dict:
        """Evaluate if new models are better."""
        improvements = {}
        
        for name, result in new_results.items():
            if result.get('status') != 'success':
                continue
            
            new_model = result['model']
            
            if name in old_models:
                old_model = old_models[name]
                
                try:
                    old_pred = old_model.predict(X_test)
                    new_pred = new_model.predict(X_test)
                    
                    old_metrics = evaluate_predictions(y_test, old_pred)
                    new_metrics = evaluate_predictions(y_test, new_pred)
                    
                    improvements[name] = {
                        'old': old_metrics,
                        'new': new_metrics,
                        'improved': {
                            k: new_metrics[k] < old_metrics[k] 
                            for k in ['mae', 'mse', 'rmse', 'mape'] 
                            if k in old_metrics and k in new_metrics
                        }
                    }
                except Exception as e:
                    logger.warning(f"Improvement check failed for {name}: {e}")
        
        return improvements


def main():
    parser = argparse.ArgumentParser(description="Retrain energy forecasting models")
    parser.add_argument(
        "--config", "-c",
        default="configs/base.yaml",
        help="Config file path"
    )
    parser.add_argument(
        "--model-dir", "-m",
        default="models/registry",
        help="Directory containing existing models"
    )
    parser.add_argument(
        "--output-dir", "-o",
        default="models/registry",
        help="Output directory for retrained models"
    )
    parser.add_argument(
        "--models",
        nargs="+",
        help="Specific models to retrain (default: all)"
    )
    parser.add_argument(
        "--force", "-f",
        action="store_true",
        help="Force retraining even if no drift detected"
    )
    parser.add_argument(
        "--incremental", "-i",
        action="store_true",
        help="Incremental retraining (not fully implemented)"
    )
    parser.add_argument(
        "--check-only",
        action="store_true",
        help="Only check if retraining is needed, don't retrain"
    )
    parser.add_argument(
        "--log-level", "-l",
        default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        help="Log level"
    )
    
    args = parser.parse_args()
    
    os.environ["CONFIG_PATH"] = args.config
    config = ConfigManager().config
    
    setup_logging(level=args.log_level)
    
    model_dir = Path(args.model_dir)
    output_dir = Path(args.output_dir)
    
    retrainer = ModelRetrainer(config, model_dir, output_dir)
    
    if args.check_only:
        logger.info("Checking if retraining is needed...")
        existing_models = retrainer.load_existing_models()
        
        # Load validation data for check
        loader = UCIHouseholdLoader(config.data)
        _, val_df, _ = loader.run_pipeline()
        
        fetcher = WeatherFetcher(config.data.weather)
        val_weather = fetcher.align_with_data(
            fetcher.fetch_for_data_range(val_df.index), val_df
        )
        
        engineer = FeatureEngineer(config.data.features)
        val_feat = engineer.create_features(val_df, config.data.target_column, val_weather)
        
        feature_cols = engineer.get_feature_columns(val_feat, config.data.target_column)
        X_val = val_feat[feature_cols].values
        y_val = val_feat[config.data.target_column].values
        
        drift_check = retrainer.check_retrain_needed(existing_models, X_val, y_val)
        
        print(json.dumps(drift_check, indent=2, default=str))
        
        if drift_check['retrain_needed']:
            print("\nRetraining recommended!")
            sys.exit(1)
        else:
            print("\nNo retraining needed.")
            sys.exit(0)
    else:
        result = retrainer.run_retrain_pipeline(
            models_to_retrain=args.models,
            force=args.force,
            incremental=args.incremental
        )
        
        print(json.dumps(result, indent=2, default=str))


if __name__ == "__main__":
    main()