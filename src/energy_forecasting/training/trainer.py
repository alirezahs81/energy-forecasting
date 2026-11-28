"""
Model training orchestration with MLflow tracking.
"""
import numpy as np
import pandas as pd
from typing import Dict, List, Optional, Any, Union, Tuple
import logging
import time
from pathlib import Path
from datetime import datetime
from contextlib import contextmanager

from energy_forecasting.config import get_config
from energy_forecasting.training.cv import cross_validate_model, time_series_cv_score
from energy_forecasting.models.base import BaseForecaster

logger = logging.getLogger(__name__)


class ModelTrainer:
    """Orchestrates model training with tracking and validation."""
    
    @staticmethod
    def _cfg_get(cfg: Any, key: str, default: Any = None) -> Any:
        """Read a config value from a dict or a dataclass/pydantic object."""
        if isinstance(cfg, dict):
            return cfg.get(key, default)
        return getattr(cfg, key, default)

    def __init__(self, config: Optional[Dict[str, Any]] = None):
        self.config = config if config is not None else get_config().training
        self.mlflow_config = get_config().mlflow
        self.random_seed = self._cfg_get(self.config, 'random_seed', 42)
        self.device = self._cfg_get(self.config, 'device', 'auto')
        
        # MLflow setup
        self.mlflow_enabled = self._cfg_get(self.mlflow_config, 'enabled', True)
        self.experiment_name = self._cfg_get(self.mlflow_config, 'experiment_name', 'energy-forecasting')
        self._setup_mlflow()
        
        # Training state
        self.current_run_id = None
        self.training_history = []
    
    def _setup_mlflow(self):
        """Initialize MLflow."""
        if not self.mlflow_enabled:
            return
        
        try:
            import mlflow
            mlflow.set_tracking_uri(self.mlflow_config.get('tracking_uri', 'http://localhost:5000'))
            mlflow.set_experiment(self.experiment_name)
            logger.info(f"MLflow tracking URI: {mlflow.get_tracking_uri()}")
        except ImportError:
            logger.warning("MLflow not installed. Tracking disabled.")
            self.mlflow_enabled = False
        except Exception as e:
            logger.warning(f"MLflow setup failed: {e}. Tracking disabled.")
            self.mlflow_enabled = False
    
    @contextmanager
    def _mlflow_run(self, run_name: str, tags: Optional[Dict] = None):
        """Context manager for MLflow run."""
        if not self.mlflow_enabled:
            yield None
            return
        
        import mlflow
        
        run_tags = {
            'project': 'energy-forecasting',
            'timestamp': datetime.now().isoformat(),
            **(tags or {})
        }
        
        with mlflow.start_run(run_name=run_name, tags=run_tags) as run:
            self.current_run_id = run.info.run_id
            try:
                yield run
            finally:
                self.current_run_id = None
    
    def train_model(
        self,
        model: BaseForecaster,
        X_train: Union[np.ndarray, pd.DataFrame],
        y_train: Union[np.ndarray, pd.Series],
        X_val: Optional[Union[np.ndarray, pd.DataFrame]] = None,
        y_val: Optional[Union[np.ndarray, pd.Series]] = None,
        X_test: Optional[Union[np.ndarray, pd.DataFrame]] = None,
        y_test: Optional[Union[np.ndarray, pd.Series]] = None,
        run_cv: bool = True,
        cv_splitter: Optional[Any] = None,
        log_model: bool = True,
        **fit_kwargs
    ) -> Dict[str, Any]:
        """
        Train a single model with full tracking.
        
        Returns:
            Dictionary with training results
        """
        model_name = model.name
        logger.info(f"Starting training for {model_name}")
        
        start_time = time.time()
        
        # Set random seeds
        self._set_seeds()
        
        # Prepare run tags
        tags = {
            'model': model_name,
            'horizon': str(model.horizon),
            'prediction_length': str(model.prediction_length),
        }
        
        with self._mlflow_run(f"train_{model_name}_{datetime.now().strftime('%Y%m%d_%H%M%S')}", tags) as run:
            # Log parameters
            if self.mlflow_enabled and run:
                import mlflow
                mlflow.log_params(model.get_params())
                mlflow.log_params({
                    'train_samples': len(X_train),
                    'val_samples': len(X_val) if X_val is not None else 0,
                    'test_samples': len(X_test) if X_test is not None else 0,
                })
            
            # Train
            try:
                model.fit(X_train, y_train, X_val, y_val, **fit_kwargs)
            except Exception as e:
                logger.error(f"Training failed for {model_name}: {e}")
                if self.mlflow_enabled and run:
                    import mlflow
                    mlflow.log_param('status', 'failed')
                    mlflow.log_param('error', str(e))
                return {'status': 'failed', 'error': str(e), 'model': model}
            
            training_time = time.time() - start_time
            
            # Evaluate on validation
            val_metrics = {}
            if X_val is not None and y_val is not None:
                val_metrics = self._evaluate_model(model, X_val, y_val, prefix='val')
            
            # Evaluate on test
            test_metrics = {}
            if X_test is not None and y_test is not None:
                test_metrics = self._evaluate_model(model, X_test, y_test, prefix='test')
            
            # Cross-validation
            cv_metrics = {}
            if run_cv:
                cv_metrics = self._run_cv(model, X_train, y_train, cv_splitter)
            
            # Log metrics
            if self.mlflow_enabled and run:
                import mlflow
                for prefix, metrics in [('val', val_metrics), ('test', test_metrics), ('cv', cv_metrics)]:
                    for k, v in metrics.items():
                        if isinstance(v, (int, float)) and not np.isnan(v):
                            mlflow.log_metric(f'{prefix}_{k}', v)
                
                mlflow.log_metric('training_time_seconds', training_time)
                mlflow.log_param('status', 'success')
            
            # Log model artifact
            if log_model and self.mlflow_enabled and run:
                import mlflow
                try:
                    # Save model to temp location
                    import tempfile
                    with tempfile.TemporaryDirectory() as tmpdir:
                        model_path = Path(tmpdir) / f"{model_name}.joblib"
                        model.save(model_path)
                        mlflow.log_artifact(str(model_path), artifact_path="models")
                except Exception as e:
                    logger.warning(f"Failed to log model artifact: {e}")
            
            # Record training history
            result = {
                'status': 'success',
                'model': model,
                'training_time': training_time,
                'val_metrics': val_metrics,
                'test_metrics': test_metrics,
                'cv_metrics': cv_metrics,
                'mlflow_run_id': self.current_run_id,
            }
            
            self.training_history.append({
                'model': model_name,
                'timestamp': datetime.now().isoformat(),
                **result
            })
            
            logger.info(f"Training completed for {model_name} in {training_time:.1f}s")
            return result
    
    def _evaluate_model(
        self,
        model: BaseForecaster,
        X: Union[np.ndarray, pd.DataFrame],
        y: Union[np.ndarray, pd.Series],
        prefix: str = ''
    ) -> Dict[str, float]:
        """Evaluate model and return metrics."""
        from energy_forecasting.evaluation.metrics import evaluate_predictions
        
        try:
            y_pred = model.predict(X)
            metrics = evaluate_predictions(y, y_pred)
            
            logger.info(f"{prefix.upper()} metrics: {metrics}")
            return metrics
        except Exception as e:
            logger.warning(f"Evaluation failed: {e}")
            return {}
    
    def _run_cv(
        self,
        model: BaseForecaster,
        X: Union[np.ndarray, pd.DataFrame],
        y: Union[np.ndarray, pd.Series],
        cv_splitter: Optional[Any] = None
    ) -> Dict[str, float]:
        """Run cross-validation."""
        try:
            cv_result = cross_validate_model(
                model, X, y, cv_splitter, verbose=False
            )
            
            if 'overall_metrics' in cv_result:
                return cv_result['overall_metrics']
            return {}
        except Exception as e:
            logger.warning(f"CV failed: {e}")
            return {}
    
    def train_multiple_models(
        self,
        models: Dict[str, BaseForecaster],
        X_train: Union[np.ndarray, pd.DataFrame],
        y_train: Union[np.ndarray, pd.Series],
        X_val: Optional[Union[np.ndarray, pd.DataFrame]] = None,
        y_val: Optional[Union[np.ndarray, pd.Series]] = None,
        X_test: Optional[Union[np.ndarray, pd.DataFrame]] = None,
        y_test: Optional[Union[np.ndarray, pd.Series]] = None,
        run_cv: bool = True,
        **fit_kwargs
    ) -> Dict[str, Dict[str, Any]]:
        """Train multiple models sequentially."""
        results = {}
        
        for name, model in models.items():
            logger.info(f"\n{'='*60}")
            logger.info(f"Training {name} ({len(models)} models total)")
            logger.info(f"{'='*60}")
            
            try:
                result = self.train_model(
                    model, X_train, y_train, X_val, y_val, X_test, y_test,
                    run_cv=run_cv, **fit_kwargs
                )
                results[name] = result
            except Exception as e:
                logger.error(f"Failed to train {name}: {e}")
                results[name] = {'status': 'failed', 'error': str(e)}
        
        return results
    
    def train_ensemble(
        self,
        ensemble: Any,  # WeightedAverageEnsemble, StackingEnsemble, etc.
        X_train: Union[np.ndarray, pd.DataFrame],
        y_train: Union[np.ndarray, pd.Series],
        X_val: Optional[Union[np.ndarray, pd.DataFrame]] = None,
        y_val: Optional[Union[np.ndarray, pd.Series]] = None,
        **fit_kwargs
    ) -> Dict[str, Any]:
        """Train an ensemble model."""
        logger.info(f"Training ensemble: {ensemble.name}")
        
        start_time = time.time()
        self._set_seeds()
        
        tags = {'model': ensemble.name, 'type': 'ensemble'}
        
        with self._mlflow_run(f"train_{ensemble.name}_{datetime.now().strftime('%Y%m%d_%H%M%S')}", tags) as run:
            try:
                ensemble.fit(X_train, y_train, X_val, y_val, **fit_kwargs)
            except Exception as e:
                logger.error(f"Ensemble training failed: {e}")
                return {'status': 'failed', 'error': str(e)}
            
            training_time = time.time() - start_time
            
            # Evaluate
            val_metrics = {}
            if X_val is not None and y_val is not None:
                from energy_forecasting.evaluation.metrics import evaluate_predictions
                y_pred = ensemble.predict(X_val)
                val_metrics = evaluate_predictions(y_val, y_pred)
            
            if self.mlflow_enabled and run:
                import mlflow
                for k, v in val_metrics.items():
                    if isinstance(v, (int, float)) and not np.isnan(v):
                        mlflow.log_metric(f'val_{k}', v)
                mlflow.log_metric('training_time_seconds', training_time)
            
            result = {
                'status': 'success',
                'model': ensemble,
                'training_time': training_time,
                'val_metrics': val_metrics,
            }
            
            logger.info(f"Ensemble training completed in {training_time:.1f}s")
            return result
    
    def _set_seeds(self):
        """Set random seeds for reproducibility."""
        import random
        random.seed(self.random_seed)
        np.random.seed(self.random_seed)
        
        try:
            import torch
            torch.manual_seed(self.random_seed)
            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(self.random_seed)
        except ImportError:
            pass
    
    def get_best_model(
        self,
        results: Dict[str, Dict[str, Any]],
        metric: str = 'val_rmse',
        higher_is_better: bool = False
    ) -> Tuple[str, BaseForecaster]:
        """Get best model from training results."""
        best_name = None
        best_model = None
        best_score = float('inf') if not higher_is_better else -float('inf')
        
        for name, result in results.items():
            if result.get('status') != 'success':
                continue
            
            val_metrics = result.get('val_metrics', {})
            score = val_metrics.get(metric, np.nan)
            
            if np.isnan(score):
                continue
            
            if higher_is_better:
                if score > best_score:
                    best_score = score
                    best_name = name
                    best_model = result['model']
            else:
                if score < best_score:
                    best_score = score
                    best_name = name
                    best_model = result['model']
        
        if best_model is None:
            logger.warning("No valid model found")
        
        return best_name, best_model
    
    def get_training_summary(self) -> pd.DataFrame:
        """Get summary of all training runs."""
        rows = []
        for h in self.training_history:
            row = {
                'model': h['model'],
                'timestamp': h['timestamp'],
                'status': h['status'],
                'training_time': h['training_time'],
            }
            # Add metrics
            for prefix in ['val', 'test', 'cv']:
                for k, v in h.get(f'{prefix}_metrics', {}).items():
                    if isinstance(v, (int, float)):
                        row[f'{prefix}_{k}'] = v
            rows.append(row)
        
        return pd.DataFrame(rows)


def train_pipeline(
    models: Dict[str, BaseForecaster],
    X_train: Union[np.ndarray, pd.DataFrame],
    y_train: Union[np.ndarray, pd.Series],
    X_val: Optional[Union[np.ndarray, pd.DataFrame]] = None,
    y_val: Optional[Union[np.ndarray, pd.Series]] = None,
    X_test: Optional[Union[np.ndarray, pd.DataFrame]] = None,
    y_test: Optional[Union[np.ndarray, pd.Series]] = None,
    config: Optional[Dict[str, Any]] = None,
    run_cv: bool = True
) -> Tuple[Dict[str, Dict[str, Any]], ModelTrainer]:
    """Convenience function to run full training pipeline."""
    trainer = ModelTrainer(config)
    results = trainer.train_multiple_models(
        models, X_train, y_train, X_val, y_val, X_test, y_test, run_cv=run_cv
    )
    return results, trainer


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    
    # Test with dummy data
    class DummyModel(BaseForecaster):
        def __init__(self, name, bias=0):
            super().__init__(name, horizon=1)
            self.bias = bias
        
        def fit(self, X, y, **kwargs):
            self.is_fitted = True
            return self
        
        def predict(self, X, **kwargs):
            return np.ones(len(X)) * (10 + self.bias + np.random.randn() * 0.1)
        
        def predict_with_interval(self, X, **kwargs):
            pred = self.predict(X)
            return pred, pred - 1, pred + 1
        
        def _get_model_state(self): return {'bias': self.bias}
        def _set_model_state(self, state): self.bias = state['bias']
    
    np.random.seed(42)
    n = 500
    X = np.random.randn(n, 5)
    y = 10 + np.random.randn(n) * 0.5
    
    models = {
        'model_a': DummyModel('model_a', bias=0),
        'model_b': DummyModel('model_b', bias=0.5),
    }
    
    trainer = ModelTrainer()
    results = trainer.train_multiple_models(models, X[:400], y[:400], X[400:], y[400:])
    
    print("\nTraining Summary:")
    print(trainer.get_training_summary())
    
    best_name, best_model = trainer.get_best_model(results, 'val_rmse')
    print(f"\nBest model: {best_name}")