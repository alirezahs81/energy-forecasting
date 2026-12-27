"""
Configuration management for Energy Forecasting System.
Supports YAML configs with environment variable overrides.
"""
import os
from pathlib import Path
from typing import Any, Dict, Optional, Union
from dataclasses import dataclass, field
import yaml
from dotenv import load_dotenv

# Load environment variables
load_dotenv()


@dataclass
class DataConfig:
    source: str = "uci_household"
    raw_path: str = "data/raw/household_power_consumption.txt"
    processed_path: str = "data/processed/"
    target_column: str = "Global_active_power"
    datetime_column: str = "Datetime"
    frequency: str = "1min"
    resample_freq: str = "1h"
    train_start: str = "2006-12-16"
    train_end: str = "2009-12-31"
    val_start: str = "2010-01-01"
    val_end: str = "2010-06-30"
    test_start: str = "2010-07-01"
    test_end: str = "2010-11-26"
    horizons: list = field(default_factory=lambda: [1, 6, 24, 168, 720, 2160])
    features: dict = field(default_factory=dict)
    weather: dict = field(default_factory=dict)


@dataclass
class ModelConfig:
    classical: dict = field(default_factory=dict)
    ml: dict = field(default_factory=dict)
    dl: dict = field(default_factory=dict)


@dataclass
class EnsembleConfig:
    enabled: bool = True
    methods: list = field(default_factory=list)
    weights: dict = field(default_factory=dict)
    stacking: dict = field(default_factory=dict)


@dataclass
class TrainingConfig:
    random_seed: int = 42
    device: str = "auto"
    mixed_precision: bool = True
    cv: dict = field(default_factory=dict)
    hyperopt: dict = field(default_factory=dict)


@dataclass
class EvaluationConfig:
    metrics: list = field(default_factory=list)
    per_horizon: bool = True
    plots: dict = field(default_factory=dict)


@dataclass
class MLflowConfig:
    enabled: bool = True
    tracking_uri: str = "http://localhost:5000"
    experiment_name: str = "energy-forecasting"


@dataclass
class ServingConfig:
    host: str = "0.0.0.0"
    port: int = 8000
    workers: int = 4


@dataclass
class MonitoringConfig:
    prometheus: dict = field(default_factory=dict)
    grafana: dict = field(default_factory=dict)
    alertmanager: dict = field(default_factory=dict)
    drift: dict = field(default_factory=dict)


@dataclass
class RetrainingConfig:
    enabled: bool = True
    schedule: str = "0 2 * * 0"
    trigger: dict = field(default_factory=dict)
    pipeline: list = field(default_factory=list)


@dataclass
class LoggingConfig:
    level: str = "INFO"
    format: str = "json"
    file: str = "logs/energy_forecasting.log"


@dataclass
class PathsConfig:
    data_raw: str = "data/raw"
    data_processed: str = "data/processed"
    data_external: str = "data/external"
    models_registry: str = "models/registry"
    models_checkpoints: str = "models/checkpoints"
    logs: str = "logs"
    reports: str = "reports"
    config: str = "configs"


@dataclass
class Config:
    project: dict = field(default_factory=dict)
    data: DataConfig = field(default_factory=DataConfig)
    models: ModelConfig = field(default_factory=ModelConfig)
    ensemble: EnsembleConfig = field(default_factory=EnsembleConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)
    evaluation: EvaluationConfig = field(default_factory=EvaluationConfig)
    mlflow: MLflowConfig = field(default_factory=MLflowConfig)
    serving: ServingConfig = field(default_factory=ServingConfig)
    monitoring: MonitoringConfig = field(default_factory=MonitoringConfig)
    retraining: RetrainingConfig = field(default_factory=RetrainingConfig)
    logging: LoggingConfig = field(default_factory=LoggingConfig)
    paths: PathsConfig = field(default_factory=PathsConfig)


class ConfigManager:
    """Manages configuration loading with env var overrides."""
    
    _instance: Optional['ConfigManager'] = None
    _config: Optional[Config] = None
    
    def __new__(cls):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance
    
    def __init__(self):
        if self._config is None:
            self._config = self._load_config()
    
    def _load_config(self) -> Config:
        config = Config()
        
        # Load from YAML
        config_path = Path(os.getenv("CONFIG_PATH", "configs/base.yaml"))
        if config_path.exists():
            with open(config_path, 'r') as f:
                yaml_config = yaml.safe_load(f)
            self._apply_yaml(config, yaml_config)
        
        # Override with environment variables
        self._apply_env_overrides(config)
        
        return config
    
    def _apply_yaml(self, config: Config, yaml_config: Dict[str, Any]):
        """Recursively apply YAML config to dataclass."""
        for key, value in yaml_config.items():
            if hasattr(config, key):
                attr = getattr(config, key)
                if hasattr(attr, '__dataclass_fields__'):
                    # Nested dataclass
                    self._apply_yaml(attr, value)
                elif isinstance(attr, dict):
                    attr.update(value)
                elif isinstance(attr, list):
                    setattr(config, key, value)
                else:
                    setattr(config, key, value)
    
    def _apply_env_overrides(self, config: Config):
        """Apply environment variable overrides."""
        env_mapping = {
            "MLFLOW_TRACKING_URI": ("mlflow", "tracking_uri"),
            "GRAFANA_PASSWORD": ("monitoring", "grafana", "admin_password"),
            "SLACK_WEBHOOK_URL": ("monitoring", "alertmanager", "receivers", 0, "webhook_url"),
            "DATA_PATH": ("data", "raw_path"),
            "MODEL_REGISTRY": ("serving", "model_registry"),
            "LOG_LEVEL": ("logging", "level"),
        }
        
        for env_var, path in env_mapping.items():
            value = os.getenv(env_var)
            if value:
                self._set_nested(config, path, value)
    
    def _set_nested(self, obj: Any, path: Union[str, tuple], value: Any):
        """Set nested attribute using dot notation or tuple path."""
        if isinstance(path, str):
            path = path.split('.')
        
        current = obj
        for i, key in enumerate(path[:-1]):
            if isinstance(current, list):
                key = int(key)
            current = getattr(current, key) if not isinstance(current, list) else current[key]
        
        last_key = path[-1]
        if isinstance(current, list):
            last_key = int(last_key)
        
        if hasattr(current, last_key):
            setattr(current, last_key, value)
        elif isinstance(current, dict):
            current[last_key] = value
        elif isinstance(current, list):
            current[last_key] = value
    
    @property
    def config(self) -> Config:
        return self._config
    
    def get(self, *keys: str) -> Any:
        """Get nested config value."""
        current = self._config
        for key in keys:
            if hasattr(current, key):
                current = getattr(current, key)
            elif isinstance(current, dict):
                current = current.get(key)
            else:
                return None
        return current
    
    def reload(self):
        """Reload configuration from file."""
        self._config = self._load_config()


# Global instance
config = ConfigManager().config


def get_config() -> Config:
    """Get global configuration instance."""
    return ConfigManager().config


def reload_config() -> Config:
    """Reload and return configuration."""
    return ConfigManager().reload()
