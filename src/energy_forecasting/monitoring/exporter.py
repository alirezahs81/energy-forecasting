"""
Monitoring exporters for pushing metrics to external systems.
"""
import os
import time
import logging
from typing import Dict, List, Optional, Any
from threading import Thread
from datetime import datetime

import psutil
import numpy as np
import pandas as pd

from energy_forecasting.monitoring.metrics import (
    REGISTRY,
    SYSTEM_MEMORY_USAGE,
    SYSTEM_CPU_USAGE,
    GPU_MEMORY_USAGE,
    GPU_UTILIZATION,
)

logger = logging.getLogger(__name__)


class SystemMetricsExporter:
    """Export system metrics to Prometheus."""
    
    def __init__(
        self,
        interval: int = 30,
        gpu_enabled: bool = False,
        registry: Optional[Any] = None
    ):
        self.interval = interval
        self.gpu_enabled = gpu_enabled
        self.registry = registry or REGISTRY
        self.running = False
        self.thread = None
        
        # Try to import GPU monitoring
        self._gpu_available = False
        if gpu_enabled:
            try:
                import pynvml
                pynvml.nvmlInit()
                self._gpu_available = True
                self.gpu_count = pynvml.nvmlDeviceGetCount()
                logger.info(f"GPU monitoring enabled: {self.gpu_count} devices")
            except ImportError:
                logger.warning("pynvml not installed, GPU monitoring disabled")
            except Exception as e:
                logger.warning(f"GPU initialization failed: {e}")
    
    def start(self):
        """Start the exporter thread."""
        if self.running:
            return
        
        self.running = True
        self.thread = Thread(target=self._run, daemon=True)
        self.thread.start()
        logger.info(f"System metrics exporter started (interval={self.interval}s)")
    
    def stop(self):
        """Stop the exporter thread."""
        self.running = False
        if self.thread:
            self.thread.join(timeout=5)
        logger.info("System metrics exporter stopped")
    
    def _run(self):
        """Main export loop."""
        while self.running:
            try:
                self._collect_metrics()
            except Exception as e:
                logger.error(f"Error collecting metrics: {e}")
            
            time.sleep(self.interval)
    
    def _collect_metrics(self):
        """Collect and update system metrics."""
        # Memory
        mem = psutil.virtual_memory()
        SYSTEM_MEMORY_USAGE.set(mem.used)
        
        # CPU
        cpu = psutil.cpu_percent(interval=1)
        SYSTEM_CPU_USAGE.set(cpu)
        
        # GPU
        if self._gpu_available:
            try:
                import pynvml
                for i in range(self.gpu_count):
                    handle = pynvml.nvmlDeviceGetHandleByIndex(i)
                    mem_info = pynvml.nvmlDeviceGetMemoryInfo(handle)
                    util = pynvml.nvmlDeviceGetUtilizationRates(handle)
                    
                    GPU_MEMORY_USAGE.labels(device=f'gpu_{i}').set(mem_info.used)
                    GPU_UTILIZATION.labels(device=f'gpu_{i}').set(util.gpu)
            except Exception as e:
                logger.debug(f"GPU metrics collection failed: {e}")


class ModelMetricsExporter:
    """Export model performance metrics."""
    
    def __init__(
        self,
        model_registry: Dict[str, Any],
        interval: int = 300,  # 5 minutes
        registry: Optional[Any] = None
    ):
        self.model_registry = model_registry
        self.interval = interval
        self.registry = registry or REGISTRY
        self.running = False
        self.thread = None
    
    def start(self):
        """Start the exporter."""
        self.running = True
        self.thread = Thread(target=self._run, daemon=True)
        self.thread.start()
        logger.info("Model metrics exporter started")
    
    def stop(self):
        """Stop the exporter."""
        self.running = False
        if self.thread:
            self.thread.join(timeout=5)
    
    def _run(self):
        while self.running:
            try:
                self._collect_model_metrics()
            except Exception as e:
                logger.error(f"Error collecting model metrics: {e}")
            
            time.sleep(self.interval)
    
    def _collect_model_metrics(self):
        """Collect metrics from loaded models."""
        for name, model in self.model_registry.items():
            try:
                # Get training history if available
                if hasattr(model, 'training_history'):
                    history = model.training_history
                    
                    # Update last known metrics
                    for key, values in history.items():
                        if isinstance(values, list) and values:
                            # Use the last value
                            last_val = values[-1]
                            if isinstance(last_val, (int, float)):
                                from energy_forecasting.monitoring.metrics import (
                                    MODEL_MAE, MODEL_RMSE, MODEL_MAPE, MODEL_R2
                                )
                                
                                metric_map = {
                                    'mae': MODEL_MAE,
                                    'rmse': MODEL_RMSE,
                                    'mape': MODEL_MAPE,
                                    'r2': MODEL_R2,
                                    'val_mae': MODEL_MAE,
                                    'val_rmse': MODEL_RMSE,
                                    'val_mape': MODEL_MAPE,
                                    'val_r2': MODEL_R2,
                                }
                                
                                if key in metric_map:
                                    metric_map[key].labels(
                                        model=name,
                                        horizon=getattr(model, 'horizon', 24),
                                        dataset='val'
                                    ).set(last_val)
            
            except Exception as e:
                logger.debug(f"Error collecting metrics for {name}: {e}")


class DataQualityExporter:
    """Export data quality metrics from incoming data."""
    
    def __init__(
        self,
        feature_names: List[str],
        interval: int = 60,
        registry: Optional[Any] = None
    ):
        self.feature_names = feature_names
        self.interval = interval
        self.registry = registry or REGISTRY
        self.running = False
        self.thread = None
        self.data_buffer: List[Dict] = []
        self.max_buffer = 10000
    
    def start(self):
        self.running = True
        self.thread = Thread(target=self._run, daemon=True)
        self.thread.start()
        logger.info("Data quality exporter started")
    
    def stop(self):
        self.running = False
        if self.thread:
            self.thread.join(timeout=5)
    
    def add_data(self, data: Dict[str, float]):
        """Add data point to buffer."""
        self.data_buffer.append(data)
        if len(self.data_buffer) > self.max_buffer:
            self.data_buffer = self.data_buffer[-self.max_buffer:]
    
    def _run(self):
        while self.running:
            try:
                if self.data_buffer:
                    self._compute_statistics()
            except Exception as e:
                logger.error(f"Error computing data statistics: {e}")
            
            time.sleep(self.interval)
    
    def _compute_statistics(self):
        """Compute and export feature statistics."""
        if len(self.data_buffer) < 10:
            return
        
        df = pd.DataFrame(self.data_buffer)
        
        for feature in self.feature_names:
            if feature in df.columns:
                series = df[feature].dropna()
                
                if len(series) > 0:
                    from energy_forecasting.monitoring.metrics import update_feature_stats
                    
                    stats = {
                        'mean': float(series.mean()),
                        'std': float(series.std()),
                        'min': float(series.min()),
                        'max': float(series.max()),
                        'median': float(series.median()),
                        'count': int(len(series)),
                        'missing_pct': float(df[feature].isna().mean() * 100),
                    }
                    
                    update_feature_stats(feature, stats)
                    
                    # Clear old buffer
                    if len(self.data_buffer) > 5000:
                        self.data_buffer = self.data_buffer[-5000:]


class PushGatewayExporter:
    """Push metrics to Prometheus Pushgateway (for batch jobs)."""
    
    def __init__(
        self,
        pushgateway_url: str,
        job_name: str,
        grouping_key: Optional[Dict[str, str]] = None,
        registry: Optional[Any] = None
    ):
        self.pushgateway_url = pushgateway_url.rstrip('/')
        self.job_name = job_name
        self.grouping_key = grouping_key or {}
        self.registry = registry or REGISTRY
    
    def push(self):
        """Push metrics to Pushgateway."""
        try:
            from prometheus_client import push_to_gateway
            push_to_gateway(
                self.pushgateway_url,
                job=self.job_name,
                registry=self.registry,
                grouping_key=self.grouping_key
            )
            logger.info(f"Metrics pushed to {self.pushgateway_url}")
        except Exception as e:
            logger.error(f"Failed to push metrics: {e}")
    
    def push_add(self):
        """Push metrics (additive)."""
        try:
            from prometheus_client import pushadd_to_gateway
            pushadd_to_gateway(
                self.pushgateway_url,
                job=self.job_name,
                registry=self.registry,
                grouping_key=self.grouping_key
            )
        except Exception as e:
            logger.error(f"Failed to push metrics (add): {e}")


class MonitoringManager:
    """Manage all monitoring exporters."""
    
    def __init__(self, config: Dict[str, Any]):
        self.config = config
        self.exporters = {}
    
    def setup(
        self,
        model_registry: Optional[Dict[str, Any]] = None,
        feature_names: Optional[List[str]] = None
    ):
        """Setup all exporters."""
        # System metrics
        if self.config.get('system_metrics', True):
            self.exporters['system'] = SystemMetricsExporter(
                interval=self.config.get('system_interval', 30),
                gpu_enabled=self.config.get('gpu_metrics', False)
            )
        
        # Model metrics
        if model_registry and self.config.get('model_metrics', True):
            self.exporters['model'] = ModelMetricsExporter(
                model_registry=model_registry,
                interval=self.config.get('model_interval', 300)
            )
        
        # Data quality
        if feature_names and self.config.get('data_quality', True):
            self.exporters['data_quality'] = DataQualityExporter(
                feature_names=feature_names,
                interval=self.config.get('data_quality_interval', 60)
            )
        
        # Pushgateway
        if self.config.get('pushgateway_url'):
            self.exporters['pushgateway'] = PushGatewayExporter(
                pushgateway_url=self.config['pushgateway_url'],
                job_name=self.config.get('pushgateway_job', 'energy-forecasting'),
                grouping_key=self.config.get('pushgateway_grouping')
            )
    
    def start_all(self):
        """Start all exporters."""
        for name, exporter in self.exporters.items():
            if hasattr(exporter, 'start'):
                exporter.start()
                logger.info(f"Started exporter: {name}")
    
    def stop_all(self):
        """Stop all exporters."""
        for name, exporter in self.exporters.items():
            if hasattr(exporter, 'stop'):
                exporter.stop()
                logger.info(f"Stopped exporter: {name}")
    
    def push_gateway(self):
        """Push to gateway if configured."""
        if 'pushgateway' in self.exporters:
            self.exporters['pushgateway'].push()


def create_monitoring_manager(config: Optional[Dict] = None) -> MonitoringManager:
    """Create monitoring manager from config."""
    default_config = {
        'system_metrics': True,
        'system_interval': 30,
        'gpu_metrics': False,
        'model_metrics': True,
        'model_interval': 300,
        'data_quality': True,
        'data_quality_interval': 60,
        'pushgateway_url': os.getenv('PUSHGATEWAY_URL', ''),
    }
    
    if config:
        default_config.update(config)
    
    return MonitoringManager(default_config)


if __name__ == "__main__":
    import logging
    logging.basicConfig(level=logging.INFO)
    
    # Test system exporter
    exporter = SystemMetricsExporter(interval=5, gpu_enabled=False)
    exporter.start()
    
    import time
    time.sleep(10)
    
    exporter.stop()
    print("Test completed")