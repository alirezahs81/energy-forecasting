"""
Feature Store Monitoring - drift detection, data quality, performance metrics.
"""
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Any, Callable
from datetime import datetime, timedelta
from enum import Enum
import asyncio
import logging
import numpy as np
import pandas as pd
from scipy import stats
from scipy.stats import ks_2samp, chi2_contingency
import json

from energy_forecasting.feature_store.core import FeatureStore, get_feature_store
from energy_forecasting.feature_store.offline import OfflineStore
from energy_forecasting.feature_store.online import OnlineStore
from energy_forecasting.feature_store.registry import FeatureRegistry

logger = logging.getLogger(__name__)


class DriftType(Enum):
    """Types of drift detection."""
    DATA_DRIFT = "data_drift"
    CONCEPT_DRIFT = "concept_drift"
    FEATURE_DRIFT = "feature_drift"
    PREDICTION_DRIFT = "prediction_drift"


class DriftMethod(Enum):
    """Drift detection methods."""
    PSI = "psi"  # Population Stability Index
    KS_TEST = "ks_test"  # Kolmogorov-Smirnov test
    CHI_SQUARE = "chi_square"  # Chi-square for categorical
    WASSERSTEIN = "wasserstein"  # Wasserstein distance
    KL_DIVERGENCE = "kl_divergence"  # KL divergence
    CUSTOM = "custom"


@dataclass
class DriftConfig:
    """Configuration for drift detection."""
    method: DriftMethod = DriftMethod.PSI
    threshold: float = 0.1
    reference_window_days: int = 7
    current_window_days: int = 1
    min_samples: int = 100
    features_to_monitor: List[str] = field(default_factory=list)
    schedule_cron: str = "0 * * * *"  # Hourly


@dataclass
class DriftResult:
    """Result of drift detection."""
    feature_name: str
    drift_type: DriftType
    method: DriftMethod
    score: float
    threshold: float
    drift_detected: bool
    reference_stats: Dict[str, float]
    current_stats: Dict[str, float]
    timestamp: datetime
    details: Dict[str, Any] = field(default_factory=dict)
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "feature_name": self.feature_name,
            "drift_type": self.drift_type.value,
            "method": self.method.value,
            "score": self.score,
            "threshold": self.threshold,
            "drift_detected": self.drift_detected,
            "reference_stats": self.reference_stats,
            "current_stats": self.current_stats,
            "timestamp": self.timestamp.isoformat(),
            "details": self.details,
        }


@dataclass
class DataQualityMetrics:
    """Data quality metrics for a feature view."""
    feature_view_name: str
    timestamp: datetime
    total_rows: int
    missing_values: Dict[str, int]
    missing_percentage: Dict[str, float]
    duplicate_rows: int
    schema_violations: Dict[str, List[str]]
    outliers: Dict[str, int]
    statistical_summary: Dict[str, Dict[str, float]]
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "feature_view_name": self.feature_view_name,
            "timestamp": self.timestamp.isoformat(),
            "total_rows": self.total_rows,
            "missing_values": self.missing_values,
            "missing_percentage": self.missing_percentage,
            "duplicate_rows": self.duplicate_rows,
            "schema_violations": self.schema_violations,
            "outliers": self.outliers,
            "statistical_summary": self.statistical_summary,
        }


@dataclass
class FeatureStoreMetrics:
    """Overall feature store metrics."""
    timestamp: datetime
    offline_store: Dict[str, Any]
    online_store: Dict[str, Any]
    materialization: Dict[str, Any]
    drift_detection: Dict[str, Any]
    data_quality: Dict[str, Any]
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "timestamp": self.timestamp.isoformat(),
            "offline_store": self.offline_store,
            "online_store": self.online_store,
            "materialization": self.materialization,
            "drift_detection": self.drift_detection,
            "data_quality": self.data_quality,
        }


class DriftDetector:
    """Drift detection for features."""
    
    def __init__(self, config: Optional[DriftConfig] = None):
        self.config = config or DriftConfig()
    
    def detect_psi(
        self,
        reference: np.ndarray,
        current: np.ndarray,
        bins: int = 10,
    ) -> float:
        """Calculate Population Stability Index."""
        # Remove NaN
        reference = reference[~np.isnan(reference)]
        current = current[~np.isnan(current)]
        
        if len(reference) == 0 or len(current) == 0:
            return 0.0
        
        # Create bins based on reference quantiles
        try:
            quantiles = np.linspace(0, 1, bins + 1)
            bin_edges = np.quantile(reference, quantiles)
            bin_edges = np.unique(bin_edges)
            
            if len(bin_edges) < 2:
                return 0.0
            
            # Histograms
            ref_hist, _ = np.histogram(reference, bins=bin_edges)
            cur_hist, _ = np.histogram(current, bins=bin_edges)
            
            # Normalize
            ref_perc = ref_hist / len(reference)
            cur_perc = cur_hist / len(current)
            
            # Avoid division by zero
            ref_perc = np.where(ref_perc == 0, 1e-6, ref_perc)
            cur_perc = np.where(cur_perc == 0, 1e-6, cur_perc)
            
            # PSI
            psi = np.sum((cur_perc - ref_perc) * np.log(cur_perc / ref_perc))
            return float(psi)
        except Exception:
            return 0.0
    
    def detect_ks_test(
        self,
        reference: np.ndarray,
        current: np.ndarray,
    ) -> float:
        """Kolmogorov-Smirnov test statistic."""
        reference = reference[~np.isnan(reference)]
        current = current[~np.isnan(current)]
        
        if len(reference) < 2 or len(current) < 2:
            return 0.0
        
        try:
            statistic, p_value = ks_2samp(reference, current)
            return float(statistic)
        except Exception:
            return 0.0
    
    def detect_chi_square(
        self,
        reference: np.ndarray,
        current: np.ndarray,
        bins: int = 10,
    ) -> float:
        """Chi-square test for categorical/binned features."""
        reference = reference[~np.isnan(reference)]
        current = current[~np.isnan(current)]
        
        if len(reference) == 0 or len(current) == 0:
            return 0.0
        
        try:
            # Bin continuous features
            if len(np.unique(reference)) > bins:
                _, bin_edges = np.histogram(reference, bins=bins)
                ref_hist, _ = np.histogram(reference, bins=bin_edges)
                cur_hist, _ = np.histogram(current, bins=bin_edges)
            else:
                # Categorical
                categories = np.unique(np.concatenate([reference, current]))
                ref_hist = np.array([np.sum(reference == c) for c in categories])
                cur_hist = np.array([np.sum(current == c) for c in categories])
            
            # Chi-square
            expected = ref_hist / np.sum(ref_hist) * np.sum(cur_hist)
            expected = np.where(expected == 0, 1e-6, expected)
            chi2 = np.sum((cur_hist - expected) ** 2 / expected)
            return float(chi2)
        except Exception:
            return 0.0
    
    def detect_wasserstein(
        self,
        reference: np.ndarray,
        current: np.ndarray,
    ) -> float:
        """Wasserstein distance (Earth Mover's Distance)."""
        reference = reference[~np.isnan(reference)]
        current = current[~np.isnan(current)]
        
        if len(reference) == 0 or len(current) == 0:
            return 0.0
        
        try:
            from scipy.stats import wasserstein_distance
            return float(wasserstein_distance(reference, current))
        except Exception:
            return 0.0
    
    def detect_kl_divergence(
        self,
        reference: np.ndarray,
        current: np.ndarray,
        bins: int = 20,
    ) -> float:
        """KL Divergence between distributions."""
        reference = reference[~np.isnan(reference)]
        current = current[~np.isnan(current)]
        
        if len(reference) == 0 or len(current) == 0:
            return 0.0
        
        try:
            # Create histograms
            min_val = min(reference.min(), current.min())
            max_val = max(reference.max(), current.max())
            bin_edges = np.linspace(min_val, max_val, bins + 1)
            
            ref_hist, _ = np.histogram(reference, bins=bin_edges, density=True)
            cur_hist, _ = np.histogram(current, bins=bin_edges, density=True)
            
            # Smooth
            ref_hist = ref_hist + 1e-10
            cur_hist = cur_hist + 1e-10
            
            # Normalize
            ref_hist = ref_hist / np.sum(ref_hist)
            cur_hist = cur_hist / np.sum(cur_hist)
            
            # KL divergence
            kl = np.sum(cur_hist * np.log(cur_hist / ref_hist))
            return float(kl)
        except Exception:
            return 0.0
    
    def detect_drift(
        self,
        feature_name: str,
        reference: np.ndarray,
        current: np.ndarray,
        method: Optional[DriftMethod] = None,
        threshold: Optional[float] = None,
    ) -> DriftResult:
        """Detect drift for a single feature."""
        method = method or self.config.method
        threshold = threshold or self.config.threshold
        
        # Compute reference statistics
        ref_clean = reference[~np.isnan(reference)]
        cur_clean = current[~np.isnan(current)]
        
        reference_stats = {
            "mean": float(np.mean(ref_clean)) if len(ref_clean) > 0 else 0,
            "std": float(np.std(ref_clean)) if len(ref_clean) > 0 else 0,
            "min": float(np.min(ref_clean)) if len(ref_clean) > 0 else 0,
            "max": float(np.max(ref_clean)) if len(ref_clean) > 0 else 0,
            "count": len(ref_clean),
        }
        
        current_stats = {
            "mean": float(np.mean(cur_clean)) if len(cur_clean) > 0 else 0,
            "std": float(np.std(cur_clean)) if len(cur_clean) > 0 else 0,
            "min": float(np.min(cur_clean)) if len(cur_clean) > 0 else 0,
            "max": float(np.max(cur_clean)) if len(cur_clean) > 0 else 0,
            "count": len(cur_clean),
        }
        
        # Detect drift based on method
        if method == DriftMethod.PSI:
            score = self.detect_psi(reference, current)
        elif method == DriftMethod.KS_TEST:
            score = self.detect_ks_test(reference, current)
        elif method == DriftMethod.CHI_SQUARE:
            score = self.detect_chi_square(reference, current)
        elif method == DriftMethod.WASSERSTEIN:
            score = self.detect_wasserstein(reference, current)
        elif method == DriftMethod.KL_DIVERGENCE:
            score = self.detect_kl_divergence(reference, current)
        else:
            score = 0.0
        
        drift_detected = score > threshold
        
        return DriftResult(
            feature_name=feature_name,
            drift_type=DriftType.FEATURE_DRIFT,
            method=method,
            score=score,
            threshold=threshold,
            drift_detected=drift_detected,
            reference_stats=reference_stats,
            current_stats=current_stats,
            timestamp=datetime.now(),
            details={"method": method.value},
        )


class DataQualityMonitor:
    """Data quality monitoring for feature views."""
    
    def __init__(self, offline_store: OfflineStore):
        self.offline_store = offline_store
    
    def check_data_quality(
        self,
        feature_view_name: str,
        df: pd.DataFrame,
        expected_schema: Optional[Dict[str, type]] = None,
    ) -> DataQualityMetrics:
        """Run data quality checks on a feature view dataframe."""
        timestamp = datetime.now()
        total_rows = len(df)
        
        # Missing values
        missing_values = df.isnull().sum().to_dict()
        missing_percentage = (df.isnull().sum() / total_rows * 100).to_dict()
        
        # Duplicates
        duplicate_rows = df.duplicated().sum()
        
        # Schema violations
        schema_violations = {}
        if expected_schema:
            for col, expected_type in expected_schema.items():
                if col in df.columns:
                    actual_type = df[col].dtype
                    if not self._is_compatible_type(actual_type, expected_type):
                        if col not in schema_violations:
                            schema_violations[col] = []
                        schema_violations[col].append(
                            f"Expected {expected_type}, got {actual_type}"
                        )
        
        # Outliers (using IQR method)
        outliers = {}
        for col in df.select_dtypes(include=[np.number]).columns:
            Q1 = df[col].quantile(0.25)
            Q3 = df[col].quantile(0.75)
            IQR = Q3 - Q1
            lower_bound = Q1 - 1.5 * IQR
            upper_bound = Q3 + 1.5 * IQR
            outlier_count = ((df[col] < lower_bound) | (df[col] > upper_bound)).sum()
            outliers[col] = int(outlier_count)
        
        # Statistical summary
        statistical_summary = {}
        for col in df.select_dtypes(include=[np.number]).columns:
            statistical_summary[col] = {
                "mean": float(df[col].mean()),
                "std": float(df[col].std()),
                "min": float(df[col].min()),
                "max": float(df[col].max()),
                "median": float(df[col].median()),
                "q25": float(df[col].quantile(0.25)),
                "q75": float(df[col].quantile(0.75)),
            }
        
        return DataQualityMetrics(
            feature_view_name=feature_view_name,
            timestamp=timestamp,
            total_rows=total_rows,
            missing_values=missing_values,
            missing_percentage=missing_percentage,
            duplicate_rows=int(duplicate_rows),
            schema_violations=schema_violations,
            outliers=outliers,
            statistical_summary=statistical_summary,
        )
    
    def _is_compatible_type(self, actual_type: np.dtype, expected_type: type) -> bool:
        """Check if actual dtype is compatible with expected type."""
        type_map = {
            int: ['int8', 'int16', 'int32', 'int64', 'uint8', 'uint16', 'uint32', 'uint64'],
            float: ['float16', 'float32', 'float64'],
            str: ['object', 'string'],
            bool: ['bool'],
            datetime: ['datetime64[ns]', 'datetime64'],
        }
        
        expected_types = type_map.get(expected_type, [str(expected_type)])
        return str(actual_type) in expected_types


class FeatureStoreMonitor:
    """Main monitor for feature store health and performance."""
    
    def __init__(
        self,
        feature_store: Optional[FeatureStore] = None,
        drift_config: Optional[DriftConfig] = None,
    ):
        self.fs = feature_store or get_feature_store()
        self.drift_detector = DriftDetector(drift_config)
        self.drift_config = drift_config or DriftConfig()
        self.quality_monitor = DataQualityMonitor(self.fs.offline_store)
        self._monitoring = False
        self._monitor_task: Optional[asyncio.Task] = None
    
    async def run_drift_detection(
        self,
        feature_view_name: str,
        reference_start: datetime,
        reference_end: datetime,
        current_start: datetime,
        current_end: datetime,
    ) -> List[DriftResult]:
        """Run drift detection for a feature view."""
        feature_view = self.fs.get_feature_view(feature_view_name)
        if not feature_view:
            raise ValueError(f"Feature view '{feature_view_name}' not found")
        
        # Read reference data
        ref_df = self.fs.offline_store.read_feature_view_range(
            feature_view=feature_view,
            start_time=reference_start,
            end_time=reference_end,
        )
        
        # Read current data
        cur_df = self.fs.offline_store.read_feature_view_range(
            feature_view=feature_view,
            start_time=current_start,
            end_time=current_end,
        )
        
        if ref_df.empty or cur_df.empty:
            logger.warning(f"Insufficient data for drift detection on '{feature_view_name}'")
            return []
        
        results = []
        features_to_check = self.drift_config.features_to_monitor or feature_view.get_feature_names()
        
        for feature_name in features_to_check:
            if feature_name not in ref_df.columns or feature_name not in cur_df.columns:
                continue
            
            reference = ref_df[feature_name].values
            current = cur_df[feature_name].values
            
            if len(reference) < self.drift_config.min_samples or len(current) < self.drift_config.min_samples:
                continue
            
            result = self.drift_detector.detect_drift(
                feature_name=feature_name,
                reference=reference,
                current=current,
            )
            results.append(result)
            
            if result.drift_detected:
                logger.warning(
                    f"Drift detected in '{feature_view_name}.{feature_name}': "
                    f"{result.method.value}={result.score:.4f} > {result.threshold}"
                )
        
        return results
    
    async def run_full_drift_check(self) -> Dict[str, List[DriftResult]]:
        """Run drift detection on all monitored feature views."""
        results = {}
        
        # Time windows
        now = datetime.now()
        current_start = now - timedelta(days=self.drift_config.current_window_days)
        current_end = now
        reference_start = current_start - timedelta(days=self.drift_config.reference_window_days)
        reference_end = current_start
        
        for fv in self.fs.list_feature_views():
            if not fv.online:
                continue
            
            try:
                drift_results = await self.run_drift_detection(
                    fv.name,
                    reference_start, reference_end,
                    current_start, current_end,
                )
                if drift_results:
                    results[fv.name] = drift_results
            except Exception as e:
                logger.error(f"Drift detection failed for '{fv.name}': {e}")
        
        return results
    
    async def run_data_quality_check(
        self,
        feature_view_name: str,
        start_time: datetime,
        end_time: datetime,
    ) -> DataQualityMetrics:
        """Run data quality check on a feature view."""
        feature_view = self.fs.get_feature_view(feature_view_name)
        if not feature_view:
            raise ValueError(f"Feature view '{feature_view_name}' not found")
        
        # Read data
        df = self.fs.offline_store.read_feature_view_range(
            feature_view=feature_view,
            start_time=start_time,
            end_time=end_time,
        )
        
        if df.empty:
            logger.warning(f"No data for quality check on '{feature_view_name}'")
            return DataQualityMetrics(
                feature_view_name=feature_view_name,
                timestamp=datetime.now(),
                total_rows=0,
                missing_values={},
                missing_percentage={},
                duplicate_rows=0,
                schema_violations={},
                outliers={},
                statistical_summary={},
            )
        
        # Build expected schema from feature view
        expected_schema = {}
        for feature in feature_view.features:
            type_map = {
                "numerical": float,
                "categorical": str,
                "boolean": bool,
                "timestamp": datetime,
            }
            expected_schema[feature.name] = type_map.get(feature.dtype.value, float)
        
        return self.quality_monitor.check_data_quality(
            feature_view_name, df, expected_schema
        )
    
    async def collect_metrics(self) -> FeatureStoreMetrics:
        """Collect all feature store metrics."""
        timestamp = datetime.now()
        
        # Offline store metrics
        offline_metrics = {}
        for fv in self.fs.list_feature_views():
            if hasattr(self.fs.offline_store, 'get_statistics'):
                offline_metrics[fv.name] = self.fs.offline_store.get_statistics(fv.name)
        
        # Online store metrics
        online_metrics = {}
        for fv in self.fs.list_feature_views():
            if fv.online:
                try:
                    online_metrics[fv.name] = await self.fs.online_store.get_stats(fv.name)
                except Exception as e:
                    online_metrics[fv.name] = {"error": str(e)}
        
        # Materialization metrics
        materialization_metrics = {}
        if self.fs.materialization_engine:
            for fv in self.fs.list_feature_views():
                history = self.fs.get_materialization_history(fv.name, limit=5)
                materialization_metrics[fv.name] = {
                    "recent_jobs": len(history),
                    "last_job": history[0] if history else None,
                    "success_rate": sum(1 for h in history if h.get("status") == "completed") / len(history) if history else 0,
                }
        
        # Drift metrics
        drift_results = await self.run_full_drift_check()
        drift_metrics = {
            "total_checks": sum(len(r) for r in drift_results.values()),
            "drift_detected": sum(1 for r_list in drift_results.values() for r in r_list if r.drift_detected),
            "by_feature_view": {
                fv_name: {
                    "checks": len(r_list),
                    "drift_count": sum(1 for r in r_list if r.drift_detected),
                    "max_score": max((r.score for r in r_list), default=0),
                }
                for fv_name, r_list in drift_results.items()
            },
        }
        
        # Data quality metrics
        quality_metrics = {}
        for fv in self.fs.list_feature_views():
            if fv.online:
                try:
                    now = datetime.now()
                    start = now - timedelta(days=1)
                    dq = await self.run_data_quality_check(fv.name, start, now)
                    quality_metrics[fv.name] = dq.to_dict()
                except Exception as e:
                    quality_metrics[fv.name] = {"error": str(e)}
        
        return FeatureStoreMetrics(
            timestamp=timestamp,
            offline_store=offline_metrics,
            online_store=online_metrics,
            materialization=materialization_metrics,
            drift_detection=drift_metrics,
            data_quality=quality_metrics,
        )
    
    async def start_monitoring(self, interval_seconds: int = 3600):
        """Start continuous monitoring."""
        self._monitoring = True
        self._monitor_task = asyncio.create_task(self._monitoring_loop(interval_seconds))
        logger.info("Feature store monitoring started")
    
    async def stop_monitoring(self):
        """Stop continuous monitoring."""
        self._monitoring = False
        if self._monitor_task:
            self._monitor_task.cancel()
            try:
                await self._monitor_task
            except asyncio.CancelledError:
                pass
        logger.info("Feature store monitoring stopped")
    
    async def _monitoring_loop(self, interval_seconds: int):
        """Main monitoring loop."""
        while self._monitoring:
            try:
                metrics = await self.collect_metrics()
                
                # Log summary
                drift_count = metrics.drift_detection.get("drift_detected", 0)
                if drift_count > 0:
                    logger.warning(f"Drift detected in {drift_count} features")
                
                # Here you could push to Prometheus, send alerts, etc.
                
            except Exception as e:
                logger.error(f"Monitoring error: {e}")
            
            await asyncio.sleep(interval_seconds)
    
    def get_drift_summary(self, results: Dict[str, List[DriftResult]]) -> Dict[str, Any]:
        """Get summary of drift detection results."""
        total_features = sum(len(r) for r in results.values())
        drifted_features = sum(1 for r_list in results.values() for r in r_list if r.drift_detected)
        
        by_method = {}
        for r_list in results.values():
            for r in r_list:
                method = r.method.value
                if method not in by_method:
                    by_method[method] = {"total": 0, "drifted": 0}
                by_method[method]["total"] += 1
                if r.drift_detected:
                    by_method[method]["drifted"] += 1
        
        return {
            "total_features_checked": total_features,
            "features_with_drift": drifted_features,
            "drift_rate": drifted_features / total_features if total_features > 0 else 0,
            "by_method": by_method,
            "top_drifted": sorted(
                [r for r_list in results.values() for r in r_list if r.drift_detected],
                key=lambda x: x.score,
                reverse=True
            )[:10],
        }


# Prometheus metrics export
def create_prometheus_metrics():
    """Create Prometheus metrics for feature store monitoring."""
    from prometheus_client import Counter, Histogram, Gauge, Info
    
    return {
        "feature_store_drift_detected": Counter(
            "feature_store_drift_detected_total",
            "Total number of drift detections",
            ["feature_view", "feature", "method"]
        ),
        "feature_store_drift_score": Gauge(
            "feature_store_drift_score",
            "Current drift score",
            ["feature_view", "feature", "method"]
        ),
        "feature_store_data_quality_missing": Gauge(
            "feature_store_data_quality_missing_percentage",
            "Percentage of missing values",
            ["feature_view", "feature"]
        ),
        "feature_store_data_quality_outliers": Gauge(
            "feature_store_data_quality_outliers_count",
            "Number of outliers detected",
            ["feature_view", "feature"]
        ),
        "feature_store_materialization_jobs": Counter(
            "feature_store_materialization_jobs_total",
            "Total materialization jobs",
            ["feature_view", "status"]
        ),
        "feature_store_materialization_duration": Histogram(
            "feature_store_materialization_duration_seconds",
            "Materialization job duration",
            ["feature_view", "mode"]
        ),
        "feature_store_online_latency": Histogram(
            "feature_store_online_latency_seconds",
            "Online store read latency",
            ["feature_view", "operation"]
        ),
        "feature_store_offline_latency": Histogram(
            "feature_store_offline_latency_seconds",
            "Offline store read latency",
            ["feature_view", "operation"]
        ),
        "feature_store_entities_online": Gauge(
            "feature_store_entities_online",
            "Number of entities in online store",
            ["feature_view"]
        ),
        "feature_store_info": Info(
            "feature_store_info",
            "Feature store information"
        ),
    }


# Convenience function
async def run_monitoring_check(
    feature_store: Optional[FeatureStore] = None,
    drift_config: Optional[DriftConfig] = None,
) -> Dict[str, Any]:
    """Run a one-time monitoring check and return results."""
    monitor = FeatureStoreMonitor(feature_store, drift_config)
    metrics = await monitor.collect_metrics()
    return metrics.to_dict()