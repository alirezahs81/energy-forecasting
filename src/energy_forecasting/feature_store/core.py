"""
Core Feature Store class - main entry point for all feature store operations.
"""
import pandas as pd
import numpy as np
from dataclasses import dataclass
from typing import Dict, List, Optional, Any, Union
from datetime import datetime, timedelta
from pathlib import Path
import asyncio
import logging

from energy_forecasting.feature_store.entities import Entity, EntityRegistry, HOUSEHOLD_ENTITY, TIMESTAMP_ENTITY, LOCATION_ENTITY, METER_ENTITY
from energy_forecasting.feature_store.features import Feature, FeatureView, FeatureService, create_energy_features, create_energy_feature_views, create_energy_feature_services
from energy_forecasting.feature_store.offline import OfflineStore, ParquetOfflineStore, create_offline_store
from energy_forecasting.feature_store.online import OnlineStore, RedisOnlineStore, MemoryOnlineStore, HybridOnlineStore, create_online_store, OnlineStoreManager
from energy_forecasting.feature_store.registry import FeatureRegistry, get_registry, init_registry
from energy_forecasting.feature_store.materialization import MaterializationEngine, MaterializationMode, MaterializationConfig, create_materialization_engine

logger = logging.getLogger(__name__)


@dataclass
class FeatureStoreConfig:
    """Configuration for Feature Store."""
    # Storage
    offline_store_type: str = "parquet"
    offline_store_path: str = "data/feature_store/offline"
    online_store_type: str = "hybrid"  # redis, memory, hybrid
    registry_db_path: str = "data/feature_store/registry.db"
    
    # Online store config
    redis_host: str = "localhost"
    redis_port: int = 6379
    redis_db: int = 0
    
    # Materialization
    enable_materialization: bool = True
    materialization_interval_minutes: int = 15
    batch_size: int = 10000
    
    # Feature serving
    default_ttl_seconds: int = 3600
    enable_caching: bool = True
    cache_ttl_seconds: int = 300
    
    # Monitoring
    enable_monitoring: bool = True
    metrics_port: int = 9091


class FeatureStore:
    """
    Main Feature Store class providing unified access to offline/online stores,
    registry, and materialization engine.
    """
    
    def __init__(self, config: Optional[FeatureStoreConfig] = None):
        self.config = config or FeatureStoreConfig()
        
        # Initialize components
        self._offline_store: Optional[OfflineStore] = None
        self._online_store: Optional[OnlineStore] = None
        self._registry: Optional[FeatureRegistry] = None
        self._materialization_engine: Optional[MaterializationEngine] = None
        self._online_store_manager: Optional[OnlineStoreManager] = None
        
        # Initialize default entities and features
        self._initialized = False
    
    def initialize(self) -> None:
        """Initialize all components."""
        if self._initialized:
            return
        
        logger.info("Initializing Feature Store...")
        
        # Initialize offline store
        self._offline_store = create_offline_store(
            self.config.offline_store_type,
            root_path=self.config.offline_store_path,
        )
        
        # Initialize online store
        self._online_store = create_online_store(
            self.config.online_store_type,
            redis_host=self.config.redis_host,
            redis_port=self.config.redis_port,
            redis_db=self.config.redis_db,
            default_ttl=self.config.default_ttl_seconds,
        )
        self._online_store_manager = OnlineStoreManager(self._online_store)
        
        # Initialize registry
        self._registry = init_registry(self.config.registry_db_path)
        
        # Initialize materialization engine
        if self.config.enable_materialization:
            materialization_config = MaterializationConfig(
                batch_size=self.config.batch_size,
                schedule_interval_minutes=self.config.materialization_interval_minutes,
            )
            self._materialization_engine = MaterializationEngine(
                offline_store=self._offline_store,
                online_store=self._online_store,
                registry=self._registry,
                config=materialization_config,
            )
        
        # Register default energy forecasting entities and features
        self._register_defaults()
        
        self._initialized = True
        logger.info("Feature Store initialized successfully")
    
    def _register_defaults(self):
        """Register default entities, features, views, and services for energy forecasting."""
        # Entities are already registered in EntityRegistry
        
        # Register feature views
        for fv in create_energy_feature_views():
            self._registry.register_feature_view(fv, created_by="system_default")
        
        # Register feature services
        for fs in create_energy_feature_services():
            self._registry.register_feature_service(fs)
        
        # Update lineage
        self._registry.update_lineage(
            feature_view_name="target_lag_features",
            upstream_sources=["raw_consumption_data"],
            downstream_consumers=["energy_forecasting_v1", "energy_forecasting_light"],
            transformations=[{"type": "lag", "params": {"lags": [1, 2, 3, 6, 12, 24, 48, 168]}}]
        )
        self._registry.update_lineage(
            feature_view_name="target_rolling_features",
            upstream_sources=["raw_consumption_data"],
            downstream_consumers=["energy_forecasting_v1", "energy_forecasting_light"],
            transformations=[{"type": "rolling", "params": {"windows": [3, 6, 12, 24, 168]}}]
        )
        self._registry.update_lineage(
            feature_view_name="weather_features",
            upstream_sources=["open_meteo_api"],
            downstream_consumers=["energy_forecasting_v1", "energy_forecasting_light", "energy_forecasting_realtime"],
            transformations=[{"type": "weather_derivatives", "params": {}}]
        )
    
    # Property accessors
    @property
    def offline_store(self) -> OfflineStore:
        if not self._initialized:
            self.initialize()
        return self._offline_store
    
    @property
    def online_store(self) -> OnlineStore:
        if not self._initialized:
            self.initialize()
        return self._online_store
    
    @property
    def registry(self) -> FeatureRegistry:
        if not self._initialized:
            self.initialize()
        return self._registry
    
    @property
    def materialization_engine(self) -> Optional[MaterializationEngine]:
        if not self._initialized:
            self.initialize()
        return self._materialization_engine
    
    # Entity operations
    def register_entity(self, entity: Entity) -> None:
        """Register an entity."""
        self.registry.register_entity(entity)
    
    def get_entity(self, name: str) -> Optional[Entity]:
        """Get entity by name."""
        return self.registry.get_entity(name)
    
    def list_entities(self) -> List[Entity]:
        """List all entities."""
        return self.registry.list_entities()
    
    # Feature View operations
    def register_feature_view(self, feature_view: FeatureView, created_by: str = "user") -> None:
        """Register a feature view."""
        self.registry.register_feature_view(feature_view, created_by)
    
    def get_feature_view(self, name: str) -> Optional[FeatureView]:
        """Get feature view by name."""
        return self.registry.get_feature_view(name)
    
    def list_feature_views(self) -> List[FeatureView]:
        """List all feature views."""
        return self.registry.list_feature_views()
    
    def get_feature_view_versions(self, name: str) -> List:
        """Get all versions of a feature view."""
        return self.registry.list_feature_view_versions(name)
    
    # Feature Service operations
    def register_feature_service(self, feature_service: FeatureService) -> None:
        """Register a feature service."""
        self.registry.register_feature_service(feature_service)
    
    def get_feature_service(self, name: str) -> Optional[FeatureService]:
        """Get feature service by name."""
        return self.registry.get_feature_service(name)
    
    def list_feature_services(self) -> List[FeatureService]:
        """List all feature services."""
        return self.registry.list_feature_services()
    
    # Offline store operations
    def write_feature_view(
        self,
        feature_view: FeatureView,
        df: pd.DataFrame,
        mode: str = "append",
    ) -> Dict[str, Any]:
        """Write feature view to offline store."""
        import pandas as pd
        return self.offline_store.write_feature_view(feature_view, df, mode)
    
    def read_feature_view(
        self,
        feature_view_name: str,
        entity_df: pd.DataFrame,
        start_time: Optional[datetime] = None,
        end_time: Optional[datetime] = None,
    ) -> pd.DataFrame:
        """Read feature view from offline store."""
        import pandas as pd
        feature_view = self.get_feature_view(feature_view_name)
        if not feature_view:
            raise ValueError(f"Feature view '{feature_view_name}' not found")
        return self.offline_store.read_feature_view(feature_view, entity_df, start_time, end_time)
    
    def read_feature_view_range(
        self,
        feature_view_name: str,
        start_time: datetime,
        end_time: datetime,
        entities: Optional[Dict[str, List]] = None,
    ) -> pd.DataFrame:
        """Read feature view for time range."""
        feature_view = self.get_feature_view(feature_view_name)
        if not feature_view:
            raise ValueError(f"Feature view '{feature_view_name}' not found")
        return self.offline_store.read_feature_view_range(feature_view, start_time, end_time, entities)
    
    # Online store operations (async)
    async def write_features(
        self,
        feature_view_name: str,
        entity_keys: Dict[str, List[Any]],
        features: Dict[str, List[Any]],
        timestamps: Optional[List[datetime]] = None,
        ttl: Optional[int] = None,
    ) -> Dict[str, Any]:
        """Write features to online store."""
        return await self.online_store.write_features(
            feature_view_name, entity_keys, features, timestamps, ttl
        )
    
    async def read_features(
        self,
        feature_view_name: str,
        entity_keys: Dict[str, List[Any]],
        feature_names: Optional[List[str]] = None,
    ) -> Dict[str, Any]:
        """Read features from online store."""
        return await self.online_store.read_features(
            feature_view_name, entity_keys, feature_names
        )
    
    async def get_feature_vector(
        self,
        feature_view_name: str,
        entity_key: Dict[str, Any],
        feature_names: Optional[List[str]] = None,
    ) -> Optional[Dict[str, Any]]:
        """Get feature vector for a single entity (low latency)."""
        return await self.online_store.get_feature_vector(
            feature_view_name, entity_key, feature_names
        )
    
    async def get_online_features(
        self,
        feature_service_name: str,
        entity_keys: Dict[str, List[Any]],
    ) -> Dict[str, Any]:
        """Get features for a feature service (multiple feature views)."""
        feature_service = self.get_feature_service(feature_service_name)
        if not feature_service:
            raise ValueError(f"Feature service '{feature_service_name}' not found")
        
        all_features = {}
        for fv_name in feature_service.feature_views:
            result = await self.read_features(fv_name, entity_keys)
            if "features" in result:
                all_features.update(result["features"])
        
        return {"features": all_features}
    
    async def get_single_feature_vector(
        self,
        feature_service_name: str,
        entity_key: Dict[str, Any],
    ) -> Optional[Dict[str, Any]]:
        """Get complete feature vector for a single entity from feature service."""
        feature_service = self.get_feature_service(feature_service_name)
        if not feature_service:
            raise ValueError(f"Feature service '{feature_service_name}' not found")
        
        all_features = {}
        for fv_name in feature_service.feature_views:
            result = await self.get_feature_vector(fv_name, entity_key)
            if result:
                all_features.update(result)
        
        return all_features if all_features else None
    
    # Materialization operations
    async def materialize(
        self,
        feature_view_name: str,
        mode: MaterializationMode = MaterializationMode.INCREMENTAL,
        **kwargs,
    ):
        """Materialize a feature view."""
        if not self._materialization_engine:
            raise RuntimeError("Materialization engine not enabled")
        return await self._materialization_engine.materialize_feature_view(
            feature_view_name, mode, **kwargs
        )
    
    async def materialize_feature_service(
        self,
        feature_service_name: str,
        mode: MaterializationMode = MaterializationMode.INCREMENTAL,
        **kwargs,
    ) -> List:
        """Materialize all feature views in a feature service."""
        if not self._materialization_engine:
            raise RuntimeError("Materialization engine not enabled")
        return await self._materialization_engine.materialize_feature_service(
            feature_service_name, mode, **kwargs
        )
    
    async def start_materialization_scheduler(self):
        """Start periodic materialization scheduler."""
        if self._materialization_engine:
            await self._materialization_engine.start_scheduler()
    
    async def stop_materialization_scheduler(self):
        """Stop periodic materialization scheduler."""
        if self._materialization_engine:
            await self._materialization_engine.stop_scheduler()
    
    # Lineage and discovery
    def get_lineage(self, feature_view_name: str):
        """Get lineage for a feature view."""
        return self.registry.get_lineage(feature_view_name)
    
    def get_full_lineage(self, feature_view_name: str, depth: int = 3) -> Dict[str, Any]:
        """Get full lineage graph."""
        return self.registry.get_full_lineage(feature_view_name, depth)
    
    def search_features(self, query: str, entity: str = None, tags: Dict[str, str] = None) -> List[Feature]:
        """Search features."""
        return self.registry.search_features(query, entity, tags)
    
    def get_feature_view_dependencies(self, feature_view_name: str) -> Dict[str, List[str]]:
        """Get feature view dependencies."""
        return self.registry.get_feature_view_dependencies(feature_view_name)
    
    # Monitoring and stats
    async def get_online_stats(self, feature_view_name: str) -> Dict[str, Any]:
        """Get online store statistics."""
        return await self.online_store.get_stats(feature_view_name)
    
    def get_offline_stats(self, feature_view_name: str) -> Dict[str, Any]:
        """Get offline store statistics."""
        if hasattr(self.offline_store, 'get_statistics'):
            return self.offline_store.get_statistics(feature_view_name)
        return {}
    
    def get_materialization_history(self, feature_view_name: str, limit: int = 10) -> List[Dict[str, Any]]:
        """Get materialization job history."""
        return self.registry.get_materialization_history(feature_view_name, limit)
    
    # Export/Import
    def export_registry(self, path: str) -> None:
        """Export registry to file."""
        self.registry.export_registry(path)
    
    def import_registry(self, path: str) -> None:
        """Import registry from file."""
        self.registry.import_registry(path)
    
    # Lifecycle
    async def close(self):
        """Close all connections."""
        if self._materialization_engine:
            await self._materialization_engine.close()
        if self._online_store:
            await self._online_store.close()
        if self._registry:
            self._registry.close()
        logger.info("Feature Store closed")
    
    def __enter__(self):
        self.initialize()
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        # Can't use async close in sync context manager
        # Use async_close() instead
        pass
    
    async def async_close(self):
        """Async close for use with async context manager."""
        await self.close()


# Global feature store instance
_global_feature_store: Optional[FeatureStore] = None


def get_feature_store(config: Optional[FeatureStoreConfig] = None) -> FeatureStore:
    """Get global feature store instance."""
    global _global_feature_store
    if _global_feature_store is None:
        _global_feature_store = FeatureStore(config)
        _global_feature_store.initialize()
    return _global_feature_store


def init_feature_store(config: Optional[FeatureStoreConfig] = None) -> FeatureStore:
    """Initialize global feature store."""
    global _global_feature_store
    _global_feature_store = FeatureStore(config)
    _global_feature_store.initialize()
    return _global_feature_store


# Convenience functions for common operations
async def get_features_for_inference(
    feature_service_name: str,
    entity_key: Dict[str, Any],
    feature_store: Optional[FeatureStore] = None,
) -> Optional[Dict[str, Any]]:
    """Get features for model inference (single entity)."""
    fs = feature_store or get_feature_store()
    return await fs.get_single_feature_vector(feature_service_name, entity_key)


async def get_batch_features_for_inference(
    feature_service_name: str,
    entity_keys: Dict[str, List[Any]],
    feature_store: Optional[FeatureStore] = None,
) -> Dict[str, Any]:
    """Get features for batch inference."""
    fs = feature_store or get_feature_store()
    return await fs.get_online_features(feature_service_name, entity_keys)


# Import pandas at module level for type hints
import pandas as pd