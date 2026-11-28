"""
Feature Store for Energy Forecasting System.
Provides offline/online feature storage, versioning, and real-time serving.
"""
from energy_forecasting.feature_store.core import FeatureStore
from energy_forecasting.feature_store.entities import Entity, EntityRegistry
from energy_forecasting.feature_store.features import Feature, FeatureView, FeatureService
from energy_forecasting.feature_store.offline import OfflineStore, ParquetOfflineStore
from energy_forecasting.feature_store.online import OnlineStore, RedisOnlineStore, MemoryOnlineStore
from energy_forecasting.feature_store.registry import FeatureRegistry
from energy_forecasting.feature_store.materialization import MaterializationEngine

__all__ = [
    "FeatureStore",
    "Entity",
    "EntityRegistry",
    "Feature",
    "FeatureView", 
    "FeatureService",
    "OfflineStore",
    "ParquetOfflineStore",
    "OnlineStore",
    "RedisOnlineStore",
    "MemoryOnlineStore",
    "FeatureRegistry",
    "MaterializationEngine",
]

__version__ = "1.0.0"