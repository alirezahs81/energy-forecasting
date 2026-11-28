"""
Integration module for connecting Feature Store with existing feature engineering pipeline and serving.
"""
from dataclasses import dataclass
from typing import Dict, List, Optional, Any, Union
from datetime import datetime, timedelta
from pathlib import Path
import asyncio
import logging
import pandas as pd
import numpy as np

from energy_forecasting.feature_store.core import FeatureStore, get_feature_store, FeatureStoreConfig
from energy_forecasting.feature_store.features import FeatureView, FeatureService
from energy_forecasting.data.features import FeatureEngineer, create_features_pipeline
from energy_forecasting.config import get_config

logger = logging.getLogger(__name__)


@dataclass
class FeatureStoreIntegrationConfig:
    """Configuration for feature store integration."""
    # Feature engineering
    use_feature_store: bool = True
    feature_service_name: str = "energy_forecasting_v1"
    materialize_after_engineering: bool = True
    
    # Online serving
    serve_from_online_store: bool = True
    fallback_to_offline: bool = True
    
    # Caching
    cache_feature_vectors: bool = True
    cache_ttl_seconds: int = 300


class FeatureStoreIntegrator:
    """
    Integrates the feature store with the existing feature engineering pipeline.
    """
    
    def __init__(
        self,
        feature_store: Optional[FeatureStore] = None,
        feature_engineer: Optional[FeatureEngineer] = None,
        config: Optional[FeatureStoreIntegrationConfig] = None,
    ):
        self.fs = feature_store or get_feature_store()
        self.feature_engineer = feature_engineer or FeatureEngineer()
        self.config = config or FeatureStoreIntegrationConfig()
    
    def engineer_and_store_features(
        self,
        train: pd.DataFrame,
        val: pd.DataFrame,
        test: pd.DataFrame,
        target_col: str,
        weather: Optional[Dict[str, pd.DataFrame]] = None,
        materialize: bool = None,
    ) -> Dict[str, pd.DataFrame]:
        """
        Run feature engineering pipeline and store results in feature store.
        """
        logger.info("Running feature engineering pipeline...")
        
        # Create features using existing pipeline
        features_dict = create_features_pipeline(
            train=train,
            val=val,
            test=test,
            target_col=target_col,
            weather=weather,
            config=get_config().data.features if hasattr(get_config(), 'data') else None,
        )
        
        # Store each split in offline store
        if self.config.use_feature_store:
            for split_name, split_df in features_dict.items():
                self._store_features_in_offline(split_name, split_df, target_col)
        
        # Materialize to online store if enabled
        if materialize or (materialize is None and self.config.materialize_after_engineering):
            asyncio.run(self._materialize_all())
        
        return features_dict
    
    def _store_features_in_offline(
        self,
        split_name: str,
        df: pd.DataFrame,
        target_col: str,
    ):
        """Store engineered features in offline feature store."""
        # Get feature views
        feature_views = self.fs.list_feature_views()
        
        for fv in feature_views:
            # Filter dataframe to feature view columns
            fv_features = fv.get_feature_names()
            available_features = [f for f in fv_features if f in df.columns]
            
            if not available_features:
                continue
            
            # Prepare entity columns
            entity_cols = {}
            for entity in fv.entities:
                if entity in df.columns:
                    entity_cols[entity] = df[entity]
                elif entity == "timestamp":
                    entity_cols[entity] = df.index
                else:
                    logger.warning(f"Entity column '{entity}' not found in {split_name}")
                    continue
            
            # Create feature view dataframe
            fv_df = pd.DataFrame(entity_cols)
            for feat in available_features:
                fv_df[feat] = df[feat]
            
            # Add target column for reference
            if target_col in df.columns:
                fv_df[target_col] = df[target_col]
            
            # Write to offline store
            try:
                self.fs.write_feature_view(fv, fv_df, mode="append")
                logger.info(f"Stored {len(fv_df)} rows for feature view '{fv.name}' ({split_name})")
            except Exception as e:
                logger.error(f"Failed to store feature view '{fv.name}': {e}")
    
    async def _materialize_all(self):
        """Materialize all online feature views."""
        if not self.fs.materialization_engine:
            logger.warning("Materialization engine not available")
            return
        
        for fv in self.fs.list_feature_views():
            if fv.online:
                try:
                    await self.fs.materialize(fv.name, triggered_by="feature_engineering")
                except Exception as e:
                    logger.error(f"Failed to materialize '{fv.name}': {e}")
    
    # Online feature retrieval for inference
    async def get_features_for_prediction(
        self,
        entity_key: Dict[str, Any],
        feature_service_name: str = None,
    ) -> Optional[Dict[str, Any]]:
        """
        Get features for a single prediction request.
        Uses online store for low-latency serving.
        """
        fs_name = feature_service_name or self.config.feature_service_name
        
        if self.config.serve_from_online_store:
            try:
                features = await self.fs.get_single_feature_vector(fs_name, entity_key)
                if features:
                    logger.debug(f"Retrieved features from online store for {entity_key}")
                    return features
            except Exception as e:
                logger.warning(f"Online store retrieval failed: {e}")
        
        # Fallback to offline store
        if self.config.fallback_to_offline:
            logger.info("Falling back to offline store")
            return await self._get_features_from_offline(fs_name, entity_key)
        
        return None
    
    async def get_batch_features_for_prediction(
        self,
        entity_keys: Dict[str, List[Any]],
        feature_service_name: str = None,
    ) -> Dict[str, Any]:
        """Get features for batch prediction."""
        fs_name = feature_service_name or self.config.feature_service_name
        
        if self.config.serve_from_online_store:
            try:
                return await self.fs.get_online_features(fs_name, entity_keys)
            except Exception as e:
                logger.warning(f"Online store batch retrieval failed: {e}")
        
        if self.config.fallback_to_offline:
            return await self._get_batch_features_from_offline(fs_name, entity_keys)
        
        return {"features": {}}
    
    async def _get_features_from_offline(
        self,
        feature_service_name: str,
        entity_key: Dict[str, Any],
    ) -> Optional[Dict[str, Any]]:
        """Fallback: get features from offline store."""
        feature_service = self.fs.get_feature_service(feature_service_name)
        if not feature_service:
            return None
        
        all_features = {}
        for fv_name in feature_service.feature_views:
            fv = self.fs.get_feature_view(fv_name)
            if not fv:
                continue
            
            # Create entity dataframe
            entity_df = pd.DataFrame([entity_key])
            
            # Read from offline store
            try:
                df = self.fs.read_feature_view(fv_name, entity_df)
                if not df.empty:
                    # Get latest row
                    latest = df.iloc[-1]
                    for feat in fv.get_feature_names():
                        if feat in latest:
                            all_features[feat] = latest[feat]
            except Exception as e:
                logger.error(f"Offline retrieval failed for {fv_name}: {e}")
        
        return all_features if all_features else None
    
    async def _get_batch_features_from_offline(
        self,
        feature_service_name: str,
        entity_keys: Dict[str, List[Any]],
    ) -> Dict[str, Any]:
        """Fallback: get batch features from offline store."""
        feature_service = self.fs.get_feature_service(feature_service_name)
        if not feature_service:
            return {"features": {}}
        
        all_features = {}
        for fv_name in feature_service.feature_views:
            fv = self.fs.get_feature_view(fv_name)
            if not fv:
                continue
            
            try:
                entity_df = pd.DataFrame(entity_keys)
                df = self.fs.read_feature_view(fv_name, entity_df)
                if not df.empty:
                    for feat in fv.get_feature_names():
                        if feat in df.columns:
                            if feat not in all_features:
                                all_features[feat] = []
                            all_features[feat].extend(df[feat].tolist())
            except Exception as e:
                logger.error(f"Offline batch retrieval failed for {fv_name}: {e}")
        
        return {"features": all_features}
    
    # Feature store management
    def register_custom_feature_view(self, feature_view: FeatureView) -> None:
        """Register a custom feature view."""
        self.fs.register_feature_view(feature_view)
        
        # Update feature service if needed
        feature_service = self.fs.get_feature_service(self.config.feature_service_name)
        if feature_service and feature_view.name not in feature_service.feature_views:
            feature_service.feature_views.append(feature_view.name)
            self.fs.register_feature_service(feature_service)
    
    def get_feature_importance_from_store(self, model_name: str) -> Optional[Dict[str, float]]:
        """Retrieve feature importance from feature store metadata."""
        # This would be stored during model training
        # Placeholder for future implementation
        return None
    
    async def refresh_online_features(self, feature_view_names: List[str] = None):
        """Refresh online features for specified views."""
        if not self.fs.materialization_engine:
            logger.warning("Materialization engine not available")
            return
        
        if feature_view_names is None:
            feature_view_names = [fv.name for fv in self.fs.list_feature_views() if fv.online]
        
        for fv_name in feature_view_names:
            try:
                await self.fs.materialize(fv_name, triggered_by="manual_refresh")
            except Exception as e:
                logger.error(f"Failed to refresh '{fv_name}': {e}")


# Integration with existing serving API
class FeatureStoreServingMixin:
    """
    Mixin to add feature store capabilities to the existing FastAPI serving.
    """
    
    def __init__(self, feature_store: Optional[FeatureStore] = None, integrator: Optional[FeatureStoreIntegrator] = None):
        self.fs = feature_store or get_feature_store()
        self.integrator = integrator or FeatureStoreIntegrator(self.fs)
    
    async def get_features_from_store(
        self,
        feature_service: str,
        entity_key: Dict[str, Any],
    ) -> Optional[Dict[str, Any]]:
        """Get features from feature store for serving."""
        return await self.integrator.get_features_for_prediction(entity_key, feature_service)
    
    async def enrich_prediction_request(
        self,
        request_features: Dict[str, Any],
        entity_key: Dict[str, Any],
        feature_service: str = "energy_forecasting_v1",
    ) -> Dict[str, Any]:
        """
        Enrich prediction request with features from feature store.
        Combines request features with stored features.
        """
        # Get stored features
        stored_features = await self.get_features_from_store(feature_service, entity_key)
        
        if stored_features:
            # Merge: request features take precedence
            enriched = {**stored_features, **request_features}
            return enriched
        
        return request_features


# Utility functions for pipeline integration
def create_feature_store_pipeline(config: Optional[FeatureStoreConfig] = None) -> FeatureStoreIntegrator:
    """Create a feature store integrator for pipeline use."""
    fs = FeatureStore(config)
    fs.initialize()
    return FeatureStoreIntegrator(fs)


async def materialize_features_for_serving(
    feature_service: str = "energy_forecasting_v1",
    config: Optional[FeatureStoreConfig] = None,
):
    """Materialize features for a feature service (for serving)."""
    fs = FeatureStore(config)
    fs.initialize()
    await fs.materialize_feature_service(feature_service, triggered_by="serving_prep")
    return fs


# Backfill utility
async def backfill_feature_store(
    start_date: datetime,
    end_date: datetime,
    config: Optional[FeatureStoreConfig] = None,
):
    """Backfill feature store with historical data."""
    from energy_forecasting.data.loader import load_data
    from energy_forecasting.data.features import FeatureEngineer
    from energy_forecasting.data.weather import WeatherFetcher
    
    fs = FeatureStore(config)
    fs.initialize()
    integrator = FeatureStoreIntegrator(fs)
    
    logger.info(f"Backfilling feature store from {start_date} to {end_date}")
    
    # Load raw data
    train, val, test = load_data()
    
    # Filter by date range
    all_data = pd.concat([train, val, test])
    all_data = all_data[start_date:end_date]
    
    # Re-split
    train_data = all_data[all_data.index <= "2009-12-31"]
    val_data = all_data[(all_data.index >= "2010-01-01") & (all_data.index <= "2010-06-30")]
    test_data = all_data[all_data.index >= "2010-07-01"]
    
    # Fetch weather
    weather_fetcher = WeatherFetcher()
    weather = {}
    for split_name, split_df in [("train", train_data), ("val", val_data), ("test", test_data)]:
        if len(split_df) > 0:
            weather[split_name] = await weather_fetcher.fetch_weather_for_period(
                split_df.index.min(), split_df.index.max()
            )
    
    # Engineer and store
    integrator.engineer_and_store_features(
        train=train_data,
        val=val_data,
        test=test_data,
        target_col="Global_active_power",
        weather=weather,
        materialize=True,
    )
    
    logger.info("Backfill completed")


# Export
__all__ = [
    "FeatureStoreIntegrator",
    "FeatureStoreIntegrationConfig",
    "FeatureStoreServingMixin",
    "create_feature_store_pipeline",
    "materialize_features_for_serving",
    "backfill_feature_store",
]