#!/usr/bin/env python
"""
Feature Store Demo Script
Demonstrates the complete Feature Store + Real-time Serving workflow.
"""
import asyncio
import logging
from datetime import datetime, timedelta
from pathlib import Path

import pandas as pd
import numpy as np

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


async def demo_feature_store_basics():
    """Demo basic feature store operations."""
    from energy_forecasting.feature_store.core import FeatureStore, FeatureStoreConfig
    from energy_forecasting.feature_store.features import FeatureView, Feature, FeatureService
    from energy_forecasting.feature_store.entities import Entity, ValueType
    
    logger.info("=" * 60)
    logger.info("DEMO: Feature Store Basics")
    logger.info("=" * 60)
    
    # Create feature store
    config = FeatureStoreConfig(
        offline_store_type="parquet",
        offline_store_path="data/feature_store/offline",
        online_store_type="memory",  # Use memory for demo
        registry_db_path="data/feature_store/registry.db",
    )
    
    fs = FeatureStore(config)
    fs.initialize()
    
    # List default feature views
    logger.info(f"Registered feature views: {len(fs.list_feature_views())}")
    for fv in fs.list_feature_views():
        logger.info(f"  - {fv.name}: {len(fv.features)} features, online={fv.online}")
    
    # List feature services
    logger.info(f"Registered feature services: {len(fs.list_feature_services())}")
    for fs_svc in fs.list_feature_services():
        logger.info(f"  - {fs_svc.name}: {fs_svc.feature_views}")
    
    # Create sample data with recent timestamps
    logger.info("\nCreating sample feature data...")
    now = datetime.now()
    timestamps = pd.date_range(now - timedelta(hours=100), periods=100, freq='1h')
    sample_df = pd.DataFrame({
        'household_id': ['household_001'] * 100,
        'timestamp': timestamps,
        'hour': timestamps.hour,
        'day_of_week': timestamps.day_of_week,
        'month': timestamps.month,
        'temp_celsius': 20 + np.random.randn(100) * 5,
        'humidity_pct': 60 + np.random.randn(100) * 10,
        'Global_active_power': 2.5 + np.random.randn(100) * 0.5,
        'Global_active_power_lag_1': np.roll(2.5 + np.random.randn(100) * 0.5, 1),
        'Global_active_power_lag_24': np.roll(2.5 + np.random.randn(100) * 0.5, 24),
        'Global_active_power_roll_24_mean': 2.5 + np.random.randn(100) * 0.3,
    })
    sample_df.loc[0, 'Global_active_power_lag_1'] = 2.4
    sample_df.loc[0, 'Global_active_power_lag_24'] = 2.3
    
    # Write to offline store
    logger.info("Writing to offline store...")
    for fv in fs.list_feature_views():
        if fv.name in ['calendar_features', 'weather_features', 'target_lag_features', 'target_rolling_features']:
            available_features = [f for f in fv.get_feature_names() if f in sample_df.columns]
            if available_features:
                fv_df = sample_df[['household_id', 'timestamp'] + available_features].copy()
                result = fs.write_feature_view(fv, fv_df, mode="overwrite")
                logger.info(f"  {fv.name}: {result['rows_written']} rows written")
    
    # Materialize to online store
    logger.info("\nMaterializing to online store...")
    if fs.materialization_engine:
        for fv in fs.list_feature_views():
            if fv.online and fv.name in ['calendar_features', 'weather_features', 'target_lag_features', 'target_rolling_features']:
                job = await fs.materialize(fv.name, triggered_by="demo")
                logger.info(f"  {fv.name}: {job.status.value}, {job.rows_processed} rows")
    
    # Retrieve features for inference
    logger.info("\nRetrieving features for inference...")
    entity_key = {
        'household_id': 'household_001',
        'timestamp': datetime(2024, 1, 1, 12, 0, 0)
    }
    
    features = await fs.get_single_feature_vector('energy_forecasting_v1', entity_key)
    if features:
        logger.info(f"Retrieved {len(features)} features:")
        for name, value in list(features.items())[:10]:
            logger.info(f"  {name}: {value}")
        logger.info(f"  ... and {len(features) - 10} more")
    
    # Batch retrieval
    logger.info("\nBatch feature retrieval...")
    entity_keys = {
        'household_id': ['household_001', 'household_001'],
        'timestamp': [datetime(2024, 1, 1, 12, 0, 0), datetime(2024, 1, 1, 13, 0, 0)]
    }
    
    batch_result = await fs.get_online_features('energy_forecasting_light', entity_keys)
    logger.info(f"Batch retrieved {len(batch_result.get('features', {}))} feature sets")
    
    await fs.async_close()
    logger.info("\nFeature store demo completed!")


async def demo_real_time_serving():
    """Demo real-time feature serving for model inference."""
    from energy_forecasting.feature_store.core import FeatureStore, FeatureStoreConfig
    from energy_forecasting.feature_store.integration import FeatureStoreIntegrator, FeatureStoreIntegrationConfig
    
    logger.info("=" * 60)
    logger.info("DEMO: Real-time Feature Serving")
    logger.info("=" * 60)
    
    # Create feature store
    config = FeatureStoreConfig(
        offline_store_type="parquet",
        offline_store_path="data/feature_store/offline",
        online_store_type="memory",
        registry_db_path="data/feature_store/registry.db",
    )
    
    fs = FeatureStore(config)
    fs.initialize()
    
    # Create integrator
    integrator = FeatureStoreIntegrator(fs, config=FeatureStoreIntegrationConfig(
        feature_service_name="energy_forecasting_realtime",  # Ultra-low latency
        serve_from_online_store=True,
        fallback_to_offline=True,
    ))
    
    # Simulate real-time inference requests
    logger.info("Simulating real-time inference requests...")
    
    for i in range(5):
        entity_key = {
            'household_id': 'household_001',
            'timestamp': datetime.now() - timedelta(hours=i)
        }
        
        # Get features for prediction (simulates what serving API does)
        start = datetime.now()
        features = await integrator.get_features_for_prediction(entity_key)
        latency = (datetime.now() - start).total_seconds() * 1000
        
        if features:
            logger.info(f"Request {i+1}: {len(features)} features retrieved in {latency:.2f}ms")
            # Show key features
            key_features = ['hour', 'day_of_week', 'temp_celsius', 'Global_active_power_lag_1', 'Global_active_power_roll_24_mean']
            for kf in key_features:
                if kf in features:
                    logger.info(f"  {kf}: {features[kf]}")
        else:
            logger.warning(f"Request {i+1}: No features found")
    
    await fs.async_close()
    logger.info("\nReal-time serving demo completed!")


async def demo_feature_store_monitoring():
    """Demo feature store monitoring and drift detection."""
    from energy_forecasting.feature_store.core import FeatureStore, FeatureStoreConfig
    from energy_forecasting.feature_store.monitoring import FeatureStoreMonitor, DriftConfig, DriftMethod
    
    logger.info("=" * 60)
    logger.info("DEMO: Feature Store Monitoring")
    logger.info("=" * 60)
    
    config = FeatureStoreConfig(
        offline_store_type="parquet",
        offline_store_path="data/feature_store/offline",
        online_store_type="memory",
        registry_db_path="data/feature_store/registry.db",
    )
    
    fs = FeatureStore(config)
    fs.initialize()
    
    # Create monitor
    drift_config = DriftConfig(
        method=DriftMethod.PSI,
        threshold=0.1,
        reference_window_days=7,
        current_window_days=1,
    )
    
    monitor = FeatureStoreMonitor(fs, drift_config)
    
    # Run drift detection
    logger.info("Running drift detection...")
    now = datetime.now()
    drift_results = await monitor.run_drift_detection(
        feature_view_name="target_lag_features",
        reference_start=now - timedelta(days=8),
        reference_end=now - timedelta(days=1),
        current_start=now - timedelta(days=1),
        current_end=now,
    )
    
    for result in drift_results[:5]:
        status = "DRIFT DETECTED" if result.drift_detected else "OK"
        logger.info(f"  {result.feature_name}: {result.method.value}={result.score:.4f} [{status}]")
    
    # Run data quality check
    logger.info("\nRunning data quality check...")
    dq = await monitor.run_data_quality_check(
        feature_view_name="target_lag_features",
        start_time=now - timedelta(days=1),
        end_time=now,
    )
    
    logger.info(f"Total rows: {dq.total_rows}")
    logger.info(f"Missing values: {sum(dq.missing_values.values())}")
    logger.info(f"Duplicates: {dq.duplicate_rows}")
    logger.info(f"Outliers: {sum(dq.outliers.values())}")
    
    # Collect full metrics
    logger.info("\nCollecting full metrics...")
    metrics = await monitor.collect_metrics()
    logger.info(f"Offline feature views: {len(metrics.offline_store)}")
    logger.info(f"Online feature views: {len(metrics.online_store)}")
    logger.info(f"Drift checks: {metrics.drift_detection.get('total_checks', 0)}")
    logger.info(f"Drift detected: {metrics.drift_detection.get('drift_detected', 0)}")
    
    await fs.async_close()
    logger.info("\nMonitoring demo completed!")


async def demo_serving_integration():
    """Demo feature store integration with serving API."""
    from energy_forecasting.feature_store.core import FeatureStore, FeatureStoreConfig
    from energy_forecasting.feature_store.integration import FeatureStoreServingMixin
    
    logger.info("=" * 60)
    logger.info("DEMO: Serving API Integration")
    logger.info("=" * 60)
    
    config = FeatureStoreConfig(
        offline_store_type="parquet",
        offline_store_path="data/feature_store/offline",
        online_store_type="memory",
        registry_db_path="data/feature_store/registry.db",
    )
    
    fs = FeatureStore(config)
    fs.initialize()
    
    # Create serving mixin
    mixin = FeatureStoreServingMixin(fs)
    
    # Simulate prediction request with partial features
    request_features = {
        'hour': 14,
        'day_of_week': 2,
        'temp_celsius': 22.5,
        'humidity_pct': 65,
    }
    
    entity_key = {
        'household_id': 'household_001',
        'timestamp': datetime(2024, 1, 15, 14, 0, 0)
    }
    
    # Enrich with feature store
    logger.info("Enriching prediction request with feature store...")
    enriched = await mixin.enrich_prediction_request(
        request_features=request_features,
        entity_key=entity_key,
        feature_service="energy_forecasting_v1",
    )
    
    logger.info(f"Original features: {len(request_features)}")
    logger.info(f"Enriched features: {len(enriched)}")
    logger.info(f"Added features: {set(enriched.keys()) - set(request_features.keys())}")
    
    # Show some enriched features
    lag_features = {k: v for k, v in enriched.items() if 'lag' in k}
    rolling_features = {k: v for k, v in enriched.items() if 'roll' in k}
    logger.info(f"Lag features: {lag_features}")
    logger.info(f"Rolling features: {rolling_features}")
    
    await fs.async_close()
    logger.info("\nServing integration demo completed!")


async def main():
    """Run all demos."""
    logger.info("Starting Feature Store + Real-time Serving Demo")
    logger.info("=" * 60)
    
    try:
        await demo_feature_store_basics()
        await demo_real_time_serving()
        await demo_feature_store_monitoring()
        await demo_serving_integration()
        
        logger.info("\n" + "=" * 60)
        logger.info("ALL DEMOS COMPLETED SUCCESSFULLY!")
        logger.info("=" * 60)
        
    except Exception as e:
        logger.error(f"Demo failed: {e}", exc_info=True)
        raise


if __name__ == "__main__":
    asyncio.run(main())