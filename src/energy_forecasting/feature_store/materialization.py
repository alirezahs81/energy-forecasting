"""
Materialization Engine for moving features from offline to online store.
Supports incremental, full, and streaming materialization.
"""
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Any, Callable, AsyncGenerator
from datetime import datetime, timedelta
from enum import Enum
import asyncio
import logging
import uuid
from concurrent.futures import ThreadPoolExecutor

import pandas as pd
import numpy as np

from energy_forecasting.feature_store.offline import OfflineStore, ParquetOfflineStore
from energy_forecasting.feature_store.online import OnlineStore, RedisOnlineStore, MemoryOnlineStore
from energy_forecasting.feature_store.registry import FeatureRegistry, get_registry
from energy_forecasting.feature_store.features import FeatureView

logger = logging.getLogger(__name__)


class MaterializationMode(Enum):
    """Materialization modes."""
    FULL = "full"           # Full refresh of all data
    INCREMENTAL = "incremental"  # Only new/changed data
    STREAMING = "streaming"      # Continuous streaming


class MaterializationStatus(Enum):
    """Materialization job status."""
    PENDING = "pending"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"


@dataclass
class MaterializationConfig:
    """Configuration for materialization engine."""
    # Batch processing
    batch_size: int = 10000
    max_parallel_jobs: int = 4
    
    # Incremental processing
    incremental_lookback_hours: int = 2  # How far back to check for updates
    watermark_column: str = "timestamp"
    
    # Scheduling
    schedule_interval_minutes: int = 15
    enable_scheduling: bool = True
    
    # Monitoring
    enable_metrics: bool = True
    metrics_port: int = 9091
    
    # Error handling
    max_retries: int = 3
    retry_delay_seconds: int = 60
    continue_on_error: bool = False


@dataclass
class MaterializationJob:
    """Materialization job definition."""
    id: str
    feature_view_name: str
    mode: MaterializationMode
    status: MaterializationStatus = MaterializationStatus.PENDING
    start_time: Optional[datetime] = None
    end_time: Optional[datetime] = None
    rows_processed: int = 0
    error_message: Optional[str] = None
    config: Dict[str, Any] = field(default_factory=dict)
    triggered_by: str = "manual"
    progress: float = 0.0


class MaterializationEngine:
    """
    Engine for materializing features from offline to online store.
    Supports full, incremental, and streaming materialization.
    """
    
    def __init__(
        self,
        offline_store: Optional[OfflineStore] = None,
        online_store: Optional[OnlineStore] = None,
        registry: Optional[FeatureRegistry] = None,
        config: Optional[MaterializationConfig] = None,
    ):
        self.offline_store = offline_store or ParquetOfflineStore()
        self.online_store = online_store or MemoryOnlineStore()
        self.registry = registry or get_registry()
        self.config = config or MaterializationConfig()
        
        self._jobs: Dict[str, MaterializationJob] = {}
        self._running = False
        self._scheduler_task: Optional[asyncio.Task] = None
        self._executor = ThreadPoolExecutor(max_workers=self.config.max_parallel_jobs)
    
    async def materialize_feature_view(
        self,
        feature_view_name: str,
        mode: MaterializationMode = MaterializationMode.INCREMENTAL,
        start_time: Optional[datetime] = None,
        end_time: Optional[datetime] = None,
        entity_filters: Optional[Dict[str, List]] = None,
        triggered_by: str = "manual",
    ) -> MaterializationJob:
        """
        Materialize a feature view from offline to online store.
        """
        # Get feature view from registry
        feature_view = self.registry.get_feature_view(feature_view_name)
        if not feature_view:
            raise ValueError(f"Feature view '{feature_view_name}' not found in registry")
        
        if not feature_view.online:
            logger.info(f"Feature view '{feature_view_name}' is not configured for online serving")
            return MaterializationJob(
                id=str(uuid.uuid4()),
                feature_view_name=feature_view_name,
                mode=mode,
                status=MaterializationStatus.COMPLETED,
                error_message="Feature view not configured for online serving",
            )
        
        # Create job
        job = MaterializationJob(
            id=str(uuid.uuid4()),
            feature_view_name=feature_view_name,
            mode=mode,
            status=MaterializationStatus.RUNNING,
            start_time=datetime.now(),
            triggered_by=triggered_by,
        )
        self._jobs[job.id] = job
        
        # Record in registry
        self.registry.record_materialization_job(
            feature_view_name=feature_view_name,
            status=MaterializationStatus.RUNNING.value,
            triggered_by=triggered_by,
        )
        
        try:
            if mode == MaterializationMode.FULL:
                await self._materialize_full(feature_view, job, entity_filters)
            elif mode == MaterializationMode.INCREMENTAL:
                await self._materialize_incremental(feature_view, job, start_time, end_time, entity_filters)
            elif mode == MaterializationMode.STREAMING:
                await self._materialize_streaming(feature_view, job)
            else:
                raise ValueError(f"Unknown materialization mode: {mode}")
            
            job.status = MaterializationStatus.COMPLETED
            job.end_time = datetime.now()
            job.progress = 1.0
            
            self.registry.complete_materialization_job(
                job_id=0,  # We don't have the registry job ID here
                status=MaterializationStatus.COMPLETED.value,
                rows_processed=job.rows_processed,
            )
            
            logger.info(f"Materialization completed for '{feature_view_name}': {job.rows_processed} rows")
            
        except Exception as e:
            job.status = MaterializationStatus.FAILED
            job.end_time = datetime.now()
            job.error_message = str(e)
            
            self.registry.complete_materialization_job(
                job_id=0,
                status=MaterializationStatus.FAILED.value,
                rows_processed=job.rows_processed,
                error_message=str(e),
            )
            
            logger.error(f"Materialization failed for '{feature_view_name}': {e}")
            if not self.config.continue_on_error:
                raise
        
        return job
    
    async def _materialize_full(
        self,
        feature_view: FeatureView,
        job: MaterializationJob,
        entity_filters: Optional[Dict[str, List]] = None,
    ):
        """Full materialization - read all data from offline store."""
        logger.info(f"Starting full materialization for '{feature_view.name}'")
        
        # Read all data from offline store
        # We need to read in batches to avoid memory issues
        batch_size = self.config.batch_size
        
        # Get total row count estimate (simplified)
        total_rows = 0
        
        # For full materialization, we read the entire feature view
        # This is a simplified implementation - in production, you'd use a cursor
        # Read all data (this could be large!)
        # We'll read by time partitions if available
        
        # Get entity dataframe - for full materialization, we need all entities
        # This is a placeholder - in reality you'd have an entity table
        # For now, we read all data and extract unique entities
        
        # Since we don't have a direct "read all" method, we'll use a wide time range
        # In production, you'd implement a proper full scan
        start_time = datetime(2000, 1, 1)
        end_time = datetime.now() + timedelta(days=1)
        
        df = self.offline_store.read_feature_view_range(
            feature_view=feature_view,
            start_time=start_time,
            end_time=end_time,
            entities=entity_filters,
        )
        
        if df.empty:
            logger.warning(f"No data found for feature view '{feature_view.name}'")
            return
        
        total_rows = len(df)
        job.rows_processed = total_rows
        
        # Write to online store in batches
        await self._write_batches_to_online(feature_view, df, batch_size, job)
    
    async def _materialize_incremental(
        self,
        feature_view: FeatureView,
        job: MaterializationJob,
        start_time: Optional[datetime] = None,
        end_time: Optional[datetime] = None,
        entity_filters: Optional[Dict[str, List]] = None,
    ):
        """Incremental materialization - only new/changed data."""
        logger.info(f"Starting incremental materialization for '{feature_view.name}'")
        
        # Determine time range
        if end_time is None:
            end_time = datetime.now()
        
        if start_time is None:
            # Look back from last materialization or config
            lookback = timedelta(hours=self.config.incremental_lookback_hours)
            start_time = end_time - lookback
        
        logger.info(f"Incremental time range: {start_time} to {end_time}")
        
        # Read incremental data
        df = self.offline_store.read_feature_view_range(
            feature_view=feature_view,
            start_time=start_time,
            end_time=end_time,
            entities=entity_filters,
        )
        
        if df.empty:
            logger.info(f"No new data for feature view '{feature_view.name}'")
            return
        
        job.rows_processed = len(df)
        
        # Write to online store in batches
        batch_size = self.config.batch_size
        await self._write_batches_to_online(feature_view, df, batch_size, job)
    
    async def _materialize_streaming(
        self,
        feature_view: FeatureView,
        job: MaterializationJob,
    ):
        """Streaming materialization - continuous updates."""
        logger.info(f"Starting streaming materialization for '{feature_view.name}'")
        
        # This would typically connect to a message queue (Kafka, etc.)
        # For now, we'll run periodic incremental materialization
        interval = self.config.schedule_interval_minutes * 60
        
        while self._running:
            try:
                await self._materialize_incremental(
                    feature_view=feature_view,
                    job=job,
                    start_time=datetime.now() - timedelta(minutes=self.config.schedule_interval_minutes + 1),
                    end_time=datetime.now(),
                )
            except Exception as e:
                logger.error(f"Streaming materialization error: {e}")
            
            await asyncio.sleep(interval)
    
    async def _write_batches_to_online(
        self,
        feature_view: FeatureView,
        df: pd.DataFrame,
        batch_size: int,
        job: MaterializationJob,
    ):
        """Write DataFrame to online store in batches."""
        total_rows = len(df)
        num_batches = (total_rows + batch_size - 1) // batch_size
        
        for batch_idx in range(num_batches):
            start_idx = batch_idx * batch_size
            end_idx = min(start_idx + batch_size, total_rows)
            batch_df = df.iloc[start_idx:end_idx]
            
            # Prepare entity keys and features
            entity_keys = {}
            for entity in feature_view.entities:
                if entity in batch_df.columns:
                    entity_keys[entity] = batch_df[entity].tolist()
                else:
                    logger.warning(f"Entity column '{entity}' not found in data")
                    entity_keys[entity] = [None] * len(batch_df)
            
            feature_names = feature_view.get_feature_names()
            features = {}
            for feat_name in feature_names:
                if feat_name in batch_df.columns:
                    features[feat_name] = batch_df[feat_name].tolist()
                else:
                    logger.warning(f"Feature column '{feat_name}' not found in data")
                    features[feat_name] = [None] * len(batch_df)
            
            # Get timestamps if available
            timestamps = None
            if "timestamp" in batch_df.columns:
                timestamps = batch_df["timestamp"].tolist()
            
            # Write batch to online store
            result = await self.online_store.write_features(
                feature_view=feature_view.name,
                entity_keys=entity_keys,
                features=features,
                timestamps=timestamps,
                ttl=int(feature_view.ttl.total_seconds()) if feature_view.ttl else None,
            )
            
            # Update progress
            job.rows_processed += result.get("entities_written", 0)
            job.progress = (batch_idx + 1) / num_batches
            
            # Small delay to avoid overwhelming the online store
            await asyncio.sleep(0.01)
    
    async def materialize_feature_service(
        self,
        feature_service_name: str,
        mode: MaterializationMode = MaterializationMode.INCREMENTAL,
        **kwargs,
    ) -> List[MaterializationJob]:
        """Materialize all feature views in a feature service."""
        feature_service = self.registry.get_feature_service(feature_service_name)
        if not feature_service:
            raise ValueError(f"Feature service '{feature_service_name}' not found")
        
        jobs = []
        for fv_name in feature_service.feature_views:
            job = await self.materialize_feature_view(fv_name, mode, **kwargs)
            jobs.append(job)
        
        return jobs
    
    async def start_scheduler(self):
        """Start the periodic materialization scheduler."""
        if self._running:
            return
        
        self._running = True
        self._scheduler_task = asyncio.create_task(self._scheduler_loop())
        logger.info("Materialization scheduler started")
    
    async def stop_scheduler(self):
        """Stop the periodic materialization scheduler."""
        self._running = False
        if self._scheduler_task:
            self._scheduler_task.cancel()
            try:
                await self._scheduler_task
            except asyncio.CancelledError:
                pass
        logger.info("Materialization scheduler stopped")
    
    async def _scheduler_loop(self):
        """Main scheduler loop."""
        while self._running:
            try:
                # Get all feature views that are online
                for fv in self.registry.list_feature_views():
                    if fv.online:
                        await self.materialize_feature_view(
                            feature_view_name=fv.name,
                            mode=MaterializationMode.INCREMENTAL,
                            triggered_by="scheduler",
                        )
            except Exception as e:
                logger.error(f"Scheduler error: {e}")
            
            await asyncio.sleep(self.config.schedule_interval_minutes * 60)
    
    def get_job_status(self, job_id: str) -> Optional[MaterializationJob]:
        """Get status of a materialization job."""
        return self._jobs.get(job_id)
    
    def list_jobs(
        self,
        feature_view_name: Optional[str] = None,
        status: Optional[MaterializationStatus] = None,
        limit: int = 100,
    ) -> List[MaterializationJob]:
        """List materialization jobs."""
        jobs = list(self._jobs.values())
        
        if feature_view_name:
            jobs = [j for j in jobs if j.feature_view_name == feature_view_name]
        
        if status:
            jobs = [j for j in jobs if j.status == status]
        
        # Sort by start time descending
        jobs.sort(key=lambda j: j.start_time or datetime.min, reverse=True)
        
        return jobs[:limit]
    
    async def close(self):
        """Close the engine."""
        await self.stop_scheduler()
        self._executor.shutdown(wait=True)
        if hasattr(self.online_store, 'close'):
            await self.online_store.close()


class AsyncMaterializationEngine:
    """
    Async wrapper for materialization engine with better concurrency control.
    """
    
    def __init__(self, engine: MaterializationEngine):
        self.engine = engine
        self._semaphore = asyncio.Semaphore(engine.config.max_parallel_jobs)
    
    async def materialize_with_concurrency_control(
        self,
        feature_view_name: str,
        mode: MaterializationMode = MaterializationMode.INCREMENTAL,
        **kwargs,
    ) -> MaterializationJob:
        """Materialize with concurrency control."""
        async with self._semaphore:
            return await self.engine.materialize_feature_view(
                feature_view_name, mode, **kwargs
            )
    
    async def materialize_multiple(
        self,
        feature_view_names: List[str],
        mode: MaterializationMode = MaterializationMode.INCREMENTAL,
        **kwargs,
    ) -> List[MaterializationJob]:
        """Materialize multiple feature views concurrently."""
        tasks = [
            self.materialize_with_concurrency_control(fv_name, mode, **kwargs)
            for fv_name in feature_view_names
        ]
        return await asyncio.gather(*tasks, return_exceptions=True)


# Convenience functions
async def create_materialization_engine(
    offline_store_type: str = "parquet",
    online_store_type: str = "memory",
    registry_db: str = "data/feature_store/registry.db",
    **kwargs,
) -> MaterializationEngine:
    """Create a materialization engine with default stores."""
    from energy_forecasting.feature_store.offline import create_offline_store
    from energy_forecasting.feature_store.online import create_online_store
    from energy_forecasting.feature_store.registry import FeatureRegistry
    
    offline_store = create_offline_store(offline_store_type, **kwargs)
    online_store = create_online_store(online_store_type, **kwargs)
    registry = FeatureRegistry(registry_db)
    
    config = MaterializationConfig(**kwargs)
    
    return MaterializationEngine(
        offline_store=offline_store,
        online_store=online_store,
        registry=registry,
        config=config,
    )