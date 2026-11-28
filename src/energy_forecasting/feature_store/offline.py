"""
Offline Feature Store for batch/historical feature storage.
Supports Parquet, Delta Lake, and other columnar formats.
"""
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Dict, List, Optional, Any, Union, Iterator
from datetime import datetime, timedelta
from pathlib import Path
import pandas as pd
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pyarrow.dataset as ds
import logging
import json
import hashlib

from energy_forecasting.feature_store.features import FeatureView, FeatureService
from energy_forecasting.feature_store.entities import Entity

logger = logging.getLogger(__name__)


@dataclass
class OfflineStoreConfig:
    """Configuration for offline store."""
    root_path: str = "data/feature_store/offline"
    format: str = "parquet"  # parquet, delta, iceberg
    partitioning: List[str] = None  # Partition columns
    compression: str = "snappy"
    max_file_size: int = 128 * 1024 * 1024  # 128MB
    
    def __post_init__(self):
        if self.partitioning is None:
            self.partitioning = ["year", "month", "day"]


class OfflineStore(ABC):
    """Abstract base class for offline feature stores."""
    
    @abstractmethod
    def write_feature_view(
        self,
        feature_view: FeatureView,
        df: pd.DataFrame,
        mode: str = "append"  # append, overwrite, upsert
    ) -> Dict[str, Any]:
        """Write feature view data to offline store."""
        pass
    
    @abstractmethod
    def read_feature_view(
        self,
        feature_view: FeatureView,
        entity_df: pd.DataFrame,
        start_time: Optional[datetime] = None,
        end_time: Optional[datetime] = None,
    ) -> pd.DataFrame:
        """Read feature view data for given entities and time range."""
        pass
    
    @abstractmethod
    def list_feature_views(self) -> List[str]:
        """List all feature views in store."""
        pass
    
    @abstractmethod
    def get_feature_view_schema(self, name: str) -> Dict[str, Any]:
        """Get schema for a feature view."""
        pass
    
    @abstractmethod
    def delete_feature_view(self, name: str) -> bool:
        """Delete a feature view."""
        pass


class ParquetOfflineStore(OfflineStore):
    """Parquet-based offline feature store with partitioning support."""
    
    def __init__(self, config: Optional[OfflineStoreConfig] = None):
        self.config = config or OfflineStoreConfig()
        self.root_path = Path(self.config.root_path)
        self.root_path.mkdir(parents=True, exist_ok=True)
        
        # Metadata directory
        self.meta_path = self.root_path / "_metadata"
        self.meta_path.mkdir(exist_ok=True)
        
        # Schema registry
        self._schema_cache: Dict[str, Dict] = {}
        self._load_metadata()
    
    def _load_metadata(self):
        """Load metadata from disk."""
        meta_file = self.meta_path / "feature_views.json"
        if meta_file.exists():
            with open(meta_file, 'r') as f:
                self._metadata = json.load(f)
        else:
            self._metadata = {}
        
        # Load schemas
        schema_dir = self.meta_path / "schemas"
        if schema_dir.exists():
            for schema_file in schema_dir.glob("*.json"):
                name = schema_file.stem
                with open(schema_file, 'r') as f:
                    self._schema_cache[name] = json.load(f)
    
    def _save_metadata(self):
        """Save metadata to disk."""
        meta_file = self.meta_path / "feature_views.json"
        with open(meta_file, 'w') as f:
            json.dump(self._metadata, f, indent=2, default=str)
        
        # Save schemas
        schema_dir = self.meta_path / "schemas"
        schema_dir.mkdir(exist_ok=True)
        for name, schema in self._schema_cache.items():
            schema_file = schema_dir / f"{name}.json"
            with open(schema_file, 'w') as f:
                json.dump(schema, f, indent=2, default=str)
    
    def _get_feature_view_path(self, name: str) -> Path:
        """Get path for feature view data."""
        return self.root_path / name
    
    def _get_partition_cols(self, feature_view: FeatureView) -> List[str]:
        """Get partition columns for a feature view."""
        if self.config.partitioning:
            return self.config.partitioning
        # Default: partition by date if timestamp entity exists
        if "timestamp" in feature_view.entities:
            return ["year", "month", "day"]
        return []
    
    def _add_partition_cols(self, df: pd.DataFrame, timestamp_col: str = "timestamp") -> pd.DataFrame:
        """Add partition columns to DataFrame."""
        df = df.copy()
        if timestamp_col in df.columns:
            ts = pd.to_datetime(df[timestamp_col])
            df["year"] = ts.dt.year
            df["month"] = ts.dt.month
            df["day"] = ts.dt.day
        return df
    
    def write_feature_view(
        self,
        feature_view: FeatureView,
        df: pd.DataFrame,
        mode: str = "append"
    ) -> Dict[str, Any]:
        """Write feature view data to Parquet files."""
        logger.info(f"Writing feature view '{feature_view.name}' with {len(df)} rows")
        
        fv_path = self._get_feature_view_path(feature_view.name)
        fv_path.mkdir(parents=True, exist_ok=True)
        
        # Add partition columns
        partition_cols = self._get_partition_cols(feature_view)
        if partition_cols and "timestamp" in df.columns:
            df = self._add_partition_cols(df)
        
        # Convert to PyArrow table
        table = pa.Table.from_pandas(df)
        
        # Write based on mode
        if mode == "overwrite":
            # Delete existing data
            if fv_path.exists():
                import shutil
                shutil.rmtree(fv_path)
                fv_path.mkdir(parents=True, exist_ok=True)
            pq.write_to_dataset(
                table,
                root_path=str(fv_path),
                partition_cols=partition_cols if partition_cols else None,
                compression=self.config.compression,
            )
        elif mode == "append":
            # Append to existing dataset
            existing_dataset = ds.dataset(str(fv_path), format="parquet") if fv_path.exists() else None
            pq.write_to_dataset(
                table,
                root_path=str(fv_path),
                partition_cols=partition_cols if partition_cols else None,
                compression=self.config.compression,
                existing_data_behavior="overwrite_or_ignore",
            )
        elif mode == "upsert":
            # For upsert, we need to merge - simplified: overwrite partitions
            pq.write_to_dataset(
                table,
                root_path=str(fv_path),
                partition_cols=partition_cols if partition_cols else None,
                compression=self.config.compression,
                existing_data_behavior="overwrite_or_ignore",
            )
        else:
            raise ValueError(f"Unknown mode: {mode}")
        
        # Update metadata
        self._metadata[feature_view.name] = {
            "name": feature_view.name,
            "entities": feature_view.entities,
            "features": feature_view.get_feature_names(),
            "updated_at": datetime.now().isoformat(),
            "row_count": len(df),
            "partition_cols": partition_cols,
            "path": str(fv_path),
            "version": feature_view.version,
            "hash": feature_view.get_hash(),
        }
        
        # Save schema
        self._schema_cache[feature_view.name] = {
            "fields": [
                {"name": col, "type": str(dtype)} 
                for col, dtype in zip(df.columns, df.dtypes)
            ],
            "feature_view": feature_view.to_dict(),
        }
        
        self._save_metadata()
        
        return {
            "status": "success",
            "feature_view": feature_view.name,
            "rows_written": len(df),
            "path": str(fv_path),
            "partitions": len(partition_cols),
        }
    
    def read_feature_view(
        self,
        feature_view: FeatureView,
        entity_df: pd.DataFrame,
        start_time: Optional[datetime] = None,
        end_time: Optional[datetime] = None,
    ) -> pd.DataFrame:
        """Read feature view data for given entities and time range."""
        fv_path = self._get_feature_view_path(feature_view.name)
        
        if not fv_path.exists():
            logger.warning(f"Feature view '{feature_view.name}' not found in offline store")
            return pd.DataFrame()
        
        # Build filter for entity_df join keys
        dataset = ds.dataset(str(fv_path), format="parquet", partitioning="hive")
        
        # Build scan filter
        filters = []
        
        # Time range filter
        if start_time and "timestamp" in entity_df.columns:
            filters.append((ds.field("timestamp") >= start_time))
        if end_time and "timestamp" in entity_df.columns:
            filters.append((ds.field("timestamp") <= end_time))
        
        # Entity filters
        for entity in feature_view.entities:
            if entity in entity_df.columns:
                unique_values = entity_df[entity].unique()
                if len(unique_values) > 0:
                    filters.append((ds.field(entity).isin(unique_values.tolist())))
        
        # Apply filters
        if filters:
            combined_filter = filters[0]
            for f in filters[1:]:
                combined_filter = combined_filter & f
            scanner = dataset.scanner(filter=combined_filter)
        else:
            scanner = dataset.scanner()
        
        # Read to pandas
        table = scanner.to_table()
        result_df = table.to_pandas()
        
        # Drop partition columns if they exist
        partition_cols = self._get_partition_cols(feature_view)
        result_df = result_df.drop(columns=[c for c in partition_cols if c in result_df.columns], errors='ignore')
        
        logger.info(f"Read {len(result_df)} rows from feature view '{feature_view.name}'")
        return result_df
    
    def read_feature_view_range(
        self,
        feature_view: FeatureView,
        start_time: datetime,
        end_time: datetime,
        entities: Optional[Dict[str, List]] = None,
    ) -> pd.DataFrame:
        """Read feature view for time range and optional entity filters."""
        fv_path = self._get_feature_view_path(feature_view.name)
        
        if not fv_path.exists():
            return pd.DataFrame()
        
        dataset = ds.dataset(str(fv_path), format="parquet", partitioning="hive")
        
        filters = [
            (ds.field("timestamp") >= start_time),
            (ds.field("timestamp") <= end_time),
        ]
        
        if entities:
            for entity_name, values in entities.items():
                if values:
                    filters.append((ds.field(entity_name).isin(values)))
        
        combined_filter = filters[0]
        for f in filters[1:]:
            combined_filter = combined_filter & f
        
        scanner = dataset.scanner(filter=combined_filter)
        table = scanner.to_table()
        result_df = table.to_pandas()
        
        # Drop partition columns
        partition_cols = self._get_partition_cols(feature_view)
        result_df = result_df.drop(columns=[c for c in partition_cols if c in result_df.columns], errors='ignore')
        
        return result_df
    
    def list_feature_views(self) -> List[str]:
        """List all feature views in store."""
        return list(self._metadata.keys())
    
    def get_feature_view_schema(self, name: str) -> Dict[str, Any]:
        """Get schema for a feature view."""
        return self._schema_cache.get(name, {})
    
    def get_feature_view_metadata(self, name: str) -> Dict[str, Any]:
        """Get metadata for a feature view."""
        return self._metadata.get(name, {})
    
    def delete_feature_view(self, name: str) -> bool:
        """Delete a feature view from offline store."""
        fv_path = self._get_feature_view_path(name)
        
        if fv_path.exists():
            import shutil
            shutil.rmtree(fv_path)
        
        if name in self._metadata:
            del self._metadata[name]
        
        if name in self._schema_cache:
            del self._schema_cache[name]
        
        # Delete schema file
        schema_file = self.meta_path / "schemas" / f"{name}.json"
        if schema_file.exists():
            schema_file.unlink()
        
        self._save_metadata()
        logger.info(f"Deleted feature view '{name}'")
        return True
    
    def get_statistics(self, name: str) -> Dict[str, Any]:
        """Get statistics for a feature view."""
        meta = self._metadata.get(name, {})
        fv_path = self._get_feature_view_path(name)
        
        if not fv_path.exists():
            return {"exists": False}
        
        dataset = ds.dataset(str(fv_path), format="parquet")
        
        # Count files and total size
        files = list(fv_path.rglob("*.parquet"))
        total_size = sum(f.stat().st_size for f in files)
        
        return {
            "exists": True,
            "row_count": meta.get("row_count", 0),
            "file_count": len(files),
            "total_size_mb": total_size / (1024 * 1024),
            "updated_at": meta.get("updated_at"),
            "version": meta.get("version", 1),
            "hash": meta.get("hash"),
            "partition_cols": meta.get("partition_cols", []),
        }


class DeltaLakeOfflineStore(OfflineStore):
    """Delta Lake based offline store (placeholder for future implementation)."""
    
    def __init__(self, config: Optional[OfflineStoreConfig] = None):
        self.config = config or OfflineStoreConfig()
        self.root_path = Path(self.config.root_path)
        self.root_path.mkdir(parents=True, exist_ok=True)
        logger.warning("DeltaLakeOfflineStore is a placeholder - not fully implemented")
    
    def write_feature_view(self, feature_view: FeatureView, df: pd.DataFrame, mode: str = "append") -> Dict[str, Any]:
        raise NotImplementedError("Delta Lake support not yet implemented")
    
    def read_feature_view(self, feature_view: FeatureView, entity_df: pd.DataFrame, 
                         start_time: Optional[datetime] = None, end_time: Optional[datetime] = None) -> pd.DataFrame:
        raise NotImplementedError("Delta Lake support not yet implemented")
    
    def list_feature_views(self) -> List[str]:
        return []
    
    def get_feature_view_schema(self, name: str) -> Dict[str, Any]:
        return {}
    
    def delete_feature_view(self, name: str) -> bool:
        return False


# Factory function
def create_offline_store(store_type: str = "parquet", **kwargs) -> OfflineStore:
    """Create offline store instance."""
    config = OfflineStoreConfig(**kwargs)
    
    if store_type == "parquet":
        return ParquetOfflineStore(config)
    elif store_type == "delta":
        return DeltaLakeOfflineStore(config)
    else:
        raise ValueError(f"Unknown offline store type: {store_type}")