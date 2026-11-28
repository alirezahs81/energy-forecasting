"""
Online Feature Store for real-time feature serving.
Supports Redis, in-memory, and other low-latency backends.
"""
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Any, Union, Tuple
from datetime import datetime, timedelta
from pathlib import Path
import json
import logging
import time
import asyncio
from concurrent.futures import ThreadPoolExecutor

import redis
import numpy as np
import pandas as pd

from energy_forecasting.feature_store.features import FeatureView

logger = logging.getLogger(__name__)


@dataclass
class OnlineStoreConfig:
    """Configuration for online store."""
    # Redis configuration
    redis_host: str = "localhost"
    redis_port: int = 6379
    redis_db: int = 0
    redis_password: Optional[str] = None
    redis_ssl: bool = False
    redis_max_connections: int = 50
    redis_socket_timeout: float = 5.0
    redis_socket_connect_timeout: float = 5.0
    
    # Memory store configuration
    memory_max_size: int = 100000  # Max entries per feature view
    memory_ttl: int = 3600  # Default TTL in seconds
    
    # General
    default_ttl: int = 3600  # Default TTL for feature values
    key_prefix: str = "fs:"  # Prefix for all keys
    enable_compression: bool = True
    batch_size: int = 1000  # Batch size for bulk operations


class OnlineStore(ABC):
    """Abstract base class for online feature stores."""
    
    @abstractmethod
    async def write_features(
        self,
        feature_view: str,
        entity_keys: Dict[str, List[Any]],
        features: Dict[str, List[Any]],
        timestamps: Optional[List[datetime]] = None,
        ttl: Optional[int] = None
    ) -> Dict[str, Any]:
        """Write feature values for entities."""
        pass
    
    @abstractmethod
    async def read_features(
        self,
        feature_view: str,
        entity_keys: Dict[str, List[Any]],
        feature_names: Optional[List[str]] = None,
    ) -> Dict[str, List[Any]]:
        """Read feature values for entities."""
        pass
    
    @abstractmethod
    async def get_feature_vector(
        self,
        feature_view: str,
        entity_key: Dict[str, Any],
        feature_names: Optional[List[str]] = None,
    ) -> Optional[Dict[str, Any]]:
        """Get feature vector for a single entity."""
        pass
    
    @abstractmethod
    async def delete_features(
        self,
        feature_view: str,
        entity_keys: Dict[str, List[Any]],
    ) -> int:
        """Delete feature values for entities."""
        pass
    
    @abstractmethod
    async def feature_view_exists(self, feature_view: str) -> bool:
        """Check if feature view exists in online store."""
        pass
    
    @abstractmethod
    async def get_stats(self, feature_view: str) -> Dict[str, Any]:
        """Get statistics for a feature view."""
        pass
    
    @abstractmethod
    async def close(self):
        """Close connections."""
        pass


class RedisOnlineStore(OnlineStore):
    """Redis-based online feature store for low-latency serving."""
    
    def __init__(self, config: Optional[OnlineStoreConfig] = None):
        self.config = config or OnlineStoreConfig()
        self._pool: Optional[redis.ConnectionPool] = None
        self._client: Optional[redis.Redis] = None
        self._executor = ThreadPoolExecutor(max_workers=4)
    
    async def _get_client(self) -> redis.Redis:
        """Get or create Redis client."""
        if self._client is None:
            self._pool = redis.ConnectionPool(
                host=self.config.redis_host,
                port=self.config.redis_port,
                db=self.config.redis_db,
                password=self.config.redis_password,
                ssl=self.config.redis_ssl,
                max_connections=self.config.redis_max_connections,
                socket_timeout=self.config.redis_socket_timeout,
                socket_connect_timeout=self.config.redis_socket_connect_timeout,
                decode_responses=False,  # We handle encoding ourselves
            )
            self._client = redis.Redis(connection_pool=self._pool)
        return self._client
    
    def _make_key(self, feature_view: str, entity_key: Dict[str, Any]) -> bytes:
        """Create Redis key for entity."""
        # Sort entity keys for consistency
        key_parts = [f"{k}={v}" for k, v in sorted(entity_key.items())]
        entity_str = "|".join(key_parts)
        return f"{self.config.key_prefix}{feature_view}:{entity_str}".encode()
    
    def _make_feature_key(self, feature_view: str, entity_key: Dict[str, Any], feature_name: str) -> bytes:
        """Create Redis key for individual feature."""
        base_key = self._make_key(feature_view, entity_key)
        return base_key + f":{feature_name}".encode()
    
    def _serialize_value(self, value: Any) -> bytes:
        """Serialize value for storage."""
        if isinstance(value, (np.integer, np.floating)):
            return str(value.item()).encode()
        elif isinstance(value, np.ndarray):
            return value.tobytes()
        elif isinstance(value, (datetime, pd.Timestamp)):
            return value.isoformat().encode()
        elif isinstance(value, (dict, list)):
            return json.dumps(value, default=str).encode()
        else:
            return str(value).encode()
    
    def _deserialize_value(self, value: bytes, dtype_hint: Optional[str] = None) -> Any:
        """Deserialize value from storage."""
        if value is None:
            return None
        
        try:
            # Try JSON first
            return json.loads(value.decode())
        except (json.JSONDecodeError, UnicodeDecodeError):
            # Return as string
            return value.decode()
    
    async def write_features(
        self,
        feature_view: str,
        entity_keys: Dict[str, List[Any]],
        features: Dict[str, List[Any]],
        timestamps: Optional[List[datetime]] = None,
        ttl: Optional[int] = None
    ) -> Dict[str, Any]:
        """Write feature values to Redis."""
        client = await self._get_client()
        ttl = ttl or self.config.default_ttl
        
        # Validate inputs
        num_entities = len(next(iter(entity_keys.values())))
        for key, values in entity_keys.items():
            if len(values) != num_entities:
                raise ValueError(f"Entity key '{key}' has {len(values)} values, expected {num_entities}")
        
        for feat_name, values in features.items():
            if len(values) != num_entities:
                raise ValueError(f"Feature '{feat_name}' has {len(values)} values, expected {num_entities}")
        
        # Build pipeline for batch write
        pipe = client.pipeline()
        written = 0
        
        for i in range(num_entities):
            entity_key = {k: v[i] for k, v in entity_keys.items()}
            base_key = self._make_key(feature_view, entity_key)
            
            # Store each feature as a hash field
            feature_data = {}
            for feat_name, values in features.items():
                feature_data[feat_name] = self._serialize_value(values[i])
            
            if feature_data:
                pipe.hset(base_key, mapping=feature_data)
                if ttl > 0:
                    pipe.expire(base_key, ttl)
                written += 1
            
            # Also store timestamp if provided
            if timestamps and i < len(timestamps):
                pipe.hset(base_key, "_timestamp", timestamps[i].isoformat().encode())
        
        # Execute pipeline
        start_time = time.time()
        await asyncio.get_event_loop().run_in_executor(self._executor, pipe.execute)
        latency_ms = (time.time() - start_time) * 1000
        
        return {
            "status": "success",
            "feature_view": feature_view,
            "entities_written": written,
            "latency_ms": latency_ms,
        }
    
    async def read_features(
        self,
        feature_view: str,
        entity_keys: Dict[str, List[Any]],
        feature_names: Optional[List[str]] = None,
    ) -> Dict[str, List[Any]]:
        """Read feature values from Redis."""
        client = await self._get_client()
        
        num_entities = len(next(iter(entity_keys.values())))
        
        # Build pipeline for batch read
        pipe = client.pipeline()
        keys = []
        
        for i in range(num_entities):
            entity_key = {k: v[i] for k, v in entity_keys.items()}
            keys.append(self._make_key(feature_view, entity_key))
        
        if feature_names:
            # Read specific features
            for key in keys:
                pipe.hmget(key, feature_names)
        else:
            # Read all features
            for key in keys:
                pipe.hgetall(key)
        
        start_time = time.time()
        results = await asyncio.get_event_loop().run_in_executor(self._executor, pipe.execute)
        latency_ms = (time.time() - start_time) * 1000
        
        # Process results
        if feature_names:
            # Results are list of lists
            output = {name: [] for name in feature_names}
            for i, result in enumerate(results):
                for j, name in enumerate(feature_names):
                    value = result[j] if j < len(result) else None
                    output[name].append(self._deserialize_value(value) if value else None)
        else:
            # Results are list of dicts
            output = {}
            for result in results:
                for name, value in result.items():
                    if name == "_timestamp":
                        continue
                    if name not in output:
                        output[name] = []
                    output[name].append(self._deserialize_value(value))
        
        return {
            "features": output,
            "latency_ms": latency_ms,
            "entities_read": num_entities,
        }
    
    async def get_feature_vector(
        self,
        feature_view: str,
        entity_key: Dict[str, Any],
        feature_names: Optional[List[str]] = None,
    ) -> Optional[Dict[str, Any]]:
        """Get feature vector for a single entity (ultra-low latency)."""
        client = await self._get_client()
        
        key = self._make_key(feature_view, entity_key)
        
        if feature_names:
            result = await asyncio.get_event_loop().run_in_executor(
                self._executor, client.hmget, key, feature_names
            )
            if not result or all(v is None for v in result):
                return None
            return {
                name: self._deserialize_value(value) if value else None
                for name, value in zip(feature_names, result)
            }
        else:
            result = await asyncio.get_event_loop().run_in_executor(
                self._executor, client.hgetall, key
            )
            if not result:
                return None
            return {
                k.decode(): self._deserialize_value(v)
                for k, v in result.items()
                if k != b"_timestamp"
            }
    
    async def delete_features(
        self,
        feature_view: str,
        entity_keys: Dict[str, List[Any]],
    ) -> int:
        """Delete feature values for entities."""
        client = await self._get_client()
        
        num_entities = len(next(iter(entity_keys.values())))
        keys = []
        
        for i in range(num_entities):
            entity_key = {k: v[i] for k, v in entity_keys.items()}
            keys.append(self._make_key(feature_view, entity_key))
        
        if keys:
            deleted = await asyncio.get_event_loop().run_in_executor(
                self._executor, client.delete, *keys
            )
            return deleted
        return 0
    
    async def feature_view_exists(self, feature_view: str) -> bool:
        """Check if feature view has any data in online store."""
        client = await self._get_client()
        
        pattern = f"{self.config.key_prefix}{feature_view}:*"
        cursor = 0
        while True:
            cursor, keys = await asyncio.get_event_loop().run_in_executor(
                self._executor, client.scan, cursor, pattern, 100
            )
            if keys:
                return True
            if cursor == 0:
                break
        return False
    
    async def get_stats(self, feature_view: str) -> Dict[str, Any]:
        """Get statistics for a feature view in online store."""
        client = await self._get_client()
        
        pattern = f"{self.config.key_prefix}{feature_view}:*"
        
        total_keys = 0
        total_memory = 0
        sample_features = set()
        
        cursor = 0
        while True:
            cursor, keys = await asyncio.get_event_loop().run_in_executor(
                self._executor, client.scan, cursor, pattern, 1000
            )
            total_keys += len(keys)
            
            # Sample first few keys for feature names
            if total_keys <= 10 and keys:
                for key in keys[:5]:
                    key_info = await asyncio.get_event_loop().run_in_executor(
                        self._executor, client.hgetall, key
                    )
                    for field in key_info:
                        if field != b"_timestamp":
                            sample_features.add(field.decode())
            
            if cursor == 0:
                break
        
        # Estimate memory
        if total_keys > 0:
            # Get memory usage for a sample
            sample_keys = []
            cursor = 0
            while len(sample_keys) < 10:
                cursor, keys = await asyncio.get_event_loop().run_in_executor(
                    self._executor, client.scan, cursor, pattern, 100
                )
                sample_keys.extend(keys)
                if cursor == 0:
                    break
            
            if sample_keys:
                memory_samples = await asyncio.get_event_loop().run_in_executor(
                    self._executor, lambda: [client.memory_usage(k) for k in sample_keys[:10]]
                )
                avg_memory = sum(m for m in memory_samples if m) / len([m for m in memory_samples if m])
                total_memory = int(avg_memory * total_keys)
        
        return {
            "feature_view": feature_view,
            "total_entities": total_keys,
            "estimated_memory_bytes": total_memory,
            "estimated_memory_mb": total_memory / (1024 * 1024),
            "features": list(sample_features),
        }
    
    async def close(self):
        """Close Redis connections."""
        if self._client:
            await asyncio.get_event_loop().run_in_executor(self._executor, self._client.close)
        if self._pool:
            await asyncio.get_event_loop().run_in_executor(self._executor, self._pool.disconnect)
        self._executor.shutdown(wait=True)


class MemoryOnlineStore(OnlineStore):
    """In-memory online feature store for development/testing."""
    
    def __init__(self, config: Optional[OnlineStoreConfig] = None):
        self.config = config or OnlineStoreConfig()
        self._data: Dict[str, Dict[Tuple, Dict[str, Any]]] = {}  # feature_view -> entity_key -> features
        self._ttls: Dict[str, Dict[Tuple, datetime]] = {}  # feature_view -> entity_key -> expiry
        self._lock = asyncio.Lock()
    
    def _make_entity_tuple(self, entity_key: Dict[str, Any]) -> Tuple:
        """Convert entity key dict to hashable tuple."""
        return tuple(sorted(entity_key.items()))
    
    async def write_features(
        self,
        feature_view: str,
        entity_keys: Dict[str, List[Any]],
        features: Dict[str, List[Any]],
        timestamps: Optional[List[datetime]] = None,
        ttl: Optional[int] = None
    ) -> Dict[str, Any]:
        """Write feature values to memory."""
        async with self._lock:
            ttl = ttl or self.config.default_ttl
            expiry = datetime.now() + timedelta(seconds=ttl) if ttl > 0 else None
            
            if feature_view not in self._data:
                self._data[feature_view] = {}
                self._ttls[feature_view] = {}
            
            num_entities = len(next(iter(entity_keys.values())))
            written = 0
            
            for i in range(num_entities):
                entity_key = {k: v[i] for k, v in entity_keys.items()}
                entity_tuple = self._make_entity_tuple(entity_key)
                
                feature_data = {}
                for feat_name, values in features.items():
                    feature_data[feat_name] = values[i]
                
                self._data[feature_view][entity_tuple] = feature_data
                if expiry:
                    self._ttls[feature_view][entity_tuple] = expiry
                
                written += 1
            
            return {
                "status": "success",
                "feature_view": feature_view,
                "entities_written": written,
                "latency_ms": 0.1,
            }
    
    async def read_features(
        self,
        feature_view: str,
        entity_keys: Dict[str, List[Any]],
        feature_names: Optional[List[str]] = None,
    ) -> Dict[str, List[Any]]:
        """Read feature values from memory."""
        async with self._lock:
            if feature_view not in self._data:
                return {"features": {}, "latency_ms": 0.1, "entities_read": 0}
            
            num_entities = len(next(iter(entity_keys.values())))
            output = {name: [] for name in feature_names} if feature_names else {}
            
            for i in range(num_entities):
                entity_key = {k: v[i] for k, v in entity_keys.items()}
                entity_tuple = self._make_entity_tuple(entity_key)
                
                if entity_tuple in self._data[feature_view]:
                    feature_data = self._data[feature_view][entity_tuple]
                    
                    if feature_names:
                        for name in feature_names:
                            output[name].append(feature_data.get(name))
                    else:
                        for name, value in feature_data.items():
                            if name not in output:
                                output[name] = []
                            output[name].append(value)
                else:
                    # Entity not found - append None
                    if feature_names:
                        for name in feature_names:
                            output[name].append(None)
            
            return {
                "features": output,
                "latency_ms": 0.1,
                "entities_read": num_entities,
            }
    
    async def get_feature_vector(
        self,
        feature_view: str,
        entity_key: Dict[str, Any],
        feature_names: Optional[List[str]] = None,
    ) -> Optional[Dict[str, Any]]:
        """Get feature vector for a single entity."""
        async with self._lock:
            if feature_view not in self._data:
                return None
            
            entity_tuple = self._make_entity_tuple(entity_key)
            
            if entity_tuple not in self._data[feature_view]:
                return None
            
            feature_data = self._data[feature_view][entity_tuple]
            
            if feature_names:
                return {name: feature_data.get(name) for name in feature_names}
            else:
                return feature_data.copy()
    
    async def delete_features(
        self,
        feature_view: str,
        entity_keys: Dict[str, List[Any]],
    ) -> int:
        """Delete feature values for entities."""
        async with self._lock:
            if feature_view not in self._data:
                return 0
            
            deleted = 0
            num_entities = len(next(iter(entity_keys.values())))
            
            for i in range(num_entities):
                entity_key = {k: v[i] for k, v in entity_keys.items()}
                entity_tuple = self._make_entity_tuple(entity_key)
                
                if entity_tuple in self._data[feature_view]:
                    del self._data[feature_view][entity_tuple]
                    if entity_tuple in self._ttls.get(feature_view, {}):
                        del self._ttls[feature_view][entity_tuple]
                    deleted += 1
            
            return deleted
    
    async def feature_view_exists(self, feature_view: str) -> bool:
        """Check if feature view has any data."""
        return feature_view in self._data and len(self._data[feature_view]) > 0
    
    async def get_stats(self, feature_view: str) -> Dict[str, Any]:
        """Get statistics for a feature view."""
        async with self._lock:
            if feature_view not in self._data:
                return {
                    "feature_view": feature_view,
                    "total_entities": 0,
                    "features": [],
                }
            
            entities = self._data[feature_view]
            all_features = set()
            for feature_data in entities.values():
                all_features.update(feature_data.keys())
            
            return {
                "feature_view": feature_view,
                "total_entities": len(entities),
                "features": list(all_features),
            }
    
    async def close(self):
        """Clear memory."""
        self._data.clear()
        self._ttls.clear()


class HybridOnlineStore(OnlineStore):
    """Hybrid store: Redis for production, Memory for fallback."""
    
    def __init__(self, config: Optional[OnlineStoreConfig] = None):
        self.config = config or OnlineStoreConfig()
        self.redis_store = RedisOnlineStore(config)
        self.memory_store = MemoryOnlineStore(config)
        self._use_redis = True
    
    async def write_features(self, *args, **kwargs):
        try:
            return await self.redis_store.write_features(*args, **kwargs)
        except Exception as e:
            logger.warning(f"Redis write failed, falling back to memory: {e}")
            self._use_redis = False
            return await self.memory_store.write_features(*args, **kwargs)
    
    async def read_features(self, *args, **kwargs):
        store = self.redis_store if self._use_redis else self.memory_store
        try:
            return await store.read_features(*args, **kwargs)
        except Exception as e:
            if self._use_redis:
                logger.warning(f"Redis read failed, falling back to memory: {e}")
                self._use_redis = False
                return await self.memory_store.read_features(*args, **kwargs)
            raise
    
    async def get_feature_vector(self, *args, **kwargs):
        store = self.redis_store if self._use_redis else self.memory_store
        try:
            return await store.get_feature_vector(*args, **kwargs)
        except Exception as e:
            if self._use_redis:
                logger.warning(f"Redis get failed, falling back to memory: {e}")
                self._use_redis = False
                return await self.memory_store.get_feature_vector(*args, **kwargs)
            raise
    
    async def delete_features(self, *args, **kwargs):
        results = []
        for store in [self.redis_store, self.memory_store]:
            try:
                result = await store.delete_features(*args, **kwargs)
                results.append(result)
            except Exception:
                pass
        return max(results) if results else 0
    
    async def feature_view_exists(self, feature_view: str) -> bool:
        try:
            return await self.redis_store.feature_view_exists(feature_view)
        except Exception:
            return await self.memory_store.feature_view_exists(feature_view)
    
    async def get_stats(self, feature_view: str) -> Dict[str, Any]:
        try:
            return await self.redis_store.get_stats(feature_view)
        except Exception:
            return await self.memory_store.get_stats(feature_view)
    
    async def close(self):
        await self.redis_store.close()
        await self.memory_store.close()


# Factory function
def create_online_store(store_type: str = "redis", **kwargs) -> OnlineStore:
    """Create online store instance."""
    config = OnlineStoreConfig(**kwargs)
    
    if store_type == "redis":
        return RedisOnlineStore(config)
    elif store_type == "memory":
        return MemoryOnlineStore(config)
    elif store_type == "hybrid":
        return HybridOnlineStore(config)
    else:
        raise ValueError(f"Unknown online store type: {store_type}")


# Async context manager for easy usage
class OnlineStoreManager:
    """Context manager for online store lifecycle."""
    
    def __init__(self, store: OnlineStore):
        self.store = store
    
    async def __aenter__(self) -> OnlineStore:
        return self.store
    
    async def __aexit__(self, exc_type, exc_val, exc_tb):
        await self.store.close()


async def get_online_store(store_type: str = "hybrid", **kwargs) -> OnlineStoreManager:
    """Get online store as async context manager."""
    store = create_online_store(store_type, **kwargs)
    return OnlineStoreManager(store)