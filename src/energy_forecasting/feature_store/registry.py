"""
Feature Registry for metadata management, versioning, and lineage.
"""
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Any, Set
from datetime import datetime
from pathlib import Path
import json
import logging
import sqlite3
import threading
from contextlib import contextmanager

from energy_forecasting.feature_store.entities import Entity, EntityRegistry
from energy_forecasting.feature_store.features import Feature, FeatureView, FeatureService

logger = logging.getLogger(__name__)


@dataclass
class FeatureViewVersion:
    """Version metadata for a feature view."""
    feature_view_name: str
    version: int
    hash: str
    created_at: datetime
    created_by: str
    description: str
    schema: Dict[str, Any]
    source_data_hash: str
    transformation_code_hash: str
    parent_versions: List[int] = field(default_factory=list)
    tags: Dict[str, str] = field(default_factory=dict)
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "feature_view_name": self.feature_view_name,
            "version": self.version,
            "hash": self.hash,
            "created_at": self.created_at.isoformat(),
            "created_by": self.created_by,
            "description": self.description,
            "schema": self.schema,
            "source_data_hash": self.source_data_hash,
            "transformation_code_hash": self.transformation_code_hash,
            "parent_versions": self.parent_versions,
            "tags": self.tags,
        }
    
    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "FeatureViewVersion":
        data = data.copy()
        data["created_at"] = datetime.fromisoformat(data["created_at"])
        return cls(**data)


@dataclass
class LineageInfo:
    """Lineage information for feature views."""
    feature_view_name: str
    upstream_sources: List[str] = field(default_factory=list)  # Source tables, feature views
    downstream_consumers: List[str] = field(default_factory=list)  # Models, feature services
    transformations: List[Dict[str, Any]] = field(default_factory=list)
    last_updated: datetime = field(default_factory=datetime.now)
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "feature_view_name": self.feature_view_name,
            "upstream_sources": self.upstream_sources,
            "downstream_consumers": self.downstream_consumers,
            "transformations": self.transformations,
            "last_updated": self.last_updated.isoformat(),
        }


class FeatureRegistry:
    """
    Central registry for feature store metadata.
    Uses SQLite for persistence with thread-safe operations.
    """
    
    def __init__(self, db_path: str = "data/feature_store/registry.db"):
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        
        self._local = threading.local()
        self._init_db()
        
        # In-memory caches
        self._entities: EntityRegistry = EntityRegistry()
        self._feature_views: Dict[str, FeatureView] = {}
        self._feature_services: Dict[str, FeatureService] = {}
        self._versions: Dict[str, List[FeatureViewVersion]] = {}
        self._lineage: Dict[str, LineageInfo] = {}
        
        self._load_from_db()
    
    def _get_connection(self) -> sqlite3.Connection:
        """Get thread-local database connection."""
        if not hasattr(self._local, 'conn') or self._local.conn is None:
            self._local.conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
            self._local.conn.row_factory = sqlite3.Row
        return self._local.conn
    
    @contextmanager
    def _transaction(self):
        """Context manager for database transactions."""
        conn = self._get_connection()
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
    
    def _init_db(self):
        """Initialize database schema."""
        with self._transaction() as conn:
            conn.executescript("""
                CREATE TABLE IF NOT EXISTS entities (
                    name TEXT PRIMARY KEY,
                    description TEXT,
                    value_type TEXT,
                    join_keys TEXT,  -- JSON array
                    labels TEXT,     -- JSON object
                    created_at TEXT,
                    updated_at TEXT
                );
                
                CREATE TABLE IF NOT EXISTS feature_views (
                    name TEXT PRIMARY KEY,
                    entities TEXT,          -- JSON array
                    features TEXT,          -- JSON array of feature dicts
                    source TEXT,
                    ttl_seconds INTEGER,
                    online BOOLEAN,
                    batch_source TEXT,
                    stream_source TEXT,
                    tags TEXT,              -- JSON object
                    owner TEXT,
                    description TEXT,
                    created_at TEXT,
                    updated_at TEXT,
                    version INTEGER,
                    hash TEXT,
                    aggregation TEXT,
                    window_seconds INTEGER,
                    transformation_code TEXT
                );
                
                CREATE TABLE IF NOT EXISTS feature_services (
                    name TEXT PRIMARY KEY,
                    feature_views TEXT,     -- JSON array
                    description TEXT,
                    tags TEXT,              -- JSON object
                    owner TEXT,
                    created_at TEXT,
                    updated_at TEXT,
                    version INTEGER
                );
                
                CREATE TABLE IF NOT EXISTS feature_view_versions (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    feature_view_name TEXT,
                    version INTEGER,
                    hash TEXT,
                    created_at TEXT,
                    created_by TEXT,
                    description TEXT,
                    schema TEXT,                 -- JSON object
                    source_data_hash TEXT,
                    transformation_code_hash TEXT,
                    parent_versions TEXT,        -- JSON array
                    tags TEXT,                   -- JSON object
                    FOREIGN KEY (feature_view_name) REFERENCES feature_views(name)
                );
                
                CREATE TABLE IF NOT EXISTS lineage (
                    feature_view_name TEXT PRIMARY KEY,
                    upstream_sources TEXT,       -- JSON array
                    downstream_consumers TEXT,   -- JSON array
                    transformations TEXT,        -- JSON array
                    last_updated TEXT
                );
                
                CREATE TABLE IF NOT EXISTS materialization_jobs (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    feature_view_name TEXT,
                    status TEXT,                 -- pending, running, completed, failed
                    start_time TEXT,
                    end_time TEXT,
                    rows_processed INTEGER,
                    error_message TEXT,
                    triggered_by TEXT,
                    FOREIGN KEY (feature_view_name) REFERENCES feature_views(name)
                );
                
                CREATE INDEX IF NOT EXISTS idx_fv_versions_name ON feature_view_versions(feature_view_name);
                CREATE INDEX IF NOT EXISTS idx_materialization_fv ON materialization_jobs(feature_view_name);
                CREATE INDEX IF NOT EXISTS idx_materialization_status ON materialization_jobs(status);
            """)
    
    def _load_from_db(self):
        """Load registry from database."""
        with self._transaction() as conn:
            # Load entities
            cursor = conn.execute("SELECT * FROM entities")
            for row in cursor:
                entity = Entity(
                    name=row["name"],
                    description=row["description"],
                    value_type=row["value_type"],
                    join_keys=json.loads(row["join_keys"]),
                    labels=json.loads(row["labels"]),
                    created_at=datetime.fromisoformat(row["created_at"]),
                    updated_at=datetime.fromisoformat(row["updated_at"]),
                )
                self._entities.register(entity)
            
            # Load feature views
            cursor = conn.execute("SELECT * FROM feature_views")
            for row in cursor:
                fv = FeatureView.from_dict({
                    "name": row["name"],
                    "entities": json.loads(row["entities"]),
                    "features": json.loads(row["features"]),
                    "source": row["source"],
                    "ttl": row["ttl_seconds"],
                    "online": bool(row["online"]),
                    "batch_source": row["batch_source"],
                    "stream_source": row["stream_source"],
                    "tags": json.loads(row["tags"]),
                    "owner": row["owner"],
                    "description": row["description"],
                    "created_at": row["created_at"],
                    "updated_at": row["updated_at"],
                    "version": row["version"],
                    "aggregation": row["aggregation"],
                    "window": row["window_seconds"],
                })
                self._feature_views[fv.name] = fv
            
            # Load feature services
            cursor = conn.execute("SELECT * FROM feature_services")
            for row in cursor:
                fs = FeatureService.from_dict({
                    "name": row["name"],
                    "feature_views": json.loads(row["feature_views"]),
                    "description": row["description"],
                    "tags": json.loads(row["tags"]),
                    "owner": row["owner"],
                    "created_at": row["created_at"],
                    "updated_at": row["updated_at"],
                    "version": row["version"],
                })
                self._feature_services[fs.name] = fs
            
            # Load versions
            cursor = conn.execute("SELECT * FROM feature_view_versions ORDER BY feature_view_name, version")
            for row in cursor:
                version = FeatureViewVersion.from_dict({
                    "feature_view_name": row["feature_view_name"],
                    "version": row["version"],
                    "hash": row["hash"],
                    "created_at": row["created_at"],
                    "created_by": row["created_by"],
                    "description": row["description"],
                    "schema": json.loads(row["schema"]),
                    "source_data_hash": row["source_data_hash"],
                    "transformation_code_hash": row["transformation_code_hash"],
                    "parent_versions": json.loads(row["parent_versions"]),
                    "tags": json.loads(row["tags"]),
                })
                if version.feature_view_name not in self._versions:
                    self._versions[version.feature_view_name] = []
                self._versions[version.feature_view_name].append(version)
            
            # Load lineage
            cursor = conn.execute("SELECT * FROM lineage")
            for row in cursor:
                lineage = LineageInfo(
                    feature_view_name=row["feature_view_name"],
                    upstream_sources=json.loads(row["upstream_sources"]),
                    downstream_consumers=json.loads(row["downstream_consumers"]),
                    transformations=json.loads(row["transformations"]),
                    last_updated=datetime.fromisoformat(row["last_updated"]),
                )
                self._lineage[lineage.feature_view_name] = lineage
    
    # Entity management
    def register_entity(self, entity: Entity) -> None:
        """Register an entity."""
        self._entities.register(entity)
        
        with self._transaction() as conn:
            conn.execute("""
                INSERT OR REPLACE INTO entities (name, description, value_type, join_keys, labels, created_at, updated_at)
                VALUES (?, ?, ?, ?, ?, ?, ?)
            """, (
                entity.name,
                entity.description,
                entity.value_type.value,
                json.dumps(entity.join_keys),
                json.dumps(entity.labels),
                entity.created_at.isoformat(),
                entity.updated_at.isoformat(),
            ))
    
    def get_entity(self, name: str) -> Optional[Entity]:
        """Get entity by name."""
        return self._entities.get(name)
    
    def list_entities(self) -> List[Entity]:
        """List all entities."""
        return self._entities.list()
    
    # Feature View management
    def register_feature_view(self, feature_view: FeatureView, created_by: str = "system") -> None:
        """Register a feature view with versioning."""
        # Check if exists and increment version
        existing = self._feature_views.get(feature_view.name)
        if existing:
            feature_view.version = existing.version + 1
            feature_view.updated_at = datetime.now()
            parent_versions = [existing.version]
        else:
            feature_view.version = 1
            feature_view.created_at = datetime.now()
            feature_view.updated_at = datetime.now()
            parent_versions = []
        
        # Create version record
        version = FeatureViewVersion(
            feature_view_name=feature_view.name,
            version=feature_view.version,
            hash=feature_view.get_hash(),
            created_at=datetime.now(),
            created_by=created_by,
            description=f"Version {feature_view.version}",
            schema={"features": [f.to_dict() for f in feature_view.features]},
            source_data_hash="",
            transformation_code_hash="",
            parent_versions=parent_versions,
            tags=feature_view.tags,
        )
        
        # Store in memory
        self._feature_views[feature_view.name] = feature_view
        if feature_view.name not in self._versions:
            self._versions[feature_view.name] = []
        self._versions[feature_view.name].append(version)
        
        # Persist to DB
        with self._transaction() as conn:
            # Update feature view
            conn.execute("""
                INSERT OR REPLACE INTO feature_views 
                (name, entities, features, source, ttl_seconds, online, batch_source, stream_source, 
                 tags, owner, description, created_at, updated_at, version, hash, aggregation, window_seconds, transformation_code)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, (
                feature_view.name,
                json.dumps(feature_view.entities),
                json.dumps([f.to_dict() for f in feature_view.features]),
                feature_view.source,
                int(feature_view.ttl.total_seconds()) if feature_view.ttl else None,
                feature_view.online,
                feature_view.batch_source,
                feature_view.stream_source,
                json.dumps(feature_view.tags),
                feature_view.owner,
                feature_view.description,
                feature_view.created_at.isoformat(),
                feature_view.updated_at.isoformat(),
                feature_view.version,
                feature_view.get_hash(),
                feature_view.aggregation.value if feature_view.aggregation else None,
                int(feature_view.window.total_seconds()) if feature_view.window else None,
                "",  # transformation_code
            ))
            
            # Insert version
            conn.execute("""
                INSERT INTO feature_view_versions
                (feature_view_name, version, hash, created_at, created_by, description, schema,
                 source_data_hash, transformation_code_hash, parent_versions, tags)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, (
                version.feature_view_name,
                version.version,
                version.hash,
                version.created_at.isoformat(),
                version.created_by,
                version.description,
                json.dumps(version.schema),
                version.source_data_hash,
                version.transformation_code_hash,
                json.dumps(version.parent_versions),
                json.dumps(version.tags),
            ))
    
    def get_feature_view(self, name: str) -> Optional[FeatureView]:
        """Get feature view by name."""
        return self._feature_views.get(name)
    
    def get_feature_view_version(self, name: str, version: int) -> Optional[FeatureViewVersion]:
        """Get specific version of a feature view."""
        versions = self._versions.get(name, [])
        for v in versions:
            if v.version == version:
                return v
        return None
    
    def list_feature_views(self) -> List[FeatureView]:
        """List all feature views."""
        return list(self._feature_views.values())
    
    def list_feature_view_versions(self, name: str) -> List[FeatureViewVersion]:
        """List all versions of a feature view."""
        return self._versions.get(name, [])
    
    def get_latest_version(self, name: str) -> Optional[FeatureViewVersion]:
        """Get latest version of a feature view."""
        versions = self._versions.get(name, [])
        return max(versions, key=lambda v: v.version) if versions else None
    
    # Feature Service management
    def register_feature_service(self, feature_service: FeatureService) -> None:
        """Register a feature service."""
        feature_service.updated_at = datetime.now()
        if feature_service.name not in self._feature_services:
            feature_service.created_at = datetime.now()
        
        self._feature_services[feature_service.name] = feature_service
        
        with self._transaction() as conn:
            conn.execute("""
                INSERT OR REPLACE INTO feature_services
                (name, feature_views, description, tags, owner, created_at, updated_at, version)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """, (
                feature_service.name,
                json.dumps(feature_service.feature_views),
                feature_service.description,
                json.dumps(feature_service.tags),
                feature_service.owner,
                feature_service.created_at.isoformat(),
                feature_service.updated_at.isoformat(),
                feature_service.version,
            ))
    
    def get_feature_service(self, name: str) -> Optional[FeatureService]:
        """Get feature service by name."""
        return self._feature_services.get(name)
    
    def list_feature_services(self) -> List[FeatureService]:
        """List all feature services."""
        return list(self._feature_services.values())
    
    # Lineage management
    def update_lineage(
        self,
        feature_view_name: str,
        upstream_sources: List[str] = None,
        downstream_consumers: List[str] = None,
        transformations: List[Dict[str, Any]] = None,
    ) -> None:
        """Update lineage information."""
        if feature_view_name not in self._lineage:
            self._lineage[feature_view_name] = LineageInfo(feature_view_name=feature_view_name)
        
        lineage = self._lineage[feature_view_name]
        
        if upstream_sources is not None:
            lineage.upstream_sources = upstream_sources
        if downstream_consumers is not None:
            lineage.downstream_consumers = downstream_consumers
        if transformations is not None:
            lineage.transformations = transformations
        
        lineage.last_updated = datetime.now()
        
        with self._transaction() as conn:
            conn.execute("""
                INSERT OR REPLACE INTO lineage
                (feature_view_name, upstream_sources, downstream_consumers, transformations, last_updated)
                VALUES (?, ?, ?, ?, ?)
            """, (
                feature_view_name,
                json.dumps(lineage.upstream_sources),
                json.dumps(lineage.downstream_consumers),
                json.dumps(lineage.transformations),
                lineage.last_updated.isoformat(),
            ))
    
    def get_lineage(self, feature_view_name: str) -> Optional[LineageInfo]:
        """Get lineage for a feature view."""
        return self._lineage.get(feature_view_name)
    
    def get_full_lineage(self, feature_view_name: str, depth: int = 3) -> Dict[str, Any]:
        """Get full lineage graph up to specified depth."""
        visited = set()
        result = {"upstream": [], "downstream": []}
        
        def traverse_upstream(name: str, current_depth: int):
            if current_depth >= depth or name in visited:
                return
            visited.add(name)
            
            lineage = self._lineage.get(name)
            if lineage:
                for upstream in lineage.upstream_sources:
                    result["upstream"].append({
                        "feature_view": upstream,
                        "depth": current_depth,
                        "transformations": lineage.transformations,
                    })
                    traverse_upstream(upstream, current_depth + 1)
        
        def traverse_downstream(name: str, current_depth: int):
            if current_depth >= depth or name in visited:
                return
            visited.add(name)
            
            lineage = self._lineage.get(name)
            if lineage:
                for downstream in lineage.downstream_consumers:
                    result["downstream"].append({
                        "consumer": downstream,
                        "depth": current_depth,
                    })
                    traverse_downstream(downstream, current_depth + 1)
        
        traverse_upstream(feature_view_name, 0)
        traverse_downstream(feature_view_name, 0)
        
        return result
    
    # Materialization job tracking
    def record_materialization_job(
        self,
        feature_view_name: str,
        status: str,
        rows_processed: int = 0,
        error_message: str = None,
        triggered_by: str = "manual",
    ) -> int:
        """Record a materialization job."""
        with self._transaction() as conn:
            cursor = conn.execute("""
                INSERT INTO materialization_jobs
                (feature_view_name, status, start_time, rows_processed, error_message, triggered_by)
                VALUES (?, ?, ?, ?, ?, ?)
            """, (
                feature_view_name,
                status,
                datetime.now().isoformat(),
                rows_processed,
                error_message,
                triggered_by,
            ))
            return cursor.lastrowid
    
    def complete_materialization_job(self, job_id: int, status: str, rows_processed: int = 0, error_message: str = None):
        """Complete a materialization job."""
        with self._transaction() as conn:
            conn.execute("""
                UPDATE materialization_jobs
                SET status = ?, end_time = ?, rows_processed = ?, error_message = ?
                WHERE id = ?
            """, (
                status,
                datetime.now().isoformat(),
                rows_processed,
                error_message,
                job_id,
            ))
    
    def get_materialization_history(self, feature_view_name: str, limit: int = 10) -> List[Dict[str, Any]]:
        """Get materialization job history."""
        with self._transaction() as conn:
            cursor = conn.execute("""
                SELECT * FROM materialization_jobs
                WHERE feature_view_name = ?
                ORDER BY start_time DESC
                LIMIT ?
            """, (feature_view_name, limit))
            
            return [dict(row) for row in cursor]
    
    # Search and discovery
    def search_features(self, query: str, entity: str = None, tags: Dict[str, str] = None) -> List[Feature]:
        """Search features by name, entity, or tags."""
        query_lower = query.lower()
        results = []
        
        for fv in self._feature_views.values():
            if entity and entity not in fv.entities:
                continue
            
            if tags:
                if not all(fv.tags.get(k) == v for k, v in tags.items()):
                    continue
            
            for feature in fv.features:
                if query_lower in feature.name.lower() or query_lower in feature.description.lower():
                    results.append(feature)
        
        return results
    
    def get_feature_view_dependencies(self, feature_view_name: str) -> Dict[str, List[str]]:
        """Get upstream and downstream dependencies."""
        lineage = self._lineage.get(feature_view_name)
        if not lineage:
            return {"upstream": [], "downstream": []}
        
        return {
            "upstream": lineage.upstream_sources,
            "downstream": lineage.downstream_consumers,
        }
    
    # Export/Import
    def export_registry(self, path: str) -> None:
        """Export registry to JSON file."""
        export_data = {
            "entities": {name: entity.to_dict() for name, entity in self._entities._entities.items()},
            "feature_views": {name: fv.to_dict() for name, fv in self._feature_views.items()},
            "feature_services": {name: fs.to_dict() for name, fs in self._feature_services.items()},
            "versions": {
                name: [v.to_dict() for v in versions] 
                for name, versions in self._versions.items()
            },
            "lineage": {name: lineage.to_dict() for name, lineage in self._lineage.items()},
            "exported_at": datetime.now().isoformat(),
        }
        
        with open(path, 'w') as f:
            json.dump(export_data, f, indent=2, default=str)
        
        logger.info(f"Registry exported to {path}")
    
    def import_registry(self, path: str) -> None:
        """Import registry from JSON file."""
        with open(path, 'r') as f:
            data = json.load(f)
        
        # Import entities
        for entity_data in data.get("entities", {}).values():
            entity = Entity.from_dict(entity_data)
            self.register_entity(entity)
        
        # Import feature views
        for fv_data in data.get("feature_views", {}).values():
            fv = FeatureView.from_dict(fv_data)
            self.register_feature_view(fv, created_by="import")
        
        # Import feature services
        for fs_data in data.get("feature_services", {}).values():
            fs = FeatureService.from_dict(fs_data)
            self.register_feature_service(fs)
        
        logger.info(f"Registry imported from {path}")
    
    def close(self):
        """Close database connections."""
        if hasattr(self._local, 'conn') and self._local.conn:
            self._local.conn.close()
            self._local.conn = None


# Global registry instance
_global_registry: Optional[FeatureRegistry] = None
_registry_lock = threading.Lock()


def get_registry(db_path: str = "data/feature_store/registry.db") -> FeatureRegistry:
    """Get global registry instance."""
    global _global_registry
    with _registry_lock:
        if _global_registry is None:
            _global_registry = FeatureRegistry(db_path)
        return _global_registry


def init_registry(db_path: str = "data/feature_store/registry.db") -> FeatureRegistry:
    """Initialize global registry."""
    global _global_registry
    with _registry_lock:
        _global_registry = FeatureRegistry(db_path)
        return _global_registry