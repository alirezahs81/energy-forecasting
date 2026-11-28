"""
Entity definitions for Feature Store.
Entities represent the primary keys for feature lookup (e.g., household_id, timestamp).
"""
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Any
from datetime import datetime
from enum import Enum
import uuid


class ValueType(Enum):
    """Supported value types for entity keys."""
    INT64 = "int64"
    INT32 = "int32"
    STRING = "string"
    FLOAT = "float"
    DOUBLE = "double"
    BOOL = "bool"
    TIMESTAMP = "timestamp"
    DATETIME = "datetime"


@dataclass
class Entity:
    """
    Represents an entity in the feature store.
    Entities are the primary keys used to join features (e.g., household_id, timestamp).
    """
    name: str
    description: str = ""
    value_type: ValueType = ValueType.INT64
    join_keys: List[str] = field(default_factory=list)
    labels: Dict[str, str] = field(default_factory=dict)
    created_at: datetime = field(default_factory=datetime.now)
    updated_at: datetime = field(default_factory=datetime.now)
    
    def __post_init__(self):
        if not self.join_keys:
            self.join_keys = [self.name]
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "description": self.description,
            "value_type": self.value_type.value,
            "join_keys": self.join_keys,
            "labels": self.labels,
            "created_at": self.created_at.isoformat(),
            "updated_at": self.updated_at.isoformat(),
        }
    
    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "Entity":
        data = data.copy()
        data["value_type"] = ValueType(data["value_type"])
        data["created_at"] = datetime.fromisoformat(data["created_at"])
        data["updated_at"] = datetime.fromisoformat(data["updated_at"])
        return cls(**data)


class EntityRegistry:
    """Registry for managing entity definitions."""
    
    def __init__(self):
        self._entities: Dict[str, Entity] = {}
        self._register_default_entities()
    
    def _register_default_entities(self):
        """Register default entities for energy forecasting."""
        # Primary entity: household/consumer
        self.register(Entity(
            name="household_id",
            description="Unique identifier for household/consumer",
            value_type=ValueType.STRING,
            join_keys=["household_id"],
            labels={"domain": "energy", "type": "primary_key"}
        ))
        
        # Time entity for time-series features
        self.register(Entity(
            name="timestamp",
            description="Event timestamp for time-series features",
            value_type=ValueType.TIMESTAMP,
            join_keys=["timestamp"],
            labels={"domain": "energy", "type": "timestamp"}
        ))
        
        # Geographic entity
        self.register(Entity(
            name="location_id",
            description="Geographic location identifier",
            value_type=ValueType.STRING,
            join_keys=["location_id"],
            labels={"domain": "energy", "type": "geographic"}
        ))
        
        # Meter entity
        self.register(Entity(
            name="meter_id",
            description="Smart meter identifier",
            value_type=ValueType.STRING,
            join_keys=["meter_id"],
            labels={"domain": "energy", "type": "device"}
        ))
    
    def register(self, entity: Entity) -> None:
        """Register an entity."""
        self._entities[entity.name] = entity
    
    def get(self, name: str) -> Optional[Entity]:
        """Get entity by name."""
        return self._entities.get(name)
    
    def list(self) -> List[Entity]:
        """List all registered entities."""
        return list(self._entities.values())
    
    def exists(self, name: str) -> bool:
        """Check if entity exists."""
        return name in self._entities
    
    def remove(self, name: str) -> bool:
        """Remove entity from registry."""
        if name in self._entities:
            del self._entities[name]
            return True
        return False


# Default entity registry instance
default_entity_registry = EntityRegistry()

# Pre-defined entities for energy forecasting
HOUSEHOLD_ENTITY = default_entity_registry.get("household_id")
TIMESTAMP_ENTITY = default_entity_registry.get("timestamp")
LOCATION_ENTITY = default_entity_registry.get("location_id")
METER_ENTITY = default_entity_registry.get("meter_id")