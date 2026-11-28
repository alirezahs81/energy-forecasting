"""
Feature definitions for Feature Store.
Features, FeatureViews, and FeatureServices for energy forecasting.
"""
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Any, Union, Callable
from datetime import datetime, timedelta
from enum import Enum
import hashlib
import json


class FeatureType(Enum):
    """Feature data types."""
    NUMERICAL = "numerical"
    CATEGORICAL = "categorical"
    EMBEDDING = "embedding"
    TEXT = "text"
    BOOLEAN = "boolean"
    TIMESTAMP = "timestamp"
    ARRAY = "array"


class AggregationType(Enum):
    """Aggregation types for feature computation."""
    MEAN = "mean"
    SUM = "sum"
    MIN = "min"
    MAX = "max"
    COUNT = "count"
    STD = "std"
    MEDIAN = "median"
    QUANTILE = "quantile"
    LAST = "last"
    FIRST = "first"
    CUSTOM = "custom"


@dataclass
class Feature:
    """
    Represents a single feature in the feature store.
    """
    name: str
    dtype: FeatureType = FeatureType.NUMERICAL
    description: str = ""
    entity: str = ""  # Entity name this feature belongs to
    labels: Dict[str, str] = field(default_factory=dict)
    default_value: Any = None
    validator: Optional[Callable] = None
    created_at: datetime = field(default_factory=datetime.now)
    updated_at: datetime = field(default_factory=datetime.now)
    version: int = 1
    
    def __post_init__(self):
        if not self.entity:
            # Try to infer from name
            parts = self.name.split("_")
            if len(parts) > 1:
                self.entity = parts[0]
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "dtype": self.dtype.value,
            "description": self.description,
            "entity": self.entity,
            "labels": self.labels,
            "default_value": self.default_value,
            "created_at": self.created_at.isoformat(),
            "updated_at": self.updated_at.isoformat(),
            "version": self.version,
        }
    
    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "Feature":
        data = data.copy()
        data["dtype"] = FeatureType(data["dtype"])
        data["created_at"] = datetime.fromisoformat(data["created_at"])
        data["updated_at"] = datetime.fromisoformat(data["updated_at"])
        return cls(**data)
    
    def get_hash(self) -> str:
        """Get content hash for versioning."""
        content = json.dumps(self.to_dict(), sort_keys=True, default=str)
        return hashlib.sha256(content.encode()).hexdigest()[:16]


@dataclass
class FeatureView:
    """
    A feature view defines a logical group of features that are:
    - Computed from the same source data
    - Share the same entity and timestamp
    - Can be materialized together
    """
    name: str
    entities: List[str]  # Entity names
    features: List[Feature]
    source: str = ""  # Source table/query description
    ttl: Optional[timedelta] = None  # Time-to-live for online store
    online: bool = True  # Whether to materialize to online store
    batch_source: Optional[str] = None  # Batch source (e.g., parquet path)
    stream_source: Optional[str] = None  # Stream source (e.g., Kafka topic)
    tags: Dict[str, str] = field(default_factory=dict)
    owner: str = ""
    description: str = ""
    created_at: datetime = field(default_factory=datetime.now)
    updated_at: datetime = field(default_factory=datetime.now)
    version: int = 1
    
    # Computation definition
    transformation_fn: Optional[Callable] = None
    aggregation: Optional[AggregationType] = None
    window: Optional[timedelta] = None
    
    def __post_init__(self):
        # Set entity for features if not set
        for feature in self.features:
            if not feature.entity and self.entities:
                feature.entity = self.entities[0]
    
    def get_feature_names(self) -> List[str]:
        """Get list of feature names."""
        return [f.name for f in self.features]
    
    def get_feature(self, name: str) -> Optional[Feature]:
        """Get feature by name."""
        for f in self.features:
            if f.name == name:
                return f
        return None
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "entities": self.entities,
            "features": [f.to_dict() for f in self.features],
            "source": self.source,
            "ttl": self.ttl.total_seconds() if self.ttl else None,
            "online": self.online,
            "batch_source": self.batch_source,
            "stream_source": self.stream_source,
            "tags": self.tags,
            "owner": self.owner,
            "description": self.description,
            "created_at": self.created_at.isoformat(),
            "updated_at": self.updated_at.isoformat(),
            "version": self.version,
            "aggregation": self.aggregation.value if self.aggregation else None,
            "window": self.window.total_seconds() if self.window else None,
        }
    
    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "FeatureView":
        data = data.copy()
        data["features"] = [Feature.from_dict(f) for f in data["features"]]
        data["created_at"] = datetime.fromisoformat(data["created_at"])
        data["updated_at"] = datetime.fromisoformat(data["updated_at"])
        if data.get("ttl"):
            data["ttl"] = timedelta(seconds=data["ttl"])
        if data.get("window"):
            data["window"] = timedelta(seconds=data["window"])
        if data.get("aggregation"):
            data["aggregation"] = AggregationType(data["aggregation"])
        return cls(**data)
    
    def get_hash(self) -> str:
        """Get content hash for versioning."""
        content = json.dumps(self.to_dict(), sort_keys=True, default=str)
        return hashlib.sha256(content.encode()).hexdigest()[:16]


@dataclass
class FeatureService:
    """
    A feature service defines a group of features from one or more feature views
    that are served together for a specific use case (e.g., model inference).
    """
    name: str
    feature_views: List[str]  # Feature view names
    description: str = ""
    tags: Dict[str, str] = field(default_factory=dict)
    owner: str = ""
    created_at: datetime = field(default_factory=datetime.now)
    updated_at: datetime = field(default_factory=datetime.now)
    version: int = 1
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "feature_views": self.feature_views,
            "description": self.description,
            "tags": self.tags,
            "owner": self.owner,
            "created_at": self.created_at.isoformat(),
            "updated_at": self.updated_at.isoformat(),
            "version": self.version,
        }
    
    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "FeatureService":
        data = data.copy()
        data["created_at"] = datetime.fromisoformat(data["created_at"])
        data["updated_at"] = datetime.fromisoformat(data["updated_at"])
        return cls(**data)


# Pre-defined features for energy forecasting
def create_energy_features() -> List[Feature]:
    """Create standard energy forecasting features."""
    return [
        # Calendar features
        Feature(name="hour", dtype=FeatureType.CATEGORICAL, description="Hour of day (0-23)", entity="timestamp"),
        Feature(name="day_of_week", dtype=FeatureType.CATEGORICAL, description="Day of week (0-6)", entity="timestamp"),
        Feature(name="day_of_month", dtype=FeatureType.NUMERICAL, description="Day of month (1-31)", entity="timestamp"),
        Feature(name="day_of_year", dtype=FeatureType.NUMERICAL, description="Day of year (1-366)", entity="timestamp"),
        Feature(name="week_of_year", dtype=FeatureType.NUMERICAL, description="Week of year (1-52)", entity="timestamp"),
        Feature(name="month", dtype=FeatureType.CATEGORICAL, description="Month (1-12)", entity="timestamp"),
        Feature(name="quarter", dtype=FeatureType.CATEGORICAL, description="Quarter (1-4)", entity="timestamp"),
        Feature(name="year", dtype=FeatureType.NUMERICAL, description="Year", entity="timestamp"),
        
        # Cyclical encoding
        Feature(name="hour_sin", dtype=FeatureType.NUMERICAL, description="Sine encoding of hour", entity="timestamp"),
        Feature(name="hour_cos", dtype=FeatureType.NUMERICAL, description="Cosine encoding of hour", entity="timestamp"),
        Feature(name="day_of_week_sin", dtype=FeatureType.NUMERICAL, description="Sine encoding of day of week", entity="timestamp"),
        Feature(name="day_of_week_cos", dtype=FeatureType.NUMERICAL, description="Cosine encoding of day of week", entity="timestamp"),
        Feature(name="day_of_year_sin", dtype=FeatureType.NUMERICAL, description="Sine encoding of day of year", entity="timestamp"),
        Feature(name="day_of_year_cos", dtype=FeatureType.NUMERICAL, description="Cosine encoding of day of year", entity="timestamp"),
        Feature(name="month_sin", dtype=FeatureType.NUMERICAL, description="Sine encoding of month", entity="timestamp"),
        Feature(name="month_cos", dtype=FeatureType.NUMERICAL, description="Cosine encoding of month", entity="timestamp"),
        
        # Binary calendar features
        Feature(name="is_weekend", dtype=FeatureType.BOOLEAN, description="Is weekend (Sat/Sun)", entity="timestamp"),
        Feature(name="is_holiday", dtype=FeatureType.BOOLEAN, description="Is holiday", entity="timestamp"),
        Feature(name="is_month_start", dtype=FeatureType.BOOLEAN, description="Is month start", entity="timestamp"),
        Feature(name="is_month_end", dtype=FeatureType.BOOLEAN, description="Is month end", entity="timestamp"),
        Feature(name="is_quarter_start", dtype=FeatureType.BOOLEAN, description="Is quarter start", entity="timestamp"),
        Feature(name="is_quarter_end", dtype=FeatureType.BOOLEAN, description="Is quarter end", entity="timestamp"),
        Feature(name="is_year_start", dtype=FeatureType.BOOLEAN, description="Is year start", entity="timestamp"),
        Feature(name="is_year_end", dtype=FeatureType.BOOLEAN, description="Is year end", entity="timestamp"),
        Feature(name="is_working_hour", dtype=FeatureType.BOOLEAN, description="Is working hour (8-18, weekdays)", entity="timestamp"),
        Feature(name="is_morning_peak", dtype=FeatureType.BOOLEAN, description="Is morning peak (6-9)", entity="timestamp"),
        Feature(name="is_evening_peak", dtype=FeatureType.BOOLEAN, description="Is evening peak (17-21)", entity="timestamp"),
        
        # Weather features
        Feature(name="temp_celsius", dtype=FeatureType.NUMERICAL, description="Temperature in Celsius", entity="location_id"),
        Feature(name="humidity_pct", dtype=FeatureType.NUMERICAL, description="Relative humidity %", entity="location_id"),
        Feature(name="wind_speed_kmh", dtype=FeatureType.NUMERICAL, description="Wind speed km/h", entity="location_id"),
        Feature(name="pressure_hpa", dtype=FeatureType.NUMERICAL, description="Surface pressure hPa", entity="location_id"),
        Feature(name="cloud_cover_pct", dtype=FeatureType.NUMERICAL, description="Cloud cover %", entity="location_id"),
        
        # Derived weather features
        Feature(name="temp_squared", dtype=FeatureType.NUMERICAL, description="Temperature squared", entity="location_id"),
        Feature(name="temp_cubed", dtype=FeatureType.NUMERICAL, description="Temperature cubed", entity="location_id"),
        Feature(name="heating_degree", dtype=FeatureType.NUMERICAL, description="Heating degree days (base 18°C)", entity="location_id"),
        Feature(name="cooling_degree", dtype=FeatureType.NUMERICAL, description="Cooling degree days (base 22°C)", entity="location_id"),
        Feature(name="temp_change_1h", dtype=FeatureType.NUMERICAL, description="Temperature change 1h", entity="location_id"),
        Feature(name="temp_change_6h", dtype=FeatureType.NUMERICAL, description="Temperature change 6h", entity="location_id"),
        Feature(name="temp_change_24h", dtype=FeatureType.NUMERICAL, description="Temperature change 24h", entity="location_id"),
        Feature(name="humidity_squared", dtype=FeatureType.NUMERICAL, description="Humidity squared", entity="location_id"),
        Feature(name="hum_change_1h", dtype=FeatureType.NUMERICAL, description="Humidity change 1h", entity="location_id"),
        Feature(name="wind_squared", dtype=FeatureType.NUMERICAL, description="Wind speed squared", entity="location_id"),
        Feature(name="wind_chill", dtype=FeatureType.NUMERICAL, description="Wind chill index", entity="location_id"),
        Feature(name="pressure_change_1h", dtype=FeatureType.NUMERICAL, description="Pressure change 1h", entity="location_id"),
        Feature(name="pressure_change_3h", dtype=FeatureType.NUMERICAL, description="Pressure change 3h", entity="location_id"),
        Feature(name="is_clear", dtype=FeatureType.BOOLEAN, description="Clear sky (<20% cloud)", entity="location_id"),
        Feature(name="is_overcast", dtype=FeatureType.BOOLEAN, description="Overcast (>80% cloud)", entity="location_id"),
        Feature(name="heat_index", dtype=FeatureType.NUMERICAL, description="Heat index approximation", entity="location_id"),
        
        # Target lag features (for Global_active_power)
        Feature(name="Global_active_power_lag_1", dtype=FeatureType.NUMERICAL, description="Target lag 1h", entity="household_id"),
        Feature(name="Global_active_power_lag_2", dtype=FeatureType.NUMERICAL, description="Target lag 2h", entity="household_id"),
        Feature(name="Global_active_power_lag_3", dtype=FeatureType.NUMERICAL, description="Target lag 3h", entity="household_id"),
        Feature(name="Global_active_power_lag_6", dtype=FeatureType.NUMERICAL, description="Target lag 6h", entity="household_id"),
        Feature(name="Global_active_power_lag_12", dtype=FeatureType.NUMERICAL, description="Target lag 12h", entity="household_id"),
        Feature(name="Global_active_power_lag_24", dtype=FeatureType.NUMERICAL, description="Target lag 24h", entity="household_id"),
        Feature(name="Global_active_power_lag_48", dtype=FeatureType.NUMERICAL, description="Target lag 48h", entity="household_id"),
        Feature(name="Global_active_power_lag_168", dtype=FeatureType.NUMERICAL, description="Target lag 168h (1 week)", entity="household_id"),
        
        # Rolling window features
        Feature(name="Global_active_power_roll_3_mean", dtype=FeatureType.NUMERICAL, description="Rolling 3h mean", entity="household_id"),
        Feature(name="Global_active_power_roll_3_std", dtype=FeatureType.NUMERICAL, description="Rolling 3h std", entity="household_id"),
        Feature(name="Global_active_power_roll_3_min", dtype=FeatureType.NUMERICAL, description="Rolling 3h min", entity="household_id"),
        Feature(name="Global_active_power_roll_3_max", dtype=FeatureType.NUMERICAL, description="Rolling 3h max", entity="household_id"),
        Feature(name="Global_active_power_roll_6_mean", dtype=FeatureType.NUMERICAL, description="Rolling 6h mean", entity="household_id"),
        Feature(name="Global_active_power_roll_6_std", dtype=FeatureType.NUMERICAL, description="Rolling 6h std", entity="household_id"),
        Feature(name="Global_active_power_roll_12_mean", dtype=FeatureType.NUMERICAL, description="Rolling 12h mean", entity="household_id"),
        Feature(name="Global_active_power_roll_12_std", dtype=FeatureType.NUMERICAL, description="Rolling 12h std", entity="household_id"),
        Feature(name="Global_active_power_roll_24_mean", dtype=FeatureType.NUMERICAL, description="Rolling 24h mean", entity="household_id"),
        Feature(name="Global_active_power_roll_24_std", dtype=FeatureType.NUMERICAL, description="Rolling 24h std", entity="household_id"),
        Feature(name="Global_active_power_roll_24_min", dtype=FeatureType.NUMERICAL, description="Rolling 24h min", entity="household_id"),
        Feature(name="Global_active_power_roll_24_max", dtype=FeatureType.NUMERICAL, description="Rolling 24h max", entity="household_id"),
        Feature(name="Global_active_power_roll_168_mean", dtype=FeatureType.NUMERICAL, description="Rolling 168h mean", entity="household_id"),
        Feature(name="Global_active_power_roll_168_std", dtype=FeatureType.NUMERICAL, description="Rolling 168h std", entity="household_id"),
        
        # Expanding features
        Feature(name="Global_active_power_expanding_mean", dtype=FeatureType.NUMERICAL, description="Expanding mean", entity="household_id"),
        Feature(name="Global_active_power_expanding_std", dtype=FeatureType.NUMERICAL, description="Expanding std", entity="household_id"),
        Feature(name="Global_active_power_expanding_min", dtype=FeatureType.NUMERICAL, description="Expanding min", entity="household_id"),
        Feature(name="Global_active_power_expanding_max", dtype=FeatureType.NUMERICAL, description="Expanding max", entity="household_id"),
        
        # Difference features
        Feature(name="Global_active_power_diff_1", dtype=FeatureType.NUMERICAL, description="Difference 1h", entity="household_id"),
        Feature(name="Global_active_power_diff_24", dtype=FeatureType.NUMERICAL, description="Difference 24h", entity="household_id"),
        Feature(name="Global_active_power_diff_168", dtype=FeatureType.NUMERICAL, description="Difference 168h", entity="household_id"),
        
        # Target transforms
        Feature(name="Global_active_power_log", dtype=FeatureType.NUMERICAL, description="Log transform of target", entity="household_id"),
        Feature(name="Global_active_power_sqrt", dtype=FeatureType.NUMERICAL, description="Square root transform of target", entity="household_id"),
        Feature(name="Global_active_power_yeojohnson", dtype=FeatureType.NUMERICAL, description="Yeo-Johnson transform of target", entity="household_id"),
    ]


def create_energy_feature_views() -> List[FeatureView]:
    """Create standard feature views for energy forecasting."""
    features = create_energy_features()
    
    # Group features by entity
    calendar_features = [f for f in features if f.entity == "timestamp"]
    weather_features = [f for f in features if f.entity == "location_id"]
    target_lag_features = [f for f in features if f.entity == "household_id" and "lag" in f.name]
    target_rolling_features = [f for f in features if f.entity == "household_id" and "roll" in f.name]
    target_expanding_features = [f for f in features if f.entity == "household_id" and "expanding" in f.name]
    target_diff_features = [f for f in features if f.entity == "household_id" and "diff" in f.name]
    target_transform_features = [f for f in features if f.entity == "household_id" and any(t in f.name for t in ["log", "sqrt", "yeojohnson"])]
    
    return [
        FeatureView(
            name="calendar_features",
            entities=["timestamp"],
            features=calendar_features,
            source="calendar_generation",
            ttl=timedelta(days=365),  # Calendar features don't change
            online=True,
            tags={"domain": "energy", "type": "calendar"},
            owner="feature_engineering",
            description="Calendar-based time features with cyclical encoding"
        ),
        FeatureView(
            name="weather_features",
            entities=["location_id", "timestamp"],
            features=weather_features,
            source="open_meteo_api",
            ttl=timedelta(hours=6),  # Weather updates every few hours
            online=True,
            tags={"domain": "energy", "type": "weather"},
            owner="data_ingestion",
            description="Weather features from Open-Meteo API with derived features"
        ),
        FeatureView(
            name="target_lag_features",
            entities=["household_id", "timestamp"],
            features=target_lag_features,
            source="feature_engineering_pipeline",
            ttl=timedelta(days=7),
            online=True,
            tags={"domain": "energy", "type": "target_lag"},
            owner="feature_engineering",
            description="Lagged target features for autoregressive modeling"
        ),
        FeatureView(
            name="target_rolling_features",
            entities=["household_id", "timestamp"],
            features=target_rolling_features,
            source="feature_engineering_pipeline",
            ttl=timedelta(days=7),
            online=True,
            tags={"domain": "energy", "type": "target_rolling"},
            owner="feature_engineering",
            description="Rolling window statistics of target variable"
        ),
        FeatureView(
            name="target_expanding_features",
            entities=["household_id", "timestamp"],
            features=target_expanding_features,
            source="feature_engineering_pipeline",
            ttl=timedelta(days=7),
            online=True,
            tags={"domain": "energy", "type": "target_expanding"},
            owner="feature_engineering",
            description="Expanding window statistics of target variable"
        ),
        FeatureView(
            name="target_diff_features",
            entities=["household_id", "timestamp"],
            features=target_diff_features,
            source="feature_engineering_pipeline",
            ttl=timedelta(days=7),
            online=True,
            tags={"domain": "energy", "type": "target_diff"},
            owner="feature_engineering",
            description="Differenced target features for stationarity"
        ),
        FeatureView(
            name="target_transform_features",
            entities=["household_id", "timestamp"],
            features=target_transform_features,
            source="feature_engineering_pipeline",
            ttl=timedelta(days=7),
            online=True,
            tags={"domain": "energy", "type": "target_transform"},
            owner="feature_engineering",
            description="Transformed target features (log, sqrt, yeojohnson)"
        ),
    ]


def create_energy_feature_services() -> List[FeatureService]:
    """Create feature services for different use cases."""
    return [
        FeatureService(
            name="energy_forecasting_v1",
            feature_views=[
                "calendar_features",
                "weather_features", 
                "target_lag_features",
                "target_rolling_features",
                "target_expanding_features",
                "target_diff_features",
                "target_transform_features",
            ],
            description="Full feature set for energy consumption forecasting",
            tags={"use_case": "forecasting", "model": "ensemble"},
            owner="ml_team"
        ),
        FeatureService(
            name="energy_forecasting_light",
            feature_views=[
                "calendar_features",
                "weather_features",
                "target_lag_features",
                "target_rolling_features",
            ],
            description="Lightweight feature set for fast inference",
            tags={"use_case": "forecasting", "model": "lightgbm", "latency": "low"},
            owner="ml_team"
        ),
        FeatureService(
            name="energy_forecasting_realtime",
            feature_views=[
                "calendar_features",
                "weather_features",
                "target_lag_features",
            ],
            description="Minimal features for real-time inference (<10ms)",
            tags={"use_case": "realtime", "latency": "ultra_low"},
            owner="ml_team"
        ),
    ]