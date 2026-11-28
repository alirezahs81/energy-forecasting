"""
Feature engineering for time series forecasting.
Calendar features, lag features, rolling statistics, and weather interactions.
"""
import pandas as pd
import numpy as np
from typing import List, Dict, Optional, Union
import logging

from energy_forecasting.config import get_config

logger = logging.getLogger(__name__)


class FeatureEngineer:
    """Create features for time series forecasting."""
    
    def __init__(self, config: Optional[dict] = None):
        self.config = config or get_config().data.features
        self.target_lags = self.config.get('target_lags', [1, 2, 3, 6, 12, 24, 48, 168])
        self.rolling_windows = self.config.get('rolling_windows', [3, 6, 12, 24, 168])
        self.use_calendar = self.config.get('calendar', True)
        self.use_weather = self.config.get('weather', True)
        self.use_lags = self.config.get('lag_features', True)
        self.use_rolling = self.config.get('rolling_features', True)
    
    def add_calendar_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Add calendar-based features."""
        if not self.use_calendar:
            return df
        
        df = df.copy()
        idx = df.index
        
        # Basic time features
        df['hour'] = idx.hour
        df['day_of_week'] = idx.dayofweek
        df['day_of_month'] = idx.day
        df['day_of_year'] = idx.dayofyear
        df['week_of_year'] = idx.isocalendar().week
        df['month'] = idx.month
        df['quarter'] = idx.quarter
        df['year'] = idx.year
        
        # Cyclical encoding (sin/cos) for periodic features
        df['hour_sin'] = np.sin(2 * np.pi * df['hour'] / 24)
        df['hour_cos'] = np.cos(2 * np.pi * df['hour'] / 24)
        df['day_of_week_sin'] = np.sin(2 * np.pi * df['day_of_week'] / 7)
        df['day_of_week_cos'] = np.cos(2 * np.pi * df['day_of_week'] / 7)
        df['day_of_year_sin'] = np.sin(2 * np.pi * df['day_of_year'] / 365.25)
        df['day_of_year_cos'] = np.cos(2 * np.pi * df['day_of_year'] / 365.25)
        df['month_sin'] = np.sin(2 * np.pi * df['month'] / 12)
        df['month_cos'] = np.cos(2 * np.pi * df['month'] / 12)
        
        # Binary features
        df['is_weekend'] = (df['day_of_week'] >= 5).astype(int)
        df['is_holiday'] = self._is_holiday(idx).astype(int)
        df['is_month_start'] = idx.is_month_start.astype(int)
        df['is_month_end'] = idx.is_month_end.astype(int)
        df['is_quarter_start'] = idx.is_quarter_start.astype(int)
        df['is_quarter_end'] = idx.is_quarter_end.astype(int)
        df['is_year_start'] = idx.is_year_start.astype(int)
        df['is_year_end'] = idx.is_year_end.astype(int)
        
        # Working hours indicator
        df['is_working_hour'] = ((df['hour'] >= 8) & (df['hour'] <= 18) & (df['is_weekend'] == 0)).astype(int)
        
        # Peak hours (typical residential)
        df['is_morning_peak'] = ((df['hour'] >= 6) & (df['hour'] <= 9)).astype(int)
        df['is_evening_peak'] = ((df['hour'] >= 17) & (df['hour'] <= 21)).astype(int)
        
        return df
    
    def _is_holiday(self, idx: pd.DatetimeIndex) -> np.ndarray:
        """Check for French holidays (UCI dataset is from France)."""
        # Simplified - major French holidays
        holidays = [
            # Fixed dates
            (1, 1),   # New Year
            (5, 1),   # Labor Day
            (5, 8),   # WWII Victory
            (7, 14),  # Bastille Day
            (8, 15),  # Assumption
            (11, 1),  # All Saints
            (11, 11), # Armistice
            (12, 25), # Christmas
        ]
        
        is_holiday = np.zeros(len(idx), dtype=bool)
        for month, day in holidays:
            is_holiday |= ((idx.month == month) & (idx.day == day))
        
        # Easter-based holidays (simplified - fixed approximations)
        # Good Friday, Easter Monday, Ascension, Pentecost
        # For production, use `holidays` library
        
        return is_holiday
    
    def add_lag_features(
        self,
        df: pd.DataFrame,
        target_col: str,
        lags: Optional[List[int]] = None
    ) -> pd.DataFrame:
        """Add lagged target features."""
        if not self.use_lags:
            return df
        
        lags = lags or self.target_lags
        df = df.copy()
        
        for lag in lags:
            df[f'{target_col}_lag_{lag}'] = df[target_col].shift(lag)
        
        return df
    
    def add_rolling_features(
        self,
        df: pd.DataFrame,
        target_col: str,
        windows: Optional[List[int]] = None,
        statistics: Optional[List[str]] = None
    ) -> pd.DataFrame:
        """Add rolling window statistics."""
        if not self.use_rolling:
            return df
        
        windows = windows or self.rolling_windows
        statistics = statistics or ['mean', 'std', 'min', 'max', 'median']
        
        df = df.copy()
        
        for window in windows:
            roller = df[target_col].shift(1).rolling(window=window, min_periods=1)
            
            for stat in statistics:
                if stat == 'mean':
                    df[f'{target_col}_roll_{window}_mean'] = roller.mean()
                elif stat == 'std':
                    df[f'{target_col}_roll_{window}_std'] = roller.std()
                elif stat == 'min':
                    df[f'{target_col}_roll_{window}_min'] = roller.min()
                elif stat == 'max':
                    df[f'{target_col}_roll_{window}_max'] = roller.max()
                elif stat == 'median':
                    df[f'{target_col}_roll_{window}_median'] = roller.median()
                elif stat == 'skew':
                    df[f'{target_col}_roll_{window}_skew'] = roller.skew()
                elif stat == 'kurt':
                    df[f'{target_col}_roll_{window}_kurt'] = roller.kurt()
        
        return df
    
    def add_expanding_features(
        self,
        df: pd.DataFrame,
        target_col: str,
        min_periods: int = 24
    ) -> pd.DataFrame:
        """Add expanding window features (cumulative stats)."""
        df = df.copy()
        
        expanding = df[target_col].shift(1).expanding(min_periods=min_periods)
        
        df[f'{target_col}_expanding_mean'] = expanding.mean()
        df[f'{target_col}_expanding_std'] = expanding.std()
        df[f'{target_col}_expanding_min'] = expanding.min()
        df[f'{target_col}_expanding_max'] = expanding.max()
        
        return df
    
    def add_weather_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Add weather interaction features."""
        if not self.use_weather:
            return df
        
        df = df.copy()
        weather_cols = [c for c in df.columns if c in [
            'temp_celsius', 'humidity_pct', 'wind_speed_kmh',
            'pressure_hpa', 'cloud_cover_pct'
        ]]
        
        if not weather_cols:
            return df
        
        # Temperature features
        if 'temp_celsius' in df.columns:
            temp = df['temp_celsius']
            df['temp_squared'] = temp ** 2
            df['temp_cubed'] = temp ** 3
            df['heating_degree'] = (18 - temp).clip(lower=0)  # HDD base 18°C
            df['cooling_degree'] = (temp - 22).clip(lower=0)  # CDD base 22°C
            df['temp_change_1h'] = temp.diff(1)
            df['temp_change_6h'] = temp.diff(6)
            df['temp_change_24h'] = temp.diff(24)
        
        # Humidity features
        if 'humidity_pct' in df.columns:
            hum = df['humidity_pct']
            df['humidity_squared'] = hum ** 2
            df['hum_change_1h'] = hum.diff(1)
        
        # Wind features
        if 'wind_speed_kmh' in df.columns:
            wind = df['wind_speed_kmh']
            df['wind_squared'] = wind ** 2
            if 'temp_celsius' in df.columns:
                df['wind_chill'] = 13.12 + 0.6215 * temp - 11.37 * (wind ** 0.16) + 0.3965 * temp * (wind ** 0.16)
                df['wind_chill'] = df['wind_chill'].where(temp <= 10, temp)
        
        # Pressure features
        if 'pressure_hpa' in df.columns:
            press = df['pressure_hpa']
            df['pressure_change_1h'] = press.diff(1)
            df['pressure_change_3h'] = press.diff(3)
        
        # Cloud cover features
        if 'cloud_cover_pct' in df.columns:
            cloud = df['cloud_cover_pct']
            df['is_clear'] = (cloud < 20).astype(int)
            df['is_overcast'] = (cloud > 80).astype(int)
        
        # Weather interactions
        if 'temp_celsius' in df.columns and 'humidity_pct' in df.columns and 'wind_speed_kmh' in df.columns:
            # Heat index approximation
            df['heat_index'] = temp + 0.33 * hum - 0.7 * wind - 4.0
        
        return df
    
    def add_target_transforms(
        self,
        df: pd.DataFrame,
        target_col: str
    ) -> pd.DataFrame:
        """Add transformed target features."""
        df = df.copy()
        
        # Log transform (for positive values)
        df[f'{target_col}_log'] = np.log1p(df[target_col].clip(lower=0))
        
        # Square root transform
        df[f'{target_col}_sqrt'] = np.sqrt(df[target_col].clip(lower=0))
        
        # Box-Cox like (Yeo-Johnson handles negatives)
        from scipy import stats
        try:
            transformed, _ = stats.yeojohnson(df[target_col].fillna(df[target_col].median()))
            df[f'{target_col}_yeojohnson'] = transformed
        except:
            pass
        
        return df
    
    def add_difference_features(
        self,
        df: pd.DataFrame,
        target_col: str,
        periods: List[int] = [1, 24, 168]
    ) -> pd.DataFrame:
        """Add differenced features for stationarity."""
        df = df.copy()
        
        for period in periods:
            df[f'{target_col}_diff_{period}'] = df[target_col].diff(period)
        
        return df
    
    def create_features(
        self,
        df: pd.DataFrame,
        target_col: str,
        weather_df: Optional[pd.DataFrame] = None
    ) -> pd.DataFrame:
        """Run complete feature engineering pipeline."""
        logger.info(f"Creating features for {len(df)} samples")
        
        df = df.copy()
        
        # Merge weather if provided
        if weather_df is not None and self.use_weather:
            df = df.join(weather_df, how='left')
        
        # Calendar features
        df = self.add_calendar_features(df)
        
        # Target-based features
        if self.use_lags:
            df = self.add_lag_features(df, target_col)
        
        if self.use_rolling:
            df = self.add_rolling_features(df, target_col)
            df = self.add_expanding_features(df, target_col)
        
        # Weather features
        if self.use_weather:
            df = self.add_weather_features(df)
        
        # Difference features
        df = self.add_difference_features(df, target_col)
        
        # Target transforms
        df = self.add_target_transforms(df, target_col)
        
        # Drop rows with NaN from lagging/differencing
        initial_len = len(df)
        df = df.dropna()
        logger.info(f"Dropped {initial_len - len(df)} rows with NaN")
        
        return df
    
    def get_feature_columns(self, df: pd.DataFrame, target_col: str) -> List[str]:
        """Get list of feature columns (excluding target)."""
        exclude = [target_col] + [c for c in df.columns if c.startswith(f'{target_col}_') and 'lag_0' in c]
        return [c for c in df.columns if c not in exclude]


def create_time_features(dates) -> pd.DataFrame:
    """Build calendar + cyclical time features from a DatetimeIndex.

    Standalone counterpart of ``FeatureEngineer.add_calendar_features``:
    takes hourly (or any) datetime stamps and returns a DataFrame indexed
    by the same stamps with hour/day/week/month/quarter/year parts,
    sin-cos encodings, and binary flags (weekend, month/quarter/year
    boundaries, working & peak hours).
    """
    if isinstance(dates, pd.Series):
        idx = pd.DatetimeIndex(dates)
    else:
        idx = pd.DatetimeIndex(dates)

    df = pd.DataFrame(index=idx)

    df['hour'] = idx.hour
    df['day_of_week'] = idx.dayofweek
    df['day_of_month'] = idx.day
    df['day_of_year'] = idx.dayofyear
    df['week_of_year'] = idx.isocalendar().week
    df['month'] = idx.month
    df['quarter'] = idx.quarter
    df['year'] = idx.year

    # Cyclical encodings for periodic parts
    df['hour_sin'] = np.sin(2 * np.pi * df['hour'] / 24)
    df['hour_cos'] = np.cos(2 * np.pi * df['hour'] / 24)
    df['day_of_week_sin'] = np.sin(2 * np.pi * df['day_of_week'] / 7)
    df['day_of_week_cos'] = np.cos(2 * np.pi * df['day_of_week'] / 7)
    df['day_of_year_sin'] = np.sin(2 * np.pi * df['day_of_year'] / 365.25)
    df['day_of_year_cos'] = np.cos(2 * np.pi * df['day_of_year'] / 365.25)
    df['month_sin'] = np.sin(2 * np.pi * df['month'] / 12)
    df['month_cos'] = np.cos(2 * np.pi * df['month'] / 12)

    # Binary flags
    df['is_weekend'] = (df['day_of_week'] >= 5).astype(int)
    df['is_month_start'] = idx.is_month_start.astype(int)
    df['is_month_end'] = idx.is_month_end.astype(int)
    df['is_quarter_start'] = idx.is_quarter_start.astype(int)
    df['is_quarter_end'] = idx.is_quarter_end.astype(int)
    df['is_year_start'] = idx.is_year_start.astype(int)
    df['is_year_end'] = idx.is_year_end.astype(int)

    # Working hours and typical residential peaks
    df['is_working_hour'] = (
        (df['hour'] >= 8) & (df['hour'] <= 18) & (df['is_weekend'] == 0)
    ).astype(int)
    df['is_morning_peak'] = ((df['hour'] >= 6) & (df['hour'] <= 9)).astype(int)
    df['is_evening_peak'] = ((df['hour'] >= 17) & (df['hour'] <= 21)).astype(int)

    return df


def create_features_pipeline(

    train: pd.DataFrame,
    val: pd.DataFrame,
    test: pd.DataFrame,
    target_col: str,
    weather: Optional[Dict[str, pd.DataFrame]] = None,
    config: Optional[dict] = None
) -> Dict[str, pd.DataFrame]:
    """Create features for all splits."""
    engineer = FeatureEngineer(config)
    
    result = {}
    for split_name, split_df in [('train', train), ('val', val), ('test', test)]:
        w_df = weather.get(split_name) if weather else None
        result[split_name] = engineer.create_features(split_df, target_col, w_df)
    
    return result


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    
    # Test with dummy data
    idx = pd.date_range('2020-01-01', periods=1000, freq='1H')
    df = pd.DataFrame({'Global_active_power': np.random.rand(1000) * 5}, index=idx)
    
    engineer = FeatureEngineer()
    df_feat = engineer.create_features(df, 'Global_active_power')
    print(f"Original: {df.shape}, With features: {df_feat.shape}")
    print(f"Features: {list(df_feat.columns)}")