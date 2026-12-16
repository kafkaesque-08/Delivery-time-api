"""Feature engineering — the single source of truth.

The SAME function is used when training and when serving the API, so the
model never sees features computed two different ways (training/serving skew).
"""
import numpy as np
import pandas as pd

RAW_COLUMNS = [
    "restaurant_avg_prep_minutes", "city_zone", "distance_km", "items_count",
    "order_subtotal", "courier_vehicle", "courier_trips_completed",
    "weather", "order_placed_at",
]

CITY_ZONES = ["downtown", "midtown", "uptown", "suburbs_north", "suburbs_south"]
VEHICLES = ["bike", "scooter", "car"]
WEATHERS = ["clear", "cloudy", "rain", "heavy_rain", "unknown"]

# Assumed average urban speeds (km/h) - an assumption, not learned from data
VEHICLE_SPEED_KMH = {"bike": 15.0, "scooter": 25.0, "car": 30.0}
RAIN_SEVERITY = {"clear": 0, "cloudy": 0, "unknown": 0, "rain": 1, "heavy_rain": 2}
PEAK_HOURS = [11, 12, 13, 18, 19, 20]

NUMERIC_FEATURES = [
    "restaurant_avg_prep_minutes", "distance_km", "items_count", "order_subtotal",
    "courier_trips_completed", "hour", "day_of_week", "month", "is_weekend",
    "is_peak_hour", "weather_missing", "trips_missing", "log_trips",
    "is_new_courier", "rain_severity", "is_rain", "vehicle_speed_kmh",
    "est_travel_minutes", "distance_x_is_rain", "distance_x_rain_severity",
    "est_travel_x_rain_severity", "prep_x_items", "subtotal_per_item",
    "distance_x_peak",
]
CATEGORICAL_FEATURES = ["city_zone", "courier_vehicle", "weather"]


def engineer(raw: pd.DataFrame) -> pd.DataFrame:
    """Raw order columns -> model features. Missing trips stay NaN here and are
    imputed (median) inside the pipeline, so the median is learned from train only."""
    df = raw.copy()

    t = pd.to_datetime(df["order_placed_at"])
    df["hour"] = t.dt.hour
    df["day_of_week"] = t.dt.dayofweek
    df["month"] = t.dt.month
    df["is_weekend"] = (df["day_of_week"] >= 5).astype(int)
    df["is_peak_hour"] = df["hour"].isin(PEAK_HOURS).astype(int)

    df["weather_missing"] = df["weather"].isna().astype(int)
    df["weather"] = df["weather"].fillna("unknown")
    df["trips_missing"] = df["courier_trips_completed"].isna().astype(int)
    df["courier_trips_completed"] = df["courier_trips_completed"].astype(float)
    df["log_trips"] = np.log1p(df["courier_trips_completed"])
    df["is_new_courier"] = (df["courier_trips_completed"] < 50).astype(int)

    df["rain_severity"] = df["weather"].map(RAIN_SEVERITY)
    df["is_rain"] = (df["rain_severity"] > 0).astype(int)

    df["vehicle_speed_kmh"] = df["courier_vehicle"].map(VEHICLE_SPEED_KMH)
    df["est_travel_minutes"] = df["distance_km"] / df["vehicle_speed_kmh"] * 60
    df["distance_x_is_rain"] = df["distance_km"] * df["is_rain"]
    df["distance_x_rain_severity"] = df["distance_km"] * df["rain_severity"]
    df["est_travel_x_rain_severity"] = df["est_travel_minutes"] * (1 + 0.5 * df["rain_severity"])
    df["prep_x_items"] = df["restaurant_avg_prep_minutes"] * df["items_count"]
    df["subtotal_per_item"] = df["order_subtotal"] / df["items_count"]
    df["distance_x_peak"] = df["distance_km"] * df["is_peak_hour"]

    return df[NUMERIC_FEATURES + CATEGORICAL_FEATURES]
