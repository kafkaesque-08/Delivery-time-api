import json
from contextlib import asynccontextmanager
from datetime import datetime
from pathlib import Path
from typing import Literal, Optional

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from .features import RAW_COLUMNS

MODEL_DIR = Path(__file__).resolve().parent.parent / "model"
state = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Load once at startup, not on every request
    state["model"] = joblib.load(MODEL_DIR / "model.joblib")
    metrics_file = MODEL_DIR / "metrics.json"
    state["metrics"] = json.loads(metrics_file.read_text()) if metrics_file.exists() else {}
    yield
    state.clear()


app = FastAPI(
    title="Delivery Time Predictor",
    description="Predicts food delivery time (minutes) from order, courier and weather details.",
    version="1.0.0",
    lifespan=lifespan,
)


class OrderIn(BaseModel):
    restaurant_avg_prep_minutes: float = Field(..., ge=0, le=120, examples=[15])
    city_zone: Literal["downtown", "midtown", "uptown", "suburbs_north", "suburbs_south"]
    distance_km: float = Field(..., gt=0, le=50, examples=[4.2])
    items_count: int = Field(..., ge=1, le=50, examples=[3])
    order_subtotal: float = Field(..., gt=0, examples=[28.5])
    courier_vehicle: Literal["bike", "scooter", "car"]
    courier_trips_completed: Optional[float] = Field(None, ge=0, description="Leave out if unknown")
    weather: Optional[Literal["clear", "cloudy", "rain", "heavy_rain"]] = Field(
        None, description="Leave out if unknown")
    order_placed_at: Optional[datetime] = Field(
        None, description="ISO timestamp. Defaults to the current time.")


class PredictionOut(BaseModel):
    predicted_delivery_minutes: float
    typical_error_minutes: Optional[float]


@app.get("/health")
def health():
    return {"status": "ok", "model_loaded": "model" in state}


@app.get("/metrics")
def metrics():
    return state.get("metrics", {})


@app.post("/predict", response_model=PredictionOut)
def predict(order: OrderIn):
    row = order.model_dump()
    row["order_placed_at"] = row["order_placed_at"] or datetime.now()
    frame = pd.DataFrame([row])[RAW_COLUMNS]
    try:
        minutes = float(state["model"].predict(frame)[0])
    except Exception as exc:  # surface a clean error instead of a stack trace
        raise HTTPException(status_code=500, detail=f"Prediction failed: {exc}")
    cv_mae = state["metrics"].get("cv_5fold_mae_mean")
    return PredictionOut(predicted_delivery_minutes=round(max(minutes, 1.0), 1),
                         typical_error_minutes=cv_mae)
