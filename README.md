# Delivery Time Predictor

Predicts food-delivery time (minutes) from order, courier and weather details.
Served as a REST API with **FastAPI**, containerised with **Docker**.

## Results (8,000 orders, Mar–Aug 2025)

| Evaluation | MAE (min) | Notes |
|---|---|---|
| Mean-prediction baseline | 7.5–7.6 | guess the average every time |
| **Final model, 5-fold CV** | **3.19 ± 0.11** | ~58% lower error than baseline |
| Time-based holdout (train Mar–Jul, test Aug) | 2.81 | RMSE 4.5, R² 0.78, p90 error 5.5 min |

**Model:** outlier-robust Huber regression on engineered features.
Compared against Linear/Ridge regression (± log target), LightGBM and XGBoost:
gradient boosting gave no meaningful gain, so the simpler, interpretable model was kept.

**Key features:** prep time, distance, estimated travel time (distance / vehicle speed),
rain × distance interactions, peak-hour and weekday effects, courier experience.

## Project layout
```
app/features.py   feature engineering (shared by training AND serving)
app/pipeline.py   sklearn Pipeline: features -> impute/scale/one-hot -> Huber
app/main.py       FastAPI service  (/predict, /health, /metrics)
train.py          trains, evaluates (time split + CV), saves model/model.joblib
tests/            API tests (pytest)
Dockerfile
```

## Run locally
```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python train.py                  # creates model/model.joblib + metrics.json
pytest -q                        # optional: run tests
uvicorn app.main:app --reload    # http://localhost:8000/docs  (interactive UI)
```

## Example request
```bash
curl -X POST http://localhost:8000/predict -H "Content-Type: application/json" -d '{
  "restaurant_avg_prep_minutes": 15, "city_zone": "downtown", "distance_km": 4.2,
  "items_count": 3, "order_subtotal": 28.5, "courier_vehicle": "bike",
  "courier_trips_completed": 150, "weather": "clear",
  "order_placed_at": "2025-08-12T19:30:00"}'
# {"predicted_delivery_minutes": 40.0, "typical_error_minutes": 3.191}
```
`weather`, `courier_trips_completed` and `order_placed_at` are optional.

## Docker
```bash
python train.py                              # model must exist before building
docker build -t delivery-time-api .
docker run -p 8000:8000 delivery-time-api
```

## Deploy (free options)
- **Render:** New Web Service -> connect GitHub repo -> Runtime: Docker. Reads $PORT automatically.
- **Google Cloud Run:** `gcloud run deploy delivery-api --source . --allow-unauthenticated`
- **Hugging Face Spaces:** create a Docker Space and set `app_port` to 8000 in the Space README header.

## Limitations
- Vehicle speeds (15/25/30 km/h) are assumptions, not learned from data.
- Trained on one city's data over six months; no traffic or live kitchen-load signals.
- Retrain with `python train.py` whenever new data arrives.
