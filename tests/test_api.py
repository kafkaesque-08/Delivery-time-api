from fastapi.testclient import TestClient
from app.main import app

ORDER = {
    "restaurant_avg_prep_minutes": 15, "city_zone": "downtown", "distance_km": 4.2,
    "items_count": 3, "order_subtotal": 28.5, "courier_vehicle": "bike",
    "courier_trips_completed": 150, "weather": "clear",
    "order_placed_at": "2025-08-12T19:30:00",
}


def test_health_and_predict():
    with TestClient(app) as c:
        assert c.get("/health").json()["model_loaded"] is True
        r = c.post("/predict", json=ORDER)
        assert r.status_code == 200
        assert 5 < r.json()["predicted_delivery_minutes"] < 120


def test_rain_and_distance_increase_time():
    with TestClient(app) as c:
        base = c.post("/predict", json=ORDER).json()["predicted_delivery_minutes"]
        rainy = c.post("/predict", json={**ORDER, "weather": "heavy_rain"}).json()["predicted_delivery_minutes"]
        far = c.post("/predict", json={**ORDER, "distance_km": 9}).json()["predicted_delivery_minutes"]
        assert rainy > base and far > base


def test_missing_optional_fields_ok():
    with TestClient(app) as c:
        o = {k: v for k, v in ORDER.items() if k not in ("weather", "courier_trips_completed", "order_placed_at")}
        assert c.post("/predict", json=o).status_code == 200


def test_bad_input_rejected():
    with TestClient(app) as c:
        assert c.post("/predict", json={**ORDER, "courier_vehicle": "helicopter"}).status_code == 422
        assert c.post("/predict", json={**ORDER, "distance_km": -3}).status_code == 422
