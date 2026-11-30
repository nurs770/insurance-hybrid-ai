"""API тесттері (FastAPI TestClient)."""


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200 and r.json()["status"] == "ok"
    assert "sex" in r.json()["excluded_features"]


def test_predict_ok(client, normal):
    r = client.post("/predict", json=normal)
    assert r.status_code == 200
    assert {"decision", "predicted_cost", "package", "annual_premium"} <= r.json().keys()


def test_explain_ok(client, normal):
    r = client.post("/explain", json=normal)
    assert r.status_code == 200 and r.json()["top_features"]


def test_negative_empty_field(client, normal):
    body = {k: v for k, v in normal.items() if k != "age"}
    r = client.post("/predict", json=body)
    assert r.status_code == 422
    assert "бос" in r.json()["details"][0]["message"]


def test_negative_wrong_type(client, normal):
    r = client.post("/predict", json={**normal, "bmi": "семіз"})
    assert r.status_code == 422


def test_negative_impossible_value(client, normal):
    r = client.post("/predict", json={**normal, "age": 250})
    assert r.status_code == 422
    assert r.json()["details"][0]["rule"] == "R1"


def test_negative_unknown_region(client, normal):
    r = client.post("/predict", json={**normal, "region": "almaty"})
    assert r.status_code == 422


def test_negative_empty_body(client):
    r = client.post("/predict", json={})
    assert r.status_code == 422


def test_stats_after_predictions(client, normal):
    client.post("/predict", json=normal)
    r = client.get("/stats")
    assert r.status_code == 200 and r.json()["count"] >= 1
