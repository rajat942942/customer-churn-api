import app as churn


def test_health_includes_environment():
    response = churn.app.test_client().get("/health")
    assert response.status_code == 200
    assert response.json["environment"] in {"dev", "sit", "uat", "prod"}


def test_predict_returns_binary_result_and_probability():
    response = churn.app.test_client().post(
        "/predict",
        json={"tenure_months": 12, "monthly_spend": 42.5, "support_tickets": 2},
    )
    assert response.status_code == 200
    assert response.json["prediction"] in {0, 1}
    assert 0.0 <= response.json["class_probability"] <= 1.0


def test_rejects_negative_or_missing_features():
    client = churn.app.test_client()
    assert client.post("/predict", json={"tenure_months": -1}).status_code == 400
    assert client.post("/predict", json={}).status_code == 400
    assert client.post(
        "/predict",
        json={"tenure_months": float("nan"), "monthly_spend": 1, "support_tickets": 0},
    ).status_code == 400
