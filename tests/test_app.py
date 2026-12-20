from app import app
from schema import FEATURES


def client():
    return app.test_client()


def test_home():
    response = client().get("/")
    assert response.status_code == 200
    assert all(f.encode() in response.data for f in FEATURES)


def test_health():
    assert client().get("/health").json["status"] == "ok"


def test_valid_inputs():
    low = dict(zip(FEATURES, [5, 1, 1, 1, 2, 1, 3, 1, 1]))
    high = dict(zip(FEATURES, [8, 10, 10, 8, 7, 10, 9, 7, 1]))
    for values, label in [(low, b"Benign (2)"), (high, b"Malignant (4)")]:
        response = client().post("/", data=values)
        assert response.status_code == 200
        assert b"Model output: " + label in response.data


def test_invalid_inputs():
    for invalid in ["", "0", "11", "2.5", "text"]:
        data = {feature: "5" for feature in FEATURES}
        data[FEATURES[0]] = invalid
        response = client().post("/", data=data)
        assert response.status_code == 400
        assert b"whole number from 1 to 10" in response.data


def test_missing_field():
    assert client().post("/", data={}).status_code == 400
