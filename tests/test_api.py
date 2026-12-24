"""Run against migrated temporary databases, never the user's history."""
from datetime import datetime, timedelta, timezone
from io import BytesIO
from secrets import token_urlsafe

import jwt
import pytest
from alembic import command
from alembic.config import Config
from fastapi.testclient import TestClient
from PIL import Image
from sqlalchemy import create_engine
from sqlalchemy.orm import Session

from app.config import ROOT, Settings
from app.database import Prediction
from app.inference import MAX_BYTES, preprocess
from app.main import create_app

PHOTO = (ROOT / "examples/leaf.jpg").read_bytes()
VERSION = "cnn_s42_n100_all_lr0.001"


@pytest.fixture
def settings():
    return Settings(username="tester", password=token_urlsafe(24), secret=token_urlsafe(32))


@pytest.fixture
def engine(tmp_path):
    engine = create_engine(f"sqlite:///{tmp_path / 'test.db'}")
    config = Config(str(ROOT / "alembic.ini"))
    with engine.begin() as conn:
        config.attributes["connection"] = conn
        command.upgrade(config, "head")
    yield engine
    engine.dispose()


@pytest.fixture
def client(settings, engine):
    with TestClient(create_app(settings, engine)) as api:
        yield api


@pytest.fixture
def auth(client, settings):
    result = client.post("/auth/login", json={
        "username": settings.username, "password": settings.password.get_secret_value(),
    })
    assert result.status_code == 200
    token = result.json()["access_token"]
    claims = jwt.decode(token, settings.secret.get_secret_value(), algorithms=["HS256"])
    assert claims["sub"] == settings.username
    assert claims["exp"] - claims["iat"] == result.json()["expires_in"] == 1800
    return {"Authorization": f"Bearer {token}"}


def predict(client):
    response = client.post("/forward", files={"file": ("leaf.jpg", PHOTO, "image/jpeg")})
    assert response.status_code == 200
    return response.json()


def test_info_and_health(client):
    response = client.get("/info")
    assert response.status_code == 200
    assert response.json()["model"] == "SmallCNN"
    assert response.json()["model_version"] == VERSION
    assert response.json()["classes"] == 38
    assert "PlantVillage" in response.json()["description"]
    assert client.get("/health").json() == {"status": "ok", "database": "ready", "model": "ready"}


def test_docs(client):
    assert client.get("/docs").status_code == 200
    paths = client.get("/openapi.json").json()["paths"]
    assert "multipart/form-data" in paths["/forward"]["post"]["requestBody"]["content"]
    assert "application/json" in paths["/auth/login"]["post"]["requestBody"]["content"]
    assert paths["/history"]["delete"]["security"] == [{"HTTPBearer": []}]
    assert "422" in paths["/forward"]["post"]["responses"]


def test_checkpoint3_prediction(client, auth):
    # Reference: test.csv, PlantVillage image 05197bf29f630489f4ba.
    row = predict(client)
    assert (row["plant"], row["condition"]) == ("Apple", "Apple scab")
    assert row["confidence"] == pytest.approx(0.6899441, abs=1e-4)
    assert row["model_version"] == VERSION and row["inference_ms"] > 0
    assert client.get(f"/history/{row['id']}", headers=auth).json() == row
    assert client.get("/history", headers=auth).json() == [row]


def test_png_preserves_aspect_ratio(client):
    buffer = BytesIO()
    Image.new("L", (60, 120), color=90).save(buffer, "PNG")
    batch = preprocess(buffer.getvalue())
    assert tuple(batch.shape) == (1, 3, 128, 128)
    assert batch[0, 0, 64, 31].item() == pytest.approx((127 / 255 - 0.5) / 0.5, abs=1e-6)
    assert batch[0, 0, 64, 32].item() == pytest.approx((90 / 255 - 0.5) / 0.5, abs=1e-6)
    result = client.post("/forward", files={"file": ("gray.png", buffer.getvalue(), "image/png")})
    assert result.status_code == 200
    assert 0 <= result.json()["confidence"] <= 1


def test_invalid_files_never_stored(client, auth):
    assert client.post("/forward").status_code == 422
    for data in (b"", b"not a photo", PHOTO[:100]):
        result = client.post("/forward", files={"file": ("a.jpg", data, "image/jpeg")})
        assert result.status_code == 422
    assert client.post("/forward", files={"file": b"x" * (MAX_BYTES + 1)}).status_code == 413
    assert client.get("/history", headers=auth).json() == []


def test_invalid_login(client):
    assert client.post("/auth/login", json={"username": "tester", "password": "no"}).status_code == 401
    result = client.post("/auth/login", json={"password": "hidden-password"})
    assert result.status_code == 422 and "hidden-password" not in result.text


def test_protected_history(client, auth, settings):
    row = predict(client)
    secret = settings.secret.get_secret_value()
    now = datetime.now(timezone.utc)
    claims = {"sub": settings.username, "role": "admin", "exp": now + timedelta(minutes=5)}
    bad_tokens = [
        None, "invalid",
        jwt.encode(claims, token_urlsafe(32), algorithm="HS256"),
        jwt.encode({**claims, "exp": now - timedelta(seconds=1)}, secret, algorithm="HS256"),
        jwt.encode({"sub": settings.username}, secret, algorithm="HS256"),
        jwt.encode({"exp": claims["exp"]}, secret, algorithm="HS256"),
    ]
    for token in bad_tokens:
        headers = {"Authorization": f"Bearer {token}"} if token else {}
        for url in ("/history", f"/history/{row['id']}"):
            for method in (client.get, client.delete):
                response = method(url, headers=headers)
                assert response.status_code == 401
                assert response.headers["www-authenticate"] == "Bearer"
    guest = jwt.encode({**claims, "role": "guest"}, secret, algorithm="HS256")
    assert client.delete("/history", headers={"Authorization": f"Bearer {guest}"}).status_code == 403
    assert client.get("/history", headers=auth).json() == [row]


def test_filter_before_pagination(client, auth, engine):
    with Session(engine) as session:
        for i in range(1, 9):
            session.add(Prediction(
                plant="Apple" if i % 2 else "Tomato", condition="healthy" if i <= 6 else "Apple scab",
                confidence=0.7, model_version=VERSION, inference_ms=1,
            ))
        session.commit()
    def ids(params):
        response = client.get("/history", params=params, headers=auth)
        assert response.status_code == 200
        return [row["id"] for row in response.json()]

    first = ids({"plant": "apple", "limit": 2})
    second = ids({"plant": "apple", "limit": 2, "offset": 2})
    assert first + second == [7, 5, 3, 1] == ids({"plant": "Apple"})
    assert ids({"plant": "Apple", "condition": "healthy"}) == [5, 3, 1]
    assert ids({"plant": "Missing"}) == ids({"offset": 8}) == []
    for params in ({"limit": 0}, {"limit": -1}, {"offset": -1}, {"limit": 101}):
        assert client.get("/history", headers=auth, params=params).status_code == 422


def test_change_persists_after_restart(settings, engine):
    with TestClient(create_app(settings, engine)) as client:
        login = {"username": settings.username, "password": settings.password.get_secret_value()}
        token = client.post("/auth/login", json=login).json()["access_token"]
        auth = {"Authorization": f"Bearer {token}"}
        first, second = predict(client), predict(client)
        url = f"/history/{first['id']}"
        assert client.delete(url, headers=auth).json() == {"deleted": 1}
    with TestClient(create_app(settings, engine)) as restarted:
        assert restarted.get(url, headers=auth).status_code == 404
        assert restarted.delete(url, headers=auth).status_code == 404
        assert restarted.get("/history", headers=auth).json() == [second]
        assert restarted.delete("/history", headers=auth).json() == {"deleted": 1}
    with TestClient(create_app(settings, engine)) as restarted:
        assert restarted.get("/history", headers=auth).json() == []


def test_web_examples(client, auth):
    page = client.get("/")
    assert page.status_code == 200 and "Проверить лист" in page.text
    assert 'href="/docs"' in page.text and "Открыть Swagger" in page.text
    for asset in ("leaf.js", "style.css", "branch.svg"):
        assert client.get("/web/" + asset).status_code == 200
    examples = {
        "leaf": ("Apple", "Apple scab"),
        "tomato": ("Tomato", "healthy"),
        # The model misclassifies this grape leaf as a healthy raspberry.
        "grape": ("Raspberry", "healthy"),
    }
    for name, expected in examples.items():
        url = f"/examples/{name}.jpg"
        assert url in page.text
        photo = client.get(url)
        assert photo.headers["content-type"] == "image/jpeg"
        result = client.post("/forward", files={"file": (name + ".jpg", photo.content, "image/jpeg")})
        assert result.status_code == 200
        assert (result.json()["plant"], result.json()["condition"]) == expected
    assert len(client.get("/history", headers=auth).json()) == len(examples)
    assert client.get("/web/.env").status_code == 404
