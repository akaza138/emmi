"""Public-deployment guards: admin token on edit/delete, per-IP rate limits, PORT handling."""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from app.database import _normalize_url


@pytest.fixture()
def client(tmp_path):
    """TestClient on a throwaway SQLite file, so tests never touch data/emmi.db."""
    from sqlalchemy import create_engine
    from sqlalchemy.orm import sessionmaker

    import app.models  # noqa: F401
    from app.database import Base, get_db
    from app.main import app

    eng = create_engine(f"sqlite:///{tmp_path / 't.db'}", connect_args={"check_same_thread": False})
    Base.metadata.create_all(bind=eng)
    Session = sessionmaker(bind=eng, expire_on_commit=False)

    def _db():
        db = Session()
        try:
            yield db
        finally:
            db.close()

    app.dependency_overrides[get_db] = _db
    with TestClient(app) as tc:
        yield tc
    app.dependency_overrides.clear()
    eng.dispose()


def _save(client) -> int:
    body = {"predicted_label": "A", "confidence": 0.9, "top3": [["A", 0.9]], "pixels": [0.0] * 784}
    return client.post("/api/recognitions", json=body).json()["id"]


def test_admin_token_protects_edit_and_delete(client, monkeypatch):
    from app.routers import recognitions

    monkeypatch.setattr(recognitions, "ADMIN_TOKEN", "s3cret")
    rid = _save(client)
    assert client.patch(f"/api/recognitions/{rid}", json={"true_label": "B"}).status_code == 403
    assert client.delete(f"/api/recognitions/{rid}").status_code == 403
    assert client.delete(f"/api/recognitions/{rid}", headers={"X-Emmi-Admin": "wrong"}).status_code == 403
    assert client.delete(f"/api/recognitions/{rid}", headers={"X-Emmi-Admin": "s3cret"}).status_code == 200


def test_no_token_configured_keeps_local_editing_open(client, monkeypatch):
    from app.routers import recognitions

    monkeypatch.setattr(recognitions, "ADMIN_TOKEN", "")
    rid = _save(client)
    assert client.delete(f"/api/recognitions/{rid}").status_code == 200


def test_rate_limit_per_ip(client, monkeypatch):
    from app import main

    monkeypatch.setitem(main.RATE_LIMITS, "/api/model/predict", 2)
    main._hits.clear()
    body = {"pixels": [0.0] * 784, "scope": "auto"}
    hdr = {"X-Forwarded-For": "203.0.113.7"}
    codes = [client.post("/api/model/predict", json=body, headers=hdr).status_code for _ in range(3)]
    assert codes == [200, 200, 429]
    other = client.post("/api/model/predict", json=body, headers={"X-Forwarded-For": "203.0.113.8"})
    assert other.status_code == 200
    main._hits.clear()


def test_postgres_urls_get_a_driver():
    assert _normalize_url("postgres://u:p@h/db") == "postgresql+psycopg://u:p@h/db"
    assert _normalize_url("postgresql://u:p@h/db") == "postgresql+psycopg://u:p@h/db"
    assert _normalize_url("sqlite:///x.db") == "sqlite:///x.db"
