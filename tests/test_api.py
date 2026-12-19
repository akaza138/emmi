"""Backend API and ML pipeline tests for Emmi (no auth, multi-class & formula support)."""

from __future__ import annotations

import base64
import io
import random
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from PIL import Image, ImageDraw
from reportlab.pdfgen import canvas as pdf_canvas
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from app.database import Base, get_db
from app.main import app as fastapi_app
from app.ml.adapter import BuiltinModelAdapter, EmmiModelAdapter, get_model_adapter
from app.ml.train_glyphs import render_stroke_glyph


@pytest.fixture()
def client(tmp_path: Path):
    """Provide a TestClient backed by a fresh temporary SQLite database."""
    db_file = tmp_path / "test_emmi.db"
    eng = create_engine(f"sqlite:///{db_file}", connect_args={"check_same_thread": False}, future=True)
    TestingSession = sessionmaker(bind=eng, autoflush=False, autocommit=False, expire_on_commit=False)
    import app.models  # noqa: F401

    Base.metadata.create_all(bind=eng)

    def override_get_db():
        db = TestingSession()
        try:
            yield db
        finally:
            db.close()

    fastapi_app.dependency_overrides[get_db] = override_get_db
    with TestClient(fastapi_app) as tc:
        yield tc
    fastapi_app.dependency_overrides.clear()
    eng.dispose()


def _make_glyph_image_bytes(glyphs: list[str]) -> bytes:
    """Create a white-paper image containing synthetic drawn digits/letters/symbols side by side."""
    img = Image.new("RGB", (max(320, len(glyphs) * 120 + 40), 140), (250, 248, 240))
    rng = random.Random(123)
    for idx, ch in enumerate(glyphs):
        vec = render_stroke_glyph(ch, rng)
        assert vec is not None
        patch = Image.fromarray(((1.0 - vec.reshape(28, 28)) * 255).astype("uint8"), mode="L").resize((70, 70))
        rgb_patch = Image.merge("RGB", (patch, patch, patch))
        img.paste(rgb_patch, (30 + idx * 120, 35))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def _make_formula_data_url() -> str:
    """Render a white-on-black handwritten formula `2 + 3 = 5` as a canvas PNG data URL."""
    img = Image.new("RGB", (560, 200), (0, 0, 0))
    draw = ImageDraw.Draw(img)
    draw.line([(40, 60), (90, 55), (90, 95), (40, 145), (95, 145)], fill=(255, 255, 255), width=12)
    draw.line([(165, 65), (165, 135)], fill=(255, 255, 255), width=12)
    draw.line([(130, 100), (200, 100)], fill=(255, 255, 255), width=12)
    draw.line([(240, 60), (290, 60), (285, 95), (250, 100), (290, 110), (290, 145), (240, 145)], fill=(255, 255, 255), width=12)
    draw.line([(335, 85), (395, 85)], fill=(255, 255, 255), width=12)
    draw.line([(335, 118), (395, 118)], fill=(255, 255, 255), width=12)
    draw.line([(495, 60), (445, 60), (445, 100), (495, 105), (495, 145), (440, 145)], fill=(255, 255, 255), width=12)

    buf = io.BytesIO()
    img.save(buf, format="PNG")
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/png;base64,{b64}"


def _make_sample_pdf_bytes(text: str) -> bytes:
    buf = io.BytesIO()
    c = pdf_canvas.Canvas(buf)
    c.setFont("Helvetica", 18)
    c.drawString(72, 720, text)
    c.save()
    return buf.getvalue()


def test_health_and_clean_index_without_manual_toggles(client: TestClient):
    res = client.get("/api/health")
    assert res.status_code == 200
    assert res.json() == {"status": "ok"}

    page = client.get("/")
    assert page.status_code == 200
    assert "Emmi" in page.text
    assert "/static/js/app.js" in page.text
    for removed in (
        "github.com",
        "Light theme",
        "Log in",
        "Create account",
        "v-login",
        "v-signup",
        "v-account",
        "drawModeTabs",
        "upTabs",
        "scopeSelect",
    ):
        assert removed not in page.text


def test_model_info_and_multiclass_predictions(client: TestClient):
    info = client.get("/api/model/info")
    assert info.status_code == 200
    body = info.json()
    assert body["is_custom"] is False
    assert body["digit_model"]["input_size"] == 784
    assert body["digit_model"]["output_size"] == 60
    assert "A" in body["labels"]
    assert "+" in body["labels"]
    assert "∑" in body["labels"]

    rng = random.Random(999)
    for target, scope in [("0", "digit"), ("7", "digit"), ("A", "alphabet"), ("E", "alphabet"), ("+", "symbol"), ("=", "symbol"), ("∑", "symbol")]:
        vec = render_stroke_glyph(target, rng)
        assert vec is not None
        res = client.post("/api/model/predict", json={"pixels": vec.tolist(), "scope": scope})
        assert res.status_code == 200
        pred = res.json()
        assert pred["label"] == target
        assert pred["confidence"] > 0.6


def test_formula_segmentation_and_decoding(client: TestClient):
    data_url = _make_formula_data_url()
    res = client.post("/api/model/predict-formula", json={"image_data_url": data_url, "scope": "formula"})
    assert res.status_code == 200
    body = res.json()
    assert len(body["symbols"]) == 5
    labels = [s["label"] for s in body["symbols"]]
    assert "+" in labels
    assert "=" in labels
    assert body["expression"]


def test_stroke_segmentation_for_nested_root_and_touching_letters(client: TestClient):
    # Simulate '√2ab' drawn on the 280x280 pad: √ overhangs 2, and a's tail touches b
    strokes = [
        # √
        {"w": 16, "p": [[18, 130], [32, 195], [40, 62], [118, 42]]},
        # 2 nested under √ roof
        {"w": 16, "p": [[64, 96], [82, 76], [102, 82], [96, 114], [64, 150], [106, 150]]},
        # a whose exit tail touches b's stem at x=166
        {"w": 16, "p": [[156, 98], [132, 92], [122, 120], [138, 146], [156, 132], [158, 96], [158, 144], [166, 140]]},
        # b touching a's tail at x=166
        {"w": 16, "p": [[166, 54], [166, 146], [192, 144], [206, 124], [194, 102], [168, 108]]},
    ]
    res = client.post(
        "/api/model/predict-formula",
        json={"image_data_url": "data:image/png;base64,iVBORw0KGgo=", "scope": "auto", "strokes": strokes},
    )
    assert res.status_code == 200
    body = res.json()
    labels = [s["label"] for s in body["symbols"]]
    assert len(labels) == 4
    assert labels == ["√", "2", "a", "b"]
    assert body["expression"] == "√2ab"
    assert body["latex"] == r"\sqrt{2}ab"

    # When √ roof extends across all of 2ab, LaTeX groups the full radicand
    strokes_full_roof = [
        {"w": 16, "p": [[18, 130], [32, 195], [40, 62], [208, 42]]},
        *strokes[1:],
    ]
    res_full = client.post(
        "/api/model/predict-formula",
        json={"image_data_url": "data:image/png;base64,iVBORw0KGgo=", "scope": "auto", "strokes": strokes_full_roof},
    )
    assert res_full.status_code == 200
    assert res_full.json()["latex"] == r"\sqrt{2ab}"


def test_recognitions_history_relabel_and_export(client: TestClient):
    pixels = [0.0] * 784
    pixels[100] = 0.9
    created = client.post(
        "/api/recognitions",
        json={
            "predicted_label": "+",
            "confidence": 0.91,
            "top3": [["+", 0.91], ["×", 0.06], ["t", 0.03]],
            "pixels": pixels,
            "source": "draw",
        },
    )
    assert created.status_code == 201
    rec_id = created.json()["id"]

    created_formula = client.post(
        "/api/recognitions",
        json={
            "predicted_label": "A + B = C",
            "confidence": 0.88,
            "top3": [["A + B = C", 0.88]],
            "pixels": pixels,
            "source": "formula",
            "note": "A + B = C",
        },
    )
    assert created_formula.status_code == 201

    patched = client.patch(f"/api/recognitions/{rec_id}", json={"true_label": "×"})
    assert patched.status_code == 200
    assert patched.json()["true_label"] == "×"

    hist = client.get("/api/recognitions/history?source=draw&label=%2B")
    assert hist.status_code == 200
    data = hist.json()
    assert len(data["recognitions"]) == 1
    assert data["stats"]["labeled_samples"] == 1
    assert data["stats"]["saved_drawings"] == 2

    exp_json = client.get("/api/recognitions/export?fmt=json")
    assert exp_json.status_code == 200
    assert any(row["label"] == "×" for row in exp_json.json())

    exp_csv = client.get("/api/recognitions/export?fmt=csv")
    assert exp_csv.status_code == 200
    assert "px_783" in exp_csv.text

    assert client.delete(f"/api/recognitions/{rec_id}").status_code == 200


def test_upload_auto_identifies_image_and_pdf(client: TestClient):
    # Math formula image -> auto-detected as math
    img_bytes = _make_glyph_image_bytes(["2", "+", "3"])
    res_img = client.post(
        "/api/upload/analyze",
        files={"file": ("formula.png", img_bytes, "image/png")},
        data={"mode": "auto"},
    )
    assert res_img.status_code == 200
    up_body = res_img.json()
    assert up_body["mode"] == "math"
    assert len(up_body["segments"]) >= 3
    assert up_body["preview_data_url"].startswith("data:image/png;base64,")

    # PDF document -> auto-detected as notes
    pdf_bytes = _make_sample_pdf_bytes("Emmi PDF Notes 2026")
    res_pdf = client.post(
        "/api/upload/analyze",
        files={"file": ("notes.pdf", pdf_bytes, "application/pdf")},
        data={"mode": "auto"},
    )
    assert res_pdf.status_code == 200
    pdf_body = res_pdf.json()
    assert pdf_body["mode"] == "notes"
    assert "Emmi PDF Notes 2026" in pdf_body["extracted_text"]
    if pdf_body["preview_data_url"] is not None:
        assert pdf_body["preview_data_url"].startswith("data:image/png;base64,")

    # Large geometric shapes -> auto-detected as diagram
    diag = Image.new("RGB", (400, 300), (255, 255, 255))
    ddraw = ImageDraw.Draw(diag)
    ddraw.rectangle((20, 40, 170, 220), outline=(20, 20, 20), width=6)
    ddraw.rectangle((220, 40, 380, 220), outline=(20, 20, 20), width=6)
    dbuf = io.BytesIO()
    diag.save(dbuf, format="PNG")
    res_diag = client.post(
        "/api/upload/analyze",
        files={"file": ("flow.png", dbuf.getvalue(), "image/png")},
    )
    assert res_diag.status_code == 200
    assert res_diag.json()["mode"] == "diagram"

    hist = client.get("/api/recognitions/history?source=upload")
    assert hist.status_code == 200
    assert len(hist.json()["uploads"]) == 3
    assert hist.json()["stats"]["saved_uploads"] == 3

    bad = client.post(
        "/api/upload/analyze",
        files={"file": ("bad.exe", b"mz", "application/octet-stream")},
    )
    assert bad.status_code == 400


def test_custom_adapter_subclass_contract():
    class DummyCustom(EmmiModelAdapter):
        name = "Dummy Net"
        is_custom = True

        def model_info(self):
            return {"adapter_name": self.name, "is_custom": True}

        def predict_digit(self, pixels_784, scope="auto"):
            return {"label": "∑", "digit": "∑", "category": "symbol", "confidence": 0.99, "probs": [0.0], "top3": [["∑", 0.99]]}

        def predict_formula(self, image_data_url, scope="formula"):
            return {
                "expression": "x^2 + 1",
                "latex": "x^2 + 1",
                "model_name": self.name,
                "is_custom_model": True,
                "confidence": 0.96,
                "symbols": [],
                "note": "ok",
            }

        def analyze_upload(self, file_bytes, filename, content_type, mode):
            return {
                "filename": filename,
                "content_type": content_type,
                "mode": mode,
                "model_name": self.name,
                "is_custom_model": True,
                "summary": "Custom ok",
                "extracted_text": "custom output",
                "segments": [],
                "preview_data_url": None,
            }

    d = DummyCustom()
    assert d.predict_digit([0.0] * 784)["label"] == "∑"
    assert d.predict_formula("data:image/png;base64,")["latex"] == "x^2 + 1"
    assert isinstance(get_model_adapter(), BuiltinModelAdapter)
