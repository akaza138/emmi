"""Checks the Colab-notebook networks plug into Emmi (random weights; tests wiring, not accuracy)."""

from __future__ import annotations

import base64
import io

import pytest
from PIL import Image, ImageDraw

torch = pytest.importorskip("torch")


_PATHS = {
    "CHAR_CKPT": "char_cnn.pt", "CRNN_CKPT": "crnn.pt", "FORMULA_CKPT": "formula_model.pt",
    "CHAR_ONNX": "char_cnn.onnx", "CRNN_ONNX": "crnn.onnx", "FORMULA_ONNX": "formula_decoder.onnx",
}


@pytest.fixture(scope="module")
def checkpoint_dir(tmp_path_factory):
    from app.ml import notebook_nets as nets

    d = tmp_path_factory.mktemp("ck")
    torch.manual_seed(0)
    torch.save(nets.CharCNN(47).state_dict(), d / "char_cnn.pt")
    torch.save(nets.CRNN().state_dict(), d / "crnn.pt")
    itos = ["<pad>", "<sos>", "<eos>", "<unk>", "+", "1", "2", "=", "x", "^", "{", "}", "\\frac"]
    torch.save({"model": nets.Im2LaTeX(len(itos)).state_dict(), "itos": itos}, d / "formula_model.pt")
    pytest.importorskip("onnxruntime")
    nets.export_onnx(d, d / "onnx")
    return d


@pytest.fixture(params=["torch", "onnx"])
def custom_adapter(request, checkpoint_dir, monkeypatch):
    from app.ml import custom_model

    for attr, fname in _PATHS.items():
        is_onnx = fname.endswith(".onnx")
        if request.param == "onnx":
            path = checkpoint_dir / "onnx" / fname if is_onnx else checkpoint_dir / "missing.pt"
        else:
            path = checkpoint_dir / "missing.onnx" if is_onnx else checkpoint_dir / fname
        monkeypatch.setattr(custom_model, attr, path)
    adapter = custom_model.CustomEmmiModel()
    assert set(adapter.backends.values()) == {request.param}
    return adapter


def _png(img: Image.Image) -> bytes:
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def test_loads_all_three_networks(custom_adapter):
    info = custom_adapter.model_info()
    assert info["is_custom"] is True
    nm = info["notebook_models"]
    assert nm["char_cnn"] and nm["crnn"] and nm["formula"] and nm["load_errors"] == {}


def test_glyph_prediction_shape(custom_adapter):
    out = custom_adapter.predict_digit([0.0] * 784, scope="auto")
    assert len(out["probs"]) == 47 and out["label"] in out["labels"]
    assert custom_adapter.predict_digit([0.0] * 784, scope="digit")["category"] == "digit"
    assert custom_adapter.predict_digit([0.0] * 784, scope="symbol")["category"] == "symbol"  # built-in MLP


def test_formula_and_uploads_run(custom_adapter):
    pad = Image.new("RGBA", (560, 560), (0, 0, 0, 0))
    d = ImageDraw.Draw(pad)
    for line in [((60, 200), (140, 300)), ((140, 200), (60, 300)), ((200, 250), (280, 250)), ((330, 200), (400, 300))]:
        d.line(line, fill=(20, 20, 20, 255), width=14)
    url = "data:image/png;base64," + base64.b64encode(_png(pad)).decode()
    res = custom_adapter.predict_formula(url, scope="auto")
    assert res["is_custom_model"] and len(res["symbols"]) >= 2

    page = Image.new("L", (900, 300), 255)
    d = ImageDraw.Draw(page)
    d.text((40, 60), "Hello world", fill=0, font_size=48)
    d.text((40, 170), "second line", fill=0, font_size=48)
    notes = custom_adapter.analyze_upload(_png(page), "n.png", "image/png", "notes")
    assert "CRNN" in notes["summary"]
    math = custom_adapter.analyze_upload(_png(page), "m.png", "image/png", "math")
    assert math["mode"] == "math" and math["model_name"] == custom_adapter.name


def test_no_checkpoints_means_builtin(tmp_path, monkeypatch):
    from app.ml import custom_model
    from app.ml.adapter import BuiltinModelAdapter, get_model_adapter

    for name in _PATHS:
        monkeypatch.setattr(custom_model, name, tmp_path / "missing")
    assert isinstance(get_model_adapter(force_reload=True), BuiltinModelAdapter)


def test_spaced_glyphs_heuristic():
    from app.ml.custom_model import CustomEmmiModel

    seg = lambda x, w=40: {"bbox": [x, 10, w, 60]}
    assert CustomEmmiModel._spaced_glyphs([seg(10), seg(120)])  # 'U   2'
    assert not CustomEmmiModel._spaced_glyphs([seg(10), seg(52), seg(94)])  # letters touching: a word
    assert not CustomEmmiModel._spaced_glyphs([{"bbox": [10, 10, 40, 40]}, {"bbox": [120, 200, 40, 40]}])  # two rows
