"""Connects the Colab notebook's trained networks to Emmi.

Put the notebook's files in `models/` (or point EMMI_CHECKPOINT_DIR elsewhere). For each
network Emmi uses the ONNX file if onnxruntime is installed, else the PyTorch checkpoint:

    char_cnn.onnx | char_cnn.pt          -> single glyphs (digits + letters)        Phase 2
    crnn.onnx     | crnn.pt              -> Notes uploads (page -> text)             Phase 3
    formula_encoder.onnx + formula_decoder.onnx + formula_vocab.json
                  | formula_model.pt     -> Draw-pad formulas + Math uploads (LaTeX) Phase 4

Make the ONNX files with `python -m app.ml.notebook_nets` (needs torch) or the notebook's
Phase 6 cell. Each network is optional; whatever is missing stays on Emmi's built-in MLP.

EMMI_CRNN_MODE=lines   if your CRNN was trained on IAM lines (default: words)
EMMI_FORMULA_BEAM=1    greedy decoding, fastest on a free-tier CPU (default: 3)
"""

from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import Any

from app.config import BASE_DIR
from app.ml.adapter import BuiltinModelAdapter, EmmiModelAdapter
from app.ml.digit_mlp import decode_data_url_image, format_expression, load_upload_visual

logger = logging.getLogger(__name__)

CHECKPOINT_DIR = Path(os.environ.get("EMMI_CHECKPOINT_DIR", str(BASE_DIR / "models")))
CHAR_CKPT = CHECKPOINT_DIR / "char_cnn.pt"
CRNN_CKPT = CHECKPOINT_DIR / "crnn.pt"
FORMULA_CKPT = CHECKPOINT_DIR / "formula_model.pt"
CHAR_ONNX = CHECKPOINT_DIR / "char_cnn.onnx"
CRNN_ONNX = CHECKPOINT_DIR / "crnn.onnx"
FORMULA_ONNX = CHECKPOINT_DIR / "formula_decoder.onnx"  # + formula_encoder.onnx, formula_vocab.json


def _backend(onnx_path: Path, pt_path: Path):
    """Pick the module that will load this network: nb_onnx, notebook_nets (torch), or None."""
    if onnx_path.exists():
        try:
            from app.ml import nb_onnx
            return nb_onnx, onnx_path
        except ImportError:
            pass
    if pt_path.exists():
        try:
            from app.ml import notebook_nets
            return notebook_nets, pt_path
        except ImportError:
            pass
    return None, None


class CustomEmmiModel(EmmiModelAdapter):
    name = "Emmi + notebook networks"
    is_custom = True

    def __init__(self) -> None:
        self._fallback = BuiltinModelAdapter()
        self.char = self.lines = self.formula = None
        self.load_errors: dict[str, str] = {}
        self.backends: dict[str, str] = {}
        beam = int(os.environ.get("EMMI_FORMULA_BEAM", "3"))
        by_words = os.environ.get("EMMI_CRNN_MODE", "words").lower() != "lines"

        def _load(key: str, onnx_path: Path, pt_path: Path, loader):
            mod, path = _backend(onnx_path, pt_path)
            if mod is None:
                return None
            try:
                obj = loader(mod, path)
                self.backends[key] = "onnx" if path.suffix == ".onnx" else "torch"
                return obj
            except Exception as exc:  # a bad file should not take the whole server down
                self.load_errors[path.name] = str(exc)
                logger.warning("Could not load %s: %s", path.name, exc)
                return None

        self.char = _load("char_cnn", CHAR_ONNX, CHAR_CKPT, lambda m, p: m.load_char(p))
        self.lines = _load("crnn", CRNN_ONNX, CRNN_CKPT, lambda m, p: m.load_crnn(p, by_words=by_words))
        self.formula = _load(
            "formula", FORMULA_ONNX, FORMULA_CKPT,
            lambda m, p: m.load_formula(p.parent if p.suffix == ".onnx" else p, beam=beam),
        )

        if not (self.char or self.lines or self.formula):
            # Raising makes get_model_adapter() fall back to the built-in adapter.
            raise RuntimeError(f"no notebook models loaded from {CHECKPOINT_DIR}: {self.load_errors or 'none found'}")

        parts = []
        if self.char:
            parts.append("CharCNN (glyphs)")
        if self.lines:
            parts.append("CRNN + CTC (notes)")
        if self.formula:
            parts.append("Im2LaTeX Transformer (formulas)")
        self.description = (
            "Your notebook's networks: " + ", ".join(parts) + ". "
            "Math symbols, diagrams and anything not covered fall back to Emmi's built-in 784→192→60 MLP."
        )
        logger.info("Notebook models loaded: %s", ", ".join(parts))

    # ------------------------------------------------------------------ info
    def model_info(self) -> dict[str, Any]:
        base = self._fallback.model_info()
        meta = dict(base.get("digit_model") or {})
        if self.char:
            meta = {"name": "CharCNN (EMNIST balanced)", "architecture": "CNN 32-32-64-64-128 → 128 → 47"}
        return {
            "adapter_name": self.name,
            "is_custom": True,
            "description": self.description,
            "supported_modes": ["notes", "math", "diagram", "formula", "glyph"],
            "labels": self.char.labels if self.char else base.get("labels"),
            "digit_model": meta,
            "notebook_models": {
                "char_cnn": bool(self.char),
                "crnn": bool(self.lines),
                "formula": bool(self.formula),
                "checkpoint_dir": str(CHECKPOINT_DIR),
                "backends": self.backends,
                "load_errors": self.load_errors,
            },
        }

    # ---------------------------------------------------------------- glyphs
    def predict_digit(self, pixels_784: list[float], scope: str = "auto") -> dict[str, Any]:
        # EMNIST has no math symbols, so the symbol scope stays on the built-in MLP.
        if self.char and scope in ("auto", "digit", "alphabet"):
            return self.char.predict(pixels_784, scope=scope)
        return self._fallback.predict_digit(pixels_784, scope=scope)

    # ---------------------------------------------------------- segment help
    def _relabel(self, segments: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Let the CharCNN re-read each segmented digit/letter when it is more confident.

        The built-in MLP still owns math symbols (EMNIST has none), so a segment it calls a symbol
        keeps its label.
        """
        if not self.char:
            return segments
        for seg in segments:
            vec = seg.get("preview_28x28")
            if not vec or seg.get("category") == "symbol":
                continue
            pred = self.char.predict(vec)
            if pred["confidence"] > seg.get("confidence", 0.0):
                seg.update(label=pred["label"], category=pred["category"],
                           confidence=round(pred["confidence"], 4), top3=pred["top3"])
        return segments

    @staticmethod
    def _spaced_glyphs(segments: list[dict[str, Any]]) -> bool:
        """True when the upload is a few separate characters on one line (e.g. 'U 2'), not words."""
        if not 1 <= len(segments) <= 8:
            return False
        boxes = sorted((s["bbox"] for s in segments), key=lambda b: b[0])
        tops, bottoms = [b[1] for b in boxes], [b[1] + b[3] for b in boxes]
        if max(tops) >= min(bottoms):  # not all on one row
            return False
        widths = sorted(b[2] for b in boxes)
        min_gap = 0.35 * widths[len(widths) // 2]
        return all(nxt[0] - (cur[0] + cur[2]) > min_gap for cur, nxt in zip(boxes, boxes[1:]))

    # -------------------------------------------------------------- formulas
    def predict_formula(
        self,
        image_data_url: str,
        scope: str = "formula",
        strokes: list[dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        # The built-in pass still gives the per-symbol boxes the network view needs.
        result = self._fallback.predict_formula(image_data_url, scope=scope, strokes=strokes)
        result["model_name"] = self.name
        result["is_custom_model"] = True
        if self.char and result.get("symbols") and scope not in ("symbol",):
            syms = self._relabel(result["symbols"])
            result["expression"], result["latex"] = format_expression([s["label"] for s in syms], syms)
            result["confidence"] = round(sum(s["confidence"] for s in syms) / len(syms), 4)
        # The pad treats 0-1 symbols as a single glyph (browser MLP), so only read 2+ as a formula.
        if self.formula and scope in ("auto", "formula", "math") and len(result.get("symbols") or []) >= 2:
            latex, conf = self.formula.read(decode_data_url_image(image_data_url))
            if latex:
                result["latex"] = latex
                result["expression"] = latex
                result["confidence"] = round(conf, 4)
                result["note"] = (
                    f"Im2LaTeX read the whole formula; the {len(result['symbols'])} boxes below are "
                    "the built-in per-symbol view."
                )
        return result

    # --------------------------------------------------------------- uploads
    def analyze_upload(
        self,
        file_bytes: bytes,
        filename: str,
        content_type: str,
        mode: str = "auto",
    ) -> dict[str, Any]:
        result = self._fallback.analyze_upload(file_bytes, filename, content_type, mode)
        result["model_name"] = self.name
        result["is_custom_model"] = True

        img, pdf_text = load_upload_visual(file_bytes, content_type, filename)
        if img is None or pdf_text:  # a PDF with real text: the embedded text beats OCR
            return result

        segments = self._relabel(result.get("segments") or [])
        kind = result.get("mode")
        page = None
        if mode == "auto" and kind == "math" and self.lines:
            # a page with several written lines is notes, even if it contains '=' or '+' (e.g. code)
            page = self.lines.read_page(img)
            if page[1]["lines"] >= 2:
                kind = result["mode"] = "notes"
        if kind in ("notes", "glyph") and self.char and self._spaced_glyphs(segments):
            # a few separate characters: classify each one; the word-level CRNN is weak on lone letters
            text = " ".join(s["label"] for s in sorted(segments, key=lambda s: s["bbox"][0]))
            avg = sum(s["confidence"] for s in segments) / len(segments)
            result["extracted_text"] = text
            result["summary"] = (
                f"Read {len(segments)} separate character(s) with the CharCNN ({avg * 100:.0f}% average confidence)."
            )
        elif kind == "notes" and self.lines:
            text, info = page or self.lines.read_page(img)
            if text.strip():
                result["extracted_text"] = text
                result["summary"] = (
                    f"Read {info['lines']} line(s) with the CRNN + CTC network "
                    f"(deskewed {info['deskew_angle']}°)."
                )
        elif kind == "math" and self.formula:
            latex, conf = self.formula.read(img)
            if latex:
                result["extracted_text"] = f"LaTeX: {latex}"
                result["summary"] = f"Im2LaTeX read the formula ({conf * 100:.0f}% mean token confidence)."
        elif kind == "math" and segments:
            expr, latex = format_expression([s["label"] for s in segments], segments)
            result["extracted_text"] = f"Expression: {expr}\nLaTeX: {latex}"
            result["summary"] = (
                f"Math formula, read one symbol at a time ({len(segments)} symbols). "
                "Fractions and powers need the Im2LaTeX formula network, which isn't loaded yet."
            )
        return result
