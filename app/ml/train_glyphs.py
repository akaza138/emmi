"""Train a unified 784 -> 192 -> 60 MLP for Digits, Alphabets, and Math Symbols.

Classes (60):
- Digits: 0-9 (10)
- Uppercase letters: A-Z (26)
- Distinct lowercase letters: a, b, d, e, f, g, h, n, q, r, t (11)
- Math & logic symbols: +, -, ×, ÷, =, (, ), <, >, √, π, ∑, ∫ (13)

Exports `static/model/glyph_weights.json` with explicit `labels` and `categories`
metadata so Emmi's live browser network and backend adapter adapt dynamically to
any class list.
"""

from __future__ import annotations

import json
import math
import random
from pathlib import Path
from typing import Sequence

import numpy as np
from fontTools.ttLib import TTFont
from PIL import Image, ImageDraw, ImageFilter, ImageFont

from app.ml.train_digits import (
    FONTS_DIR,
    FONT_CANDIDATES,
    _catmull_rom_points,
    _digit_strokes,
    _draw_thick_polyline,
    _jitter_pts,
    normalize_28x28,
)

DIGITS = list("0123456789")
UPPER = list("ABCDEFGHIJKLMNOPQRSTUVWXYZ")
LOWER = list("abdefghnqrt")
SYMBOLS = ["+", "-", "×", "÷", "=", "(", ")", "<", ">", "√", "π", "∑", "∫"]

LABELS: list[str] = DIGITS + UPPER + LOWER + SYMBOLS

CATEGORY_MAP: dict[str, str] = {
    **{c: "digit" for c in DIGITS},
    **{c: "alphabet" for c in UPPER + LOWER},
    **{c: "symbol" for c in SYMBOLS},
}

PLAIN_WORDS: dict[str, str] = {
    "0": "a closed, tall loop",
    "1": "a single near-vertical stroke",
    "2": "a curve across the top that slides into a flat base",
    "3": "two bumps stacked on the right",
    "4": "an angle with a vertical stroke crossing it",
    "5": "a flat top, a stroke down the left and a belly curving right",
    "6": "a long curve down the left that closes into a loop",
    "7": "a stroke across the top and a diagonal down to the left",
    "8": "two loops stacked on top of each other",
    "9": "a loop at the top with a tail going down",
    "+": "two perpendicular lines crossing at the center (addition)",
    "-": "a single horizontal stroke (minus / subtraction)",
    "×": "two diagonal strokes crossing at the center (multiplication)",
    "÷": "a horizontal bar with dots above and below (division)",
    "=": "two parallel horizontal bars (equals)",
    "(": "a curved arc opening to the right (left parenthesis)",
    ")": "a curved arc opening to the left (right parenthesis)",
    "<": "an angled chevron pointing left (less than)",
    ">": "an angled chevron pointing right (greater than)",
    "√": "a check-like hook extending into an upper bar (square root)",
    "π": "two vertical legs beneath a flat top bar (pi)",
    "∑": "an angular zig-zag with horizontal top and bottom arms (summation)",
    "∫": "a tall S-curved vertical sweep (integral)",
}


def load_font_glyph_map() -> dict[str, list[Path]]:
    """Map each label character to system fonts that actually contain that glyph."""
    available = [FONTS_DIR / name for name in FONT_CANDIDATES if (FONTS_DIR / name).exists()]
    font_cmaps: list[tuple[Path, set[int]]] = []
    for fp in available:
        try:
            tt = TTFont(str(fp), fontNumber=0)
            cmap = tt.getBestCmap() or {}
            font_cmaps.append((fp, set(cmap.keys())))
        except Exception:
            continue

    mapping: dict[str, list[Path]] = {}
    for ch in LABELS:
        code = ord(ch)
        mapping[ch] = [fp for fp, cp in font_cmaps if code in cp]
    return mapping


def _extra_strokes(ch: str, rng: random.Random) -> list[list[tuple[float, float]]] | None:
    """Custom handwritten Bezier/polyline strokes for common math symbols & letters."""
    if ch == "+":
        return [
            _jitter_pts([(0.5, 0.2), (0.5, 0.8)], rng, 0.02),
            _jitter_pts([(0.2, 0.5), (0.8, 0.5)], rng, 0.02),
        ]
    if ch == "-":
        return [_jitter_pts([(0.16, 0.5), (0.5, 0.5), (0.84, 0.5)], rng, 0.015)]
    if ch == "=":
        return [
            _jitter_pts([(0.18, 0.36), (0.82, 0.36)], rng, 0.018),
            _jitter_pts([(0.18, 0.64), (0.82, 0.64)], rng, 0.018),
        ]
    if ch == "×":
        return [
            _jitter_pts([(0.22, 0.22), (0.78, 0.78)], rng, 0.022),
            _jitter_pts([(0.78, 0.22), (0.22, 0.78)], rng, 0.022),
        ]
    if ch == "÷":
        return [
            _jitter_pts([(0.18, 0.5), (0.82, 0.5)], rng, 0.018),
            _jitter_pts([(0.49, 0.25), (0.51, 0.27)], rng, 0.01),
            _jitter_pts([(0.49, 0.73), (0.51, 0.75)], rng, 0.01),
        ]
    if ch == "(":
        return [_jitter_pts([(0.65, 0.14), (0.42, 0.32), (0.36, 0.50), (0.42, 0.68), (0.65, 0.86)], rng, 0.02)]
    if ch == ")":
        return [_jitter_pts([(0.35, 0.14), (0.58, 0.32), (0.64, 0.50), (0.58, 0.68), (0.35, 0.86)], rng, 0.02)]
    if ch == "<":
        return [_jitter_pts([(0.76, 0.20), (0.24, 0.50), (0.76, 0.80)], rng, 0.02)]
    if ch == ">":
        return [_jitter_pts([(0.24, 0.20), (0.76, 0.50), (0.24, 0.80)], rng, 0.02)]
    if ch == "√":
        variant = rng.random()
        if variant < 0.45:
            return [_jitter_pts([(0.14, 0.54), (0.26, 0.54), (0.38, 0.84), (0.56, 0.20), (0.86, 0.20)], rng, 0.02)]
        # Steep/long-roofed radical matching handwritten √2ab
        top_x = rng.uniform(0.24, 0.46)
        top_y = rng.uniform(0.16, 0.28)
        end_y = top_y + rng.uniform(-0.08, 0.04)
        return [_jitter_pts([(0.14, 0.56), (0.26, 0.86), (top_x, top_y), (0.88, end_y)], rng, 0.02)]
    if ch == "π":
        return [
            _jitter_pts([(0.18, 0.28), (0.82, 0.26)], rng, 0.018),
            _jitter_pts([(0.36, 0.28), (0.34, 0.78)], rng, 0.02),
            _jitter_pts([(0.64, 0.27), (0.66, 0.74), (0.75, 0.78)], rng, 0.02),
        ]
    if ch == "∑":
        return [_jitter_pts([(0.76, 0.18), (0.24, 0.18), (0.54, 0.50), (0.24, 0.82), (0.76, 0.82)], rng, 0.02)]
    if ch == "∫":
        return [_jitter_pts([(0.68, 0.16), (0.54, 0.16), (0.50, 0.50), (0.46, 0.84), (0.32, 0.84)], rng, 0.02)]
    if ch == "A":
        return [
            _jitter_pts([(0.20, 0.84), (0.50, 0.16), (0.80, 0.84)], rng, 0.022),
            _jitter_pts([(0.30, 0.56), (0.70, 0.56)], rng, 0.02),
        ]
    if ch == "B":
        return [
            _jitter_pts([(0.26, 0.16), (0.26, 0.84)], rng, 0.02),
            _jitter_pts([(0.26, 0.16), (0.64, 0.20), (0.68, 0.36), (0.26, 0.48), (0.72, 0.60), (0.70, 0.80), (0.26, 0.84)], rng, 0.02),
        ]
    if ch == "C":
        return [_jitter_pts([(0.74, 0.24), (0.50, 0.15), (0.26, 0.34), (0.24, 0.64), (0.48, 0.85), (0.76, 0.76)], rng, 0.022)]
    if ch == "E":
        return [
            _jitter_pts([(0.72, 0.18), (0.28, 0.18), (0.28, 0.82), (0.74, 0.82)], rng, 0.02),
            _jitter_pts([(0.28, 0.50), (0.64, 0.50)], rng, 0.02),
        ]
    if ch == "F":
        return [
            _jitter_pts([(0.74, 0.18), (0.28, 0.18), (0.28, 0.84)], rng, 0.02),
            _jitter_pts([(0.28, 0.50), (0.64, 0.50)], rng, 0.02),
        ]
    if ch == "H":
        return [
            _jitter_pts([(0.26, 0.16), (0.26, 0.84)], rng, 0.02),
            _jitter_pts([(0.74, 0.16), (0.74, 0.84)], rng, 0.02),
            _jitter_pts([(0.26, 0.50), (0.74, 0.50)], rng, 0.02),
        ]
    if ch == "X":
        return [
            _jitter_pts([(0.22, 0.16), (0.78, 0.84)], rng, 0.022),
            _jitter_pts([(0.78, 0.16), (0.22, 0.84)], rng, 0.022),
        ]
    if ch == "Y":
        return [
            _jitter_pts([(0.22, 0.16), (0.50, 0.50), (0.78, 0.16)], rng, 0.022),
            _jitter_pts([(0.50, 0.50), (0.50, 0.84)], rng, 0.02),
        ]
    if ch == "Z":
        return [_jitter_pts([(0.22, 0.18), (0.78, 0.18), (0.22, 0.82), (0.78, 0.82)], rng, 0.022)]
    if ch == "a":
        if rng.random() < 0.78:
            # Single-storey handwritten 'a' (oval + right vertical stem + optional exit tail)
            pts = [
                (0.68, 0.34), (0.48, 0.26), (0.28, 0.38), (0.26, 0.64),
                (0.46, 0.78), (0.68, 0.64), (0.70, 0.30), (0.72, 0.76), (0.84, 0.72),
            ]
            return [_jitter_pts(pts, rng, 0.022)]
        # Double-storey handwritten 'a'
        return [_jitter_pts([(0.32, 0.28), (0.58, 0.24), (0.68, 0.42), (0.68, 0.78), (0.40, 0.80), (0.28, 0.64), (0.48, 0.50), (0.68, 0.54)], rng, 0.02)]
    if ch == "b":
        # Tall left stem + lower-right loop (handwritten 'b')
        return [
            _jitter_pts([
                (0.28, 0.14), (0.28, 0.84), (0.48, 0.84),
                (0.72, 0.68), (0.68, 0.46), (0.46, 0.42), (0.28, 0.54),
            ], rng, 0.022)
        ]
    if ch == "d":
        return [
            _jitter_pts([
                (0.72, 0.14), (0.72, 0.84), (0.48, 0.84),
                (0.28, 0.68), (0.30, 0.46), (0.52, 0.42), (0.72, 0.54),
            ], rng, 0.022)
        ]
    if ch == "e":
        return [_jitter_pts([(0.28, 0.54), (0.72, 0.50), (0.68, 0.30), (0.46, 0.26), (0.26, 0.44), (0.28, 0.72), (0.52, 0.82), (0.76, 0.72)], rng, 0.022)]
    if ch == "f":
        return [
            _jitter_pts([(0.72, 0.22), (0.56, 0.14), (0.44, 0.28), (0.44, 0.86)], rng, 0.02),
            _jitter_pts([(0.26, 0.46), (0.68, 0.46)], rng, 0.02),
        ]
    if ch == "g":
        return [_jitter_pts([(0.68, 0.34), (0.46, 0.26), (0.28, 0.42), (0.34, 0.62), (0.56, 0.64), (0.68, 0.34), (0.68, 0.78), (0.46, 0.88), (0.28, 0.80)], rng, 0.022)]
    if ch == "h":
        return [_jitter_pts([(0.28, 0.14), (0.28, 0.84), (0.30, 0.52), (0.52, 0.42), (0.72, 0.52), (0.72, 0.84)], rng, 0.022)]
    if ch == "n":
        return [_jitter_pts([(0.28, 0.30), (0.28, 0.82), (0.30, 0.46), (0.54, 0.34), (0.72, 0.48), (0.74, 0.82)], rng, 0.022)]
    if ch == "q":
        return [_jitter_pts([(0.68, 0.34), (0.46, 0.26), (0.28, 0.42), (0.34, 0.62), (0.56, 0.64), (0.68, 0.34), (0.68, 0.88), (0.80, 0.78)], rng, 0.022)]
    if ch == "r":
        return [_jitter_pts([(0.32, 0.32), (0.32, 0.82), (0.34, 0.50), (0.54, 0.34), (0.74, 0.40)], rng, 0.022)]
    if ch == "t":
        return [
            _jitter_pts([(0.44, 0.16), (0.44, 0.76), (0.58, 0.84), (0.74, 0.78)], rng, 0.02),
            _jitter_pts([(0.26, 0.38), (0.68, 0.38)], rng, 0.02),
        ]
    return None


def render_stroke_glyph(ch: str, rng: random.Random) -> np.ndarray | None:
    """Render a hand-drawn stroke sample if a stroke template exists for `ch`."""
    if ch.isdigit():
        strokes = _digit_strokes(int(ch), rng)
    else:
        strokes = _extra_strokes(ch, rng)
    if not strokes:
        return None

    size = 280
    img = Image.new("L", (size, size), 0)
    draw = ImageDraw.Draw(img)

    angle = math.radians(rng.uniform(-14, 14))
    shear = rng.uniform(-0.20, 0.20)
    sx = rng.uniform(0.84, 1.12)
    sy = rng.uniform(0.86, 1.10)
    brush = rng.uniform(12.0, 28.0)
    ca, sa = math.cos(angle), math.sin(angle)

    def xform(pt: tuple[float, float]) -> tuple[float, float]:
        x = (pt[0] - 0.5) * sx
        y = (pt[1] - 0.5) * sy
        x = x + shear * y
        rx = x * ca - y * sa
        ry = x * sa + y * ca
        return (140.0 + rx * 200.0, 140.0 + ry * 200.0)

    for ctrl in strokes:
        smooth = _catmull_rom_points(ctrl, steps=12)
        pts = [xform(p) for p in smooth]
        _draw_thick_polyline(draw, pts, brush)

    if rng.random() < 0.35:
        img = img.filter(ImageFilter.GaussianBlur(radius=rng.uniform(0.5, 1.6)))
    return normalize_28x28(img)


def render_font_glyph(ch: str, fonts: list[Path], rng: random.Random) -> np.ndarray | None:
    """Render any glyph (digit, letter, symbol) from verified fonts with augmentation."""
    size = 140
    img = Image.new("L", (size, size), 0)
    draw = ImageDraw.Draw(img)
    font_path = rng.choice(fonts)
    font_size = rng.randint(72, 106)
    font = ImageFont.truetype(str(font_path), font_size)
    stroke_w = rng.randint(0, 3)
    draw.text((70, 70), ch, fill=255, font=font, anchor="mm", stroke_width=stroke_w, stroke_fill=255)

    angle = rng.uniform(-14, 14)
    shear = rng.uniform(-0.20, 0.20)
    img = img.rotate(angle, resample=Image.Resampling.BICUBIC, fillcolor=0)
    img = img.transform(
        (size, size),
        Image.Transform.AFFINE,
        (1, shear, -shear * 70, 0, 1, 0),
        resample=Image.Resampling.BICUBIC,
        fillcolor=0,
    )
    if rng.random() < 0.35:
        img = img.filter(ImageFilter.MaxFilter(3))
    if rng.random() < 0.40:
        img = img.filter(ImageFilter.GaussianBlur(radius=rng.uniform(0.3, 1.1)))
    return normalize_28x28(img)


def build_glyph_dataset(
    samples_per_class_train: int = 520,
    samples_per_class_val: int = 80,
    seed: int = 101,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Generate balanced train and validation splits across all 60 classes."""
    rng = random.Random(seed)
    font_map = load_font_glyph_map()

    def gen(per_cls: int) -> tuple[np.ndarray, np.ndarray]:
        total = per_cls * len(LABELS)
        xs = np.zeros((total, 784), dtype=np.float32)
        ys = np.zeros(total, dtype=np.int64)
        idx = 0
        for cls_idx, ch in enumerate(LABELS):
            fonts = font_map[ch]
            for _ in range(per_cls):
                vec = None
                attempts = 0
                while vec is None and attempts < 8:
                    attempts += 1
                    use_stroke = rng.random() < 0.55
                    if use_stroke:
                        vec = render_stroke_glyph(ch, rng)
                    if vec is None and fonts:
                        vec = render_font_glyph(ch, fonts, rng)
                if vec is None:
                    raise RuntimeError(f"Failed rendering sample for glyph {ch!r}")
                xs[idx] = vec
                ys[idx] = cls_idx
                idx += 1
        perm = np.random.default_rng(seed + total).permutation(total)
        return xs[perm], ys[perm]

    return (*gen(samples_per_class_train), *gen(samples_per_class_val))


def train_glyph_mlp(
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_val: np.ndarray,
    y_val: np.ndarray,
    hidden: int = 192,
    epochs: int = 24,
    batch_size: int = 160,
    lr: float = 2.6e-3,
    weight_decay: float = 8e-5,
    seed: int = 101,
) -> dict:
    """Train 784 -> 192 -> 60 ReLU MLP with Adam and cosine learning rate decay."""
    num_classes = len(LABELS)
    np_rng = np.random.default_rng(seed)
    w1 = np_rng.normal(0.0, math.sqrt(2.0 / 784), size=(hidden, 784)).astype(np.float32)
    b1 = np.zeros(hidden, dtype=np.float32)
    w2 = np_rng.normal(0.0, math.sqrt(2.0 / hidden), size=(num_classes, hidden)).astype(np.float32)
    b2 = np.zeros(num_classes, dtype=np.float32)

    params = [w1, b1, w2, b2]
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    beta1, beta2, eps = 0.9, 0.999, 1e-8
    step = 0
    n = x_train.shape[0]
    best_acc = 0.0
    best_params = [p.copy() for p in params]

    for epoch in range(1, epochs + 1):
        perm = np_rng.permutation(n)
        cur_lr = lr * 0.5 * (1.0 + math.cos(math.pi * (epoch - 1) / epochs))
        for start in range(0, n, batch_size):
            idx = perm[start : start + batch_size]
            xb = x_train[idx]
            yb = y_train[idx]
            bs = xb.shape[0]

            noise = np_rng.normal(0.0, 0.02, size=xb.shape).astype(np.float32)
            xb_noisy = np.clip(xb + noise, 0.0, 1.0)

            z1 = xb_noisy @ w1.T + b1
            h1 = np.maximum(0.0, z1)
            drop_mask = (np_rng.random(h1.shape) > 0.12).astype(np.float32) / 0.88
            h1_drop = h1 * drop_mask
            logits = h1_drop @ w2.T + b2
            logits -= logits.max(axis=1, keepdims=True)
            exp_l = np.exp(logits)
            probs = exp_l / exp_l.sum(axis=1, keepdims=True)

            d_logits = probs
            d_logits[np.arange(bs), yb] -= 1.0
            d_logits /= bs

            gw2 = d_logits.T @ h1_drop + weight_decay * w2
            gb2 = d_logits.sum(axis=0)
            dh1 = (d_logits @ w2) * drop_mask
            dz1 = dh1 * (z1 > 0)
            gw1 = dz1.T @ xb_noisy + weight_decay * w1
            gb1 = dz1.sum(axis=0)

            step += 1
            for p, g, mp, vp in zip(params, [gw1, gb1, gw2, gb2], m, v):
                mp[:] = beta1 * mp + (1.0 - beta1) * g
                vp[:] = beta2 * vp + (1.0 - beta2) * (g * g)
                m_hat = mp / (1.0 - beta1**step)
                v_hat = vp / (1.0 - beta2**step)
                p -= cur_lr * m_hat / (np.sqrt(v_hat) + eps)

        val_h = np.maximum(0.0, x_val @ w1.T + b1)
        val_logits = val_h @ w2.T + b2
        val_acc = float((val_logits.argmax(axis=1) == y_val).mean())
        if val_acc > best_acc:
            best_acc = val_acc
            best_params = [p.copy() for p in params]
        if epoch % 6 == 0 or epoch == epochs:
            print(f"Epoch {epoch:2d}/{epochs} - val_acc={val_acc:.4f} (best={best_acc:.4f})")

    bw1, bb1, bw2, bb2 = best_params
    return {
        "meta": {
            "name": "Emmi Multi-Glyph MLP v1",
            "architecture": f"784 -> {hidden} (ReLU) -> {num_classes} (Softmax)",
            "input_size": 784,
            "hidden_size": hidden,
            "output_size": num_classes,
            "val_accuracy": round(best_acc, 4),
            "train_samples": int(x_train.shape[0]),
            "classes_summary": "Digits (0-9), Alphabets (A-Z, a-t), Math Symbols (+ - × ÷ = ( ) < > √ π ∑ ∫)",
        },
        "labels": LABELS,
        "categories": [CATEGORY_MAP[ch] for ch in LABELS],
        "descriptions": {ch: PLAIN_WORDS.get(ch, f"handwritten {CATEGORY_MAP[ch]} '{ch}'") for ch in LABELS},
        "w1": [[round(float(v), 4) for v in row] for row in bw1],
        "b1": [round(float(v), 4) for v in bb1],
        "w2": [[round(float(v), 4) for v in row] for row in bw2],
        "b2": [round(float(v), 4) for v in bb2],
    }


def main() -> None:
    out_path = Path(__file__).resolve().parents[2] / "static" / "model" / "glyph_weights.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    print(f"Building 60-class dataset ({len(LABELS)} classes)...")
    x_tr, y_tr, x_va, y_va = build_glyph_dataset()
    print(f"Dataset ready: train={x_tr.shape}, val={x_va.shape}. Training MLP...")
    payload = train_glyph_mlp(x_tr, y_tr, x_va, y_va)
    out_path.write_text(json.dumps(payload, separators=(",", ":"), ensure_ascii=False), encoding="utf-8")
    size_kb = out_path.stat().st_size / 1024.0
    print(f"Saved {out_path} ({size_kb:.1f} KB), val_accuracy={payload['meta']['val_accuracy']}")


if __name__ == "__main__":
    main()
