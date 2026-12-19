"""Train a standard 784 -> 128 -> 10 MLP for handwritten digits (0-9).

Generates diverse synthetic handwritten-style digits using both parametric
Bezier strokes (matching mouse/touch canvas strokes) and system handwriting/type
fonts with affine + thickness augmentations, then exports JSON weights
compatible with Emmi's live browser forward pass (`static/model/digit_weights.json`)
and PyTorch/NumPy model loaders.
"""

from __future__ import annotations

import json
import math
import os
import random
from pathlib import Path
from typing import Sequence

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

FONTS_DIR = Path(r"C:\Windows\Fonts")
FONT_CANDIDATES = [
    "Inkfree.ttf",
    "segoesc.ttf",
    "segoescb.ttf",
    "segoepr.ttf",
    "segoeprb.ttf",
    "BRADHITC.TTF",
    "comic.ttf",
    "comicbd.ttf",
    "mvboli.ttf",
    "FRSCRIPT.TTF",
    "SCRIPTBL.TTF",
    "georgia.ttf",
    "georgiab.ttf",
    "georgiai.ttf",
    "arial.ttf",
    "arialbd.ttf",
    "ariali.ttf",
    "consola.ttf",
    "consolab.ttf",
    "times.ttf",
    "timesbd.ttf",
    "verdana.ttf",
    "verdanab.ttf",
    "calibri.ttf",
    "trebuc.ttf",
]


def load_available_fonts() -> list[Path]:
    """Return paths to existing font files on the system."""
    return [FONTS_DIR / name for name in FONT_CANDIDATES if (FONTS_DIR / name).exists()]


def normalize_28x28(img: Image.Image) -> np.ndarray | None:
    """Mirror Emmi's browser canvas normalization into a 784-element float vector."""
    arr = np.asarray(img.convert("L"), dtype=np.uint8)
    ys, xs = np.where(arr > 40)
    if xs.size == 0:
        return None
    x0, x1 = int(xs.min()), int(xs.max())
    y0, y1 = int(ys.min()), int(ys.max())
    w, h = x1 - x0 + 1, y1 - y0 + 1
    scale = 20.0 / max(w, h)
    dw = max(1, int(round(w * scale)))
    dh = max(1, int(round(h * scale)))

    crop = img.convert("L").crop((x0, y0, x1 + 1, y1 + 1))
    resized = crop.resize((dw, dh), Image.Resampling.BICUBIC)
    canvas = Image.new("L", (28, 28), 0)
    ox = int(round((28 - dw) / 2.0))
    oy = int(round((28 - dh) / 2.0))
    canvas.paste(resized, (ox, oy))
    return (np.asarray(canvas, dtype=np.float32).reshape(784) / 255.0)


def _catmull_rom_points(ctrl: Sequence[tuple[float, float]], steps: int = 24) -> list[tuple[float, float]]:
    """Interpolate smooth stroke points through control vertices."""
    if len(ctrl) < 2:
        return list(ctrl)
    pts = [ctrl[0], *ctrl, ctrl[-1]]
    out: list[tuple[float, float]] = []
    for i in range(1, len(pts) - 2):
        p0, p1, p2, p3 = pts[i - 1], pts[i], pts[i + 1], pts[i + 2]
        for s in range(steps):
            t = s / steps
            t2 = t * t
            t3 = t2 * t
            x = 0.5 * (
                (2 * p1[0])
                + (-p0[0] + p2[0]) * t
                + (2 * p0[0] - 5 * p1[0] + 4 * p2[0] - p3[0]) * t2
                + (-p0[0] + 3 * p1[0] - 3 * p2[0] + p3[0]) * t3
            )
            y = 0.5 * (
                (2 * p1[1])
                + (-p0[1] + p2[1]) * t
                + (2 * p0[1] - 5 * p1[1] + 4 * p2[1] - p3[1]) * t2
                + (-p0[1] + 3 * p1[1] - 3 * p2[1] + p3[1]) * t3
            )
            out.append((x, y))
    out.append(ctrl[-1])
    return out


def _draw_thick_polyline(draw: ImageDraw.ImageDraw, pts: Sequence[tuple[float, float]], width: float) -> None:
    """Render a smooth anti-aliased round-capped stroke on PIL ImageDraw."""
    if len(pts) < 2:
        return
    w_int = max(2, int(round(width)))
    r = w_int / 2.0
    for i in range(len(pts) - 1):
        draw.line([pts[i], pts[i + 1]], fill=255, width=w_int)
        x, y = pts[i]
        draw.ellipse((x - r, y - r, x + r, y + r), fill=255)
    x, y = pts[-1]
    draw.ellipse((x - r, y - r, x + r, y + r), fill=255)


def _jitter_pts(
    pts: Sequence[tuple[float, float]], rng: random.Random, amp: float = 0.035
) -> list[tuple[float, float]]:
    return [(x + rng.gauss(0, amp), y + rng.gauss(0, amp)) for x, y in pts]


def _digit_strokes(digit: int, rng: random.Random) -> list[list[tuple[float, float]]]:
    """Generate realistic multi-style stroke control points in normalized [0, 1]^2 space."""
    strokes: list[list[tuple[float, float]]] = []
    if digit == 0:
        rx = rng.uniform(0.22, 0.34)
        ry = rng.uniform(0.32, 0.40)
        cx, cy = 0.5, 0.5
        a0 = rng.uniform(-0.6, 0.6)
        n = 12
        pts = []
        for i in range(n + 1):
            ang = a0 + 2 * math.pi * i / n
            pts.append((cx + rx * math.cos(ang), cy + ry * math.sin(ang)))
        strokes.append(_jitter_pts(pts, rng, 0.02))
    elif digit == 1:
        variant = rng.random()
        x_top = rng.uniform(0.45, 0.58)
        x_bot = x_top + rng.uniform(-0.14, 0.06)
        if variant < 0.5:
            # Simple vertical / slight slant stroke
            strokes.append(_jitter_pts([(x_top, 0.14), (0.5 * (x_top + x_bot), 0.5), (x_bot, 0.86)], rng, 0.02))
        else:
            # Flag serif at top, optional base
            strokes.append(
                _jitter_pts(
                    [(x_top - rng.uniform(0.12, 0.22), rng.uniform(0.24, 0.34)), (x_top, 0.14), (x_bot, 0.86)],
                    rng,
                    0.02,
                )
            )
            if variant > 0.72:
                strokes.append(_jitter_pts([(x_bot - 0.16, 0.86), (x_bot + 0.16, 0.86)], rng, 0.015))
    elif digit == 2:
        variant = rng.random()
        base = [
            (0.26, 0.28),
            (0.42, 0.15),
            (0.68, 0.18),
            (0.75, 0.34),
            (0.55, 0.56),
            (0.25, 0.84),
        ]
        if variant < 0.25:
            base.extend([(0.34, 0.78), (0.48, 0.85), (0.76, 0.84)])
        elif variant < 0.55:
            # Narrow / cursive handwritten '2' with rounded upturned base
            base = [
                (0.22, 0.36),
                (0.38, 0.16),
                (0.60, 0.20),
                (0.64, 0.48),
                (0.52, 0.82),
                (0.68, 0.84),
                (0.84, 0.74),
            ]
        else:
            base.extend([(0.50, 0.84), (0.78, 0.84)])
        strokes.append(_jitter_pts(base, rng, 0.025))
    elif digit == 3:
        strokes.append(
            _jitter_pts(
                [
                    (0.28, 0.22),
                    (0.52, 0.14),
                    (0.73, 0.24),
                    (0.68, 0.41),
                    (0.44, 0.48),
                    (0.72, 0.56),
                    (0.76, 0.74),
                    (0.52, 0.86),
                    (0.25, 0.78),
                ],
                rng,
                0.025,
            )
        )
    elif digit == 4:
        if rng.random() < 0.65:
            # Open-top 4
            strokes.append(_jitter_pts([(0.32, 0.16), (0.24, 0.54), (0.78, 0.54)], rng, 0.022))
            strokes.append(_jitter_pts([(0.64, 0.16), (0.64, 0.86)], rng, 0.022))
        else:
            # Closed-top triangle 4
            strokes.append(_jitter_pts([(0.62, 0.16), (0.23, 0.56), (0.78, 0.56)], rng, 0.022))
            strokes.append(_jitter_pts([(0.62, 0.16), (0.62, 0.86)], rng, 0.022))
    elif digit == 5:
        if rng.random() < 0.5:
            # Two-stroke 5
            strokes.append(_jitter_pts([(0.33, 0.17), (0.28, 0.46), (0.56, 0.44), (0.74, 0.58), (0.70, 0.77), (0.48, 0.86), (0.26, 0.78)], rng, 0.024))
            strokes.append(_jitter_pts([(0.33, 0.17), (0.72, 0.17)], rng, 0.018))
        else:
            # One-stroke 5
            strokes.append(_jitter_pts([(0.72, 0.17), (0.33, 0.17), (0.28, 0.46), (0.56, 0.44), (0.74, 0.58), (0.68, 0.79), (0.46, 0.86), (0.25, 0.77)], rng, 0.024))
    elif digit == 6:
        strokes.append(
            _jitter_pts(
                [
                    (0.65, 0.16),
                    (0.42, 0.24),
                    (0.26, 0.50),
                    (0.26, 0.75),
                    (0.46, 0.86),
                    (0.70, 0.78),
                    (0.72, 0.57),
                    (0.50, 0.48),
                    (0.28, 0.58),
                ],
                rng,
                0.024,
            )
        )
    elif digit == 7:
        if rng.random() < 0.35:
            strokes.append(_jitter_pts([(0.24, 0.26), (0.26, 0.17), (0.74, 0.17), (0.44, 0.86)], rng, 0.022))
        else:
            strokes.append(_jitter_pts([(0.24, 0.17), (0.74, 0.17), (0.42, 0.86)], rng, 0.022))
        if rng.random() < 0.45:
            # Crossbar 7
            strokes.append(_jitter_pts([(0.36, 0.51), (0.68, 0.51)], rng, 0.02))
    elif digit == 8:
        if rng.random() < 0.65:
            # Continuous S-curve figure-8
            strokes.append(
                _jitter_pts(
                    [
                        (0.52, 0.46),
                        (0.70, 0.34),
                        (0.66, 0.18),
                        (0.48, 0.15),
                        (0.32, 0.26),
                        (0.36, 0.41),
                        (0.54, 0.49),
                        (0.74, 0.62),
                        (0.72, 0.79),
                        (0.50, 0.86),
                        (0.28, 0.78),
                        (0.29, 0.60),
                        (0.48, 0.47),
                    ],
                    rng,
                    0.02,
                )
            )
        else:
            # Stacked two circles
            for cy, r in [(0.32, 0.17), (0.68, 0.20)]:
                pts = [(0.5 + r * math.cos(2 * math.pi * i / 10), cy + r * math.sin(2 * math.pi * i / 10)) for i in range(11)]
                strokes.append(_jitter_pts(pts, rng, 0.02))
    else:  # 9
        stem_curve = rng.random() < 0.45
        loop = [
            (0.68, 0.36),
            (0.64, 0.18),
            (0.42, 0.16),
            (0.27, 0.29),
            (0.30, 0.47),
            (0.52, 0.52),
            (0.69, 0.38),
        ]
        if stem_curve:
            loop.extend([(0.68, 0.66), (0.56, 0.84), (0.34, 0.84)])
        else:
            loop.extend([(0.66, 0.64), (0.60, 0.86)])
        strokes.append(_jitter_pts(loop, rng, 0.023))
    return strokes


def render_stroke_digit(digit: int, rng: random.Random) -> np.ndarray | None:
    """Render a synthetic handwritten digit on a 280x280 pad and normalize to 28x28."""
    size = 280
    img = Image.new("L", (size, size), 0)
    draw = ImageDraw.Draw(img)

    angle = math.radians(rng.uniform(-16, 16))
    shear = rng.uniform(-0.22, 0.22)
    sx = rng.uniform(0.82, 1.15)
    sy = rng.uniform(0.85, 1.12)
    brush = rng.uniform(11.0, 29.0)
    ca, sa = math.cos(angle), math.sin(angle)

    def xform(pt: tuple[float, float]) -> tuple[float, float]:
        x = (pt[0] - 0.5) * sx
        y = (pt[1] - 0.5) * sy
        x = x + shear * y
        rx = x * ca - y * sa
        ry = x * sa + y * ca
        return (140.0 + rx * 200.0, 140.0 + ry * 200.0)

    for ctrl in _digit_strokes(digit, rng):
        smooth = _catmull_rom_points(ctrl, steps=14)
        pts = [xform(p) for p in smooth]
        _draw_thick_polyline(draw, pts, brush)

    if rng.random() < 0.35:
        img = img.filter(ImageFilter.GaussianBlur(radius=rng.uniform(0.6, 1.8)))
    return normalize_28x28(img)


def render_font_digit(digit: int, fonts: list[Path], rng: random.Random) -> np.ndarray | None:
    """Render a digit from system fonts with affine/thickness augmentations."""
    size = 140
    img = Image.new("L", (size, size), 0)
    draw = ImageDraw.Draw(img)
    font_path = rng.choice(fonts)
    font_size = rng.randint(76, 108)
    font = ImageFont.truetype(str(font_path), font_size)
    stroke_w = rng.randint(0, 3)
    draw.text((70, 70), str(digit), fill=255, font=font, anchor="mm", stroke_width=stroke_w, stroke_fill=255)

    angle = rng.uniform(-16, 16)
    shear = rng.uniform(-0.22, 0.22)
    img = img.rotate(angle, resample=Image.Resampling.BICUBIC, fillcolor=0)
    img = img.transform(
        (size, size),
        Image.Transform.AFFINE,
        (1, shear, -shear * 70, 0, 1, 0),
        resample=Image.Resampling.BICUBIC,
        fillcolor=0,
    )
    if rng.random() < 0.4:
        img = img.filter(ImageFilter.MaxFilter(3))
    if rng.random() < 0.4:
        img = img.filter(ImageFilter.GaussianBlur(radius=rng.uniform(0.4, 1.2)))
    return normalize_28x28(img)


def build_dataset(n_train: int = 24000, n_val: int = 4000, seed: int = 42) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Generate balanced train and validation splits."""
    rng = random.Random(seed)
    fonts = load_available_fonts()
    if not fonts:
        raise RuntimeError("No system fonts found for synthetic generation.")

    def gen(n: int) -> tuple[np.ndarray, np.ndarray]:
        xs = np.zeros((n, 784), dtype=np.float32)
        ys = np.zeros(n, dtype=np.int64)
        for i in range(n):
            d = i % 10
            vec = None
            while vec is None:
                if rng.random() < 0.65:
                    vec = render_stroke_digit(d, rng)
                else:
                    vec = render_font_digit(d, fonts, rng)
            xs[i] = vec
            ys[i] = d
        perm = np.random.default_rng(seed + n).permutation(n)
        return xs[perm], ys[perm]

    return (*gen(n_train), *gen(n_val))


def train_mlp(
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_val: np.ndarray,
    y_val: np.ndarray,
    hidden: int = 128,
    epochs: int = 22,
    batch_size: int = 128,
    lr: float = 2.5e-3,
    weight_decay: float = 1e-4,
    seed: int = 42,
) -> dict:
    """Train 784 -> 128 -> 10 ReLU MLP with Adam and cosine learning rate decay."""
    np_rng = np.random.default_rng(seed)
    w1 = np_rng.normal(0.0, math.sqrt(2.0 / 784), size=(hidden, 784)).astype(np.float32)
    b1 = np.zeros(hidden, dtype=np.float32)
    w2 = np_rng.normal(0.0, math.sqrt(2.0 / hidden), size=(10, hidden)).astype(np.float32)
    b2 = np.zeros(10, dtype=np.float32)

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

            # Add subtle pixel jitter/noise for robustness
            noise = np_rng.normal(0.0, 0.02, size=xb.shape).astype(np.float32)
            xb_noisy = np.clip(xb + noise, 0.0, 1.0)

            # Forward
            z1 = xb_noisy @ w1.T + b1
            h1 = np.maximum(0.0, z1)
            # Dropout 0.15
            drop_mask = (np_rng.random(h1.shape) > 0.15).astype(np.float32) / 0.85
            h1_drop = h1 * drop_mask
            logits = h1_drop @ w2.T + b2
            logits -= logits.max(axis=1, keepdims=True)
            exp_l = np.exp(logits)
            probs = exp_l / exp_l.sum(axis=1, keepdims=True)

            # Backward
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
            grads = [gw1, gb1, gw2, gb2]
            for p, g, mp, vp in zip(params, grads, m, v):
                mp[:] = beta1 * mp + (1.0 - beta1) * g
                vp[:] = beta2 * vp + (1.0 - beta2) * (g * g)
                m_hat = mp / (1.0 - beta1**step)
                v_hat = vp / (1.0 - beta2**step)
                p -= cur_lr * m_hat / (np.sqrt(v_hat) + eps)

        # Validation accuracy
        val_h = np.maximum(0.0, x_val @ w1.T + b1)
        val_logits = val_h @ w2.T + b2
        val_acc = float((val_logits.argmax(axis=1) == y_val).mean())
        if val_acc > best_acc:
            best_acc = val_acc
            best_params = [p.copy() for p in params]
        if epoch % 5 == 0 or epoch == epochs:
            print(f"Epoch {epoch:2d}/{epochs} - val_acc={val_acc:.4f} (best={best_acc:.4f})")

    bw1, bb1, bw2, bb2 = best_params
    return {
        "meta": {
            "name": "Emmi Digit MLP v1",
            "architecture": "784 -> 128 (ReLU) -> 10 (Softmax)",
            "input_size": 784,
            "hidden_size": hidden,
            "output_size": 10,
            "val_accuracy": round(best_acc, 4),
            "train_samples": int(x_train.shape[0]),
        },
        "w1": [[round(float(v), 4) for v in row] for row in bw1],
        "b1": [round(float(v), 4) for v in bb1],
        "w2": [[round(float(v), 4) for v in row] for row in bw2],
        "b2": [round(float(v), 4) for v in bb2],
    }


def main() -> None:
    out_path = Path(__file__).resolve().parents[2] / "static" / "model" / "digit_weights.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    print("Building synthetic handwritten dataset...")
    x_tr, y_tr, x_va, y_va = build_dataset()
    print(f"Dataset ready: train={x_tr.shape}, val={x_va.shape}. Training MLP...")
    payload = train_mlp(x_tr, y_tr, x_va, y_va)
    out_path.write_text(json.dumps(payload, separators=(",", ":")), encoding="utf-8")
    size_kb = out_path.stat().st_size / 1024.0
    print(f"Saved {out_path} ({size_kb:.1f} KB), val_accuracy={payload['meta']['val_accuracy']}")


if __name__ == "__main__":
    main()
