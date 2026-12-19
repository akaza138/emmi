"""Multi-class (digits, alphabets, symbols) 784->H->C MLP and formula segmentation."""

from __future__ import annotations

import base64
import io
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageOps
from scipy import ndimage

from app.config import WEIGHTS_PATH

BINARY_OPERATORS = {"+", "-", "×", "÷", "=", "<", ">"}
LATEX_MAP = {
    "×": r"\times",
    "÷": r"\div",
    "√": r"\sqrt{}",
    "π": r"\pi",
    "∑": r"\sum",
    "∫": r"\int",
}


class GlyphMLP:
    """2-layer ReLU MLP supporting arbitrary class labels (digits, letters, math symbols)."""

    def __init__(self, weights_path: Path = WEIGHTS_PATH) -> None:
        self.weights_path = weights_path
        self.meta: dict[str, Any] = {}
        self.labels: list[str] = [str(i) for i in range(10)]
        self.categories: list[str] = ["digit"] * 10
        self.descriptions: dict[str, str] = {}
        self.w1: np.ndarray | None = None
        self.b1: np.ndarray | None = None
        self.w2: np.ndarray | None = None
        self.b2: np.ndarray | None = None
        self.reload()

    def reload(self) -> None:
        if not self.weights_path.exists():
            self.meta = {"name": "Uninitialized", "architecture": "784 -> 192 -> 60"}
            return
        data = json.loads(self.weights_path.read_text(encoding="utf-8"))
        self.meta = data.get("meta", {})
        self.w1 = np.asarray(data["w1"], dtype=np.float32)
        self.b1 = np.asarray(data["b1"], dtype=np.float32)
        self.w2 = np.asarray(data["w2"], dtype=np.float32)
        self.b2 = np.asarray(data["b2"], dtype=np.float32)
        num_out = int(self.b2.shape[0])
        self.labels = list(data.get("labels") or [str(i) for i in range(num_out)])
        self.categories = list(data.get("categories") or ["digit"] * len(self.labels))
        self.descriptions = dict(data.get("descriptions") or {})

    def predict(self, pixels_784: np.ndarray | list[float], scope: str = "auto") -> dict[str, Any]:
        """Run forward pass on a normalized 784-element grayscale vector in [0, 1]."""
        if self.w1 is None or self.b1 is None or self.w2 is None or self.b2 is None:
            raise RuntimeError(f"Model weights not found at {self.weights_path}")

        x = np.asarray(pixels_784, dtype=np.float32).reshape(784)
        h = np.maximum(0.0, self.w1 @ x + self.b1)
        logits = self.w2 @ h + self.b2

        # Restrict candidate classes if a specific category scope is selected
        if scope in ("digit", "alphabet", "symbol"):
            mask = np.array([cat == scope for cat in self.categories], dtype=bool)
            if mask.any():
                logits = np.where(mask, logits, -1e9)

        logits = logits - logits.max()
        exp_l = np.exp(logits)
        probs = exp_l / exp_l.sum()

        top_idx = int(probs.argmax())
        order = np.argsort(-probs)[:3]
        top_label = self.labels[top_idx]
        top_cat = self.categories[top_idx] if top_idx < len(self.categories) else "glyph"

        return {
            "label": top_label,
            "digit": top_idx if top_label.isdigit() else top_label,
            "category": top_cat,
            "confidence": float(probs[top_idx]),
            "probs": [round(float(p), 5) for p in probs],
            "top3": [[self.labels[int(k)], round(float(probs[k]), 5)] for k in order],
            "labels": self.labels,
        }


# Backwards-compatible alias
DigitMLP = GlyphMLP


def normalize_crop_28x28(gray_crop: Image.Image) -> np.ndarray | None:
    """Center a white-on-black foreground crop into a 28x28 float vector."""
    arr = np.asarray(gray_crop.convert("L"), dtype=np.uint8)
    ys, xs = np.where(arr > 40)
    if xs.size == 0:
        return None
    x0, x1 = int(xs.min()), int(xs.max())
    y0, y1 = int(ys.min()), int(ys.max())
    w, h = x1 - x0 + 1, y1 - y0 + 1
    scale = 20.0 / max(w, h)
    dw = max(1, int(round(w * scale)))
    dh = max(1, int(round(h * scale)))
    cropped = gray_crop.convert("L").crop((x0, y0, x1 + 1, y1 + 1))
    resized = cropped.resize((dw, dh), Image.Resampling.BICUBIC)
    canvas = Image.new("L", (28, 28), 0)
    ox = int(round((28 - dw) / 2.0))
    oy = int(round((28 - dh) / 2.0))
    canvas.paste(resized, (ox, oy))
    return (np.asarray(canvas, dtype=np.float32).reshape(784) / 255.0)


def _to_foreground_mask(gray: Image.Image) -> tuple[np.ndarray, np.ndarray]:
    """Detect ink polarity automatically and return (foreground_intensity, binary_mask)."""
    arr = np.asarray(gray, dtype=np.float32)
    border = np.concatenate([arr[0, :], arr[-1, :], arr[:, 0], arr[:, -1]])
    bg_lum = float(np.median(border)) if border.size else float(np.median(arr))
    if bg_lum >= 128.0:
        fg = np.clip(bg_lum - arr, 0.0, 255.0)
    else:
        fg = np.clip(arr - bg_lum, 0.0, 255.0)
    max_fg = float(fg.max())
    if max_fg > 1.0:
        fg = (fg / max_fg) * 255.0
    thresh = max(38.0, float(np.percentile(fg, 85)) * 0.45)
    mask = fg > thresh
    return fg.astype(np.uint8), mask


def _should_merge_vertical(
    a: tuple[int, int, int, int, set[int]],
    b: tuple[int, int, int, int, set[int]],
) -> bool:
    """Decide if two X-overlapping boxes form one multi-part glyph ('=', '÷', 'i', 'π').

    Avoids merging full characters nested inside a radical roof (like '√2ab').
    """
    ax0, ay0, ax1, ay1, _ = a
    bx0, by0, bx1, by1, _ = b
    aw, ah = max(1, ax1 - ax0), max(1, ay1 - ay0)
    bw, bh = max(1, bx1 - bx0), max(1, by1 - by0)

    x_ov = min(ax1, bx1) - max(ax0, bx0)
    if x_ov / min(aw, bw) < 0.45:
        return False

    y_ov = min(ay1, by1) - max(ay0, by0)
    v_gap = max(0, max(ay0, by0) - min(ay1, by1))
    max_h = max(ah, bh, 12)
    if v_gap > max(26, int(max_h * 1.35)):
        return False

    # Flat bars ('='), small dots/bars ('÷', 'i', 'j', 'π' roof bar) merge when vertically disjoint or tiny
    a_flat = (ah / aw) < 0.42
    b_flat = (bh / bw) < 0.42
    small_part = min(ah, bh) < 0.30 * max(ah, bh) and min(aw * ah, bw * bh) < 0.16 * max(aw * ah, bw * bh)
    if (a_flat and b_flat) or (y_ov <= 4 and (small_part or ((a_flat or b_flat) and v_gap <= 18))):
        return True

    # Two substantial non-flat components overlapping in Y where one sits under an overhang (e.g. √ + 2)
    if ax0 <= bx0 and bx0 > ax0 + 0.12 * aw and by0 > ay0 + 0.08 * ah:
        return False
    if bx0 <= ax0 and ax0 > bx0 + 0.12 * bw and ay0 > by0 + 0.08 * bh:
        return False

    # Only merge remaining closely centered broken strokes (e.g. split vertical stem)
    cx_a = (ax0 + ax1) * 0.5
    cx_b = (bx0 + bx1) * 0.5
    return abs(cx_a - cx_b) <= 0.25 * max(aw, bw)


def _merge_vertical_symbol_boxes(
    boxes: list[tuple[int, int, int, int, set[int]]]
) -> list[tuple[int, int, int, int, set[int]]]:
    """Merge vertically aligned components belonging to a single multi-part glyph."""
    if len(boxes) <= 1:
        return boxes
    merged = list(boxes)
    changed = True
    while changed:
        changed = False
        merged.sort(key=lambda b: b[0])
        out: list[tuple[int, int, int, int, set[int]]] = []
        used = [False] * len(merged)
        for i in range(len(merged)):
            if used[i]:
                continue
            cur = merged[i]
            x0, y0, x1, y1, ids = cur
            ids = set(ids)
            for j in range(i + 1, len(merged)):
                if used[j]:
                    continue
                cand = merged[j]
                if cand[0] > x1 + 6:
                    break
                if _should_merge_vertical((x0, y0, x1, y1, ids), cand):
                    x0, y0 = min(x0, cand[0]), min(y0, cand[1])
                    x1, y1 = max(x1, cand[2]), max(y1, cand[3])
                    ids |= cand[4]
                    used[j] = True
                    changed = True
            used[i] = True
            out.append((x0, y0, x1, y1, ids))
        merged = out
    return merged


def _sort_reading_order(items: list[Any], get_bbox) -> list[Any]:
    """Cluster items into lines via vertical Y-overlap, then sort left-to-right within each line."""
    if len(items) <= 1:
        return items
    by_y = sorted(items, key=lambda it: (get_bbox(it)[1] + get_bbox(it)[3]) * 0.5)
    lines: list[dict[str, Any]] = []
    for it in by_y:
        x0, y0, x1, y1 = get_bbox(it)
        ih = max(1, y1 - y0)
        cy = (y0 + y1) * 0.5
        placed = False
        for line in lines:
            ly0, ly1 = line["y0"], line["y1"]
            lh = max(1, ly1 - ly0)
            lcy = (ly0 + ly1) * 0.5
            y_ov = min(ly1, y1) - max(ly0, y0)
            if y_ov >= 0.25 * min(ih, lh) or abs(cy - lcy) <= 0.55 * max(ih, lh):
                line["items"].append(it)
                line["y0"] = min(ly0, y0)
                line["y1"] = max(ly1, y1)
                placed = True
                break
        if not placed:
            lines.append({"y0": y0, "y1": y1, "items": [it]})

    lines.sort(key=lambda ln: ln["y0"])
    ordered: list[Any] = []
    for ln in lines:
        ln["items"].sort(key=lambda it: get_bbox(it)[0])
        ordered.extend(ln["items"])
    return ordered


def _tight_bbox(patch: np.ndarray, ox: int, oy: int) -> tuple[int, int, int, int] | None:
    ys, xs = np.where(patch > 24)
    if xs.size == 0:
        return None
    x0, x1 = int(xs.min()), int(xs.max()) + 1
    y0, y1 = int(ys.min()), int(ys.max()) + 1
    return ox + x0, oy + y0, x1 - x0, y1 - y0


def _split_touching_patch(
    patch: np.ndarray,
    ox: int,
    oy: int,
    mlp: GlyphMLP,
    scope: str,
    depth: int = 0,
) -> list[tuple[np.ndarray, list[int], dict[str, Any]]]:
    """Recursively split touching handwritten characters using projection valleys + MLP confidence."""
    vec = normalize_crop_28x28(Image.fromarray(patch, mode="L"))
    if vec is None:
        return []
    whole_pred = mlp.predict(vec, scope=scope)
    tight = _tight_bbox(patch, ox, oy) or (ox, oy, patch.shape[1], patch.shape[0])
    single_result = [(vec, [tight[0], tight[1], tight[2], tight[3]], whole_pred)]

    if whole_pred["label"] == "√" and float(whole_pred["confidence"]) >= 0.60:
        return single_result

    ph, pw = patch.shape
    aspect = pw / max(1, ph)
    if depth >= 3 or pw < 20 or ph < 12 or aspect < 1.05:
        return single_result

    col_mass = (patch > 32).sum(axis=0).astype(np.float32)
    total_mass = float(col_mass.sum())
    if total_mass <= 0:
        return single_result

    # Candidate valley columns in the interior where a thin bridge joins two letters
    lo = max(4, int(pw * 0.22))
    hi = min(pw - 4, int(pw * 0.78))
    if hi <= lo:
        return single_result

    candidates: list[tuple[float, int]] = []
    min_sub_w = max(6, int(ph * 0.20))
    for x in range(lo, hi):
        if x < min_sub_w or (pw - x) < min_sub_w:
            continue
        left_peak = float(col_mass[:x].max())
        right_peak = float(col_mass[x + 1 :].max())
        peak_min = min(left_peak, right_peak)
        if peak_min <= 0 or col_mass[x] > 0.48 * peak_min:
            continue
        left_mass = float(col_mass[:x].sum())
        right_mass = float(col_mass[x:].sum())
        if left_mass < 0.16 * total_mass or right_mass < 0.16 * total_mass:
            continue
        score = float(col_mass[x]) / peak_min
        candidates.append((score, x))

    if not candidates:
        return single_result

    candidates.sort(key=lambda t: t[0])
    chosen_cuts: list[int] = []
    for _, x in candidates:
        if all(abs(x - cx) >= max(8, int(pw * 0.12)) for cx in chosen_cuts):
            chosen_cuts.append(x)
        if len(chosen_cuts) >= 3:
            break

    whole_conf = float(whole_pred["confidence"])
    best_split: list[tuple[np.ndarray, list[int], dict[str, Any]]] | None = None
    best_score = whole_conf

    for cut_x in chosen_cuts:
        left_p = patch[:, :cut_x]
        right_p = patch[:, cut_x:]
        l_vec = normalize_crop_28x28(Image.fromarray(left_p, mode="L"))
        r_vec = normalize_crop_28x28(Image.fromarray(right_p, mode="L"))
        if l_vec is None or r_vec is None:
            continue
        l_pred = mlp.predict(l_vec, scope=scope)
        r_pred = mlp.predict(r_vec, scope=scope)
        mean_c = 0.5 * (float(l_pred["confidence"]) + float(r_pred["confidence"]))
        min_c = min(float(l_pred["confidence"]), float(r_pred["confidence"]))

        accept = (
            (min_c >= 0.42 and (mean_c > whole_conf + 0.04 or whole_conf < 0.78))
            or (aspect >= 1.38 and min_c >= 0.34 and mean_c >= 0.48)
        )
        if accept and mean_c > best_score - 0.10:
            left_items = _split_touching_patch(left_p, ox, oy, mlp, scope, depth + 1)
            right_items = _split_touching_patch(right_p, ox + cut_x, oy, mlp, scope, depth + 1)
            if len(left_items) + len(right_items) >= 2:
                best_split = left_items + right_items
                best_score = mean_c

    return best_split if best_split is not None else single_result


def extract_image_components(
    image: Image.Image,
    mlp: GlyphMLP,
    max_items: int = 48,
    scope: str = "auto",
) -> list[dict[str, Any]]:
    """Segment ink regions (keeping √ separate from nested digits & splitting touching letters)."""
    work = ImageOps.exif_transpose(image).convert("L")
    if max(work.size) > 1200:
        work.thumbnail((1200, 1200), Image.Resampling.LANCZOS)

    fg_u8, mask = _to_foreground_mask(work)
    labeled, num_features = ndimage.label(mask, structure=np.ones((3, 3), dtype=int))
    if num_features == 0:
        return []

    slices = ndimage.find_objects(labeled)
    img_h, img_w = fg_u8.shape
    min_area = max(8, int((img_w * img_h) * 0.00008))

    raw_boxes: list[tuple[int, int, int, int, set[int]]] = []
    for comp_id, sl in enumerate(slices, start=1):
        if sl is None:
            continue
        ys, xs = sl
        y0, y1 = int(ys.start), int(ys.stop)
        x0, x1 = int(xs.start), int(xs.stop)
        bw, bh = x1 - x0, y1 - y0
        if bw < 2 or bh < 2 or max(bw, bh) < 5:
            continue
        area = int((labeled[ys, xs] == comp_id).sum())
        if area < min_area:
            continue
        raw_boxes.append((x0, y0, x1, y1, {comp_id}))

    if not raw_boxes:
        return []

    merged_boxes = _merge_vertical_symbol_boxes(raw_boxes)
    merged_boxes = _sort_reading_order(merged_boxes, lambda b: (b[0], b[1], b[2], b[3]))

    results: list[dict[str, Any]] = []
    for x0, y0, x1, y1, comp_ids in merged_boxes:
        if len(results) >= max_items:
            break
        pad = 2
        px0, py0 = max(0, x0 - pad), max(0, y0 - pad)
        px1, py1 = min(img_w, x1 + pad), min(img_h, y1 + pad)
        patch = fg_u8[py0:py1, px0:px1].copy()
        comp_mask = np.isin(labeled[py0:py1, px0:px1], list(comp_ids))
        patch[~comp_mask] = 0

        split_items = _split_touching_patch(patch, px0, py0, mlp, scope)
        for vec, bbox, pred in split_items:
            if len(results) >= max_items:
                break
            results.append(
                {
                    "index": len(results) + 1,
                    "label": pred["label"],
                    "category": pred["category"],
                    "confidence": round(pred["confidence"], 4),
                    "bbox": bbox,
                    "preview_28x28": [round(float(v), 3) for v in vec],
                    "top3": pred["top3"],
                }
            )
    return results


def _render_strokes_patch(
    strokes_list: list[dict[str, Any]],
    canvas_size: int = 560,
    scale: float = 2.0,
) -> tuple[np.ndarray, tuple[int, int, int, int]] | None:
    """Render a list of canvas strokes cleanly at 560x560 and return (full_mask, tight_bbox)."""
    from PIL import ImageDraw

    img = Image.new("L", (canvas_size, canvas_size), 0)
    draw = ImageDraw.Draw(img)
    for s in strokes_list:
        pts = [(float(q[0]) * scale, float(q[1]) * scale) for q in s.get("p", [])]
        if not pts:
            continue
        w_int = max(2, int(round(float(s.get("w", 16)) * scale)))
        r = w_int / 2.0
        if len(pts) == 1:
            x, y = pts[0]
            draw.ellipse((x - r, y - r, x + r, y + r), fill=255)
            continue
        for i in range(len(pts) - 1):
            draw.line([pts[i], pts[i + 1]], fill=255, width=w_int)
            x, y = pts[i]
            draw.ellipse((x - r, y - r, x + r, y + r), fill=255)
        x, y = pts[-1]
        draw.ellipse((x - r, y - r, x + r, y + r), fill=255)

    arr = np.asarray(img, dtype=np.uint8)
    ys, xs = np.where(arr > 24)
    if xs.size == 0:
        return None
    x0, x1 = int(xs.min()), int(xs.max()) + 1
    y0, y1 = int(ys.min()), int(ys.max()) + 1
    return arr, (x0, y0, x1, y1)


def segment_strokes(
    strokes: list[dict[str, Any]],
    mlp: GlyphMLP,
    max_items: int = 48,
    scope: str = "auto",
) -> list[dict[str, Any]]:
    """Segment canvas strokes one character at a time (separating touching/nested glyphs)."""
    if not strokes:
        return []

    rendered: list[dict[str, Any]] = []
    for s in strokes:
        out = _render_strokes_patch([s])
        if out is None:
            continue
        arr, (x0, y0, x1, y1) = out
        vec = normalize_crop_28x28(Image.fromarray(arr[y0:y1, x0:x1], mode="L"))
        if vec is None:
            continue
        pred = mlp.predict(vec, scope=scope)
        mask = arr[y0:y1, x0:x1] > 24
        rendered.append(
            {
                "strokes": [s],
                "arr": arr,
                "bbox": (x0, y0, x1, y1),
                "area": int(mask.sum()),
                "pred": pred,
            }
        )

    if not rendered:
        return []

    def should_merge_groups(ga: dict[str, Any], gb: dict[str, Any]) -> bool:
        ax0, ay0, ax1, ay1 = ga["bbox"]
        bx0, by0, bx1, by1 = gb["bbox"]
        aw, ah = max(1, ax1 - ax0), max(1, ay1 - ay0)
        bw, bh = max(1, bx1 - bx0), max(1, by1 - by0)

        x_ov = min(ax1, bx1) - max(ax0, bx0)
        y_ov = min(ay1, by1) - max(ay0, by0)
        x_ratio = x_ov / min(aw, bw)
        v_gap = max(0, max(ay0, by0) - min(ay1, by1))
        max_h = max(ah, bh, 24)

        a_flat = (ah / aw) < 0.42
        b_flat = (bh / bw) < 0.42
        small_part = min(ah, bh) < 0.30 * max(ah, bh) and min(ga["area"], gb["area"]) < 0.16 * max(ga["area"], gb["area"])

        # 1. Disjoint vertically: '=', '÷', 'i', 'j', disconnected 'π' roof bar
        if y_ov <= 6:
            if x_ratio >= 0.42 and v_gap <= max(44, int(max_h * 1.35)):
                if (a_flat and b_flat) or small_part or ((a_flat or b_flat) and v_gap <= 24):
                    return True
            return False

        # 2. Check actual pixel contact (with small 4px tolerance)
        ix0, iy0 = max(ax0, bx0), max(ay0, by0)
        ix1, iy1 = min(ax1, bx1), min(ay1, by1)
        touches = False
        if ix1 > ix0 - 6 and iy1 > iy0 - 6:
            px0, py0 = max(0, ix0 - 4), max(0, iy0 - 4)
            px1, py1 = min(560, ix1 + 4), min(560, iy1 + 4)
            if px1 > px0 and py1 > py0:
                ma = ga["arr"][py0:py1, px0:px1] > 24
                mb = gb["arr"][py0:py1, px0:px1] > 24
                touches = bool((ma & ndimage.binary_dilation(mb, iterations=2)).any())

        # Nested overhang under a radical ('√' roof over '2' or 'b', even if ascender grazes roof) stays separate
        is_root_nest = (
            (ga["pred"]["label"] == "√" and float(ga["pred"]["confidence"]) >= 0.55 and not b_flat and not small_part and bx0 > ax0 + 0.14 * aw)
            or (gb["pred"]["label"] == "√" and float(gb["pred"]["confidence"]) >= 0.55 and not a_flat and not small_part and ax0 > bx0 + 0.14 * bw)
        )
        if is_root_nest:
            return False
        if not touches and not small_part:
            if ax0 <= bx0 and bx0 > ax0 + 0.12 * aw and by0 > ay0 + 0.08 * ah:
                return False
            if bx0 <= ax0 and ax0 > bx0 + 0.12 * bw and ay0 > by0 + 0.08 * bh:
                return False

        if not touches and x_ratio < 0.48:
            return False

        # Check model confidence: if both are confident standalone glyphs and barely overlap horizontally, keep separate!
        cx_a = (ax0 + ax1) * 0.5
        cx_b = (bx0 + bx1) * 0.5
        conf_a = float(ga["pred"]["confidence"])
        conf_b = float(gb["pred"]["confidence"])

        if x_ratio < 0.40 and not a_flat and not b_flat and not small_part:
            if conf_a >= 0.55 and conf_b >= 0.55:
                return False
            if abs(cx_a - cx_b) > 0.45 * max(aw, bw):
                return False

        if not a_flat and not b_flat and not small_part:
            comb = _render_strokes_patch(ga["strokes"] + gb["strokes"])
            if comb is not None:
                carr, (cx0, cy0, cx1, cy1) = comb
                cvec = normalize_crop_28x28(Image.fromarray(carr[cy0:cy1, cx0:cx1], mode="L"))
                if cvec is not None:
                    cpred = mlp.predict(cvec, scope=scope)
                    comb_conf = float(cpred["confidence"])
                    mean_sep = 0.5 * (conf_a + conf_b)
                    # Only merge if combined glyph is solid or strokes clearly overlap strongly
                    if min(conf_a, conf_b) >= 0.62 and comb_conf < mean_sep - 0.06 and x_ratio < 0.65:
                        return False

        return touches or x_ratio >= 0.50

    groups = rendered
    changed = True
    while changed:
        changed = False
        groups.sort(key=lambda g: g["bbox"][0])
        out_groups: list[dict[str, Any]] = []
        used = [False] * len(groups)
        for i in range(len(groups)):
            if used[i]:
                continue
            cur = dict(groups[i])
            cur["strokes"] = list(cur["strokes"])
            used[i] = True
            for j in range(i + 1, len(groups)):
                if used[j]:
                    continue
                if should_merge_groups(cur, groups[j]):
                    merged_strokes = cur["strokes"] + groups[j]["strokes"]
                    comb = _render_strokes_patch(merged_strokes)
                    if comb is not None:
                        arr, bbox = comb
                        x0, y0, x1, y1 = bbox
                        vec = normalize_crop_28x28(Image.fromarray(arr[y0:y1, x0:x1], mode="L"))
                        if vec is not None:
                            cur = {
                                "strokes": merged_strokes,
                                "arr": arr,
                                "bbox": bbox,
                                "area": int((arr[y0:y1, x0:x1] > 24).sum()),
                                "pred": mlp.predict(vec, scope=scope),
                            }
                            used[j] = True
                            changed = True
            out_groups.append(cur)
        groups = out_groups

    # Sort into reading order and split any single wide cursive stroke (e.g. 'ab' drawn in 1 stroke)
    groups = _sort_reading_order(groups, lambda g: g["bbox"])

    results: list[dict[str, Any]] = []
    for g in groups:
        if len(results) >= max_items:
            break
        x0, y0, x1, y1 = g["bbox"]
        patch = g["arr"][y0:y1, x0:x1]
        split_items = _split_touching_patch(patch, x0, y0, mlp, scope)
        for vec, bbox, pred in split_items:
            if len(results) >= max_items:
                break
            results.append(
                {
                    "index": len(results) + 1,
                    "label": pred["label"],
                    "category": pred["category"],
                    "confidence": round(pred["confidence"], 4),
                    "bbox": bbox,
                    "preview_28x28": [round(float(v), 3) for v in vec],
                    "top3": pred["top3"],
                }
            )
    return results


def detect_upload_kind(
    image: Image.Image | None,
    pdf_text: str,
    segments: list[dict[str, Any]],
) -> str:
    """Automatically classify an upload as 'math', 'diagram', 'notes', or 'glyph'."""
    math_ops = {"+", "-", "×", "÷", "=", "<", ">", "√", "π", "∑", "∫"}
    if pdf_text:
        if any(op in pdf_text for op in ("=", "×", "÷", "√", "∑", "∫")) and len(pdf_text) < 220:
            return "math"
        return "notes"

    if image is None:
        return "notes"

    img_w, img_h = image.size
    if img_w > 1200 or img_h > 1200:
        scale = 1200.0 / max(img_w, img_h)
        img_w, img_h = int(img_w * scale), int(img_h * scale)

    labels = [s["label"] for s in segments]
    if len(segments) == 1:
        bw, bh = segments[0]["bbox"][2], segments[0]["bbox"][3]
        if bw > img_w * 0.55 and bh > img_h * 0.55 and labels[0] not in math_ops:
            return "diagram"
        return "glyph"

    has_math = any(l in math_ops for l in labels)
    huge_frames = sum(
        1
        for s in segments
        if s["bbox"][2] > img_w * 0.45 and s["bbox"][3] > img_h * 0.45
    )
    large_shapes = sum(
        1
        for s in segments
        if s["bbox"][2] > img_w * 0.30 and s["bbox"][3] > img_h * 0.30
    )

    if huge_frames >= 1 or (large_shapes >= 2 and not has_math):
        return "diagram"

    if has_math:
        return "math"

    return "notes"


def format_expression(tokens: list[str], segments: list[dict[str, Any]] | None = None) -> tuple[str, str]:
    """Build readable expression and LaTeX string, grouping tokens under a radical roof."""
    if not tokens:
        return "", ""

    expr_parts: list[str] = []
    latex_parts: list[str] = []
    i = 0
    while i < len(tokens):
        tok = tokens[i]
        if tok == "√" and segments and i < len(segments):
            rx, ry, rw, rh = segments[i]["bbox"]
            root_right = rx + rw
            inner_tokens: list[str] = []
            j = i + 1
            while j < len(tokens) and j < len(segments):
                sx, sy, sw, sh = segments[j]["bbox"]
                cx = sx + sw * 0.5
                cy = sy + sh * 0.5
                if cx <= root_right + 10 and cy >= ry and sy <= ry + rh + 12 and tokens[j] not in ("=", "<", ">"):
                    inner_tokens.append(tokens[j])
                    j += 1
                else:
                    break
            if inner_tokens:
                inner_expr, inner_lx = format_expression(inner_tokens)
                expr_parts.append(f"√({inner_expr})" if len(inner_tokens) > 1 and any(op in inner_tokens for op in BINARY_OPERATORS) else f"√{inner_expr}")
                latex_parts.append(rf"\sqrt{{{inner_lx}}}")
                i = j
                continue

        lx = LATEX_MAP.get(tok, tok)
        if tok in BINARY_OPERATORS:
            expr_parts.append(f" {tok} ")
            latex_parts.append(f" {lx} ")
        else:
            expr_parts.append(tok)
            latex_parts.append(lx)
        i += 1

    expr = " ".join("".join(expr_parts).split())
    latex = " ".join("".join(latex_parts).split())
    return expr, latex


def decode_data_url_image(data_url: str) -> Image.Image:
    """Decode a base64 PNG/JPEG data URL into a PIL Image."""
    if "," in data_url:
        _, b64 = data_url.split(",", 1)
    else:
        b64 = data_url
    raw = base64.b64decode(b64)
    return Image.open(io.BytesIO(raw))


def image_to_preview_data_url(image: Image.Image, max_dim: int = 720) -> str:
    """Encode an image as a compressed PNG data URL for browser preview."""
    preview = ImageOps.exif_transpose(image).convert("RGB")
    preview.thumbnail((max_dim, max_dim), Image.Resampling.LANCZOS)
    buf = io.BytesIO()
    preview.save(buf, format="PNG", optimize=True)
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/png;base64,{b64}"


def _render_pdf_first_page(file_bytes: bytes) -> Image.Image | None:
    """Render page 1 of a PDF in an isolated subprocess so native DLL issues cannot crash the server."""
    script = (
        "import io, sys, pypdfium2 as pdfium; "
        "data = sys.stdin.buffer.read(); "
        "doc = pdfium.PdfDocument(data); "
        "sys.exit(1) if len(doc) == 0 else None; "
        "img = doc[0].render(scale=2.0).to_pil(); "
        "buf = io.BytesIO(); img.save(buf, format='PNG'); "
        "sys.stdout.buffer.write(buf.getvalue())"
    )
    try:
        proc = subprocess.run(
            [sys.executable, "-c", script],
            input=file_bytes,
            capture_output=True,
            timeout=10,
            check=False,
        )
        if proc.returncode == 0 and proc.stdout:
            return Image.open(io.BytesIO(proc.stdout))
    except Exception:
        pass
    return None


def load_upload_visual(file_bytes: bytes, content_type: str, filename: str) -> tuple[Image.Image | None, str]:
    """Load an uploaded image or render page 1 of a PDF plus any embedded PDF text."""
    is_pdf = content_type == "application/pdf" or filename.lower().endswith(".pdf")
    if is_pdf:
        pdf_text_parts: list[str] = []
        try:
            import pdfplumber

            with pdfplumber.open(io.BytesIO(file_bytes)) as pdf:
                for page in pdf.pages[:5]:
                    txt = (page.extract_text() or "").strip()
                    if txt:
                        pdf_text_parts.append(txt)
        except Exception:
            pass

        pil_img = _render_pdf_first_page(file_bytes)
        return pil_img, "\n\n".join(pdf_text_parts)

    img = Image.open(io.BytesIO(file_bytes))
    return img, ""
