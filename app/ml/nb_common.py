"""Backend-neutral pieces of the Colab notebook's networks: labels, preprocessing, decoding.

No torch here. Each recognizer takes plain NumPy callables, so the same code runs on
PyTorch checkpoints (`notebook_nets.py`, for local development) or ONNX files
(`nb_onnx.py`, small enough for free hosting).

Preprocessing mirrors the notebook but uses NumPy / Pillow / SciPy instead of OpenCV.
"""

from __future__ import annotations

import string
from collections.abc import Callable
from typing import Any

import numpy as np
from PIL import Image, ImageOps
from scipy import ndimage

# ---------------------------------------------------------------- vocabularies
EMNIST_LABELS = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabdefghnqrt"

CHARSET = string.ascii_letters + string.digits + " .,;:!?'\"-()"
BLANK = 0
IDX2CHAR = {i + 1: c for i, c in enumerate(CHARSET)}
LINE_H = 32

PAD, SOS, EOS, UNK = 0, 1, 2, 3
FH, FW = 96, 384
FORMULA_MAX_LEN = 256


# ---------------------------------------------------------------- math helpers
def softmax(z: np.ndarray, axis: int = -1) -> np.ndarray:
    z = z - z.max(axis=axis, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=axis, keepdims=True)


def log_softmax(z: np.ndarray, axis: int = -1) -> np.ndarray:
    z = z - z.max(axis=axis, keepdims=True)
    return z - np.log(np.exp(z).sum(axis=axis, keepdims=True))


def ctc_greedy_decode(log_probs: np.ndarray) -> list[str]:
    """(B, T, C) -> strings: collapse repeats, drop blanks."""
    texts = []
    for seq in log_probs.argmax(2):
        out, prev = [], BLANK
        for s in seq:
            if s != prev and s != BLANK:
                out.append(IDX2CHAR.get(int(s), ""))
            prev = s
        texts.append("".join(out))
    return texts


def latex_tokens(ids: list[int], itos: list[str]) -> list[str]:
    out = []
    for i in ids:
        if i == EOS:
            break
        if UNK < i < len(itos):
            out.append(itos[i])
    return out


def join_latex(tokens: list[str]) -> str:
    """Join tokens compactly, keeping a space only where a \\command would merge into a letter."""
    out = ""
    for tok in tokens:
        if out and out[-1].isalpha() and tok[:1].isalpha():
            last = out[out.rfind("\\"):] if "\\" in out else ""
            if last[1:].isalpha():
                out += " "
        out += tok
    return out


# ---------------------------------------------------------------- image helpers
def to_gray01(image: Image.Image) -> np.ndarray:
    """Any PIL image -> float32 HxW in [0,1], dark ink on light paper (transparent -> white)."""
    img = ImageOps.exif_transpose(image)
    if img.mode in ("RGBA", "LA", "P") and (img.mode != "P" or "transparency" in img.info):
        bg = Image.new("RGBA", img.size, (255, 255, 255, 255))
        img = Image.alpha_composite(bg, img.convert("RGBA"))
    g = np.asarray(img.convert("L"), dtype=np.float32) / 255.0
    if np.median(g) < 0.5:  # white ink on a dark canvas
        g = 1.0 - g
    return g


def _resize(arr01: np.ndarray, w: int, h: int) -> np.ndarray:
    """BOX filter when shrinking (~cv2.INTER_AREA), bilinear when growing."""
    im = Image.fromarray(np.clip(arr01 * 255.0, 0, 255).astype(np.uint8))
    shrinking = w < arr01.shape[1] or h < arr01.shape[0]
    im = im.resize((max(1, w), max(1, h)), Image.Resampling.BOX if shrinking else Image.Resampling.BILINEAR)
    return np.asarray(im, dtype=np.float32) / 255.0


def ink_bbox(ink: np.ndarray, thresh: float = 0.25, pad: int = 8) -> tuple[int, int, int, int] | None:
    ys, xs = np.where(ink > thresh)
    if xs.size == 0:
        return None
    h, w = ink.shape
    return (max(0, int(ys.min()) - pad), min(h, int(ys.max()) + 1 + pad),
            max(0, int(xs.min()) - pad), min(w, int(xs.max()) + 1 + pad))


def prep_line(gray01: np.ndarray, height: int = LINE_H, max_w: int = 1024) -> np.ndarray:
    """Line/word crop (dark ink on light) -> height x W, ink = 1. Notebook prep_line."""
    g = 1.0 - gray01
    w = int(np.clip(round(g.shape[1] * height / max(g.shape[0], 1)), 16, max_w))
    return _resize(g, w, height)


def prep_formula(gray01: np.ndarray, H: int = FH, W: int = FW) -> np.ndarray:
    """Formula (dark ink on light) -> H x W, ink = 1, top-left aligned. Notebook prep_formula."""
    s = min(H / max(gray01.shape[0], 1), W / max(gray01.shape[1], 1))
    nh = min(H, max(1, int(gray01.shape[0] * s)))
    nw = min(W, max(1, int(gray01.shape[1] * s)))
    canvas = np.ones((H, W), np.float32)
    canvas[:nh, :nw] = _resize(gray01, nw, nh)
    return 1.0 - canvas


def otsu_binarize(gray01: np.ndarray) -> np.ndarray:
    """Otsu threshold after a light blur. Bool mask, True = ink."""
    u8 = np.clip(ndimage.gaussian_filter(gray01, 0.8) * 255.0, 0, 255).astype(np.uint8)
    p = np.bincount(u8.ravel(), minlength=256).astype(np.float64)
    p /= max(p.sum(), 1.0)
    omega, mu = np.cumsum(p), np.cumsum(p * np.arange(256))
    with np.errstate(divide="ignore", invalid="ignore"):
        sigma_b = (mu[-1] * omega - mu) ** 2 / (omega * (1.0 - omega))
    return u8 <= int(np.nanargmax(sigma_b))


def _rotate(arr: np.ndarray, angle: float, fill: float) -> np.ndarray:
    im = Image.fromarray(arr.astype(np.float32), mode="F")
    return np.asarray(im.rotate(angle, resample=Image.Resampling.BILINEAR, fillcolor=fill), dtype=np.float32)


def deskew(gray01: np.ndarray, max_angle: float = 5.0, step: float = 0.5) -> tuple[np.ndarray, float]:
    """Rotation that makes text rows sharpest (max variance of the row profile)."""
    if min(gray01.shape) < 4:
        return gray01, 0.0
    ink = otsu_binarize(gray01).astype(np.float32)
    small = _resize(ink, max(1, ink.shape[1] // 2), max(1, ink.shape[0] // 2))
    best, best_score = 0.0, -1.0
    for a in np.arange(-max_angle, max_angle + 1e-6, step):
        score = float(_rotate(small, float(a), 0.0).sum(axis=1).astype(np.float64).var())
        if score > best_score:
            best, best_score = float(a), score
    if abs(best) < 1e-6:
        return gray01, 0.0
    return np.clip(_rotate(gray01, best, float(np.median(gray01))), 0, 1), best


def split_lines(ink: np.ndarray, min_height: int = 12, merge_gap: int = 6, pad: int = 4) -> list[tuple[int, int]]:
    prof = ink.sum(axis=1).astype(np.float64)
    if prof.max() <= 0:
        return []
    active = prof > max(1.0, 0.03 * prof.max())
    runs, start = [], None
    for y, a in enumerate(active):
        if a and start is None:
            start = y
        if not a and start is not None:
            runs.append([start, y])
            start = None
    if start is not None:
        runs.append([start, len(active)])
    merged: list[list[int]] = []
    for r in runs:
        if merged and r[0] - merged[-1][1] < merge_gap:
            merged[-1][1] = r[1]
        else:
            merged.append(r)
    h = ink.shape[0]
    return [(max(0, a - pad), min(h, b + pad)) for a, b in merged if b - a >= min_height]


def split_words(ink_line: np.ndarray, gap_frac: float = 0.35) -> list[tuple[int, int, int, int]]:
    """Split a text line into words: (x, 0, w, line_h) boxes, left to right.

    Columns with ink, after closing gaps narrower than ~a third of the line height, form one word.
    Working on columns (not 2-D blobs) keeps i/j dots and accents with their word.
    """
    h = ink_line.shape[0]
    cols = ink_line.any(axis=0)
    gap = max(5, int(gap_frac * h))
    cols = ndimage.binary_closing(cols, structure=np.ones(gap, dtype=bool)) | cols
    labeled, _ = ndimage.label(cols)
    boxes = []
    for sl in ndimage.find_objects(labeled):
        if sl is None:
            continue
        x0, x1 = sl[0].start, sl[0].stop
        if (x1 - x0) * h > 40 and ink_line[:, x0:x1].sum() > 8:
            boxes.append((x0, 0, x1 - x0, h))
    return boxes


# ---------------------------------------------------------------- page photos
def _vertical_run_length(mask: np.ndarray) -> np.ndarray:
    """For each ink pixel, the height of the vertical ink run it belongs to."""
    out = np.zeros(mask.shape, np.int32)
    for x in np.flatnonzero(mask.any(axis=0)):
        lab, _ = ndimage.label(mask[:, x])
        sizes = np.bincount(lab)
        out[:, x] = np.where(lab > 0, sizes[lab], 0)
    return out


def clean_page(gray01: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
    """Photo of a page -> (clean gray 0..1 dark-on-white, ink mask, deskew angle).

    Handles what phone photos of notebooks bring: uneven light and shadows (divide by the
    estimated paper brightness), the desk or other objects around the page (keep the largest
    bright paper region), ruled and margin lines (light-coloured, thin and long), and tilt.
    """
    h, w = gray01.shape
    s = 4
    bg_small = ndimage.grey_closing(gray01[::s, ::s], size=(15, 15))
    bg = _resize(np.clip(bg_small, 0, 1), w, h)
    bg = ndimage.gaussian_filter(bg, 8)
    norm = np.clip(gray01 / np.maximum(bg, 0.05), 0, 1)

    paper = bg > 0.55 * np.percentile(bg, 95)
    lab, n = ndimage.label(paper)
    if n:
        paper = lab == (int(np.argmax(ndimage.sum(paper, lab, range(1, n + 1)))) + 1)
    paper = ndimage.binary_fill_holes(paper)

    # pen ink is darker than printed ruling: strong ink, plus a 1-px soft edge around it
    strong = (norm < 0.55) & paper
    ink = strong | (ndimage.binary_dilation(strong) & (norm < 0.68) & paper)

    small = ink[::2, ::2].astype(np.float32)
    angle, best = 0.0, -1.0
    for a in np.arange(-8.0, 8.01, 0.25):
        v = float(_rotate(small, float(a), 0.0).sum(axis=1).var())
        if v > best:
            angle, best = float(a), v
    if abs(angle) > 1e-6:
        ink = _rotate(ink.astype(np.float32), angle, 0.0) > 0.5
        norm = _rotate(norm, angle, 1.0)

    # ruled lines left over: thin (<= 3 px) horizontal runs >= 22 px; margin lines: tall vertical runs
    thin = ink & (_vertical_run_length(ink) <= 3)
    ruled = ndimage.binary_opening(thin, structure=np.ones((1, 22), dtype=bool))
    ruled = ndimage.binary_dilation(ruled, structure=np.ones((1, 3), dtype=bool)) & thin
    margin = ndimage.binary_opening(ink, structure=np.ones((max(80, int(0.35 * h)), 1), dtype=bool))
    clean = ink & ~ruled & ~ndimage.binary_dilation(margin, structure=np.ones((3, 9), dtype=bool))

    lab, n = ndimage.label(clean, structure=np.ones((3, 3)))
    if n:
        areas = ndimage.sum(clean, lab, range(1, n + 1))
        keep = np.zeros(n + 1, dtype=bool)
        for i, (sl, a) in enumerate(zip(ndimage.find_objects(lab), areas), start=1):
            ch, cw = sl[0].stop - sl[0].start, sl[1].stop - sl[1].start
            keep[i] = (
                a >= 8
                and not (ch <= 5 and cw >= 25)        # line fragment
                and not (ch > h / 5 and cw < 15)      # vertical rule
                and cw < 0.8 * w
                and a / (ch * cw) < 0.6               # solid blobs: shadows, objects
                and a < 0.01 * h * w
            )
        clean = keep[lab]
    gray = np.where(ndimage.binary_dilation(clean), norm, 1.0).astype(np.float32)
    return gray, clean, angle


def looks_like_photo(gray01: np.ndarray) -> bool:
    """Camera photo (uneven light, background around the page, ruled paper) vs a clean scan/drawing."""
    small = gray01[::4, ::4]
    bg = ndimage.grey_closing(small, size=(15, 15))
    if float(np.std(bg)) > 0.04 or float(np.percentile(bg, 5)) < 0.75:
        return True
    # ruled paper: many rows with long thin horizontal runs
    ink = small < 0.8
    rows = ndimage.binary_opening(ink, structure=np.ones((1, 12), dtype=bool)).sum(axis=1) > 0.3 * small.shape[1]
    return int(rows.sum()) >= 3


def split_text_lines(ink: np.ndarray, pad: int = 4) -> list[tuple[int, int]]:
    """Text-line bands from a smoothed row profile (valleys, not empty rows, separate lines)."""
    prof = ndimage.gaussian_filter1d(ink.sum(axis=1).astype(np.float64), 3)
    if prof.max() <= 0:
        return []
    lab, _ = ndimage.label(prof > 0.12 * prof.max())
    out = []
    for sl in ndimage.find_objects(lab):
        a, b = sl[0].start, sl[0].stop
        if b - a >= 12:
            out.append((max(0, a - pad), min(ink.shape[0], b + pad)))
    return out


# ---------------------------------------------------------------- recognizers
Array = np.ndarray


class CharRecognizer:
    """Phase 2 CharCNN. logits_fn: (1,1,28,28) float32 -> (1,47) logits."""

    def __init__(self, logits_fn: Callable[[Array], Array]) -> None:
        self.logits_fn = logits_fn
        self.labels = list(EMNIST_LABELS)
        self.categories = ["digit" if c.isdigit() else "alphabet" for c in self.labels]

    def predict(self, pixels_784, scope: str = "auto") -> dict[str, Any]:
        x = np.asarray(pixels_784, dtype=np.float32).reshape(1, 1, 28, 28)
        logits = np.asarray(self.logits_fn(x), dtype=np.float64)[0]
        if scope in ("digit", "alphabet"):
            logits = np.where([c == scope for c in self.categories], logits, -1e9)
        probs = softmax(logits)
        order = np.argsort(-probs)[:3]
        top = int(order[0])
        label = self.labels[top]
        return {
            "label": label,
            "digit": int(label) if label.isdigit() else label,
            "category": self.categories[top],
            "confidence": float(probs[top]),
            "probs": [round(float(p), 5) for p in probs],
            "top3": [[self.labels[int(k)], round(float(probs[k]), 5)] for k in order],
            "labels": self.labels,
        }


class LineReader:
    """Phase 3 CRNN. logprob_fn: (1,1,32,W) float32 -> (1,T,C) log-probs."""

    def __init__(self, logprob_fn: Callable[[Array], Array], by_words: bool) -> None:
        self.logprob_fn = logprob_fn
        self.by_words = by_words

    def recognize(self, gray01_crop: np.ndarray) -> str:
        x = prep_line(gray01_crop)[None, None].astype(np.float32)
        return ctc_greedy_decode(np.asarray(self.logprob_fn(x)))[0]

    def read_page(self, image: Image.Image, max_dim: int = 1600) -> tuple[str, dict[str, Any]]:
        g = to_gray01(image)
        if max(g.shape) > max_dim:
            s = max_dim / max(g.shape)
            g = _resize(g, int(g.shape[1] * s), int(g.shape[0] * s))
        if looks_like_photo(g):
            g, ink, angle = clean_page(g)
            bands = split_text_lines(ink)
        else:  # clean image: the notebook's own pipeline
            g, angle = deskew(g)
            ink = otsu_binarize(g)
            bands = split_lines(ink)
        out = []
        for y0, y1 in bands:
            crop = g[y0:y1]
            if self.by_words:
                words = [self.recognize(crop[:, x:x + w]) for x, _, w, _ in split_words(ink[y0:y1])]
                out.append(" ".join(w for w in words if w))
            else:
                out.append(self.recognize(crop))
        return "\n".join(out), {"deskew_angle": round(angle, 2), "lines": len(bands)}


class FormulaReader:
    """Phase 4 Im2LaTeX.

    encode_fn: (1,1,96,384) float32 -> memory (1, N, d)
    decode_fn: (memory, ids (1,L) int64) -> logits (1, L, V)
    """

    def __init__(self, encode_fn, decode_fn, itos: list[str], beam: int = 4, max_len: int = 150) -> None:
        self.encode_fn, self.decode_fn, self.itos = encode_fn, decode_fn, list(itos)
        self.beam, self.max_len = beam, min(max_len, FORMULA_MAX_LEN - 1)

    def _next_logp(self, mem, seq: list[int]) -> np.ndarray:
        logits = np.asarray(self.decode_fn(mem, np.asarray([seq], dtype=np.int64)))[0, -1]
        return log_softmax(logits.astype(np.float64))

    def _decode(self, mem, beam: int) -> list[int]:
        if beam <= 1:  # greedy: fastest on a tiny free-tier CPU
            seq = [SOS]
            for _ in range(self.max_len):
                nxt = int(self._next_logp(mem, seq).argmax())
                seq.append(nxt)
                if nxt == EOS:
                    break
            return seq[1:]
        beams: list[tuple[list[int], float]] = [([SOS], 0.0)]
        finished: list[tuple[list[int], float]] = []
        for _ in range(self.max_len):
            cand = []
            for seq, score in beams:
                lp = self._next_logp(mem, seq)
                for i in np.argsort(-lp)[:beam]:
                    i = int(i)
                    (finished if i == EOS else cand).append((seq + [i], score + float(lp[i])))
            beams = sorted(cand, key=lambda b: b[1], reverse=True)[:beam]
            if not beams or len(finished) >= beam:
                break
        pool = finished or beams
        return max(pool, key=lambda b: b[1] / len(b[0]))[0][1:]

    def read(self, image: Image.Image, beam: int | None = None, crop: bool = True) -> tuple[str, float]:
        g = to_gray01(image)
        if crop:  # training images are tightly cropped; a big drawing pad is not
            box = ink_bbox(1.0 - g)
            if box is not None:
                g = g[box[0]:box[1], box[2]:box[3]]
        x = prep_formula(g)[None, None].astype(np.float32)
        mem = self.encode_fn(x)
        ids = self._decode(mem, self.beam if beam is None else beam)
        toks = latex_tokens(ids, self.itos)
        conf = 0.0
        if toks:
            seq = np.asarray([[SOS] + ids], dtype=np.int64)
            lp = log_softmax(np.asarray(self.decode_fn(mem, seq[:, :-1]))[0].astype(np.float64))
            conf = float(np.exp(lp[np.arange(len(ids)), seq[0, 1:]]).mean())
        return join_latex(toks), conf
