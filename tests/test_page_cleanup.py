"""Photo cleanup for notebook pages: shadows, ruled lines and tilt must not hide the writing."""

from __future__ import annotations

import numpy as np
from PIL import Image, ImageDraw

from app.ml import nb_common as c


def _lined_page_photo(lines: list[str]) -> Image.Image:
    w, h = 1000, 520
    x = np.linspace(0.62, 0.95, w)[None, :] * np.ones((h, 1))  # uneven lighting, darker on the left
    img = Image.fromarray((x * 255).astype(np.uint8)).convert("RGB")
    d = ImageDraw.Draw(img)
    for y in range(30, h, 34):  # light ruled lines
        d.line([(0, y), (w, y)], fill=(150, 160, 185), width=2)
    d.line([(90, 0), (90, h)], fill=(170, 120, 130), width=2)  # margin line
    for i, text in enumerate(lines):
        d.text((120, 70 + i * 100), text, fill=(25, 25, 30), font_size=46)
    return img.rotate(1.5, fillcolor=(90, 90, 90), expand=False)


def test_photo_detection():
    assert c.looks_like_photo(c.to_gray01(_lined_page_photo(["hello"])))
    clean = Image.new("L", (600, 200), 255)
    ImageDraw.Draw(clean).text((20, 60), "hello world", fill=0, font_size=48)
    assert not c.looks_like_photo(c.to_gray01(clean))


def test_ruled_lines_removed_and_text_lines_found():
    lines = ["Remove duplicate", "for i in range", "return seen"]
    gray, ink, angle = c.clean_page(c.to_gray01(_lined_page_photo(lines)))
    bands = c.split_text_lines(ink)
    assert len(bands) == len(lines)
    # no ruled line survives as a full-width row of ink
    assert (ink.sum(axis=1) < 0.5 * ink.shape[1]).all()
