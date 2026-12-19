"""End-to-end headless browser tests for Emmi UI and FastAPI backend."""

from __future__ import annotations

import math
import os
import socket
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path

import pytest
from PIL import Image, ImageDraw
from playwright.sync_api import sync_playwright

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


@pytest.fixture(scope="module")
def live_server():
    """Launch uvicorn against an isolated temporary data directory for E2E testing."""
    with tempfile.TemporaryDirectory() as tmp:
        port = _free_port()
        env = os.environ.copy()
        env["EMMI_DATA_DIR"] = tmp
        env["EMMI_DB_PATH"] = str(Path(tmp) / "e2e_emmi.db")
        env["EMMI_HOST"] = "127.0.0.1"
        env["EMMI_PORT"] = str(port)

        proc = subprocess.Popen(
            [sys.executable, "-m", "uvicorn", "app.main:app", "--host", "127.0.0.1", "--port", str(port)],
            cwd=str(PROJECT_ROOT),
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
        )
        base_url = f"http://127.0.0.1:{port}"
        deadline = time.time() + 15.0
        ready = False
        while time.time() < deadline:
            try:
                with urllib.request.urlopen(f"{base_url}/api/health", timeout=1.0) as resp:
                    if resp.status == 200:
                        ready = True
                        break
            except Exception:
                time.sleep(0.25)

        if not ready:
            proc.terminate()
            out = proc.stdout.read().decode("utf-8", errors="replace") if proc.stdout else ""
            raise RuntimeError(f"Server failed to start within 15s:\n{out}")

        try:
            yield base_url
        finally:
            proc.terminate()
            proc.wait(timeout=5)


def _make_digit_upload_file(tmp_path: Path) -> Path:
    img = Image.new("RGB", (200, 200), (255, 255, 255))
    draw = ImageDraw.Draw(img)
    draw.ellipse((55, 35, 145, 165), outline=(20, 20, 20), width=16)
    p = tmp_path / "sample_zero.png"
    img.save(p, format="PNG")
    return p


def _launch_browser(p):
    """Launch bundled Chromium if installed, else fall back to system Edge/Chrome."""
    for kwargs in (
        {"headless": True},
        {"headless": True, "channel": "msedge"},
        {"headless": True, "channel": "chrome"},
    ):
        try:
            return p.chromium.launch(**kwargs)
        except Exception:
            continue
    raise RuntimeError("No Playwright-compatible browser executable found.")


def test_full_user_journey(live_server: str, tmp_path: Path):
    console_errors: list[str] = []
    page_errors: list[str] = []

    with sync_playwright() as p:
        browser = _launch_browser(p)
        context = browser.new_context(viewport={"width": 1280, "height": 900})
        page = context.new_page()
        page.on("console", lambda msg: console_errors.append(msg.text) if msg.type == "error" else None)
        page.on("pageerror", lambda err: page_errors.append(str(err)))

        page.goto(live_server, wait_until="networkidle")
        page.wait_for_function("document.querySelector('#modelStatus').textContent.includes('Emmi')")

        # 1. Draw a clear '0' circle on #pad
        pad_box = page.locator("#pad").bounding_box()
        assert pad_box is not None
        cx = pad_box["x"] + pad_box["width"] / 2
        cy = pad_box["y"] + pad_box["height"] / 2
        rx = pad_box["width"] * 0.24
        ry = pad_box["height"] * 0.32

        steps = 24
        page.mouse.move(cx + rx, cy)
        page.mouse.down()
        for i in range(1, steps + 1):
            ang = 2 * math.pi * i / steps
            page.mouse.move(cx + rx * math.cos(ang), cy + ry * math.sin(ang))
        page.mouse.up()

        page.wait_for_function("document.querySelector('#bigd').textContent !== '–'")
        assert page.locator("#bigd").text_content() == "0"

        # 2. Save sample directly (no login required)
        page.fill("#trueLabelInput", "0")
        page.click("#saveSampleBtn")
        page.wait_for_function("document.querySelector('#saveStatus').textContent === 'Saved'")

        # 3. Upload tab auto-analysis
        page.click('#mainTabs button[data-t="up"]')
        upload_file = _make_digit_upload_file(tmp_path)
        page.set_input_files("#file", str(upload_file))
        page.click("#upAnalyze")
        page.wait_for_selector("#upResult:not([hidden])")
        assert "detected:" in (page.locator("#upModeTag").text_content() or "")
        # the upload result also lands in the Recognized panel
        page.wait_for_function("document.querySelector('#recognizedLbl').textContent.startsWith('Recognized ·')")
        assert page.locator("#formulaReadout").is_visible()
        assert page.locator("#glyphReadout").is_hidden()
        assert (page.locator("#formulaExpr").text_content() or "").strip() not in ("", "–")

        # 4. History view shows saved glyph & upload
        page.click('a[data-route="history"]')
        page.wait_for_selector("#historyDrawGrid .sample-card")
        assert page.locator("#historyDrawGrid .sample-card").count() == 1
        assert page.locator("#historyUploadList .upload-item").count() == 1

        # 5. How It Works view
        page.click('a[data-route="how"]')
        page.wait_for_function("document.querySelector('#howAcc').textContent !== '–'")
        assert "784" in (page.locator("#howArch").text_content() or "")

        browser.close()

    assert console_errors == [], f"Console errors: {console_errors}"
    assert page_errors == [], f"Page errors: {page_errors}"
