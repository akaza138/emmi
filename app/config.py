"""Application configuration and filesystem paths."""

from __future__ import annotations

import os
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = Path(os.environ.get("EMMI_DATA_DIR", str(BASE_DIR / "data")))
STATIC_DIR = BASE_DIR / "static"

_DEFAULT_GLYPH_WEIGHTS = STATIC_DIR / "model" / "glyph_weights.json"
_FALLBACK_DIGIT_WEIGHTS = STATIC_DIR / "model" / "digit_weights.json"
WEIGHTS_PATH = Path(
    os.environ.get(
        "EMMI_WEIGHTS_PATH",
        str(_DEFAULT_GLYPH_WEIGHTS if _DEFAULT_GLYPH_WEIGHTS.exists() else _FALLBACK_DIGIT_WEIGHTS),
    )
)
DB_PATH = Path(os.environ.get("EMMI_DB_PATH", str(DATA_DIR / "emmi.db")))

UPLOAD_MAX_BYTES = 10 * 1024 * 1024  # 10 MB

# Hosted database (e.g. a free Neon / Supabase Postgres). Unset = local SQLite file above.
DATABASE_URL = os.environ.get("DATABASE_URL", "").strip()

# When set, editing or deleting saved history needs this token (header X-Emmi-Admin).
# Leave unset on your own machine; set it on any public deployment.
ADMIN_TOKEN = os.environ.get("EMMI_ADMIN_TOKEN", "").strip()

# Requests per minute per visitor IP on the expensive endpoints. 0 disables limiting.
RATE_LIMITS = {
    "/api/upload/analyze": int(os.environ.get("EMMI_RATE_UPLOADS", "20")),
    "/api/model/predict-formula": int(os.environ.get("EMMI_RATE_FORMULAS", "90")),
    "/api/model/predict": int(os.environ.get("EMMI_RATE_FORMULAS", "90")),
    "/api/recognitions": int(os.environ.get("EMMI_RATE_SAVES", "60")),
}
