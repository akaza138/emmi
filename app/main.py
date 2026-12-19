"""FastAPI application entrypoint for Emmi."""

from __future__ import annotations

import time
from collections import defaultdict, deque
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from app.config import RATE_LIMITS, STATIC_DIR
from app.database import init_db
from app.ml.adapter import get_model_adapter
from app.routers import recognitions as recognitions_router
from app.routers import upload as upload_router


@asynccontextmanager
async def lifespan(_app: FastAPI):
    init_db()
    get_model_adapter()
    yield


app = FastAPI(title="Emmi", version="1.0.0", lifespan=lifespan)


_hits: dict[tuple[str, str], deque[float]] = defaultdict(deque)


def _client_ip(request: Request) -> str:
    fwd = request.headers.get("x-forwarded-for")  # set by Render / most proxies
    if fwd:
        return fwd.split(",")[0].strip()
    return request.client.host if request.client else "unknown"


@app.middleware("http")
async def _rate_limit(request: Request, call_next):
    """Per-IP sliding one-minute window on the endpoints that cost CPU or storage."""
    limit = RATE_LIMITS.get(request.url.path.rstrip("/")) if request.method == "POST" else None
    if limit:
        key = (_client_ip(request), request.url.path)
        now = time.monotonic()
        q = _hits[key]
        while q and now - q[0] > 60.0:
            q.popleft()
        if len(q) >= limit:
            retry = int(60 - (now - q[0])) + 1
            return JSONResponse(
                {"detail": f"Too many requests. Try again in {retry}s."},
                status_code=429,
                headers={"Retry-After": str(retry)},
            )
        q.append(now)
        if len(_hits) > 5000:  # keep memory bounded on a small instance
            for k in [k for k, v in _hits.items() if not v or now - v[-1] > 60.0]:
                del _hits[k]
    return await call_next(request)


@app.middleware("http")
async def _no_stale_static_cache(request: Request, call_next):
    response = await call_next(request)
    if request.url.path.startswith("/static/") or request.url.path == "/":
        response.headers["Cache-Control"] = "no-cache, must-revalidate"
    return response


app.include_router(recognitions_router.router)
app.include_router(upload_router.router)

app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


@app.get("/api/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.get("/", include_in_schema=False)
def serve_index() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html")
