"""Upload analysis, formula recognition, and model metadata/inference endpoints."""

from __future__ import annotations

import json
from typing import Literal

from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile, status
from pydantic import BaseModel, Field
from sqlalchemy.orm import Session

from app.config import UPLOAD_MAX_BYTES
from app.database import get_db
from app.ml.adapter import get_model_adapter
from app.models import UploadAnalysis
from app.schemas import FormulaPredictOut, FormulaPredictRequest, UploadAnalysisOut

router = APIRouter(prefix="/api", tags=["model"])

ALLOWED_EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".gif", ".pdf"}


class PredictPixelsRequest(BaseModel):
    pixels: list[float] = Field(min_length=784, max_length=784)
    scope: Literal["auto", "digit", "alphabet", "symbol"] = "auto"


@router.get("/model/info")
def model_info() -> dict:
    """Return metadata about the currently active Emmi model adapter."""
    return get_model_adapter().model_info()


@router.post("/model/predict")
def predict_pixels(payload: PredictPixelsRequest) -> dict:
    """Run server-side single-glyph inference through the active Emmi model adapter."""
    return get_model_adapter().predict_digit(payload.pixels, scope=payload.scope)


@router.post("/model/predict-formula", response_model=FormulaPredictOut)
def predict_formula(payload: FormulaPredictRequest) -> FormulaPredictOut:
    """Segment and decode a multi-character handwritten formula or expression."""
    adapter = get_model_adapter()
    try:
        stroke_dicts = [s.model_dump() for s in payload.strokes] if payload.strokes else None
        out = adapter.predict_formula(payload.image_data_url, scope=payload.scope, strokes=stroke_dicts)
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=f"Could not decode formula: {exc}",
        ) from exc
    return FormulaPredictOut(**out)


@router.post("/upload/analyze", response_model=UploadAnalysisOut)
async def analyze_upload(
    file: UploadFile = File(...),
    mode: Literal["auto", "notes", "math", "diagram"] = Form("auto"),
    db: Session = Depends(get_db),
) -> UploadAnalysisOut:
    """Analyze an uploaded image or PDF using the active Emmi model adapter and save to history."""
    filename = (file.filename or "upload").strip()
    ext = ("." + filename.rsplit(".", 1)[-1].lower()) if "." in filename else ""
    content_type = file.content_type or "application/octet-stream"
    if not (content_type.startswith("image/") or content_type == "application/pdf" or ext in ALLOWED_EXTENSIONS):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Upload a PNG, JPG, WEBP, BMP, or PDF file.",
        )

    raw = await file.read()
    if not raw:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Uploaded file is empty.")
    if len(raw) > UPLOAD_MAX_BYTES:
        raise HTTPException(
            status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
            detail="File is too large. Keep uploads under 10 MB.",
        )

    adapter = get_model_adapter()
    try:
        result = adapter.analyze_upload(raw, filename, content_type, mode)
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=f"Could not process file: {exc}",
        ) from exc

    compact_segs = [
        {
            "index": s["index"],
            "label": s["label"],
            "category": s.get("category"),
            "confidence": s["confidence"],
            "bbox": s["bbox"],
        }
        for s in result.get("segments", [])
    ]
    record = UploadAnalysis(
        filename=filename[:255],
        content_type=content_type[:128],
        mode=str(result.get("mode", mode))[:32],
        model_name=str(result.get("model_name", adapter.name))[:128],
        summary=str(result.get("summary", "")),
        extracted_text=str(result.get("extracted_text", "")),
        segments_json=json.dumps(compact_segs, ensure_ascii=False),
    )
    db.add(record)
    db.commit()
    db.refresh(record)

    return UploadAnalysisOut(
        id=record.id,
        filename=result["filename"],
        content_type=result["content_type"],
        mode=result["mode"],
        model_name=result["model_name"],
        is_custom_model=bool(result.get("is_custom_model", False)),
        summary=result["summary"],
        extracted_text=result["extracted_text"],
        segments=result.get("segments", []),
        preview_data_url=result.get("preview_data_url"),
        created_at=record.created_at,
    )
