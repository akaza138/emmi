"""Recognition history, sample saving, labeling, and dataset export routes."""

from __future__ import annotations

import csv
import io
import json
from typing import Literal

import hmac

from fastapi import APIRouter, Depends, Header, HTTPException, Query, Response, status
from sqlalchemy import desc, select
from sqlalchemy.orm import Session

from app.config import ADMIN_TOKEN
from app.database import get_db
from app.models import RecognitionRecord, UploadAnalysis
from app.schemas import (
    HistoryResponse,
    RecognitionCreateRequest,
    RecognitionLabelUpdate,
    RecognitionOut,
    UploadAnalysisOut,
)

router = APIRouter(prefix="/api/recognitions", tags=["recognitions"])


def require_admin(x_emmi_admin: str | None = Header(default=None)) -> None:
    """Editing or deleting shared history needs EMMI_ADMIN_TOKEN when one is configured."""
    if ADMIN_TOKEN and not hmac.compare_digest(x_emmi_admin or "", ADMIN_TOKEN):
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Only the site owner can edit or delete saved history.",
        )


def _serialize_recognition(rec: RecognitionRecord) -> RecognitionOut:
    return RecognitionOut(
        id=rec.id,
        source=rec.source,
        predicted_label=rec.predicted_label,
        confidence=rec.confidence,
        top3=json.loads(rec.top3_json),
        true_label=rec.true_label,
        pixels=json.loads(rec.pixels_json),
        note=rec.note,
        created_at=rec.created_at,
    )


def _serialize_upload(up: UploadAnalysis) -> UploadAnalysisOut:
    return UploadAnalysisOut(
        id=up.id,
        filename=up.filename,
        content_type=up.content_type,
        mode=up.mode,
        model_name=up.model_name,
        is_custom_model=not up.model_name.startswith("Emmi "),
        summary=up.summary,
        extracted_text=up.extracted_text,
        segments=json.loads(up.segments_json),
        preview_data_url=None,
        created_at=up.created_at,
    )


@router.post("", response_model=RecognitionOut, status_code=status.HTTP_201_CREATED)
def save_recognition(
    payload: RecognitionCreateRequest,
    db: Session = Depends(get_db),
) -> RecognitionOut:
    """Save a 28x28 glyph or formula sample and prediction to history."""
    rounded_pixels = [round(max(0.0, min(1.0, float(v))), 3) for v in payload.pixels]
    top3_clean = [[str(lbl), round(float(p), 5)] for lbl, p in payload.top3]
    rec = RecognitionRecord(
        source=payload.source,
        predicted_label=payload.predicted_label.strip(),
        confidence=round(float(payload.confidence), 5),
        top3_json=json.dumps(top3_clean, ensure_ascii=False),
        true_label=payload.true_label.strip() if payload.true_label else None,
        pixels_json=json.dumps(rounded_pixels),
        note=payload.note.strip() if payload.note else None,
    )
    db.add(rec)
    db.commit()
    db.refresh(rec)
    return _serialize_recognition(rec)


@router.get("/history", response_model=HistoryResponse)
def get_history(
    source: Literal["all", "draw", "formula", "upload"] = "all",
    label: str | None = Query(default=None, max_length=64),
    db: Session = Depends(get_db),
) -> HistoryResponse:
    """List saved draw/formula recognitions and upload analyses."""
    recognitions: list[RecognitionOut] = []
    uploads: list[UploadAnalysisOut] = []

    if source in ("all", "draw", "formula"):
        stmt = select(RecognitionRecord)
        if source != "all":
            stmt = stmt.where(RecognitionRecord.source == source)
        if label:
            stmt = stmt.where(RecognitionRecord.predicted_label == label.strip())
        stmt = stmt.order_by(desc(RecognitionRecord.created_at), desc(RecognitionRecord.id)).limit(100)
        recognitions = [_serialize_recognition(r) for r in db.scalars(stmt).all()]

    if source in ("all", "upload") and not label:
        u_stmt = (
            select(UploadAnalysis)
            .order_by(desc(UploadAnalysis.created_at), desc(UploadAnalysis.id))
            .limit(50)
        )
        uploads = [_serialize_upload(u) for u in db.scalars(u_stmt).all()]

    all_recs = db.scalars(select(RecognitionRecord)).all()
    all_ups = db.scalars(select(UploadAnalysis)).all()
    labeled = sum(1 for r in all_recs if r.true_label is not None)
    avg_conf = round(sum(r.confidence for r in all_recs) / len(all_recs), 4) if all_recs else 0.0

    return HistoryResponse(
        recognitions=recognitions,
        uploads=uploads,
        stats={
            "saved_drawings": len(all_recs),
            "saved_uploads": len(all_ups),
            "labeled_samples": labeled,
            "avg_confidence": avg_conf,
        },
    )


@router.patch("/{record_id}", response_model=RecognitionOut)
def update_recognition_label(
    record_id: int,
    payload: RecognitionLabelUpdate,
    db: Session = Depends(get_db),
    _admin: None = Depends(require_admin),
) -> RecognitionOut:
    """Confirm or correct the ground-truth label on a saved sample."""
    rec = db.get(RecognitionRecord, record_id)
    if rec is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Record not found.")
    if "true_label" in payload.model_fields_set:
        rec.true_label = payload.true_label.strip() if payload.true_label else None
    if "note" in payload.model_fields_set:
        rec.note = payload.note.strip() if payload.note else None
    db.add(rec)
    db.commit()
    db.refresh(rec)
    return _serialize_recognition(rec)


@router.delete("/{record_id}")
def delete_recognition(
    record_id: int,
    db: Session = Depends(get_db),
    _admin: None = Depends(require_admin),
) -> dict[str, bool]:
    """Delete a saved drawing record."""
    rec = db.get(RecognitionRecord, record_id)
    if rec is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Record not found.")
    db.delete(rec)
    db.commit()
    return {"ok": True}


@router.delete("/uploads/{upload_id}")
def delete_upload_record(
    upload_id: int,
    db: Session = Depends(get_db),
    _admin: None = Depends(require_admin),
) -> dict[str, bool]:
    """Delete a saved upload analysis record."""
    up = db.get(UploadAnalysis, upload_id)
    if up is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Upload record not found.")
    db.delete(up)
    db.commit()
    return {"ok": True}


@router.get("/export")
def export_dataset(
    fmt: Literal["json", "csv"] = "json",
    db: Session = Depends(get_db),
) -> Response:
    """Export saved 28x28 samples (digits, alphabets, symbols, formulas)."""
    stmt = select(RecognitionRecord).order_by(desc(RecognitionRecord.created_at))
    recs = db.scalars(stmt).all()
    if fmt == "csv":
        buf = io.StringIO()
        writer = csv.writer(buf)
        writer.writerow(["id", "source", "label", "predicted_label", "confidence", *[f"px_{i}" for i in range(784)]])
        for r in recs:
            lbl = r.true_label if r.true_label is not None else r.predicted_label
            pixels = json.loads(r.pixels_json)
            writer.writerow([r.id, r.source, lbl, r.predicted_label, r.confidence, *pixels])
        return Response(
            content=buf.getvalue(),
            media_type="text/csv",
            headers={"Content-Disposition": 'attachment; filename="emmi_samples.csv"'},
        )

    payload = [
        {
            "id": r.id,
            "source": r.source,
            "label": r.true_label if r.true_label is not None else r.predicted_label,
            "true_label": r.true_label,
            "predicted_label": r.predicted_label,
            "confidence": r.confidence,
            "pixels": json.loads(r.pixels_json),
            "created_at": r.created_at.isoformat(),
        }
        for r in recs
    ]
    return Response(
        content=json.dumps(payload, indent=2, ensure_ascii=False),
        media_type="application/json",
        headers={"Content-Disposition": 'attachment; filename="emmi_samples.json"'},
    )
