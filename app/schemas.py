"""Pydantic schemas for request validation and API responses."""

from __future__ import annotations

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, Field


class RecognitionCreateRequest(BaseModel):
    predicted_label: str = Field(min_length=1, max_length=64)
    confidence: float = Field(ge=0.0, le=1.0)
    top3: list[tuple[str, float]] = Field(min_length=1, max_length=5)
    pixels: list[float] = Field(min_length=784, max_length=784)
    true_label: str | None = Field(default=None, max_length=64)
    source: Literal["draw", "formula", "upload"] = "draw"
    note: str | None = Field(default=None, max_length=255)


class RecognitionLabelUpdate(BaseModel):
    true_label: str | None = Field(default=None, max_length=64)
    note: str | None = Field(default=None, max_length=255)


class RecognitionOut(BaseModel):
    id: int
    source: str
    predicted_label: str
    confidence: float
    top3: list[list]
    true_label: str | None
    pixels: list[float]
    note: str | None
    created_at: datetime


class UploadSegmentOut(BaseModel):
    index: int
    label: str
    category: str | None = None
    confidence: float
    bbox: list[int]
    preview_28x28: list[float] | None = None


class UploadAnalysisOut(BaseModel):
    id: int | None = None
    filename: str
    content_type: str
    mode: str
    model_name: str
    is_custom_model: bool = False
    summary: str
    extracted_text: str
    segments: list[UploadSegmentOut]
    preview_data_url: str | None = None
    created_at: datetime | None = None


class StrokeInput(BaseModel):
    w: float = Field(default=16.0, ge=1.0, le=80.0)
    p: list[list[float]] = Field(min_length=1)


class FormulaPredictRequest(BaseModel):
    image_data_url: str = Field(min_length=20)
    scope: Literal["auto", "digit", "alphabet", "symbol", "math", "formula"] = "formula"
    strokes: list[StrokeInput] | None = None


class FormulaSymbolOut(BaseModel):
    index: int
    label: str
    category: str
    confidence: float
    bbox: list[int]
    preview_28x28: list[float]
    top3: list[list]


class FormulaPredictOut(BaseModel):
    expression: str
    latex: str
    model_name: str
    is_custom_model: bool = False
    confidence: float
    symbols: list[FormulaSymbolOut]
    image_size: list[int] | None = None
    note: str | None = None


class HistoryResponse(BaseModel):
    recognitions: list[RecognitionOut]
    uploads: list[UploadAnalysisOut]
    stats: dict
