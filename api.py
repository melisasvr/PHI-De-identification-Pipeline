"""
api.py
------
FastAPI Gateway for the PHI De-identification Pipeline (Step 4)
Exposes the pipeline as a REST API for integration with downstream AI tools.

Endpoints:
  POST /deidentify        - Process a single clinical note
  POST /deidentify/batch  - Process multiple notes
  POST /evaluate          - Run evaluation against labeled data
  GET  /health            - Service health check
  GET  /metrics           - Aggregate pipeline metrics

Usage:
    uvicorn api:app --host 0.0.0.0 --port 8000 --reload

Integration with Medical Note AI Assistant:
    1. POST clinical note to /deidentify
    2. Use returned `deidentified_text` as input to your AI assistant
    3. Preserve the `surrogate_map` to optionally re-identify for authorized users
"""

import sys
import os
import time
import uuid
from collections import defaultdict
from typing import List, Optional

from fastapi import FastAPI, HTTPException, UploadFile, File, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "../core"))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "../eval"))

from pipeline import PHIPipeline, DeidentificationReport
from evaluator import PHIEvaluator, AnnotatedSpan

# ─── App setup ────────────────────────────────────────────────────────────────

app = FastAPI(
    title="PHI De-identification API",
    description=(
        "HIPAA Safe Harbor compliant PHI de-identification pipeline. "
        "Scrubs Protected Health Information from clinical notes using "
        "hybrid regex + NER detection with surrogate generation."
    ),
    version="1.0.0",
    docs_url="/docs",
    redoc_url="/redoc",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# ─── Shared pipeline instances ─────────────────────────────────────────────────
_pipelines = {
    "surrogate": PHIPipeline(mode="surrogate", confidence_threshold=0.75),
    "redact":    PHIPipeline(mode="redact",    confidence_threshold=0.75),
    "tag":       PHIPipeline(mode="tag",       confidence_threshold=0.75),
}

# In-memory metrics store (replace with Redis/DB in production)
_metrics = defaultdict(int)
_metrics["requests"] = 0
_metrics["phi_detected"] = 0
_metrics["total_chars"] = 0


# ─── Request / Response Models ────────────────────────────────────────────────

class DeidentifyRequest(BaseModel):
    text: str = Field(..., min_length=1, max_length=1_000_000, description="Clinical note text to de-identify")
    mode: str = Field("surrogate", description="Redaction mode: surrogate | redact | tag")
    confidence_threshold: float = Field(0.75, ge=0.0, le=1.0, description="Minimum detection confidence (0–1)")
    doc_id: Optional[str] = Field(None, description="Optional document identifier")
    include_surrogate_map: bool = Field(True, description="Return the original→surrogate mapping in response")

    class Config:
        json_schema_extra = {
            "example": {
                "text": "Patient John Smith, DOB: 01/15/1980, SSN: 123-45-6789, Phone: (555) 123-4567",
                "mode": "surrogate",
                "confidence_threshold": 0.75,
            }
        }


class DeidentifyResponse(BaseModel):
    request_id: str
    doc_id: str
    deidentified_text: str
    phi_count: int
    categories_redacted: List[str]
    date_shift_days: int
    processing_time_ms: float
    hipaa_safe_harbor_compliant: bool
    surrogate_map: Optional[List[dict]] = None


class BatchDeidentifyRequest(BaseModel):
    documents: List[str] = Field(..., max_length=100)
    mode: str = Field("surrogate")
    confidence_threshold: float = Field(0.75, ge=0.0, le=1.0)


class BatchDeidentifyResponse(BaseModel):
    total_documents: int
    total_phi_detected: int
    total_processing_time_ms: float
    results: List[DeidentifyResponse]


class EvaluateRequest(BaseModel):
    documents: List[dict] = Field(
        ...,
        description="List of {text: str, gold_spans: [{start, end, category, text}]} objects"
    )
    confidence_threshold: float = Field(0.75, ge=0.0, le=1.0)
    match_strategy: str = Field("overlap", description="exact | overlap")


class HealthResponse(BaseModel):
    status: str
    version: str
    modes_available: List[str]
    uptime_seconds: float


# ─── Startup ──────────────────────────────────────────────────────────────────
_start_time = time.time()


# ─── Endpoints ────────────────────────────────────────────────────────────────

@app.get("/health", response_model=HealthResponse, tags=["System"])
def health_check():
    """Service health check."""
    return HealthResponse(
        status="healthy",
        version="1.0.0",
        modes_available=["surrogate", "redact", "tag"],
        uptime_seconds=round(time.time() - _start_time, 1),
    )


@app.get("/metrics", tags=["System"])
def get_metrics():
    """Aggregate request/PHI detection metrics."""
    return {
        "total_requests": _metrics["requests"],
        "total_phi_detected": _metrics["phi_detected"],
        "total_characters_processed": _metrics["total_chars"],
        "avg_phi_per_request": (
            round(_metrics["phi_detected"] / _metrics["requests"], 2)
            if _metrics["requests"] else 0
        ),
    }


@app.post("/deidentify", response_model=DeidentifyResponse, tags=["De-identification"])
def deidentify_note(request: DeidentifyRequest):
    """
    De-identify a single clinical note.

    Returns the scrubbed text with optional surrogate map showing what was
    replaced with what. Use `mode=surrogate` for AI downstream consumption
    (preserves semantic context), `mode=redact` for strict PHI removal.
    """
    try:
        pipeline = _pipelines.get(request.mode)
        if pipeline is None:
            raise HTTPException(400, detail=f"Invalid mode '{request.mode}'. Use: surrogate, redact, tag")

        # Rebuild pipeline if custom threshold requested
        if request.confidence_threshold != 0.75:
            pipeline = PHIPipeline(mode=request.mode, confidence_threshold=request.confidence_threshold)

        report: DeidentificationReport = pipeline.process(
            request.text,
            doc_id=request.doc_id,
        )

        # Update metrics
        _metrics["requests"] += 1
        _metrics["phi_detected"] += report.phi_count
        _metrics["total_chars"] += report.original_char_count

        return DeidentifyResponse(
            request_id=str(uuid.uuid4()),
            doc_id=report.doc_id,
            deidentified_text=report.deidentified_text,
            phi_count=report.phi_count,
            categories_redacted=report.categories_redacted,
            date_shift_days=report.date_shift_days,
            processing_time_ms=report.processing_time_ms,
            hipaa_safe_harbor_compliant=report.hipaa_safe_harbor_compliant,
            surrogate_map=report.surrogate_map if request.include_surrogate_map else None,
        )

    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(500, detail=f"Pipeline error: {str(e)}")


@app.post("/deidentify/batch", response_model=BatchDeidentifyResponse, tags=["De-identification"])
def deidentify_batch(request: BatchDeidentifyRequest):
    """
    De-identify a batch of clinical notes (max 100 per request).

    Processes each document independently with document-level consistent
    surrogate generation (same patient name → same fake name per document).
    """
    pipeline = _pipelines.get(request.mode, _pipelines["surrogate"])
    if request.confidence_threshold != 0.75:
        pipeline = PHIPipeline(mode=request.mode, confidence_threshold=request.confidence_threshold)

    results = []
    total_phi = 0
    total_time = 0.0

    for i, text in enumerate(request.documents):
        try:
            report = pipeline.process(text, doc_id=f"batch_{i}")
            total_phi += report.phi_count
            total_time += report.processing_time_ms

            results.append(DeidentifyResponse(
                request_id=str(uuid.uuid4()),
                doc_id=report.doc_id,
                deidentified_text=report.deidentified_text,
                phi_count=report.phi_count,
                categories_redacted=report.categories_redacted,
                date_shift_days=report.date_shift_days,
                processing_time_ms=report.processing_time_ms,
                hipaa_safe_harbor_compliant=report.hipaa_safe_harbor_compliant,
                surrogate_map=report.surrogate_map,
            ))
        except Exception as e:
            results.append(DeidentifyResponse(
                request_id=str(uuid.uuid4()),
                doc_id=f"batch_{i}_error",
                deidentified_text=f"[PIPELINE ERROR: {str(e)}]",
                phi_count=0,
                categories_redacted=[],
                date_shift_days=0,
                processing_time_ms=0.0,
                hipaa_safe_harbor_compliant=False,
                surrogate_map=None,
            ))

    _metrics["requests"] += len(request.documents)
    _metrics["phi_detected"] += total_phi
    _metrics["total_chars"] += sum(len(t) for t in request.documents)

    return BatchDeidentifyResponse(
        total_documents=len(results),
        total_phi_detected=total_phi,
        total_processing_time_ms=round(total_time, 2),
        results=results,
    )


@app.post("/deidentify/file", tags=["De-identification"])
async def deidentify_file(
    file: UploadFile = File(...),
    mode: str = "surrogate",
):
    """
    Upload a .txt or .md clinical note file for de-identification.
    Returns the de-identified text as a downloadable file.
    """
    if file.content_type not in ("text/plain", "text/markdown", "application/octet-stream"):
        raise HTTPException(400, detail="Only .txt or .md files are supported.")

    content = await file.read()
    text = content.decode("utf-8", errors="replace")

    pipeline = _pipelines.get(mode, _pipelines["surrogate"])
    report = pipeline.process(text, doc_id=file.filename)

    return JSONResponse({
        "filename": file.filename,
        "deidentified_text": report.deidentified_text,
        "phi_count": report.phi_count,
        "categories_redacted": report.categories_redacted,
        "processing_time_ms": report.processing_time_ms,
    })


@app.post("/evaluate", tags=["Evaluation"])
def run_evaluation(request: EvaluateRequest):
    """
    Evaluate the pipeline against gold-standard labeled data.
    Returns Precision, Recall, F1 per PHI category.

    Each document in `documents` should be:
      { "text": "...", "gold_spans": [{"start": 0, "end": 10, "category": "NAME", "text": "John"}] }
    """
    evaluator = PHIEvaluator(
        confidence_threshold=request.confidence_threshold,
        match_strategy=request.match_strategy,
    )

    docs = []
    for doc in request.documents:
        text = doc.get("text", "")
        spans = [
            AnnotatedSpan(
                start=s["start"], end=s["end"],
                category=s["category"], text=s["text"],
            )
            for s in doc.get("gold_spans", [])
        ]
        docs.append((text, spans))

    result = evaluator.evaluate(docs)
    return result.to_dict()


@app.get("/evaluate/demo", tags=["Evaluation"])
def run_demo_evaluation():
    """Run evaluation on the built-in labeled test dataset."""
    evaluator = PHIEvaluator()
    documents = PHIEvaluator.load_inline_dataset()
    result = evaluator.evaluate(documents)
    return result.to_dict()