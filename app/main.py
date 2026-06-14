"""FastAPI application: ingest, query and health endpoints."""

import logging
import shutil
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, UploadFile

from app.config import get_settings
from app.ingestion.loaders import SUPPORTED_EXTENSIONS
from app.ingestion.pipeline import ingest_file
from app.llm.factory import get_llm_client
from app.logging_config import configure_logging
from app.rag.pipeline import answer_question
from app.retrieval.qdrant_store import get_qdrant_store
from app.schemas import HealthResponse, IngestResponse, QueryRequest, QueryResponse

configure_logging()
logger = logging.getLogger(__name__)

settings = get_settings()
app = FastAPI(title=settings.app_name)


@app.post("/ingest", response_model=IngestResponse)
async def ingest(file: UploadFile = File(...)) -> IngestResponse:
    if not file.filename:
        raise HTTPException(status_code=400, detail="Missing filename")

    suffix = Path(file.filename).suffix.lower()
    if suffix not in SUPPORTED_EXTENSIONS:
        raise HTTPException(status_code=400, detail=f"Unsupported file type: {suffix}")

    upload_dir = Path(settings.upload_dir)
    upload_dir.mkdir(parents=True, exist_ok=True)
    dest = upload_dir / file.filename

    try:
        with dest.open("wb") as out_file:
            shutil.copyfileobj(file.file, out_file)
        chunks_indexed = await ingest_file(dest, file.filename)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception:
        logger.exception("Failed to ingest %s", file.filename)
        raise HTTPException(status_code=500, detail="Failed to ingest document")

    return IngestResponse(filename=file.filename, chunks_indexed=chunks_indexed)


@app.post("/query", response_model=QueryResponse)
async def query(request: QueryRequest) -> QueryResponse:
    try:
        return await answer_question(request.question, top_k=request.top_k)
    except Exception:
        logger.exception("Failed to answer question: %r", request.question)
        raise HTTPException(status_code=500, detail="Failed to answer question")


@app.get("/health", response_model=HealthResponse)
async def health() -> HealthResponse:
    store = get_qdrant_store()
    llm = get_llm_client()

    qdrant_ok = await store.health()
    llm_ok = await llm.health()

    return HealthResponse(
        status="ok" if qdrant_ok and llm_ok else "degraded",
        qdrant="ok" if qdrant_ok else "unavailable",
        llm="ok" if llm_ok else "unavailable",
    )
