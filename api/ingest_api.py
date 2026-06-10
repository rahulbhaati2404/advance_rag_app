from pathlib import Path
from typing import Any
import time
from fastapi import APIRouter, File, UploadFile
from core.logger import logger
from observability.metrics import metrics_collector
from pipeline.doc_ingestion import indexing_pipeline

router = APIRouter()

@router.post("/ingest")
async def ingest_document(file: UploadFile = File(...)) -> dict[str, Any]:
    """Save Document to Vector Database and return ingestion status. Supported file types include:
    1.PDFs
    2.Markdown files
    3.HTML pages
    4.Plain text files
    """
    pipeline_start = time.perf_counter()
    try:
        indexing_result = await indexing_pipeline.index_documents(file);
        logger.info(f"Document ingestion successful: {file.filename}")
        return indexing_result;

    except Exception as exc:
        pipeline_elapsed_ms = (time.perf_counter() - pipeline_start) * 1000
        metrics_collector.record("api_ingest_total_time_ms", pipeline_elapsed_ms)
        metrics_collector.record("api_ingest_failed", 1)
        logger.error(f"Document ingestion failed: {exc}")
        return {"status": "error", "message": str(exc), "filename": file.filename}
