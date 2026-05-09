from __future__ import annotations

import asyncio
import json
import logging
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

from fastapi import APIRouter, Depends, File, HTTPException, Request, UploadFile

from backend.config import AppConfig, get_config
from backend.ingestion import pdf_loader
from backend.ingestion.pdf_loader import clear_cancel, request_cancel
from backend.models import GroundTruthPair, IngestStatusResponse
from backend.pipeline.graph_pipeline import GraphPipeline
from backend.pipeline.vector_pipeline import VectorPipeline
from backend.session_manager import SessionManager

logger = logging.getLogger(__name__)

router = APIRouter()

_ingest_status: Dict[str, Any] = {
    "status": "idle",
    "message": "No ingestion started yet.",
    "stage": "idle",
    "progress_percent": 0,
    "current_file": None,
    "current_file_index": None,
    "total_files": None,
}

_ingest_task: asyncio.Task | None = None
_pending_file_paths: List[Path] = []


def _write_raw_markdown(pages: List[str], file_stem: str, config: AppConfig) -> None:
    """Write the raw MarkItDown output to data/raw_markdown/<file_stem>.md for inspection."""
    output_dir = Path(config.raw_markdown_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / f"{file_stem}.md"
    output_path.write_text("\n\n".join(pages), encoding="utf-8")
    logger.info("Raw markdown written to %s (%d chars)", output_path, sum(len(p) for p in pages))


def _set_status(
    status: str,
    message: str,
    *,
    stage: str,
    progress_percent: int,
    current_file: Optional[str] = None,
    current_file_index: Optional[int] = None,
    total_files: Optional[int] = None,
) -> None:
    _ingest_status.update(
        {
            "status": status,
            "message": message,
            "stage": stage,
            "progress_percent": max(0, min(100, progress_percent)),
            "current_file": current_file,
            "current_file_index": current_file_index,
            "total_files": total_files,
        }
    )
    logger.info(
        "Ingest status changed: status=%s stage=%s progress=%d%% file=%s message=%s",
        status,
        stage,
        _ingest_status["progress_percent"],
        current_file,
        message,
    )


async def _run_ingestion(
    file_paths: List[Path],
    vector_pipeline: VectorPipeline,
    graph_pipeline: GraphPipeline,
    session_manager: SessionManager,
    config: AppConfig,
) -> None:
    global _pending_file_paths
    try:
        total_files = len(file_paths)
        for file_idx, file_path in enumerate(file_paths, start=1):
            try:
                _set_status(
                    "ingesting",
                    f"[{file_idx}/{total_files}] Extracting text from {file_path.name}…",
                    stage="extracting_text",
                    progress_percent=_progress_for_file(file_idx, total_files, 0),
                    current_file=file_path.name,
                    current_file_index=file_idx,
                    total_files=total_files,
                )
                ocr_callback = _make_ocr_progress_callback(
                    file_idx, total_files, file_path.name
                )
                pages = await asyncio.to_thread(pdf_loader.load_pdf, file_path, config, ocr_callback)
                await asyncio.to_thread(
                    _write_raw_markdown, pages, file_path.stem, config
                )
            except ValueError as exc:
                logger.error("PDF extraction failed for %s: %s", file_path.name, exc)
                _set_status(
                    "error",
                    str(exc),
                    stage="error",
                    progress_percent=_progress_for_file(file_idx, total_files, 0),
                    current_file=file_path.name,
                    current_file_index=file_idx,
                    total_files=total_files,
                )
                return

            _log_extracted_pages(file_path.name, pages, config)
            page_chars = sum(len(page) for page in pages)
            _set_status(
                "ingesting",
                f"[{file_idx}/{total_files}] Extracted {len(pages)} page(s), {page_chars:,} characters from {file_path.name}. Updating indexes…",
                stage="text_extracted",
                progress_percent=_progress_for_file(file_idx, total_files, 25),
                current_file=file_path.name,
                current_file_index=file_idx,
                total_files=total_files,
            )

            vector_task = asyncio.create_task(vector_pipeline.ingest(pages, file_path.name))
            graph_task = asyncio.create_task(graph_pipeline.ingest(pages, file_path.name))

            _set_status(
                "ingesting",
                f"[{file_idx}/{total_files}] Building vector index and knowledge graph for {file_path.name}…",
                stage="building_indexes",
                progress_percent=_progress_for_file(file_idx, total_files, 50),
                current_file=file_path.name,
                current_file_index=file_idx,
                total_files=total_files,
            )
            await asyncio.gather(vector_task, graph_task)

            _set_status(
                "ingesting",
                f"[{file_idx}/{total_files}] Finished indexing {file_path.name}.",
                stage="file_indexed",
                progress_percent=_progress_for_file(file_idx, total_files, 100),
                current_file=file_path.name,
                current_file_index=file_idx,
                total_files=total_files,
            )

        _pending_file_paths = []
        session_manager.set_ingestion_ready(True)
        _set_status(
            "ready",
            f"Ingestion complete. {len(file_paths)} file(s) indexed.",
            stage="ready",
            progress_percent=100,
            total_files=len(file_paths),
        )
        logger.info("Background ingestion finished for %d file(s)", len(file_paths))

    except (asyncio.CancelledError, InterruptedError):
        logger.info("Ingestion task cancelled — rollback will be handled by cancel endpoint")
        raise

    except Exception as exc:
        _pending_file_paths = []
        logger.error("Background ingestion failed: %s", exc)
        _set_status(
            "error",
            f"Ingestion failed: {exc}",
            stage="error",
            progress_percent=int(_ingest_status.get("progress_percent") or 0),
            current_file=_ingest_status.get("current_file"),
            current_file_index=_ingest_status.get("current_file_index"),
            total_files=_ingest_status.get("total_files"),
        )


@router.post("/upload", response_model=IngestStatusResponse, status_code=202)
async def upload_pdfs(
    request: Request,
    files: List[UploadFile] = File(...),
    qa_file: Optional[UploadFile] = File(None),
    config: AppConfig = Depends(get_config),
) -> IngestStatusResponse:
    """Accept PDF files and an optional Q&A ground truth JSON file, then launch ingestion."""
    global _ingest_task, _pending_file_paths

    for file in files:
        if file.content_type != "application/pdf" or not (
            file.filename or ""
        ).lower().endswith(".pdf"):
            raise HTTPException(
                status_code=400,
                detail=f"File {file.filename!r} is not a PDF. Only PDF files are accepted.",
            )

    # Parse and validate the Q&A ground truth file if provided
    ground_truth_pairs: List[GroundTruthPair] = []
    if qa_file is not None:
        if not (qa_file.filename or "").lower().endswith(".json"):
            raise HTTPException(
                status_code=400,
                detail=f"Ground truth file {qa_file.filename!r} must be a .json file.",
            )
        try:
            raw_content = await qa_file.read()
            raw_list = json.loads(raw_content)
            if not isinstance(raw_list, list):
                raise ValueError("JSON root must be an array")
            ground_truth_pairs = [GroundTruthPair(**item) for item in raw_list]
        except (json.JSONDecodeError, TypeError, ValueError) as exc:
            raise HTTPException(
                status_code=400,
                detail=f"Invalid ground truth JSON: {exc}. "
                'Expected format: [{"question": "...", "ground_truth": "..."}]',
            ) from exc

    uploads_dir = Path(config.uploads_dir)
    uploads_dir.mkdir(parents=True, exist_ok=True)

    saved_paths: List[Path] = []
    for file in files:
        dest = uploads_dir / (file.filename or "upload.pdf")
        content = await file.read()
        dest.write_bytes(content)
        saved_paths.append(dest)

    vector_pipeline: VectorPipeline = request.app.state.vector_pipeline
    graph_pipeline: GraphPipeline = request.app.state.graph_pipeline
    session_manager: SessionManager = request.app.state.session_manager

    session_manager.upsert_documents([path.name for path in saved_paths])
    session_manager.clear_evaluations()

    if ground_truth_pairs:
        session_manager.set_ground_truth(ground_truth_pairs)
        logger.info("Stored %d ground truth pairs", len(ground_truth_pairs))

    session_manager.set_ingestion_ready(False)
    _set_status(
        "ingesting",
        f"Queued {len(files)} file(s) for indexing. Preparing upload artifacts…",
        stage="queued",
        progress_percent=0,
        total_files=len(files),
    )

    clear_cancel()
    _pending_file_paths = saved_paths
    _ingest_task = asyncio.create_task(
        _run_ingestion(saved_paths, vector_pipeline, graph_pipeline, session_manager, config)
    )

    return IngestStatusResponse(
        status="ingesting",
        message=f"Queued {len(files)} file(s) for indexing.",
        stage="queued",
        progress_percent=0,
        total_files=len(files),
    )


@router.post("/upload/cancel", response_model=IngestStatusResponse)
async def cancel_upload(
    request: Request,
    config: AppConfig = Depends(get_config),
) -> IngestStatusResponse:
    """Cancel an in-progress ingestion and roll back all saved state."""
    global _ingest_task, _pending_file_paths

    if _ingest_task is None or _ingest_task.done():
        _set_status("idle", "No active ingestion to cancel.", stage="idle", progress_percent=0)
        return _current_ingest_response()

    file_paths = list(_pending_file_paths)
    _pending_file_paths = []

    request_cancel()  # stops the OCR thread between pages
    _ingest_task.cancel()  # stops any async await points
    try:
        await _ingest_task
    except (asyncio.CancelledError, InterruptedError, Exception):
        pass
    _ingest_task = None
    clear_cancel()

    vector_pipeline: VectorPipeline = request.app.state.vector_pipeline
    graph_pipeline: GraphPipeline = request.app.state.graph_pipeline
    session_manager: SessionManager = request.app.state.session_manager

    await asyncio.gather(
        *[vector_pipeline.delete_source(p.name) for p in file_paths],
        *[graph_pipeline.delete_source(p.name) for p in file_paths],
        return_exceptions=True,
    )

    for path in file_paths:
        session_manager.remove_document(path.name)
        try:
            if path.exists():
                path.unlink()
        except OSError as exc:
            logger.warning("Could not delete upload file %s: %s", path, exc)

    remaining = len(session_manager.get_documents())
    session_manager.set_ingestion_ready(remaining > 0)

    _set_status("idle", "Ingestion cancelled.", stage="idle", progress_percent=0)
    logger.info("Ingestion cancelled; cleaned up %d file(s)", len(file_paths))

    return _current_ingest_response()


@router.get("/ingest-status", response_model=IngestStatusResponse)
async def ingest_status(request: Request) -> IngestStatusResponse:
    """Return current ingestion status."""
    session_manager: SessionManager = request.app.state.session_manager
    if _ingest_status["status"] == "idle" and session_manager.is_index_ready():
        return IngestStatusResponse(
            status="ready",
            message="Indexed documents are ready.",
            stage="ready",
            progress_percent=100,
        )
    return _current_ingest_response()


def _current_ingest_response() -> IngestStatusResponse:
    return IngestStatusResponse(
        status=str(_ingest_status["status"]),
        message=str(_ingest_status["message"]),
        stage=_ingest_status.get("stage"),
        progress_percent=_ingest_status.get("progress_percent"),
        current_file=_ingest_status.get("current_file"),
        current_file_index=_ingest_status.get("current_file_index"),
        total_files=_ingest_status.get("total_files"),
    )


def _progress_for_file(file_idx: int, total_files: int, file_percent: int) -> int:
    if total_files <= 0:
        return 0
    completed_files = max(0, file_idx - 1)
    overall = ((completed_files + file_percent / 100) / total_files) * 100
    return int(overall)


def _make_ocr_progress_callback(
    file_idx: int, total_files: int, file_name: str
) -> Callable[[int, int], None]:
    """Return a thread-safe callback that updates the status message with page ETA.

    Tracks seconds-per-page from the first completed page and multiplies by
    remaining pages to produce the estimate.
    """
    start_time: list[float] = [0.0]
    first_done: list[bool] = [False]

    def on_page_done(completed: int, total: int) -> None:
        now = time.monotonic()
        if not first_done[0]:
            start_time[0] = now
            first_done[0] = True
            eta_str = "estimating…"
        else:
            elapsed = now - start_time[0]
            pages_timed = completed - 1  # pages since we started timing
            if pages_timed > 0 and elapsed > 0:
                secs_per_page = elapsed / pages_timed
                remaining = total - completed
                eta_str = _format_eta(int(secs_per_page * remaining))
            else:
                eta_str = "estimating…"
        _ingest_status["message"] = (
            f"[{file_idx}/{total_files}] Extracting text from {file_name}… "
            f"({completed}/{total} pages — ETA {eta_str})"
        )

    return on_page_done


def _format_eta(seconds: int) -> str:
    if seconds <= 0:
        return "almost done"
    if seconds < 60:
        return f"{seconds}s"
    minutes, secs = divmod(seconds, 60)
    if minutes < 60:
        return f"{minutes}m {secs:02d}s"
    hours, mins = divmod(minutes, 60)
    return f"{hours}h {mins}m"


def _log_extracted_pages(source_file: str, pages: List[str], config: AppConfig) -> None:
    if not config.debug_log_chunks:
        return

    max_chars = max(1, config.debug_chunk_max_chars)
    logger.debug("PDF text extracted: source=%s pages=%d", source_file, len(pages))
    for idx, page in enumerate(pages):
        logger.debug(
            "PDF page text: source=%s page=%d chars=%d text=%r",
            source_file,
            idx,
            len(page),
            page[:max_chars],
        )


@router.delete("/documents/{filename:path}", response_model=IngestStatusResponse)
async def delete_document(
    filename: str,
    request: Request,
    config: AppConfig = Depends(get_config),
) -> IngestStatusResponse:
    """Delete one uploaded document and remove its vector/graph index data."""
    safe_filename = Path(filename).name
    if safe_filename != filename or not safe_filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Invalid document filename.")

    session_manager: SessionManager = request.app.state.session_manager
    if safe_filename not in session_manager.get_documents():
        raise HTTPException(status_code=404, detail="Document not found.")

    vector_pipeline: VectorPipeline = request.app.state.vector_pipeline
    graph_pipeline: GraphPipeline = request.app.state.graph_pipeline

    await asyncio.gather(
        vector_pipeline.delete_source(safe_filename),
        graph_pipeline.delete_source(safe_filename),
    )

    upload_path = Path(config.uploads_dir) / safe_filename
    if upload_path.exists():
        upload_path.unlink()

    session_manager.remove_document(safe_filename)
    session_manager.clear_evaluations()
    remaining_count = len(session_manager.get_documents())
    session_manager.set_ingestion_ready(remaining_count > 0)

    if remaining_count == 0:
        _set_status(
            "idle",
            "All uploaded documents have been deleted.",
            stage="idle",
            progress_percent=0,
        )
    else:
        _set_status(
            "ready",
            f"Deleted {safe_filename}. {remaining_count} document(s) remain indexed.",
            stage="ready",
            progress_percent=100,
        )

    logger.info("Deleted document %s from uploads, vector index, and graph", safe_filename)
    return _current_ingest_response()
