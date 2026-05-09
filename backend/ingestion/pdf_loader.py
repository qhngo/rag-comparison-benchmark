from __future__ import annotations

import logging
import queue
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Callable, List, Optional, Tuple

import fitz  # PyMuPDF
import numpy as np

from backend.config import AppConfig

logger = logging.getLogger(__name__)

_cancel_flag = threading.Event()

# Reader pool keyed by (models_dir, gpu, max_workers)
_pool_key: Tuple[str, bool, int] = ("", False, 0)
_reader_pool: Optional[queue.Queue] = None
_pool_lock = threading.Lock()


def request_cancel() -> None:
    """Signal the OCR loop to abort after the current page completes."""
    _cancel_flag.set()


def clear_cancel() -> None:
    """Clear the cancellation flag before starting a new ingestion."""
    _cancel_flag.clear()


def _build_reader_pool(config: AppConfig) -> queue.Queue:
    """Create a pool of EasyOCR Reader instances (one per worker thread)."""
    import easyocr

    pool: queue.Queue = queue.Queue()
    for _ in range(config.ocr_max_workers):
        reader = easyocr.Reader(
            ["en"],
            model_storage_directory=config.ocr_models_dir,
            gpu=config.ocr_use_gpu,
            download_enabled=False,
        )
        pool.put(reader)
    logger.info(
        "EasyOCR reader pool created: %d workers, gpu=%s, dir=%s",
        config.ocr_max_workers,
        config.ocr_use_gpu,
        config.ocr_models_dir,
    )
    return pool


def _get_reader_pool(config: AppConfig) -> queue.Queue:
    """Return (or rebuild) the reader pool when config changes."""
    global _reader_pool, _pool_key
    key = (config.ocr_models_dir, config.ocr_use_gpu, config.ocr_max_workers)
    with _pool_lock:
        if _reader_pool is None or _pool_key != key:
            _reader_pool = _build_reader_pool(config)
            _pool_key = key
        return _reader_pool


def _render_page_rgb(page: fitz.Page, zoom: float = 2.0) -> np.ndarray:
    """Render a PDF page to an RGB numpy array at the given zoom factor (2× ≈ 144 DPI)."""
    pix = page.get_pixmap(matrix=fitz.Matrix(zoom, zoom))
    img = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.h, pix.w, pix.n)
    if pix.n == 4:
        img = img[:, :, :3]  # drop alpha
    return img


def _ocr_page(reader, img_rgb: np.ndarray, confidence_threshold: float = 0.5) -> str:
    """Run EasyOCR on an RGB image and return the page text as a single string."""
    results = reader.readtext(img_rgb)
    return "\n".join(text for _, text, conf in results if conf >= confidence_threshold)


def _ocr_worker(
    reader_pool: queue.Queue,
    page_num: int,
    img_rgb: np.ndarray,
    file_name: str,
    total_pages: int,
) -> Tuple[int, str]:
    """Borrow a reader from the pool, OCR one page image, return it."""
    reader = reader_pool.get()
    try:
        page_text = _ocr_page(reader, img_rgb)
        logger.info(
            "OCR page %d/%d: %d chars (source=%s)",
            page_num,
            total_pages,
            len(page_text),
            file_name,
        )
        return page_num, page_text
    finally:
        reader_pool.put(reader)


def load_pdf(
    file_path: Path,
    config: AppConfig,
    on_page_done: Optional[Callable[[int, int], None]] = None,
) -> List[str]:
    """Extract text from a PDF using EasyOCR with concurrent page processing.

    Args:
        file_path: Absolute or relative path to the PDF file.
        config: Application configuration (provides OCR model directory, GPU flag,
                and ocr_max_workers for concurrent page processing).
        on_page_done: Optional callback called after each page completes with
                      (pages_completed, total_pages) so callers can track progress.

    Returns:
        List of page text strings (one element per PDF page).

    Raises:
        InterruptedError: If cancellation was requested mid-ingestion.
        ValueError: If no text is extracted across all pages (blank or corrupt PDF).
    """
    reader_pool = _get_reader_pool(config)
    doc = fitz.open(str(file_path))
    total_pages = len(doc)

    # Render all pages to numpy arrays sequentially (PyMuPDF is not thread-safe).
    # Check the cancel flag at each page boundary so we abort quickly.
    page_images: List[Tuple[int, np.ndarray]] = []
    for page_num, page in enumerate(doc, start=1):
        if _cancel_flag.is_set():
            doc.close()
            logger.info("OCR cancelled during render at page %d/%d for %s", page_num, total_pages, file_path.name)
            raise InterruptedError("Ingestion cancelled by user")
        page_images.append((page_num, _render_page_rgb(page)))
    doc.close()

    # Dispatch OCR tasks concurrently; collect results in page order.
    pages: List[str] = [""] * total_pages
    completed = 0
    with ThreadPoolExecutor(max_workers=config.ocr_max_workers) as executor:
        futures = {
            executor.submit(_ocr_worker, reader_pool, page_num, img, file_path.name, total_pages): page_num
            for page_num, img in page_images
        }
        for future in as_completed(futures):
            if _cancel_flag.is_set():
                executor.shutdown(wait=False, cancel_futures=True)
                logger.info("OCR cancelled during processing for %s", file_path.name)
                raise InterruptedError("Ingestion cancelled by user")
            page_num, page_text = future.result()
            pages[page_num - 1] = page_text
            completed += 1
            if on_page_done is not None:
                on_page_done(completed, total_pages)

    if not any(p.strip() for p in pages):
        raise ValueError(
            f"PDF {file_path.name} yielded no text after OCR across {total_pages} page(s)."
        )

    logger.info(
        "Loaded %d page(s), %d chars total from %s via EasyOCR (%d workers)",
        len(pages),
        sum(len(p) for p in pages),
        file_path.name,
        config.ocr_max_workers,
    )
    return pages
