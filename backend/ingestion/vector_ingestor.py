from __future__ import annotations

import logging
from typing import List

import chromadb

from backend.config import AppConfig

logger = logging.getLogger(__name__)


def build_embedding_function(config: AppConfig) -> chromadb.EmbeddingFunction:
    """Return the configured ChromaDB embedding function."""
    if config.embedding_provider == "openai":
        return chromadb.utils.embedding_functions.OpenAIEmbeddingFunction(
            api_key=config.openai_api_key,
            model_name=config.embedding_model,
        )
    if config.embedding_provider == "huggingface":
        # Downloads the model on first use; cached locally in ~/.cache/huggingface
        return chromadb.utils.embedding_functions.SentenceTransformerEmbeddingFunction(
            model_name=config.embedding_model,
        )
    raise ValueError(f"Unsupported embedding provider: {config.embedding_provider}")


def ingest_pages(
    pages: List[str],
    source_file: str,
    collection: chromadb.Collection,
    config: AppConfig,
) -> int:
    """Chunk page texts, embed, and upsert into the ChromaDB collection.

    Args:
        pages: Non-empty page strings from pdf_loader.load_pdf.
        source_file: Original filename — used to build deterministic chunk IDs.
        collection: Target ChromaDB collection (pre-configured with embedding function).
        config: Application configuration for chunk size / overlap settings.

    Returns:
        Total number of chunks upserted.
    """
    ids: List[str] = []
    documents: List[str] = []
    metadatas: List[dict] = []

    chunk_size = config.vector_chunk_size
    overlap = config.vector_chunk_overlap
    step = max(1, chunk_size - overlap)

    logger.info(
        "Vector ingest start: source=%s pages=%d chunk_size=%d overlap=%d step=%d",
        source_file,
        len(pages),
        chunk_size,
        overlap,
        step,
    )

    for page_idx, page_text in enumerate(pages):
        page_chunks_before = len(ids)
        chunk_idx = 0
        start = 0
        while start < len(page_text):
            chunk_text = page_text[start : start + chunk_size]
            if chunk_text.strip():
                chunk_id = f"{source_file}::page{page_idx}::chunk{chunk_idx}"
                ids.append(chunk_id)
                documents.append(chunk_text)
                metadatas.append(
                    {
                        "source_file": source_file,
                        "page_number": page_idx,
                        "chunk_index": chunk_idx,
                    }
                )
                if config.debug_log_chunks:
                    logger.debug(
                        "Vector chunk prepared: id=%s source=%s page=%d chunk=%d chars=%d text=%r",
                        chunk_id,
                        source_file,
                        page_idx,
                        chunk_idx,
                        len(chunk_text),
                        chunk_text[: max(1, config.debug_chunk_max_chars)],
                    )
                chunk_idx += 1
            start += step

        page_chunk_count = len(ids) - page_chunks_before
        logger.info(
            "Vector ingest page %d/%d: %d chunks (source=%s chars=%d)",
            page_idx + 1,
            len(pages),
            page_chunk_count,
            source_file,
            len(page_text),
        )

    logger.info(
        "Vector ingest embedding+upsert: %d total chunks from %s",
        len(ids),
        source_file,
    )
    if ids:
        collection.upsert(ids=ids, documents=documents, metadatas=metadatas)

    logger.info(
        "Vector ingest complete: %d chunks upserted from %s", len(ids), source_file
    )
    return len(ids)


def delete_source_file(collection: chromadb.Collection, source_file: str) -> None:
    """Remove all vector chunks previously indexed for one source document."""
    collection.delete(where={"source_file": source_file})
    logger.info("Vector index: deleted chunks for %s", source_file)
