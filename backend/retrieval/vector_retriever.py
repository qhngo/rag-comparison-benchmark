from __future__ import annotations

import logging
from typing import List, Optional, Tuple

import chromadb

from backend.config import AppConfig

logger = logging.getLogger(__name__)

# Module-level cross-encoder cache — loaded once per process
_reranker = None
_reranker_model_name: Optional[str] = None


def _get_reranker(model_name: str):
    global _reranker, _reranker_model_name
    if _reranker is None or _reranker_model_name != model_name:
        from sentence_transformers import CrossEncoder
        logger.info("Loading cross-encoder reranker: %s", model_name)
        _reranker = CrossEncoder(model_name)
        _reranker_model_name = model_name
    return _reranker


def _rerank(
    question: str,
    chunks: List[str],
    model_name: str,
    top_k: int,
) -> List[str]:
    """Score each chunk against the question and return the top_k by score."""
    reranker = _get_reranker(model_name)
    pairs: List[Tuple[str, str]] = [(question, chunk) for chunk in chunks]
    scores: List[float] = reranker.predict(pairs).tolist()
    ranked = sorted(zip(scores, chunks), key=lambda x: x[0], reverse=True)
    top = [chunk for _, chunk in ranked[:top_k]]
    logger.info(
        "Reranker: scored %d chunks, kept top %d (scores: %s)",
        len(chunks),
        len(top),
        [f"{s:.3f}" for s, _ in ranked[:top_k]],
    )
    return top


def retrieve_chunks(
    question: str,
    collection: chromadb.Collection,
    config: AppConfig,
) -> List[str]:
    """Fetch fetch_k chunks from ChromaDB, rerank, and return the top top_k.

    Args:
        question: The user's query string.
        collection: ChromaDB collection configured with an embedding function.
        config: Application config for fetch_k, top_k, and rerank_model settings.

    Returns:
        List of up to top_k chunk text strings sorted by cross-encoder relevance.
    """
    try:
        results = collection.query(
            query_texts=[question],
            n_results=config.vector_fetch_k,
            include=["documents", "metadatas"],
        )
        candidates: List[str] = results["documents"][0] if results["documents"] else []
        logger.info("Vector retrieval: %d candidates fetched (fetch_k=%d)", len(candidates), config.vector_fetch_k)

        if config.debug_log_chunks:
            metadatas = results["metadatas"][0] if results["metadatas"] else []
            max_chars = max(1, config.debug_chunk_max_chars)
            for idx, chunk in enumerate(candidates):
                metadata = metadatas[idx] if idx < len(metadatas) else {}
                logger.debug(
                    "Vector candidate: rank=%d metadata=%s chars=%d text=%r",
                    idx + 1,
                    metadata,
                    len(chunk),
                    chunk[:max_chars],
                )

        if not candidates:
            return []

        return _rerank(question, candidates, config.vector_rerank_model, config.vector_top_k)

    except Exception as exc:
        logger.warning("Vector retrieval returned no results: %s", exc)
        return []
