from __future__ import annotations

import asyncio
import logging
import time
from typing import List

import chromadb

from backend.config import AppConfig
from backend.generation import generator
from backend.ingestion.vector_ingestor import (
    build_embedding_function,
    delete_source_file,
    ingest_pages,
)
from backend.models import PipelineResult
from backend.retrieval import vector_retriever

logger = logging.getLogger(__name__)


class VectorPipeline:
    """Orchestrates the vector RAG pipeline; owns ChromaDB client and collection."""

    def __init__(self, config: AppConfig) -> None:
        self._config = config
        self._client = chromadb.PersistentClient(path=config.chroma_persist_dir)
        self._collection = self._client.get_or_create_collection(
            config.chroma_collection_name,
            embedding_function=build_embedding_function(config),
        )

    async def ingest(self, pages: List[str], source_file: str) -> None:
        """Chunk, embed, and upsert pages into ChromaDB."""
        await self.delete_source(source_file)
        count = await asyncio.to_thread(
            ingest_pages, pages, source_file, self._collection, self._config
        )
        logger.info("Vector ingest complete for %s: %d chunks upserted", source_file, count)

    async def delete_source(self, source_file: str) -> None:
        """Delete chunks previously indexed for one source document."""
        await asyncio.to_thread(delete_source_file, self._collection, source_file)

    async def query(self, question: str) -> PipelineResult:
        """Retrieve relevant chunks and generate an answer; errors surface as success=False."""
        start = time.monotonic()
        try:
            chunks = await asyncio.to_thread(
                vector_retriever.retrieve_chunks, question, self._collection, self._config
            )
            context = (
                "\n\n---\n\n".join(chunks) if chunks else "No relevant documents found."
            )
            answer = await asyncio.to_thread(
                generator.generate_answer, question, context, self._config
            )
            return PipelineResult(
                pipeline="vector",
                answer=answer,
                context=context,
                latency_seconds=time.monotonic() - start,
                success=True,
            )
        except Exception as exc:
            logger.error("Vector pipeline query failed: %s", exc)
            return PipelineResult(
                pipeline="vector",
                answer="",
                context="",
                latency_seconds=time.monotonic() - start,
                success=False,
                error=str(exc),
            )
