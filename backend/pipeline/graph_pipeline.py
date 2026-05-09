from __future__ import annotations

import asyncio
import logging
import pickle
import time
from pathlib import Path
from typing import List

import networkx as nx

from backend.config import AppConfig
from backend.generation import generator
from backend.ingestion import graph_ingestor
from backend.models import PipelineResult
from backend.retrieval import graph_retriever

logger = logging.getLogger(__name__)


class GraphPipeline:
    """Orchestrates the graph RAG pipeline; owns NetworkX DiGraph and handles persistence."""

    def __init__(self, config: AppConfig) -> None:
        self._config = config
        self._graph_file = Path(config.sessions_dir) / "graph.gpickle"
        if self._graph_file.exists():
            with open(self._graph_file, "rb") as f:
                self._graph: nx.DiGraph = pickle.load(f)
            logger.info(
                "Loaded existing graph with %d nodes from %s",
                self._graph.number_of_nodes(),
                self._graph_file,
            )
        else:
            self._graph = nx.DiGraph()

    async def ingest(self, pages: List[str], source_file: str) -> None:
        """Extract entities and relations from pages, merge into graph, and persist."""
        await self.delete_source(source_file)
        entities, relations = await asyncio.to_thread(
            graph_ingestor.extract_entities_and_relations, pages, self._config, source_file
        )
        self._graph = graph_ingestor.merge_into_graph(
            self._graph,
            entities,
            relations,
            source_file,
        )
        await asyncio.to_thread(self._save_graph)
        logger.info(
            "Graph ingest complete for %s: %d entities, %d relations added",
            source_file,
            len(entities),
            len(relations),
        )

    async def query(self, question: str) -> PipelineResult:
        """Retrieve subgraph context and generate an answer; errors surface as success=False."""
        start = time.monotonic()
        try:
            context = await asyncio.to_thread(
                graph_retriever.retrieve_subgraph, question, self._graph, self._config
            )
            answer = await asyncio.to_thread(
                generator.generate_answer, question, context, self._config
            )
            return PipelineResult(
                pipeline="graph",
                answer=answer,
                context=context,
                latency_seconds=time.monotonic() - start,
                success=True,
            )
        except Exception as exc:
            logger.error("Graph pipeline query failed: %s", exc)
            return PipelineResult(
                pipeline="graph",
                answer="",
                context="",
                latency_seconds=time.monotonic() - start,
                success=False,
                error=str(exc),
            )

    async def delete_source(self, source_file: str) -> None:
        """Delete graph facts previously extracted from one source document."""
        self._graph = await asyncio.to_thread(
            graph_ingestor.delete_source_file,
            self._graph,
            source_file,
        )
        await asyncio.to_thread(self._save_graph)

    def export_graph(self) -> nx.DiGraph:
        """Return the current knowledge graph for read-only API serialization."""
        return self._graph.copy()

    def _save_graph(self) -> None:
        self._graph_file.parent.mkdir(parents=True, exist_ok=True)
        with open(self._graph_file, "wb") as f:
            pickle.dump(self._graph, f)
