from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from typing import List, Optional

import networkx as nx

from backend.config import AppConfig

logger = logging.getLogger(__name__)

NO_CONTEXT_MESSAGE = "No relevant context found in knowledge graph."
TOP_DEGREE_FALLBACK_COUNT = 10


@dataclass
class TraversalConfig:
    """Controls for subgraph expansion — prevents unbounded graph traversal."""

    max_hops: int = 2
    max_nodes: int = 50
    confidence_threshold: float = 0.6
    top_k_edges: int = 30  # max edges in serialized context, sorted by composite_weight DESC
    relation_filter: Optional[List[str]] = field(default=None)


def _canonical_key(label: str) -> str:
    """Normalise a surface form to a lookup key (mirrors graph_ingestor logic)."""
    label = re.sub(r"\s+", " ", label.strip(" \t\r\n,.;:()[]{}")).strip()
    label = re.sub(r"^(the|a|an)\s+", "", label, flags=re.IGNORECASE)
    label = re.sub(
        r"\b(inc|inc\.|llc|ltd|corp|corp\.|corporation)\b\.?", "", label, flags=re.IGNORECASE
    )
    return re.sub(r"[^a-z0-9]+", " ", label.lower()).strip()


def _link_entities_to_nodes(question: str, graph: nx.DiGraph) -> list[str]:
    """Map question terms to canonical graph node IDs via two-pass matching.

    Pass 1 — canonical key equality: normalise every graph node name and check
              whether the normalised question contains the normalised node name.
    Pass 2 — substring: fall back to case-insensitive substring matching.

    Returns a de-duplicated, ordered list of matched node names.
    """
    question_lower = question.lower()
    question_canonical = _canonical_key(question)

    matched: list[str] = []
    seen: set[str] = set()

    # Pass 1: canonical key match (strips articles, suffixes, punctuation)
    for node in graph.nodes():
        node_canonical = _canonical_key(str(node))
        if node_canonical and node_canonical in question_canonical and node not in seen:
            matched.append(node)
            seen.add(node)

    # Pass 2: substring match on the original node name (catches proper nouns
    # that normalisation would mangle, e.g. "GPT-4" → "gpt 4")
    for node in graph.nodes():
        if node in seen:
            continue
        if str(node).lower() in question_lower:
            matched.append(node)
            seen.add(node)

    return matched


def _build_subgraph(
    graph: nx.DiGraph,
    seed_nodes: list[str],
    cfg: TraversalConfig,
) -> nx.DiGraph:
    """BFS-expand from seed nodes up to cfg.max_hops, then hard-cap at cfg.max_nodes.

    Nodes are added breadth-first from the seeds so that the closest neighbours
    are always included before distant ones when the cap is hit.
    """
    collected: set[str] = set()
    for seed in seed_nodes:
        if seed not in graph:
            continue
        ego = nx.ego_graph(graph, seed, radius=cfg.max_hops)
        collected.update(ego.nodes())
        if len(collected) >= cfg.max_nodes:
            break

    # Enforce hard cap: keep seeds first, then fill by degree (most-connected first)
    if len(collected) > cfg.max_nodes:
        priority = sorted(
            collected,
            key=lambda n: (n not in seed_nodes, -graph.degree(n)),
        )
        collected = set(priority[: cfg.max_nodes])

    return graph.subgraph(collected)


def _serialize_subgraph(subgraph: nx.DiGraph, cfg: TraversalConfig) -> str:
    """Render nodes and edges as a human-readable string with inline provenance.

    Each node shows its description.
    Each edge shows the relation triple and, when available, the chunk_id that
    supports it so the LLM can cite its source.

    Edges whose confidence is below cfg.confidence_threshold are skipped, and
    optionally filtered by cfg.relation_filter.
    """
    node_lines: list[str] = []
    for node in subgraph.nodes():
        desc = subgraph.nodes[node].get("description", "")
        node_lines.append(f"[{node}]: {desc}")

    # Sort all candidate edges by composite_weight DESC before applying the top-k cap.
    # This ensures the strongest, most-evidenced edges are always included.
    candidate_edges = sorted(
        subgraph.edges(data=True),
        key=lambda e: float(e[2].get("composite_weight", e[2].get("confidence", 0.0))),
        reverse=True,
    )

    edge_lines: list[str] = []
    for u, v, data in candidate_edges:
        if len(edge_lines) >= cfg.top_k_edges:
            break
        confidence = float(data.get("confidence", 1.0))
        if confidence < cfg.confidence_threshold:
            continue
        predicate = data.get("predicate", "relatedTo")
        if cfg.relation_filter and predicate not in cfg.relation_filter:
            continue
        # pick the most informative text_span (first non-empty one)
        text_spans = data.get("text_spans", [])
        supporting_span = next(
            (s["text"] for s in text_spans if s.get("text")), ""
        )
        chunk_ids = data.get("chunk_ids", [])
        citation = chunk_ids[0] if chunk_ids else data.get("chunk_id", "")
        composite_w = data.get("composite_weight", "")
        weight_tag = f"weight={composite_w:.3f}" if isinstance(composite_w, float) else ""
        source_tag = f"source: {citation}" if citation else ""
        tags = ", ".join(t for t in [source_tag, weight_tag] if t)
        if tags and supporting_span:
            edge_lines.append(f'{u} --[{predicate}]--> {v}  [{tags}; "{supporting_span}"]')
        elif tags:
            edge_lines.append(f"{u} --[{predicate}]--> {v}  [{tags}]")
        else:
            edge_lines.append(f"{u} --[{predicate}]--> {v}")

    if not node_lines and not edge_lines:
        return NO_CONTEXT_MESSAGE

    parts: list[str] = []
    if node_lines:
        parts.append("\n".join(node_lines))
    if edge_lines:
        parts.append("\n".join(edge_lines))
    return "\n\n".join(parts)


def retrieve_subgraph(
    question: str,
    graph: nx.DiGraph,
    config: AppConfig,
) -> str:
    """Identify seed entities from the question, expand a bounded subgraph, and serialise it.

    Entity linking uses two-pass canonical key + substring matching against graph
    node names (no external NLP dependency at query time).

    Graph expansion is capped by TraversalConfig.max_hops and max_nodes so that
    a dense graph cannot flood the LLM context window.

    Args:
        question: The user's query string.
        graph: The full knowledge graph.
        config: Application config (graph_max_hop, graph_max_nodes, graph_confidence_threshold).

    Returns:
        Human-readable string of node descriptions + relation triples with inline
        citations, or a fallback message if the graph is empty or no context is found.
    """
    if graph.number_of_nodes() == 0:
        return NO_CONTEXT_MESSAGE

    traversal_cfg = TraversalConfig(
        max_hops=config.graph_max_hop,
        max_nodes=config.graph_max_nodes,
        confidence_threshold=config.graph_confidence_threshold,
        top_k_edges=config.graph_top_k_edges,
    )

    seed_nodes = _link_entities_to_nodes(question, graph)

    if not seed_nodes:
        # Fallback: seed from the most-connected nodes
        centrality = nx.degree_centrality(graph)
        seed_nodes = sorted(centrality, key=centrality.get, reverse=True)[
            :TOP_DEGREE_FALLBACK_COUNT
        ]
        logger.info(
            "Graph retrieval: no entity match for question; falling back to top-%d hubs",
            TOP_DEGREE_FALLBACK_COUNT,
        )
    else:
        logger.info(
            "Graph retrieval: linked %d seed node(s) for question: %.60s…",
            len(seed_nodes),
            question,
        )

    subgraph = _build_subgraph(graph, seed_nodes, traversal_cfg)
    result = _serialize_subgraph(subgraph, traversal_cfg)

    logger.info(
        "Graph retrieval complete: %d nodes, %d edges in subgraph (max_hops=%d, max_nodes=%d, conf≥%.2f)",
        subgraph.number_of_nodes(),
        subgraph.number_of_edges(),
        traversal_cfg.max_hops,
        traversal_cfg.max_nodes,
        traversal_cfg.confidence_threshold,
    )
    return result
