from __future__ import annotations

import itertools
import json
import logging
import re
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import List, Optional, Tuple

import networkx as nx
from spacy.language import Language

from backend.config import AppConfig

logger = logging.getLogger(__name__)

_NLP: Optional[Language] = None


@dataclass
class GraphEntity:
    name: str
    entity_type: str
    description: str
    chunk_ids: List[str] = field(default_factory=list)
    text_spans: List[dict] = field(default_factory=list)  # [{"chunk_id": ..., "text": ...}]
    confidence: float = 1.0
    extraction_method: str = "spacy_ner"


@dataclass
class GraphRelation:
    subject: str
    predicate: str
    object: str
    weight: int = 1
    chunk_id: str = ""
    text_span: str = ""
    confidence: float = 1.0
    extraction_method: str = "co_occurrence"


def _load_nlp(config: AppConfig) -> Language:
    """Load and cache the spaCy model. Raises RuntimeError if unavailable."""
    global _NLP
    if _NLP is None:
        import spacy

        if config.graph_use_gpu:
            activated = spacy.prefer_gpu()
            logger.info("spaCy GPU: %s", "enabled" if activated else "not available, using CPU")
        else:
            logger.info("spaCy GPU: disabled by config")

        logger.info("Loading spaCy model: %s", config.graph_spacy_model)
        try:
            _NLP = spacy.load(config.graph_spacy_model)
        except OSError as exc:
            raise RuntimeError(
                f"spaCy model '{config.graph_spacy_model}' not found. "
                f"Run: python -m spacy download {config.graph_spacy_model}"
            ) from exc
    return _NLP


def _extract_doc_mentions(
    doc: "spacy.tokens.Doc",
    page_text: str,
    config: AppConfig,
) -> list[tuple[str, str, str]]:
    """Extract de-duplicated (label, entity_type, context_snippet) from a spaCy Doc."""
    seen: set[str] = set()
    mentions: list[tuple[str, str, str]] = []
    for ent in doc.ents:
        label = _clean_label(ent.text)
        canonical = _canonical_key(label)
        if not canonical or canonical in seen:
            continue
        if len(canonical) < config.graph_min_entity_chars:
            continue
        seen.add(canonical)
        # grab a ±80-char window around the entity as its provenance snippet
        snippet_start = max(0, ent.start_char - 80)
        snippet_end = min(len(page_text), ent.end_char + 80)
        snippet = _clean_whitespace(page_text[snippet_start:snippet_end])
        mentions.append((label, ent.label_, snippet))
        if len(mentions) >= config.graph_max_entities_per_page:
            break
    return mentions


def _llm_extract_relations(
    page_text: str,
    entity_names: list[str],
    chunk_id: str,
    config: AppConfig,
) -> list[GraphRelation]:
    """Extract typed (subject, predicate, object) triples from a page using the LLM.

    Only called when config.graph_use_llm_relations is True and the page has 2+ entities.
    Every returned relation carries the verbatim text_span that supports it.
    """
    from backend.generation import llm_client

    entities_str = ", ".join(f'"{e}"' for e in entity_names[:20])
    prompt = (
        f"Extract relationships between these entities: {entities_str}\n\n"
        f"Text:\n{page_text[:2000]}\n\n"
        "Return a JSON array. Each item must have: subject, predicate, object, text_span.\n"
        "Rules:\n"
        "- Only extract relationships that are EXPLICITLY stated in the text.\n"
        "- text_span must be a verbatim quote (≤200 chars) from the text that supports the relation.\n"
        "- predicate must be a short verb phrase in snake_case (e.g. acquired_by, founded_in, reports_to).\n"
        "- Return [] if no clear relationships are present.\n"
        "Return JSON only, no explanation."
    )

    try:
        raw = llm_client.call_llm(prompt=prompt, config=config)
        # strip markdown code fences if present
        raw = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw.strip())
        triples = json.loads(raw)
        if not isinstance(triples, list):
            return []

        relations: list[GraphRelation] = []
        for item in triples:
            if not all(k in item for k in ("subject", "predicate", "object")):
                continue
            subj = _clean_label(str(item["subject"]))
            pred = _clean_label(str(item["predicate"])).lower().replace(" ", "_")
            obj = _clean_label(str(item["object"]))
            span = str(item.get("text_span", ""))[:200]
            if not subj or not pred or not obj:
                continue
            # only accept triples whose subject and object appeared in NER output
            known = {_canonical_key(e) for e in entity_names}
            if _canonical_key(subj) not in known or _canonical_key(obj) not in known:
                continue
            relations.append(GraphRelation(
                subject=subj,
                predicate=pred,
                object=obj,
                weight=1,
                chunk_id=chunk_id,
                text_span=span,
                confidence=0.85 if span else 0.65,
                extraction_method="llm",
            ))
        logger.info(
            "LLM relation extraction: %d triples from chunk %s", len(relations), chunk_id
        )
        return relations
    except (json.JSONDecodeError, Exception) as exc:
        logger.warning("LLM relation extraction failed for %s: %s", chunk_id, exc)
        return []


def extract_entities_and_relations(
    pages: List[str],
    config: AppConfig,
    source_file: str = "",
) -> Tuple[List[GraphEntity], List[GraphRelation]]:
    """Extract named entities and relations from document pages.

    For each page:
    - spaCy NER extracts candidate entities with surrounding text spans.
    - Co-occurrence edges are built for entity pairs on the same page.
    - When config.graph_use_llm_relations is True and a page has ≥2 entities,
      the LLM extracts typed (subject, predicate, object) triples as well.

    Every entity and relation records its source chunk_id and a text_span so
    that every graph fact traces back to a specific document location.

    Args:
        pages: Full-page text strings from pdf_loader.load_pdf.
        config: Application configuration.
        source_file: Document filename used to build chunk IDs (e.g. "report.pdf").

    Returns:
        Tuple of (entities, relations) ready to merge into a NetworkX graph.
    """
    nlp = _load_nlp(config)

    # per-canonical-key accumulator: tracks labels, types, page counts, and provenance
    entity_stats: dict[str, dict] = defaultdict(lambda: {
        "labels": Counter(),
        "types": Counter(),
        "page_count": 0,
        "chunk_ids": [],
        "text_spans": [],  # list of {"chunk_id": str, "text": str}
    })
    # per co-occurrence pair: maps (left_canonical, right_canonical) → list of chunk_ids
    cooccurrence_chunks: dict[tuple[str, str], list[str]] = defaultdict(list)
    llm_relations: list[GraphRelation] = []

    total_pages = len(pages)
    logger.info(
        "Graph NER extraction start: pages=%d source=%s spacy_model=%s",
        total_pages,
        source_file or "(unknown)",
        config.graph_spacy_model,
    )

    docs = nlp.pipe(pages, batch_size=config.graph_nlp_batch_size)

    for page_idx, (page_text, doc) in enumerate(zip(pages, docs)):
        chunk_id = f"{source_file}::page{page_idx}" if source_file else f"page{page_idx}"
        mentions = _extract_doc_mentions(doc, page_text, config)
        canonical_mentions: list[str] = []

        for label, entity_type, snippet in mentions:
            canonical = _canonical_key(label)
            stats = entity_stats[canonical]
            stats["labels"][label] += 1
            stats["types"][entity_type] += 1
            stats["page_count"] += 1
            stats["chunk_ids"].append(chunk_id)
            if len(stats["text_spans"]) < 5:
                stats["text_spans"].append({"chunk_id": chunk_id, "text": snippet})
            canonical_mentions.append(canonical)

        unique_mentions = sorted(set(canonical_mentions))

        # co-occurrence edges: every pair of entities on the same page
        for left, right in itertools.combinations(unique_mentions, 2):
            cooccurrence_chunks[(left, right)].append(chunk_id)

        # optional LLM relation extraction for pages with multiple entities
        if config.graph_use_llm_relations and len(unique_mentions) >= 2:
            page_label_by_canonical = {
                _canonical_key(label): label
                for label, _, _ in mentions
            }
            entity_names = [
                page_label_by_canonical[c] for c in unique_mentions if c in page_label_by_canonical
            ]
            page_llm_relations = _llm_extract_relations(
                page_text, entity_names, chunk_id, config
            )
            llm_relations.extend(page_llm_relations)

        logger.info(
            "Graph NER page %d/%d: %d entities (source=%s chunk=%s)",
            page_idx + 1,
            total_pages,
            len(unique_mentions),
            source_file or "(unknown)",
            chunk_id,
        )

    # Build entity list with confidence based on normalized page frequency
    entities = [
        GraphEntity(
            name=_best_label(stats),
            entity_type=_best_type(stats),
            description=_entity_description(stats),
            chunk_ids=sorted(set(stats["chunk_ids"])),
            text_spans=stats["text_spans"],
            confidence=min(1.0, stats["page_count"] / max(1, total_pages * 0.5)),
            extraction_method="spacy_ner",
        )
        for _, stats in sorted(
            entity_stats.items(),
            key=lambda item: (-item[1]["page_count"], _best_label(item[1]).lower()),
        )
    ]

    label_by_canonical = {
        canonical: _best_label(stats) for canonical, stats in entity_stats.items()
    }

    # Build co-occurrence relations with provenance and composite weight
    cooccurrence_relations = []
    for (left, right), chunks in cooccurrence_chunks.items():
        if len(chunks) < config.graph_min_cooccurrence_count:
            continue
        if left not in label_by_canonical or right not in label_by_canonical:
            continue
        co_confidence = min(1.0, len(chunks) / 3.0)  # 3+ co-occurrences → confidence 1.0
        cooccurrence_relations.append(GraphRelation(
            subject=label_by_canonical[left],
            predicate="co_occurs_with",
            object=label_by_canonical[right],
            weight=len(chunks),
            chunk_id=chunks[0],
            text_span="",
            confidence=co_confidence,
            extraction_method="co_occurrence",
        ))

    relations = cooccurrence_relations + llm_relations

    logger.info(
        "Graph NER extraction complete: %d entities, %d co-occurrence edges, %d llm edges",
        len(entities),
        len(cooccurrence_relations),
        len(llm_relations),
    )
    return entities, relations


def merge_into_graph(
    graph: nx.DiGraph,
    entities: List[GraphEntity],
    relations: List[GraphRelation],
    source_file: str,
) -> nx.DiGraph:
    """Merge extracted entities and relations into NetworkX, preserving provenance on every node/edge."""
    for entity in entities:
        existing = graph.nodes[entity.name] if entity.name in graph else {}
        merged_sources = sorted(set(existing.get("source_files", [])) | {source_file})
        merged_chunks = sorted(set(existing.get("chunk_ids", [])) | set(entity.chunk_ids))
        existing_spans = existing.get("text_spans", [])
        merged_spans = existing_spans + [
            s for s in entity.text_spans if s not in existing_spans
        ]
        graph.add_node(
            entity.name,
            type=entity.entity_type,
            description=entity.description,
            source_files=merged_sources,
            chunk_ids=merged_chunks,
            text_spans=merged_spans[:10],  # cap stored spans to keep graph lean
            confidence=max(existing.get("confidence", 0.0), entity.confidence),
            extraction_method=entity.extraction_method,
        )

    for relation in relations:
        if not graph.has_node(relation.subject) or not graph.has_node(relation.object):
            continue
        existing_edge = (
            graph.edges[relation.subject, relation.object]
            if graph.has_edge(relation.subject, relation.object)
            else {}
        )
        merged_sources = sorted(
            set(existing_edge.get("source_files", [])) | {source_file}
        )
        merged_chunks = sorted(
            set(existing_edge.get("chunk_ids", [])) | ({relation.chunk_id} if relation.chunk_id else set())
        )
        existing_spans = existing_edge.get("text_spans", [])
        new_span = {"chunk_id": relation.chunk_id, "text": relation.text_span}
        if relation.text_span and new_span not in existing_spans:
            merged_spans = (existing_spans + [new_span])[:5]
        else:
            merged_spans = existing_spans
        new_source_count = len(merged_chunks)
        new_confidence = max(existing_edge.get("confidence", 0.0), relation.confidence)
        graph.add_edge(
            relation.subject,
            relation.object,
            predicate=relation.predicate,
            weight=existing_edge.get("weight", 0) + relation.weight,
            source_files=merged_sources,
            chunk_ids=merged_chunks,
            source_count=new_source_count,
            text_spans=merged_spans,
            confidence=new_confidence,
            composite_weight=_compute_edge_weight(new_confidence, new_source_count),
            extraction_method=relation.extraction_method,
            last_seen_at=datetime.now(timezone.utc).isoformat(),
        )

    _assign_connected_components(graph)
    logger.info(
        "Graph merge complete: %d nodes, %d edges after merging %s",
        graph.number_of_nodes(),
        graph.number_of_edges(),
        source_file,
    )
    return graph


def delete_source_file(graph: nx.DiGraph, source_file: str) -> nx.DiGraph:
    """Remove graph facts that were extracted solely from one source document."""
    has_source_tracking = any(
        "source_files" in data for _, data in graph.nodes(data=True)
    ) or any("source_files" in data for _, _, data in graph.edges(data=True))

    if graph.number_of_nodes() > 0 and not has_source_tracking:
        logger.warning(
            "Graph has no source-file metadata; clearing legacy graph before re-indexing %s",
            source_file,
        )
        graph.clear()
        return graph

    for source, target, data in list(graph.edges(data=True)):
        source_files = set(data.get("source_files", []))
        if source_file not in source_files:
            continue
        source_files.remove(source_file)
        if source_files:
            graph.edges[source, target]["source_files"] = sorted(source_files)
        else:
            graph.remove_edge(source, target)

    for node, data in list(graph.nodes(data=True)):
        source_files = set(data.get("source_files", []))
        if source_file not in source_files:
            continue
        source_files.remove(source_file)
        if source_files:
            graph.nodes[node]["source_files"] = sorted(source_files)
        else:
            graph.remove_node(node)

    _assign_connected_components(graph)
    return graph


def _compute_edge_weight(confidence: float, source_count: int) -> float:
    """Composite edge weight used by the retriever for top-k selection.

    Formula (simplified from PDF recommendation):
      weight = 0.6 * extraction_confidence + 0.4 * frequency_score

    frequency_score is normalized so that 5+ distinct source chunks → 1.0.
    Source reliability and recency default to 1.0 until those signals are available.
    """
    frequency_score = min(1.0, source_count / 5.0)
    return round(0.6 * confidence + 0.4 * frequency_score, 4)


def _clean_label(value: str) -> str:
    return re.sub(r"\s+", " ", value.strip(" \t\r\n,.;:()[]{}")).strip()


def _clean_whitespace(value: str) -> str:
    return re.sub(r"\s+", " ", value).strip()


def _canonical_key(label: str) -> str:
    label = _clean_label(label)
    label = re.sub(r"^(the|a|an)\s+", "", label, flags=re.IGNORECASE)
    label = re.sub(
        r"\b(inc|inc\.|llc|ltd|corp|corp\.|corporation)\b\.?", "", label, flags=re.IGNORECASE
    )
    return re.sub(r"[^a-z0-9]+", " ", label.lower()).strip()


def _best_label(stats: dict) -> str:
    return stats["labels"].most_common(1)[0][0]


def _best_type(stats: dict) -> str:
    return stats["types"].most_common(1)[0][0]


def _entity_description(stats: dict) -> str:
    spans = [s["text"] for s in stats["text_spans"][:2] if s.get("text")]
    context = "; ".join(spans) if spans else ""
    base = f"Detected by spaCy NER across {stats['page_count']} page(s)."
    return f"{base} Example context: {context}" if context else base


def _assign_connected_components(graph: nx.DiGraph) -> None:
    undirected = graph.to_undirected()
    components = sorted(nx.connected_components(undirected), key=len, reverse=True)
    for idx, component in enumerate(components, start=1):
        for node in component:
            graph.nodes[node]["community"] = idx


def _truncate(value: str, max_chars: int) -> str:
    cleaned = _clean_whitespace(value)
    if len(cleaned) <= max_chars:
        return cleaned
    return f"{cleaned[: max_chars - 3]}..."
