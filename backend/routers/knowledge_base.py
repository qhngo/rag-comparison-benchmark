from __future__ import annotations

from fastapi import APIRouter, Request

from backend.models import (
    KnowledgeBaseNode,
    KnowledgeBaseRelation,
    KnowledgeBaseResponse,
)

router = APIRouter()


@router.get("/knowledge-base", response_model=KnowledgeBaseResponse)
async def get_knowledge_base(request: Request) -> KnowledgeBaseResponse:
    """Return the current extracted knowledge graph for visualization."""
    session_manager = request.app.state.session_manager
    graph = request.app.state.graph_pipeline.export_graph()

    nodes = [
        KnowledgeBaseNode(
            id=str(node),
            label=str(node),
            type=str(data.get("type", "Entity")),
            description=str(data.get("description", "")),
            degree=int(graph.degree(node)),
            source_files=list(data.get("source_files", [])),
            chunk_ids=list(data.get("chunk_ids", [])),
            confidence=float(data.get("confidence", 1.0)),
        )
        for node, data in graph.nodes(data=True)
    ]
    nodes.sort(key=lambda item: (-item.degree, item.label.lower()))

    relations = [
        KnowledgeBaseRelation(
            id=f"{idx}-{source}-{target}",
            source=str(source),
            target=str(target),
            predicate=str(data.get("predicate", "relatedTo")),
            source_files=list(data.get("source_files", [])),
            confidence=float(data.get("confidence", 1.0)),
            chunk_id=str(data.get("chunk_ids", [""])[0]) if data.get("chunk_ids") else str(data.get("chunk_id", "")),
            text_span=str(data.get("text_spans", [{}])[0].get("text", "")) if data.get("text_spans") else "",
        )
        for idx, (source, target, data) in enumerate(graph.edges(data=True))
    ]
    relations.sort(key=lambda item: (item.source.lower(), item.predicate.lower(), item.target.lower()))

    return KnowledgeBaseResponse(
        documents=session_manager.get_documents(),
        nodes=nodes,
        relations=relations,
    )
