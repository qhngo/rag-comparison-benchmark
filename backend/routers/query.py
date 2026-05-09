from __future__ import annotations

import asyncio
import logging

from fastapi import APIRouter, HTTPException, Request

from backend.models import QATurn, QueryRequest, QueryResponse

logger = logging.getLogger(__name__)

router = APIRouter()


@router.post("/query", response_model=QueryResponse)
async def query_pipelines(request: Request, body: QueryRequest) -> QueryResponse:
    """Run both RAG pipelines in parallel for the given question and record the turn."""
    vector_pipeline = request.app.state.vector_pipeline
    graph_pipeline = request.app.state.graph_pipeline
    session_manager = request.app.state.session_manager

    if not session_manager.is_index_ready():
        raise HTTPException(
            status_code=409,
            detail="No documents have been indexed yet. Please upload and index documents first.",
        )

    vector_result, graph_result = await asyncio.gather(
        vector_pipeline.query(body.question),
        graph_pipeline.query(body.question),
    )

    turn = QATurn(
        question=body.question,
        vector_result=vector_result,
        graph_result=graph_result,
    )
    session_manager.add_turn(turn)

    logger.info(
        "Query turn %s stored (vector=%s, graph=%s)",
        turn.turn_id,
        vector_result.success,
        graph_result.success,
    )

    return QueryResponse(
        turn_id=turn.turn_id,
        vector_result=vector_result,
        graph_result=graph_result,
    )
