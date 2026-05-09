from __future__ import annotations

import asyncio
import csv
import io
import json
import logging
import time
from collections import defaultdict
from typing import Iterable

from fastapi import APIRouter, Depends, HTTPException, Query, Request
from fastapi.responses import JSONResponse, Response, StreamingResponse

from backend.config import AppConfig, get_config
from backend.evaluation import evaluator
from backend.models import (
    AverageEvaluationScore,
    EvaluationScore,
    GroundTruthEvaluationCase,
    GroundTruthMetricsResponse,
    MetricsRequest,
    MetricsResponse,
    QATurn,
)

logger = logging.getLogger(__name__)

router = APIRouter()


@router.post("/metrics", response_model=MetricsResponse)
async def evaluate_turn(
    request: Request,
    body: MetricsRequest,
    config: AppConfig = Depends(get_config),
) -> MetricsResponse:
    """Evaluate a previously stored QA turn and persist the scores."""
    session_manager = request.app.state.session_manager

    try:
        turn = session_manager.get_turn(body.turn_id)
    except KeyError:
        raise HTTPException(status_code=404, detail="Turn not found")

    if not turn.is_evaluatable():
        raise HTTPException(
            status_code=422,
            detail="This turn cannot be evaluated because one or more pipeline answers are missing.",
        )

    scores = await evaluator.evaluate_turn(turn, config)
    session_manager.add_scores(scores)

    logger.info("Evaluated turn %s: %d scores stored", turn.turn_id, len(scores))

    return MetricsResponse(turn_id=turn.turn_id, scores=scores)


@router.get("/metrics/results", response_model=GroundTruthMetricsResponse)
async def get_metrics_results(request: Request) -> GroundTruthMetricsResponse:
    """Return the persisted assessment for the current document set."""
    session_manager = request.app.state.session_manager
    assessment = session_manager.get_assessment()
    if assessment is not None:
        return assessment
    return GroundTruthMetricsResponse(
        question_count=0,
        evaluated_question_count=0,
        documents=session_manager.get_documents(),
        scores=[],
        cases=[],
    )


@router.post("/metrics/ground-truth")
async def evaluate_ground_truth(
    request: Request,
    resume: bool = Query(False),
    config: AppConfig = Depends(get_config),
) -> StreamingResponse:
    """Run every ground-truth question and stream SSE progress events, then the final result."""
    session_manager = request.app.state.session_manager

    if not session_manager.is_index_ready():
        raise HTTPException(
            status_code=409,
            detail="No documents have been indexed yet. Please upload and index documents first.",
        )

    ground_truth_pairs = session_manager.get_ground_truth()
    if not ground_truth_pairs:
        raise HTTPException(
            status_code=422,
            detail="No Q&A ground truth has been uploaded yet.",
        )

    vector_pipeline = request.app.state.vector_pipeline
    graph_pipeline = request.app.state.graph_pipeline
    total = len(ground_truth_pairs)

    def _sse(payload: dict) -> str:
        return f"data: {json.dumps(payload)}\n\n"

    # Load prior partial progress when resuming; otherwise start fresh
    prior_questions: set[str] = set()
    prior_scores: list[EvaluationScore] = []
    prior_cases: list[GroundTruthEvaluationCase] = []
    if resume:
        existing = session_manager.get_assessment()
        if existing and existing.is_partial:
            prior_questions = {c.question for c in existing.cases}
            prior_scores = list(existing.raw_scores)
            prior_cases = list(existing.cases)
            logger.info("Resuming evaluation — skipping %d already-evaluated questions", len(prior_questions))
    else:
        session_manager.clear_evaluations()

    cancel_event = asyncio.Event()
    request.app.state.eval_cancel_event = cancel_event

    async def generate():
        all_scores: list[EvaluationScore] = list(prior_scores)
        cases: list[GroundTruthEvaluationCase] = list(prior_cases)
        evaluated_question_count = len({c.question for c in prior_cases})

        try:
            for i, pair in enumerate(ground_truth_pairs, start=1):
                if cancel_event.is_set():
                    _save_partial(session_manager, all_scores, cases, evaluated_question_count, total)
                    yield _sse({"type": "cancelled"})
                    return

                if pair.question in prior_questions:
                    yield _sse({"type": "skipped", "current": i, "total": total, "question": pair.question})
                    continue

                question_start = time.perf_counter()
                yield _sse({"type": "querying", "current": i, "total": total, "question": pair.question})

                vector_result, graph_result = await asyncio.gather(
                    vector_pipeline.query(pair.question),
                    graph_pipeline.query(pair.question),
                )
                turn = QATurn(
                    question=pair.question,
                    vector_result=vector_result,
                    graph_result=graph_result,
                )
                case = GroundTruthEvaluationCase(
                    question=pair.question,
                    expected_answer=pair.ground_truth,
                    vector_answer=vector_result.answer,
                    graph_answer=graph_result.answer,
                )
                cases.append(case)
                yield _sse({"type": "question_answered", "current": i, "total": total, "case": case.model_dump()})

                if not turn.is_evaluatable():
                    logger.warning("Skipping unevaluatable turn %s", turn.turn_id)
                    yield _sse({"type": "question_done", "current": i, "total": total})
                    continue

                yield _sse({"type": "evaluating", "current": i, "total": total})

                scores = await evaluator.evaluate_turn(turn, config, ground_truth=pair.ground_truth)
                all_scores.extend(scores)
                evaluated_question_count += 1

                # Attach per-question scores to the case for persistence
                for s in scores:
                    score_dict = s.model_dump(exclude={"turn_id", "pipeline", "framework"})
                    if s.framework == "ragas" and s.pipeline == "vector":
                        case.ragas_vector = score_dict
                    elif s.framework == "ragas" and s.pipeline == "graph":
                        case.ragas_graph = score_dict
                    elif s.framework == "deepeval" and s.pipeline == "vector":
                        case.deepeval_vector = score_dict
                    elif s.framework == "deepeval" and s.pipeline == "graph":
                        case.deepeval_graph = score_dict
                    logger.info(
                        "[%d/%d] %s/%s  faith=%.3f  relevancy=%.3f  precision=%.3f  recall=%.3f",
                        i, total, s.framework, s.pipeline,
                        s.faithfulness or 0,
                        s.answer_relevancy or 0,
                        s.context_precision or 0,
                        s.context_recall or 0,
                    )

                elapsed_ms = int((time.perf_counter() - question_start) * 1000)
                logger.info(
                    "[%d/%d] question completed in %.1fs: %s",
                    i, total, elapsed_ms / 1000, pair.question[:80],
                )
                _save_partial(session_manager, all_scores, cases, evaluated_question_count, total)
                yield _sse({"type": "question_done", "current": i, "total": total, "elapsed_ms": elapsed_ms, "case": case.model_dump()})

            averages = _average_scores(all_scores)
            logger.info(
                "Evaluated %d/%d ground-truth questions",
                evaluated_question_count,
                total,
            )
            result = GroundTruthMetricsResponse(
                question_count=total,
                evaluated_question_count=evaluated_question_count,
                documents=session_manager.get_documents(),
                scores=averages,
                cases=cases,
                raw_scores=all_scores,
                is_partial=evaluated_question_count < total,
            )
            session_manager.save_assessment(result)
            session_manager.save_processed_cases(cases)
            yield _sse({"type": "done", "result": result.model_dump()})

        except Exception as exc:
            logger.exception("Ground-truth evaluation stream failed")
            yield _sse({"type": "error", "message": str(exc)})

    return StreamingResponse(
        generate(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@router.post("/metrics/ground-truth/cancel")
async def cancel_ground_truth_evaluation(request: Request) -> dict:
    """Signal the running ground-truth evaluation to stop after the current question."""
    cancel_event: asyncio.Event | None = getattr(request.app.state, "eval_cancel_event", None)
    if cancel_event is not None:
        cancel_event.set()
    return {"status": "cancelled"}


@router.get("/export/json")
async def export_json(request: Request) -> JSONResponse:
    """Export the current assessment as a JSON file download."""
    session_manager = request.app.state.session_manager
    assessment = session_manager.get_assessment()
    data = assessment.model_dump() if assessment is not None else {}
    return JSONResponse(
        content=data,
        headers={"Content-Disposition": "attachment; filename=session_scores.json"},
    )


def _save_partial(
    session_manager: object,
    all_scores: list[EvaluationScore],
    cases: list[GroundTruthEvaluationCase],
    evaluated_count: int,
    total: int,
) -> None:
    from backend.session_manager import SessionManager
    assert isinstance(session_manager, SessionManager)
    partial = GroundTruthMetricsResponse(
        question_count=total,
        evaluated_question_count=evaluated_count,
        documents=session_manager.get_documents(),
        scores=_average_scores(all_scores),
        cases=cases,
        raw_scores=all_scores,
        is_partial=True,
    )
    session_manager.save_assessment(partial)
    session_manager.save_processed_cases(cases)


def _average_scores(scores: Iterable[EvaluationScore]) -> list[AverageEvaluationScore]:
    metric_names = [
        "faithfulness",
        "answer_relevancy",
        "context_precision",
        "context_recall",
        "context_entity_recall",
        "answer_similarity",
        "contextual_relevancy",
        "hallucination",
        "answer_correctness",
        "bias",
        "toxicity",
    ]
    grouped: dict[tuple[str, str], dict[str, list[float]]] = defaultdict(
        lambda: {metric: [] for metric in metric_names}
    )

    for score in scores:
        metric_values = grouped[(score.pipeline, score.framework)]
        for metric in metric_names:
            value = getattr(score, metric)
            if value is not None:
                metric_values[metric].append(value)

    averages: list[AverageEvaluationScore] = []
    for (pipeline, framework), metric_values in sorted(grouped.items()):
        averages.append(
            AverageEvaluationScore(
                pipeline=pipeline,
                framework=framework,
                **{
                    metric: _average(values)
                    for metric, values in metric_values.items()
                },
            )
        )
    return averages


def _average(values: list[float]) -> float | None:
    if not values:
        return None
    return sum(values) / len(values)


@router.get("/export/csv")
async def export_csv(request: Request) -> Response:
    """Export assessment scores as a CSV file download."""
    session_manager = request.app.state.session_manager
    assessment = session_manager.get_assessment()

    output = io.StringIO()
    fieldnames = [
        "pipeline", "framework",
        "faithfulness", "answer_relevancy",
        "context_precision", "context_recall", "context_entity_recall", "answer_similarity",
        "contextual_relevancy", "hallucination", "answer_correctness",
        "bias", "toxicity",
    ]
    writer = csv.DictWriter(output, fieldnames=fieldnames)
    writer.writeheader()

    if assessment is not None:
        for score in assessment.scores:
            writer.writerow(score.model_dump())

    return Response(
        content=output.getvalue(),
        media_type="text/csv",
        headers={"Content-Disposition": "attachment; filename=session_scores.csv"},
    )
