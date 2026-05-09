from __future__ import annotations

import asyncio
import logging
from typing import List

from backend.config import AppConfig
from backend.evaluation import deepeval_evaluator, ragas_evaluator
from backend.models import EvaluationScore, QATurn

logger = logging.getLogger(__name__)


async def evaluate_turn(
    turn: QATurn,
    config: AppConfig,
    ground_truth: str | None = None,
) -> List[EvaluationScore]:
    """Run enabled evaluation frameworks in parallel for both pipeline results.

    Returns one EvaluationScore per (pipeline × framework) combination.
    If a framework call raises, scores for that combination are all None.
    """
    if not turn.is_evaluatable():
        raise ValueError(
            f"Turn {turn.turn_id} cannot be evaluated: one or both pipeline results failed"
        )

    frameworks = config.active_eval_frameworks()
    pipeline_results = [turn.vector_result, turn.graph_result]

    coroutines = []
    labels: List[tuple[str, str]] = []  # (pipeline, framework)

    for result in pipeline_results:
        for framework in frameworks:
            labels.append((result.pipeline, framework))
            if framework == "ragas":
                coroutines.append(
                    ragas_evaluator.evaluate_with_ragas(
                        turn.question,
                        result.answer,
                        result.context,
                        config,
                        ground_truth=ground_truth,
                    )
                )
            elif framework == "deepeval":
                coroutines.append(
                    deepeval_evaluator.evaluate_with_deepeval(
                        turn.question,
                        result.answer,
                        result.context,
                        config,
                        ground_truth=ground_truth,
                    )
                )
            else:
                logger.warning("Unknown evaluation framework: %s — skipping", framework)
                labels.pop()

    raw_results = []
    for i, coro in enumerate(coroutines):
        if i > 0:
            await asyncio.sleep(1)
        try:
            raw_results.append(await coro)
        except Exception as exc:
            raw_results.append(exc)

    scores: List[EvaluationScore] = []
    for (pipeline, framework), raw in zip(labels, raw_results):
        if isinstance(raw, Exception):
            logger.error(
                "Evaluation failed for %s/%s on turn %s: %s",
                pipeline,
                framework,
                turn.turn_id,
                raw,
            )
            metric_scores = {
                "faithfulness": None,
                "answer_relevancy": None,
                "context_precision": None,
                "context_recall": None,
            }
        else:
            metric_scores = raw  # type: ignore[assignment]

        scores.append(
            EvaluationScore(
                turn_id=turn.turn_id,
                pipeline=pipeline,
                framework=framework,
                **metric_scores,
            )
        )

    return scores
