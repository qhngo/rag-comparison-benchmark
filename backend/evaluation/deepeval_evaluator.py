from __future__ import annotations

import asyncio
import logging
import os
from typing import Dict, List, Optional

from backend.config import AppConfig
from backend.generation import llm_client

logger = logging.getLogger(__name__)

CONTEXT_SEPARATOR = "\n\n---\n\n"


def _split_context(context: str) -> List[str]:
    if CONTEXT_SEPARATOR in context:
        parts = [c.strip() for c in context.split(CONTEXT_SEPARATOR) if c.strip()]
        return parts if parts else [context]
    return [context]


async def evaluate_with_deepeval(
    question: str,
    answer: str,
    context: str,
    config: AppConfig,
    ground_truth: str | None = None,
) -> Dict[str, Optional[float]]:
    """Score one pipeline answer using DeepEval without requiring a Confident AI account."""
    null_scores: Dict[str, Optional[float]] = {
        "faithfulness": None,
        "answer_relevancy": None,
        "context_precision": None,
        "context_recall": None,
        "contextual_relevancy": None,
        "hallucination": None,
        "answer_correctness": None,
        "bias": None,
        "toxicity": None,
    }
    try:
        os.environ.setdefault("DEEPEVAL_TELEMETRY_OPT_OUT", "YES")

        from deepeval.metrics import (
            AnswerRelevancyMetric,
            BiasMetric,
            ContextualPrecisionMetric,
            ContextualRecallMetric,
            ContextualRelevancyMetric,
            FaithfulnessMetric,
            HallucinationMetric,
            ToxicityMetric,
        )
        from deepeval.test_case import LLMTestCase

        judge_model = _build_judge_model(config)
        context_list = _split_context(context)

        test_case = LLMTestCase(
            input=question,
            actual_output=answer,
            expected_output=ground_truth,
            retrieval_context=context_list,
            context=context_list,  # required by HallucinationMetric
        )

        metric_kwargs = {"model": judge_model, "include_reason": False, "async_mode": False}
        faithfulness_metric = FaithfulnessMetric(**metric_kwargs)
        relevancy_metric = AnswerRelevancyMetric(**metric_kwargs)
        precision_metric = ContextualPrecisionMetric(**metric_kwargs)
        recall_metric = ContextualRecallMetric(**metric_kwargs)
        contextual_relevancy_metric = ContextualRelevancyMetric(**metric_kwargs)
        hallucination_metric = HallucinationMetric(**metric_kwargs)
        bias_metric = BiasMetric(**metric_kwargs)
        toxicity_metric = ToxicityMetric(**metric_kwargs)

        correctness_metric = None
        if ground_truth is not None:
            from deepeval.metrics import GEval
            from deepeval.test_case import LLMTestCaseParams

            correctness_metric = GEval(
                name="Answer Correctness",
                criteria="Determine if the actual output is factually correct based on the expected output.",
                evaluation_params=[
                    LLMTestCaseParams.INPUT,
                    LLMTestCaseParams.ACTUAL_OUTPUT,
                    LLMTestCaseParams.EXPECTED_OUTPUT,
                ],
                model=judge_model,
                async_mode=False,
            )

        def _run_metrics() -> None:
            metrics = [
                faithfulness_metric,
                relevancy_metric,
                precision_metric,
                recall_metric,
                contextual_relevancy_metric,
                hallucination_metric,
                bias_metric,
                toxicity_metric,
            ]
            if correctness_metric is not None:
                metrics.append(correctness_metric)
            for metric in metrics:
                try:
                    metric.measure(test_case)
                except Exception as exc:
                    logger.warning(
                        "DeepEval metric %s failed: %s", type(metric).__name__, exc
                    )

        await asyncio.to_thread(_run_metrics)

        return {
            "faithfulness": _safe_float(faithfulness_metric.score),
            "answer_relevancy": _safe_float(relevancy_metric.score),
            "context_precision": _safe_float(precision_metric.score),
            "context_recall": _safe_float(recall_metric.score),
            "contextual_relevancy": _safe_float(contextual_relevancy_metric.score),
            "hallucination": _safe_float(hallucination_metric.score),
            "answer_correctness": _safe_float(correctness_metric.score) if correctness_metric else None,
            "bias": _safe_float(bias_metric.score),
            "toxicity": _safe_float(toxicity_metric.score),
        }
    except Exception:
        logger.exception("DeepEval evaluation failed")
        return null_scores


def _safe_float(value: object) -> Optional[float]:
    try:
        f = float(value)  # type: ignore[arg-type]
        import math
        return None if math.isnan(f) or math.isinf(f) else f
    except (TypeError, ValueError):
        return None


def _build_judge_model(config: AppConfig):
    if config.llm_provider != "ollama":
        return config.resolved_eval_llm_model()

    from deepeval.models import DeepEvalBaseLLM

    class OllamaDeepEvalModel(DeepEvalBaseLLM):
        def __init__(self, app_config: AppConfig) -> None:
            self._config = app_config
            super().__init__(model=app_config.resolved_eval_llm_model())

        def load_model(self):
            return self

        def generate(self, prompt: str, schema=None, *args, **kwargs) -> str:
            fmt: dict | None = None
            if schema is not None:
                try:
                    fmt = schema.model_json_schema()
                except Exception:
                    fmt = {"type": "object"}
            return llm_client.call_llm(
                prompt=prompt,
                config=self._config,
                model=self._config.resolved_eval_llm_model(),
                response_format=fmt,
            )

        async def a_generate(self, prompt: str, schema=None, *args, **kwargs) -> str:
            return await asyncio.to_thread(self.generate, prompt, schema)

        def get_model_name(self, *args, **kwargs) -> str:
            return f"ollama/{self._config.resolved_eval_llm_model()}"

    return OllamaDeepEvalModel(config)
