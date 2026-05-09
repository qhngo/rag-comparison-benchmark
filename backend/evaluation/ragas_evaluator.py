from __future__ import annotations

import asyncio
import logging
from typing import Dict, List, Optional

from backend.config import AppConfig

import os

logger = logging.getLogger(__name__)

os.environ["RAGAS_DO_NOT_TRACK"] = "true"
os.environ["RAGAS_ANALYTICS_OPT_OUT"] = "true"
logging.getLogger("ragas._analytics").setLevel(logging.CRITICAL)

CONTEXT_SEPARATOR = "\n\n---\n\n"


def _split_context(context: str) -> List[str]:
    if CONTEXT_SEPARATOR in context:
        parts = [c.strip() for c in context.split(CONTEXT_SEPARATOR) if c.strip()]
        return parts if parts else [context]
    return [context]


def _build_langchain_llm(config: AppConfig):
    provider = config.llm_provider
    model = config.resolved_eval_llm_model()

    if provider == "anthropic":
        from langchain_anthropic import ChatAnthropic
        return ChatAnthropic(model=model, api_key=config.anthropic_api_key)

    if provider == "openai":
        from langchain_openai import ChatOpenAI
        return ChatOpenAI(model=model, api_key=config.openai_api_key)

    if provider == "ollama":
        from langchain_openai import ChatOpenAI
        return ChatOpenAI(
            model=model,
            api_key="ollama",
            base_url=config.ollama_openai_base_url(),
        )

    raise ValueError(f"Unsupported LLM provider for RAGAS: {provider}")


def _build_langchain_embeddings(config: AppConfig):
    provider = config.embedding_provider.lower()

    if provider == "openai":
        from langchain_openai import OpenAIEmbeddings
        return OpenAIEmbeddings(
            model=config.embedding_model,
            api_key=config.openai_api_key,
        )

    if provider == "ollama":
        from langchain_openai import OpenAIEmbeddings
        return OpenAIEmbeddings(
            model=config.embedding_model,
            api_key="ollama",
            base_url=config.ollama_openai_base_url(),
        )

    if provider == "huggingface":
        from langchain_community.embeddings import HuggingFaceEmbeddings
        return HuggingFaceEmbeddings(model_name=config.embedding_model)

    return None


async def evaluate_with_ragas(
    question: str,
    answer: str,
    context: str,
    config: AppConfig,
    ground_truth: str | None = None,
) -> Dict[str, Optional[float]]:
    """Score one pipeline answer using RAGAS faithfulness, relevancy, precision, recall."""
    null_scores: Dict[str, Optional[float]] = {
        "faithfulness": None,
        "answer_relevancy": None,
        "context_precision": None,
        "context_recall": None,
        "context_entity_recall": None,
        "answer_similarity": None,
        "answer_correctness": None,
    }
    try:
        from datasets import Dataset
        from ragas import RunConfig, evaluate
        from ragas.embeddings import LangchainEmbeddingsWrapper
        from ragas.llms import LangchainLLMWrapper
        from ragas.metrics import (
            answer_correctness,
            answer_relevancy,
            answer_similarity,
            context_entity_recall,
            context_precision,
            context_recall,
            faithfulness,
        )

        context_list = _split_context(context)
        dataset_dict = {
            "question": [question],
            "answer": [answer],
            "contexts": [context_list],
        }
        if ground_truth is not None:
            dataset_dict["ground_truth"] = [ground_truth]
            dataset_dict["reference"] = [ground_truth]

        dataset = Dataset.from_dict(dataset_dict)

        wrapped_llm = LangchainLLMWrapper(_build_langchain_llm(config))

        lc_embeddings = _build_langchain_embeddings(config)
        wrapped_embeddings = LangchainEmbeddingsWrapper(lc_embeddings) if lc_embeddings else None

        metrics = [faithfulness, context_precision, context_recall]
        if wrapped_embeddings is not None:
            metrics.append(answer_relevancy)
        else:
            logger.warning(
                "Skipping answer_relevancy: no embedding model available for provider=%s",
                config.embedding_provider,
            )
        if ground_truth is not None:
            metrics.append(context_entity_recall)
            metrics.append(answer_correctness)
            if wrapped_embeddings is not None:
                metrics.append(answer_similarity)
            else:
                logger.warning(
                    "Skipping answer_similarity: no embedding model available for provider=%s",
                    config.embedding_provider,
                )

        run_config = RunConfig(
            timeout=config.ollama_timeout_seconds,
            max_retries=6,
            max_wait=60,
            max_workers=1,
        )
        result = await asyncio.to_thread(
            evaluate,
            dataset,
            metrics=metrics,
            llm=wrapped_llm,
            embeddings=wrapped_embeddings,
            run_config=run_config,
        )

        row = result.to_pandas().iloc[0]
        return {
            "faithfulness": _safe_float(row.get("faithfulness")),
            "answer_relevancy": _safe_float(row.get("answer_relevancy")),
            "context_precision": _safe_float(row.get("context_precision")),
            "context_recall": _safe_float(row.get("context_recall")),
            "context_entity_recall": _safe_float(row.get("context_entity_recall")),
            "answer_similarity": _safe_float(row.get("answer_similarity")),
            "answer_correctness": _safe_float(row.get("answer_correctness")),
        }
    except Exception as exc:
        logger.error("RAGAS evaluation failed: %s", exc)
        return null_scores


def _safe_float(value: object) -> Optional[float]:
    try:
        f = float(value)  # type: ignore[arg-type]
        import math
        return None if math.isnan(f) or math.isinf(f) else f
    except (TypeError, ValueError):
        return None
