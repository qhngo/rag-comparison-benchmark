from __future__ import annotations

import logging

from backend.config import AppConfig
from backend.generation import llm_client

logger = logging.getLogger(__name__)

SYSTEM_PROMPT = (
    "You are a precise, factual assistant. "
    "Answer the question using ONLY the information in the provided context. "
    "When you state a fact that comes from the context, cite its source using the "
    "chunk ID shown in brackets (e.g. [report.pdf::page3]). "
    "If the context does not contain enough information to answer, say so explicitly "
    "rather than speculating."
)


def generate_answer(question: str, context: str, config: AppConfig) -> str:
    """Call the configured LLM with the RAG prompt and return the answer text.

    Args:
        question: The user's question.
        context: Retrieved context (chunks or graph triples) for this question.
        config: Application config specifying LLM provider and model.

    Returns:
        The LLM-generated answer string.
    """
    user_prompt = f"Context:\n{context}\n\nQuestion: {question}\n\nAnswer:"
    answer = llm_client.call_llm(
        prompt=user_prompt,
        config=config,
        system=SYSTEM_PROMPT,
    )
    logger.info("Generated answer (%d chars) for question: %.60s…", len(answer), question)
    return answer
