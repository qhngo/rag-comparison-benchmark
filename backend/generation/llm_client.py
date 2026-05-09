from __future__ import annotations

import logging
import json
from typing import Optional
from urllib import request

from backend.config import AppConfig

logger = logging.getLogger(__name__)

# Module-level client singletons — initialised on first call per provider
_anthropic_client = None
_openai_client = None


def call_llm(
    prompt: str,
    config: AppConfig,
    system: Optional[str] = None,
    model: Optional[str] = None,
    response_format: Optional[dict] = None,
) -> str:
    """Send a raw prompt to the configured LLM and return the response text.

    Used by graph_ingestor for entity-extraction calls. For answer generation
    use generator.generate_answer instead, which applies the RAG prompt format.
    """
    global _anthropic_client, _openai_client

    if config.llm_provider == "anthropic":
        if _anthropic_client is None:
            import anthropic
            _anthropic_client = anthropic.Anthropic(api_key=config.anthropic_api_key)

        kwargs: dict = {
            "model": model or config.llm_model,
            "max_tokens": 2048,
            "messages": [{"role": "user", "content": prompt}],
        }
        if system:
            kwargs["system"] = system

        response = _anthropic_client.messages.create(**kwargs)
        return response.content[0].text

    if config.llm_provider == "openai":
        if _openai_client is None:
            import openai
            _openai_client = openai.OpenAI(api_key=config.openai_api_key)

        messages = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": prompt})

        response = _openai_client.chat.completions.create(
            model=model or config.llm_model,
            messages=messages,
        )
        return response.choices[0].message.content

    if config.llm_provider == "ollama":
        return _call_ollama(prompt=prompt, config=config, system=system, model=model,
                            response_format=response_format)

    raise ValueError(f"Unsupported LLM provider: {config.llm_provider}")


def _call_ollama(
    prompt: str,
    config: AppConfig,
    system: Optional[str] = None,
    model: Optional[str] = None,
    response_format: Optional[dict] = None,
) -> str:
    """Call a local Ollama chat model via its HTTP API."""
    messages = []
    if system:
        messages.append({"role": "system", "content": system})
    messages.append({"role": "user", "content": prompt})

    body: dict = {
        "model": model or config.llm_model,
        "messages": messages,
        "stream": False,
    }
    if response_format is not None:
        body["format"] = response_format
    payload = json.dumps(body).encode("utf-8")
    url = f"{config.ollama_base_url.rstrip('/')}/api/chat"
    req = request.Request(
        url,
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )

    with request.urlopen(req, timeout=config.ollama_timeout_seconds) as response:
        data = json.loads(response.read().decode("utf-8"))

    message = data.get("message", {})
    content = message.get("content")
    if not isinstance(content, str):
        raise ValueError(f"Unexpected Ollama response shape: {data}")
    return content
