from __future__ import annotations

from typing import List, Optional

from pydantic import model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class AppConfig(BaseSettings):
    """All application settings loaded from environment / .env file."""

    model_config = SettingsConfigDict(env_file=".env", case_sensitive=False)

    # LLM
    llm_provider: str = "anthropic"
    llm_model: str = "claude-sonnet-4-6"
    anthropic_api_key: Optional[str] = None
    openai_api_key: Optional[str] = None
    ollama_base_url: str = "http://localhost:11434"
    ollama_timeout_seconds: int = 600

    # OCR (EasyOCR)
    ocr_models_dir: str = "./models/easyocr"
    ocr_use_gpu: bool = False
    ocr_max_workers: int = 2

    # Embeddings
    embedding_provider: str = "openai"
    embedding_model: str = "text-embedding-3-small"
    models_dir: str = "./models"

    # Vector pipeline
    vector_chunk_size: int = 512
    vector_chunk_overlap: int = 64
    vector_fetch_k: int = 10
    vector_top_k: int = 5
    vector_rerank_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"
    chroma_persist_dir: str = "./chroma_db"
    chroma_collection_name: str = "rag_benchmark"

    # Graph pipeline
    graph_backend: str = "networkx"
    neo4j_uri: str = "bolt://localhost:7687"
    neo4j_user: str = "neo4j"
    neo4j_password: Optional[str] = None
    graph_max_hop: int = 2
    graph_pages_per_batch: int = 1

    # Graph NER / co-occurrence settings
    graph_spacy_model: str = "en_core_web_trf"
    graph_use_gpu: bool = True
    graph_nlp_batch_size: int = 8
    graph_min_cooccurrence_count: int = 1    # min times two entities must co-occur to form an edge
    graph_min_entity_chars: int = 3          # shorter tokens are discarded
    graph_max_entities_per_page: int = 100
    graph_use_llm_relations: bool = False  # opt-in LLM triple extraction (slower, costs tokens)
    graph_confidence_threshold: float = 0.6  # minimum edge confidence included during retrieval
    graph_max_nodes: int = 50  # hard cap on subgraph node count per query
    graph_top_k_edges: int = 30  # max edges serialized into context per query (sorted by weight DESC)

    # Evaluation
    eval_frameworks: str = "ragas,deepeval"
    eval_llm_model: Optional[str] = None

    # Debugging
    debug_log_chunks: bool = False
    debug_chunk_max_chars: int = 1000

    # Paths
    uploads_dir: str = "./data/uploads"
    sessions_dir: str = "./data/book"
    raw_markdown_dir: str = "./data/raw_markdown"

    @model_validator(mode="after")
    def validate_api_keys(self) -> "AppConfig":
        """Fail fast at startup if the active provider's key is missing."""
        self.llm_provider = self.llm_provider.lower().strip()
        if self.llm_provider == "anthropic" and self.anthropic_api_key is None:
            raise ValueError("ANTHROPIC_API_KEY required when LLM_PROVIDER=anthropic")
        if self.llm_provider == "openai" and self.openai_api_key is None:
            raise ValueError("OPENAI_API_KEY required when LLM_PROVIDER=openai")
        if self.llm_provider not in {"anthropic", "openai", "ollama"}:
            raise ValueError(
                "LLM_PROVIDER must be one of: anthropic, openai, ollama"
            )
        return self

    def active_eval_frameworks(self) -> List[str]:
        """Return the list of enabled evaluation framework names."""
        return [f.strip() for f in self.eval_frameworks.split(",") if f.strip()]

    def resolved_eval_llm_model(self) -> str:
        """Return the judge model, falling back to the generation model if unset."""
        return self.eval_llm_model if self.eval_llm_model else self.llm_model

    def ollama_openai_base_url(self) -> str:
        """Return Ollama's OpenAI-compatible base URL."""
        return f"{self.ollama_base_url.rstrip('/')}/v1"


_config: Optional[AppConfig] = None


def get_config() -> AppConfig:
    """FastAPI Depends factory — returns a cached AppConfig singleton."""
    global _config
    if _config is None:
        _config = AppConfig()
    return _config
