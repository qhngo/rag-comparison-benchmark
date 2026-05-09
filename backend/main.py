from __future__ import annotations

import logging
import os
from pathlib import Path

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from backend.config import AppConfig, get_config
from backend.pipeline.graph_pipeline import GraphPipeline
from backend.pipeline.vector_pipeline import VectorPipeline
from backend.routers import ground_truth, knowledge_base, metrics, query, upload
from backend.session_manager import SessionManager

_log_level = os.getenv("LOG_LEVEL", "DEBUG").upper()
logging.basicConfig(
    level=getattr(logging, _log_level, logging.DEBUG),
    format="%(asctime)s %(levelname)-8s %(name)s  %(message)s",
    datefmt="%H:%M:%S",
)
# Silence noisy third-party loggers at WARNING unless overridden
for _noisy in ("httpx", "httpcore", "chromadb", "openai", "anthropic", "urllib3", "pdfminer", "uvicorn.access"):
    logging.getLogger(_noisy).setLevel(logging.WARNING)

logger = logging.getLogger(__name__)

CORS_ORIGINS = ["http://localhost:5173", "http://localhost:4173"]

config: AppConfig = get_config()

app = FastAPI(title="RAG Comparison Benchmark", version="0.1.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=CORS_ORIGINS,
    allow_methods=["*"],
    allow_headers=["*"],
)

for directory in [config.uploads_dir, config.sessions_dir, config.models_dir]:
    Path(directory).mkdir(parents=True, exist_ok=True)

app.state.session_manager = SessionManager(config)
app.state.vector_pipeline = VectorPipeline(config)
app.state.graph_pipeline = GraphPipeline(config)

app.include_router(upload.router, prefix="/api")
app.include_router(query.router, prefix="/api")
app.include_router(metrics.router, prefix="/api")
app.include_router(ground_truth.router, prefix="/api")
app.include_router(knowledge_base.router, prefix="/api")

_frontend_dist = Path("frontend/dist")
if _frontend_dist.exists():
    app.mount("/", StaticFiles(directory=str(_frontend_dist), html=True), name="frontend")
    logger.info("Serving frontend SPA from %s", _frontend_dist)
