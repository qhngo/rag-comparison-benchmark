from __future__ import annotations

import json
import logging
import re
from pathlib import Path
from typing import Dict, List, Optional

from backend.config import AppConfig
from backend.models import (
    EvaluationScore,
    GroundTruthMetricsResponse,
    GroundTruthPair,
    QATurn,
    Session,
)

logger = logging.getLogger(__name__)


def _doc_dir_name(documents: List[str]) -> str:
    """Human-readable directory name derived from document filenames (no extensions)."""
    stems = sorted(Path(doc).stem for doc in documents)
    combined = " + ".join(stems)
    # Strip characters unsafe on Windows/macOS/Linux filesystems
    safe = re.sub(r'[<>:"/\\|?*\x00-\x1f]', "_", combined)
    return safe[:200]  # cap at 200 chars to avoid path-length issues


class SessionManager:
    """Per-document-set storage following the model: Document → Ground Truth → Assessment."""

    def __init__(self, config: AppConfig) -> None:
        self._sessions_dir = Path(config.sessions_dir)
        self._sessions_dir.mkdir(parents=True, exist_ok=True)
        self._documents_file = self._sessions_dir / "documents.json"

        self._documents: List[str] = self._load_documents()
        self._ingestion_ready: bool = bool(self._documents)

        # In-memory only — used by Q&A page /metrics endpoint (not persisted)
        self._active_turns: Dict[str, QATurn] = {}
        self._active_scores: List[EvaluationScore] = []

    # ------------------------------------------------------------------
    # Documents
    # ------------------------------------------------------------------

    def set_documents(self, documents: List[str]) -> None:
        self._documents = documents
        self._persist_documents()

    def upsert_documents(self, documents: List[str]) -> None:
        merged = list(self._documents)
        for document in documents:
            if document in merged:
                merged.remove(document)
            merged.append(document)
        self._documents = merged
        self._persist_documents()

    def remove_document(self, document: str) -> None:
        self._documents = [d for d in self._documents if d != document]
        self._persist_documents()

    def get_documents(self) -> List[str]:
        return self._documents

    # ------------------------------------------------------------------
    # In-memory Q&A turns (not persisted — used by /query + /metrics)
    # ------------------------------------------------------------------

    def add_turn(self, turn: QATurn) -> None:
        self._active_turns[turn.turn_id] = turn

    def get_turn(self, turn_id: str) -> QATurn:
        try:
            return self._active_turns[turn_id]
        except KeyError:
            raise KeyError(f"Turn {turn_id} not found")

    def add_scores(self, scores: List[EvaluationScore]) -> None:
        self._active_scores.extend(scores)

    def clear_evaluations(self) -> None:
        self._active_turns.clear()
        self._active_scores.clear()

    # ------------------------------------------------------------------
    # Per-document-set ground truth
    # ------------------------------------------------------------------

    def set_ground_truth(self, pairs: List[GroundTruthPair]) -> None:
        doc_dir = self._current_doc_dir()
        doc_dir.mkdir(parents=True, exist_ok=True)
        self._write_manifest(doc_dir)
        gt_file = doc_dir / "ground_truth.json"
        try:
            gt_file.write_text(
                json.dumps([p.model_dump() for p in pairs], indent=2, ensure_ascii=False),
                encoding="utf-8",
            )
            logger.info("Persisted %d ground truth pairs to %s", len(pairs), gt_file)
        except Exception as exc:
            logger.error("Failed to persist ground truth: %s", exc)

    def get_ground_truth(self) -> List[GroundTruthPair]:
        gt_file = self._current_doc_dir() / "ground_truth.json"
        if not gt_file.exists():
            return []
        try:
            raw = json.loads(gt_file.read_text(encoding="utf-8"))
            pairs = [GroundTruthPair(**item) for item in raw]
            logger.info("Loaded %d ground truth pairs from %s", len(pairs), gt_file)
            return pairs
        except Exception as exc:
            logger.warning("Could not load ground truth (%s) — returning empty", exc)
            return []

    # ------------------------------------------------------------------
    # Per-document-set processed cases (per-question answers + scores)
    # ------------------------------------------------------------------

    def save_processed_cases(self, cases: List["GroundTruthEvaluationCase"]) -> None:
        doc_dir = self._current_doc_dir()
        doc_dir.mkdir(parents=True, exist_ok=True)
        cases_file = doc_dir / "processed_cases.json"
        try:
            cases_file.write_text(
                json.dumps([c.model_dump() for c in cases], indent=2, ensure_ascii=False),
                encoding="utf-8",
            )
            logger.info("Persisted %d processed cases to %s", len(cases), cases_file)
        except Exception as exc:
            logger.error("Failed to persist processed cases: %s", exc)

    def get_processed_cases(self) -> List[dict]:
        cases_file = self._current_doc_dir() / "processed_cases.json"
        if not cases_file.exists():
            return []
        try:
            return json.loads(cases_file.read_text(encoding="utf-8"))
        except Exception as exc:
            logger.warning("Could not load processed_cases.json (%s)", exc)
            return []

    # ------------------------------------------------------------------
    # Per-document-set assessment results
    # ------------------------------------------------------------------

    def save_assessment(self, result: GroundTruthMetricsResponse) -> None:
        doc_dir = self._current_doc_dir()
        doc_dir.mkdir(parents=True, exist_ok=True)
        self._write_manifest(doc_dir)
        assessment_file = doc_dir / "assessment.json"
        try:
            assessment_file.write_text(
                json.dumps(result.model_dump(), indent=2, ensure_ascii=False),
                encoding="utf-8",
            )
            logger.info(
                "Persisted assessment (%d/%d questions) to %s",
                result.evaluated_question_count,
                result.question_count,
                assessment_file,
            )
        except Exception as exc:
            logger.error("Failed to persist assessment: %s", exc)

    def get_assessment(self) -> Optional[GroundTruthMetricsResponse]:
        assessment_file = self._current_doc_dir() / "assessment.json"
        if not assessment_file.exists():
            return None
        try:
            data = json.loads(assessment_file.read_text(encoding="utf-8"))
            return GroundTruthMetricsResponse(**data)
        except Exception as exc:
            logger.warning("Could not load assessment (%s) — returning None", exc)
            return None

    # ------------------------------------------------------------------
    # Status
    # ------------------------------------------------------------------

    def is_index_ready(self) -> bool:
        return self._ingestion_ready

    def set_ingestion_ready(self, value: bool) -> None:
        self._ingestion_ready = value

    # ------------------------------------------------------------------
    # Legacy compatibility — used by export endpoints
    # ------------------------------------------------------------------

    def get_session(self) -> Session:
        """Return a lightweight in-memory session view (documents + active Q&A turns/scores)."""
        session = Session()
        session.documents = list(self._documents)
        for turn in self._active_turns.values():
            session.turns.append(turn)
        session.scores = list(self._active_scores)
        return session

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _write_manifest(self, doc_dir: Path) -> None:
        manifest = doc_dir / "manifest.json"
        try:
            manifest.write_text(
                json.dumps({"documents": self._documents}, indent=2, ensure_ascii=False),
                encoding="utf-8",
            )
        except Exception as exc:
            logger.error("Failed to write manifest: %s", exc)

    def _current_doc_dir(self) -> Path:
        """Return the per-document-set subdirectory based on the current document list."""
        if not self._documents:
            return self._sessions_dir / "_empty"
        return self._sessions_dir / _doc_dir_name(self._documents)

    def _load_documents(self) -> List[str]:
        if self._documents_file.exists():
            try:
                data = json.loads(self._documents_file.read_text(encoding="utf-8"))
                docs = data.get("documents", [])
                logger.info("Loaded %d documents from documents.json", len(docs))
                return docs
            except Exception as exc:
                logger.warning("Could not load documents.json (%s)", exc)
                return []
        # One-time migration from legacy session.json
        old_session = self._sessions_dir / "session.json"
        if old_session.exists():
            try:
                data = json.loads(old_session.read_text(encoding="utf-8"))
                docs = data.get("documents", [])
                if docs:
                    logger.info("Migrated %d documents from legacy session.json", len(docs))
                    return docs
            except Exception:
                pass
        return []

    def _persist_documents(self) -> None:
        try:
            self._documents_file.write_text(
                json.dumps({"documents": self._documents}, indent=2, ensure_ascii=False),
                encoding="utf-8",
            )
        except Exception as exc:
            logger.error("Failed to persist documents: %s", exc)
