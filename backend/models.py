from __future__ import annotations

import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Dict, List, Optional

from pydantic import BaseModel, field_validator


# ---------------------------------------------------------------------------
# Domain models (dataclasses — internal state management)
# ---------------------------------------------------------------------------


class PipelineResult(BaseModel):
    """Result produced by a single pipeline for one query."""

    pipeline: str
    answer: str
    context: str
    latency_seconds: float
    success: bool
    error: Optional[str] = None

    def to_dict(self) -> dict:
        return self.model_dump()


class EvaluationScore(BaseModel):
    """Metric scores from one evaluation framework for one pipeline result."""

    turn_id: str
    pipeline: str
    framework: str
    faithfulness: Optional[float] = None
    answer_relevancy: Optional[float] = None
    context_precision: Optional[float] = None
    context_recall: Optional[float] = None
    context_entity_recall: Optional[float] = None
    answer_similarity: Optional[float] = None
    contextual_relevancy: Optional[float] = None
    hallucination: Optional[float] = None
    answer_correctness: Optional[float] = None
    bias: Optional[float] = None
    toxicity: Optional[float] = None

    def to_dict(self) -> dict:
        return self.model_dump()


@dataclass
class QATurn:
    """One question-answer exchange across both pipelines."""

    question: str
    vector_result: PipelineResult
    graph_result: PipelineResult
    turn_id: str = field(default_factory=lambda: str(uuid.uuid4()))
    created_at: str = field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )

    def is_evaluatable(self) -> bool:
        """Return True only when both pipeline calls succeeded."""
        return self.vector_result.success and self.graph_result.success

    def to_dict(self) -> dict:
        return {
            "turn_id": self.turn_id,
            "question": self.question,
            "vector_result": self.vector_result.to_dict(),
            "graph_result": self.graph_result.to_dict(),
            "created_at": self.created_at,
        }

    @classmethod
    def from_dict(cls, data: dict) -> "QATurn":
        return cls(
            turn_id=data["turn_id"],
            question=data["question"],
            vector_result=PipelineResult(**data["vector_result"]),
            graph_result=PipelineResult(**data["graph_result"]),
            created_at=data["created_at"],
        )


@dataclass
class Session:
    """In-memory accumulation of QA turns and evaluation scores for a run."""

    session_id: str = field(default_factory=lambda: str(uuid.uuid4()))
    documents: List[str] = field(default_factory=list)
    turns: List[QATurn] = field(default_factory=list)
    scores: List[EvaluationScore] = field(default_factory=list)

    def set_documents(self, documents: List[str]) -> None:
        self.documents = documents

    def remove_document(self, document: str) -> None:
        self.documents = [name for name in self.documents if name != document]

    def add_turn(self, turn: QATurn) -> None:
        self.turns.append(turn)

    def add_scores(self, new_scores: List[EvaluationScore]) -> None:
        self.scores.extend(new_scores)

    def get_turn(self, turn_id: str) -> QATurn:
        for turn in self.turns:
            if turn.turn_id == turn_id:
                return turn
        raise KeyError(f"Turn {turn_id} not found")

    def get_all_scores(self) -> List[EvaluationScore]:
        return self.scores

    def clear_evaluations(self) -> None:
        self.turns = []
        self.scores = []

    def to_dict(self) -> dict:
        return {
            "session_id": self.session_id,
            "documents": self.documents,
            "turns": [t.to_dict() for t in self.turns],
            "scores": [s.to_dict() for s in self.scores],
        }

    @classmethod
    def from_dict(cls, data: dict) -> "Session":
        session = cls(session_id=data["session_id"])
        session.documents = list(data.get("documents", []))
        session.turns = [QATurn.from_dict(t) for t in data.get("turns", [])]
        session.scores = [EvaluationScore(**s) for s in data.get("scores", [])]
        return session


# ---------------------------------------------------------------------------
# API DTOs (Pydantic BaseModel — HTTP boundary)
# ---------------------------------------------------------------------------


class IngestStatusResponse(BaseModel):
    status: str
    message: str
    stage: Optional[str] = None
    progress_percent: Optional[int] = None
    current_file: Optional[str] = None
    current_file_index: Optional[int] = None
    total_files: Optional[int] = None


class QueryRequest(BaseModel):
    question: str

    @field_validator("question")
    @classmethod
    def question_not_empty(cls, v: str) -> str:
        if not v.strip():
            raise ValueError("Question must not be empty or whitespace-only")
        return v


class QueryResponse(BaseModel):
    turn_id: str
    vector_result: PipelineResult
    graph_result: PipelineResult


class MetricsRequest(BaseModel):
    turn_id: str


class MetricsResponse(BaseModel):
    turn_id: str
    scores: List[EvaluationScore]


class AverageEvaluationScore(BaseModel):
    """Average metric scores for one pipeline/framework combination."""

    pipeline: str
    framework: str
    faithfulness: Optional[float] = None
    answer_relevancy: Optional[float] = None
    context_precision: Optional[float] = None
    context_recall: Optional[float] = None
    context_entity_recall: Optional[float] = None
    answer_similarity: Optional[float] = None
    contextual_relevancy: Optional[float] = None
    hallucination: Optional[float] = None
    answer_correctness: Optional[float] = None
    bias: Optional[float] = None
    toxicity: Optional[float] = None


class GroundTruthEvaluationCase(BaseModel):
    """Answers generated for one uploaded ground-truth question, with per-question scores."""

    question: str
    expected_answer: str
    vector_answer: str
    graph_answer: str
    ragas_vector: Optional[Dict[str, Optional[float]]] = None
    ragas_graph: Optional[Dict[str, Optional[float]]] = None
    deepeval_vector: Optional[Dict[str, Optional[float]]] = None
    deepeval_graph: Optional[Dict[str, Optional[float]]] = None


class GroundTruthMetricsResponse(BaseModel):
    """Averaged evaluation results across the uploaded Q&A ground truth set."""

    question_count: int
    evaluated_question_count: int
    documents: List[str]
    scores: List[AverageEvaluationScore]
    cases: List[GroundTruthEvaluationCase]
    raw_scores: List[EvaluationScore] = []
    is_partial: bool = False


class GroundTruthPair(BaseModel):
    """One question + expected answer used as evaluation reference."""

    question: str
    ground_truth: str


class KnowledgeBaseNode(BaseModel):
    """One entity node in the extracted knowledge graph."""

    id: str
    label: str
    type: str
    description: str
    degree: int
    source_files: List[str] = []
    chunk_ids: List[str] = []
    confidence: float = 1.0


class KnowledgeBaseRelation(BaseModel):
    """One directed relation in the extracted knowledge graph."""

    id: str
    source: str
    target: str
    predicate: str
    source_files: List[str] = []
    confidence: float = 1.0
    chunk_id: str = ""
    text_span: str = ""


class KnowledgeBaseResponse(BaseModel):
    """Serializable snapshot used by the Knowledge Base visualization page."""

    documents: List[str]
    nodes: List[KnowledgeBaseNode]
    relations: List[KnowledgeBaseRelation]
