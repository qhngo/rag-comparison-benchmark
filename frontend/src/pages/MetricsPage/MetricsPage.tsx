import { useCallback, useEffect, useRef, useState } from "react";
import {
  cancelGroundTruth,
  deleteDocument,
  evaluateGroundTruth,
  fetchMetricsResults,
  type EvalProgressEvent,
  type GroundTruthEvaluationCase,
} from "../../api";
import type { PipelineId, SessionScores } from "../../types";
import ScoreMatrix from "../../components/ScoreMatrix/ScoreMatrix";
import styles from "./MetricsPage.module.css";

const EMPTY_METRIC_SCORE = {
  faithfulness: null,
  answerRelevancy: null,
  contextPrecision: null,
  contextRecall: null,
  contextEntityRecall: null,
  answerSimilarity: null,
  contextualRelevancy: null,
  hallucination: null,
  answerCorrectness: null,
  bias: null,
  toxicity: null,
  latencyMs: 0,
};

const EMPTY_AVERAGE_SCORES: SessionScores = {
  ragas: { vector: { ...EMPTY_METRIC_SCORE }, graph: { ...EMPTY_METRIC_SCORE } },
  deepeval: { vector: { ...EMPTY_METRIC_SCORE }, graph: { ...EMPTY_METRIC_SCORE } },
};

export default function MetricsPage() {
  const [scores, setScores] = useState<SessionScores>(EMPTY_AVERAGE_SCORES);
  const [questionCount, setQuestionCount] = useState(0);
  const [evaluatedQuestionCount, setEvaluatedQuestionCount] = useState(0);
  const [documents, setDocuments] = useState<string[]>([]);
  const [cases, setCases] = useState<GroundTruthEvaluationCase[]>([]);
  type QuestionStatus = "querying" | "evaluating" | "done";
  type ProgressItem = { question: string; status: QuestionStatus; elapsedMs?: number };

  const [isLoading, setIsLoading] = useState(false);
  const [isCancelling, setIsCancelling] = useState(false);
  const [canResume, setCanResume] = useState(false);
  const [progressItems, setProgressItems] = useState<Map<number, ProgressItem>>(new Map());
  const [progressTotal, setProgressTotal] = useState(0);
  const [deletingDocument, setDeletingDocument] = useState<string | null>(null);
  const [errorMessage, setErrorMessage] = useState<string | null>(null);
  const [statusMessage, setStatusMessage] = useState<string | null>(null);
  const [docSearch, setDocSearch] = useState("");
  const [isDocDropdownOpen, setIsDocDropdownOpen] = useState(false);
  const docDropdownRef = useRef<HTMLDivElement>(null);
  const hiddenLinkRef = useRef<HTMLAnchorElement>(null);
  const logRef = useRef<HTMLDivElement>(null);

  const closeDocDropdown = useCallback(() => setIsDocDropdownOpen(false), []);

  useEffect(() => {
    function onClickOutside(e: MouseEvent) {
      if (docDropdownRef.current && !docDropdownRef.current.contains(e.target as Node)) {
        closeDocDropdown();
      }
    }
    if (isDocDropdownOpen) document.addEventListener("mousedown", onClickOutside);
    return () => document.removeEventListener("mousedown", onClickOutside);
  }, [isDocDropdownOpen, closeDocDropdown]);

  useEffect(() => {
    async function loadPersistedResults() {
      try {
        const result = await fetchMetricsResults();
        if (result.evaluated_question_count > 0) {
          setScores(toSessionScores(result.scores));
          setQuestionCount(result.question_count);
          setEvaluatedQuestionCount(result.evaluated_question_count);
          setDocuments(result.documents);
          setCases(result.cases);
        } else if (result.documents.length > 0) {
          setDocuments(result.documents);
        }
        setCanResume(result.is_partial === true && result.evaluated_question_count < result.question_count);
      } catch {
        // backend not ready or no session yet — silently ignore
      }
    }
    void loadPersistedResults();
  }, []);

  useEffect(() => {
    if (logRef.current) logRef.current.scrollTop = logRef.current.scrollHeight;
  }, [progressItems]);

  async function handleEvaluate(resume = false) {
    setIsLoading(true);
    setCanResume(false);
    if (!resume) {
      setProgressItems(new Map());
      setProgressTotal(0);
      setCases([]);
    }
    setErrorMessage(null);
    setStatusMessage(null);

    function onEvent(event: EvalProgressEvent) {
      if (event.type === "querying") {
        setProgressTotal(event.total);
        setProgressItems((prev) => new Map(prev).set(event.current, { question: event.question, status: "querying" }));
      } else if (event.type === "skipped") {
        setProgressTotal(event.total);
        setProgressItems((prev) => new Map(prev).set(event.current, { question: event.question, status: "done" }));
      } else if (event.type === "question_answered") {
        setCases((prev) => [...prev, event.case]);
      } else if (event.type === "evaluating") {
        setProgressItems((prev) => {
          const next = new Map(prev);
          const item = next.get(event.current);
          if (item) next.set(event.current, { ...item, status: "evaluating" });
          return next;
        });
      } else if (event.type === "question_done") {
        setProgressItems((prev) => {
          const next = new Map(prev);
          const item = next.get(event.current);
          if (item) next.set(event.current, { ...item, status: "done", elapsedMs: event.elapsed_ms });
          return next;
        });
        if (event.case) {
          setCases((prev) => prev.map((c) => c.question === event.case!.question ? event.case! : c));
        }
      }
    }

    try {
      const result = await evaluateGroundTruth(onEvent, resume);
      if (result !== null) {
        setScores(toSessionScores(result.scores));
        setQuestionCount(result.question_count);
        setEvaluatedQuestionCount(result.evaluated_question_count);
        setDocuments(result.documents);
        setCanResume(false);
      } else {
        // cancelled — check if there's partial progress to resume
        setCanResume(true);
      }
    } catch (err) {
      setErrorMessage(err instanceof Error ? err.message : String(err));
    } finally {
      setIsLoading(false);
      setIsCancelling(false);
    }
  }

  async function handleRerun() {
    const confirmed = window.confirm(
      "This will clear all existing scores and re-run the full assessment from the beginning. Continue?"
    );
    if (!confirmed) return;
    void handleEvaluate(false);
  }

  async function handleCancelEvaluation() {
    if (!isLoading || isCancelling) return;
    setIsCancelling(true);
    try {
      await cancelGroundTruth();
    } catch {
      // best-effort
    }
  }

  async function handleDeleteDocument(document: string) {
    const confirmed = window.confirm(
      `Delete ${document} and clear metrics computed from the current indexed content?`
    );
    if (!confirmed) return;

    setDeletingDocument(document);
    setErrorMessage(null);
    setStatusMessage(null);
    try {
      await deleteDocument(document);
      setDocuments((current) => current.filter((item) => item !== document));
      setScores(EMPTY_AVERAGE_SCORES);
      setQuestionCount(0);
      setEvaluatedQuestionCount(0);
      setCases([]);
      setStatusMessage(
        `${document} was deleted. Run assessment again to compute metrics for the remaining documents.`
      );
    } catch (err) {
      setErrorMessage(err instanceof Error ? err.message : String(err));
    } finally {
      setDeletingDocument(null);
    }
  }

  function handleExportJSON() {
    const payload = { questionCount, evaluatedQuestionCount, documents, scores, cases };
    const blob = new Blob([JSON.stringify(payload, null, 2)], { type: "application/json" });
    const href = URL.createObjectURL(blob);
    const a = hiddenLinkRef.current!;
    a.href = href;
    a.download = "rag-scores.json";
    a.click();
    URL.revokeObjectURL(href);
  }

  function handleExportCSV() {
    const rows = [
      ["Pipeline", "Framework", "Faithfulness", "Answer Relevancy", "Context Precision", "Context Recall", "Context Entity Recall", "Answer Similarity", "Contextual Relevancy", "Hallucination", "Answer Correctness", "Bias", "Toxicity"],
      buildCSVRow("vector", "ragas"),
      buildCSVRow("graph", "ragas"),
      buildCSVRow("vector", "deepeval"),
      buildCSVRow("graph", "deepeval"),
    ];
    const csv = rows.map((r) => r.join(",")).join("\n");
    const blob = new Blob([csv], { type: "text/csv" });
    const href = URL.createObjectURL(blob);
    const a = hiddenLinkRef.current!;
    a.href = href;
    a.download = "rag-scores.csv";
    a.click();
    URL.revokeObjectURL(href);
  }

  function buildCSVRow(pipeline: "vector" | "graph", framework: "ragas" | "deepeval"): string[] {
    const s = scores[framework][pipeline];
    return [
      pipeline,
      framework,
      formatCsvScore(s.faithfulness),
      formatCsvScore(s.answerRelevancy),
      formatCsvScore(s.contextPrecision),
      formatCsvScore(s.contextRecall),
      formatCsvScore(s.contextEntityRecall),
      formatCsvScore(s.answerSimilarity),
      formatCsvScore(s.contextualRelevancy),
      formatCsvScore(s.hallucination),
      formatCsvScore(s.answerCorrectness),
      formatCsvScore(s.bias),
      formatCsvScore(s.toxicity),
    ];
  }

  const hasAssessment = questionCount > 0;

  return (
    <div className={styles.page}>
      <h1 className={styles.heading}>Evaluation Metrics</h1>
      <p className={styles.context}>
        {questionCount > 0
          ? `Showing average scores across ${evaluatedQuestionCount} of ${questionCount} ground-truth question${questionCount === 1 ? "" : "s"}.`
          : "Ground-truth averages will appear here after assessment."}
      </p>
      {errorMessage && <p className={styles.error}>{errorMessage}</p>}
      {statusMessage && <p className={styles.status}>{statusMessage}</p>}
      {(isLoading || progressItems.size > 0) && (
        <div className={styles.progressLog} ref={logRef}>
          {progressItems.size === 0 ? (
            <span className={styles.logLine}>Starting evaluation…</span>
          ) : (
            Array.from(progressItems.entries()).map(([i, item]) => (
              <span key={i} className={`${styles.logLine} ${item.status !== "done" ? styles.logLineCurrent : ""}`}>
                {item.status === "done" ? "✓" : item.status === "evaluating" ? "◌" : "⟳"}
                {" "}[{i}/{progressTotal}]{" "}
                {item.status === "querying" ? "Querying" : item.status === "evaluating" ? "Scoring" : "Done"}
                {item.status === "done" && item.elapsedMs !== undefined && (
                  <span className={styles.logElapsed}> ({(item.elapsedMs / 1000).toFixed(1)}s)</span>
                )}
                {"  "}
                <span className={styles.logQuestion}>
                  {item.question.length > 80 ? item.question.slice(0, 80) + "…" : item.question}
                </span>
              </span>
            ))
          )}
        </div>
      )}
      <div className={styles.exportRow}>
        {isLoading ? (
          <>
            <button type="button" className={styles.exportBtn} disabled>
              {progressTotal > 0
                ? `Assessing [${progressItems.size}/${progressTotal}]…`
                : "Starting…"}
            </button>
            <button
              type="button"
              className={styles.cancelBtn}
              onClick={() => void handleCancelEvaluation()}
              disabled={isCancelling}
            >
              {isCancelling ? "Cancelling…" : "Cancel"}
            </button>
          </>
        ) : canResume || hasAssessment ? (
          <>
            {canResume && (
              <button
                type="button"
                className={styles.exportBtn}
                onClick={() => void handleEvaluate(true)}
              >
                Resume
              </button>
            )}
            <button
              type="button"
              className={styles.rerunBtn}
              onClick={() => void handleRerun()}
            >
              Re-run from Start
            </button>
          </>
        ) : (
          <button
            type="button"
            className={styles.exportBtn}
            onClick={() => void handleEvaluate(false)}
          >
            Assess Ground Truth
          </button>
        )}
        <button
          type="button"
          className={styles.exportBtn}
          onClick={handleExportJSON}
          disabled={!hasAssessment}
        >
          Export JSON
        </button>
        <button
          type="button"
          className={styles.exportBtn}
          onClick={handleExportCSV}
          disabled={!hasAssessment}
        >
          Export CSV
        </button>
      </div>
      {/* hidden anchor used for programmatic downloads */}
      <a ref={hiddenLinkRef} className={styles.hiddenLink} aria-hidden="true" />
      {hasAssessment ? (
        <ScoreMatrix scores={scores} activeQuestion="Ground-truth average" />
      ) : (
        <p className={styles.empty}>Run a ground-truth assessment to see aggregate metrics.</p>
      )}
      <section className={styles.section}>
        <h2 className={styles.subheading}>Documents Uploaded</h2>
        {documents.length === 0 ? (
          <p className={styles.empty}>No documents recorded for this benchmark yet.</p>
        ) : documents.length === 1 ? (
          <ul className={styles.documentList}>
            <li className={styles.documentItem}>
              <span className={styles.documentName}>{documents[0]}</span>
              <button
                type="button"
                className={styles.deleteBtn}
                onClick={() => void handleDeleteDocument(documents[0])}
                disabled={deletingDocument === documents[0] || isLoading}
                title={`Delete ${documents[0]}`}
              >
                {deletingDocument === documents[0] ? "Deleting..." : "Delete"}
              </button>
            </li>
          </ul>
        ) : (
          <div className={styles.docDropdown} ref={docDropdownRef}>
            <button
              type="button"
              className={styles.docDropdownTrigger}
              onClick={() => { setIsDocDropdownOpen((o) => !o); setDocSearch(""); }}
            >
              {documents.length} documents uploaded
              <span className={styles.docDropdownCaret}>{isDocDropdownOpen ? "▲" : "▼"}</span>
            </button>
            {isDocDropdownOpen && (
              <div className={styles.docDropdownPanel}>
                <input
                  className={styles.docSearchInput}
                  type="text"
                  placeholder="Search documents…"
                  value={docSearch}
                  onChange={(e) => setDocSearch(e.target.value)}
                  autoFocus
                />
                <ul className={styles.docDropdownList}>
                  {documents
                    .filter((d) => d.toLowerCase().includes(docSearch.toLowerCase()))
                    .map((document) => (
                      <li key={document} className={styles.docDropdownItem}>
                        <span className={styles.documentName}>{document}</span>
                        <button
                          type="button"
                          className={styles.deleteBtn}
                          onClick={() => { void handleDeleteDocument(document); closeDocDropdown(); }}
                          disabled={deletingDocument === document || isLoading}
                          title={`Delete ${document}`}
                        >
                          {deletingDocument === document ? "Deleting..." : "Delete"}
                        </button>
                      </li>
                    ))}
                  {documents.filter((d) => d.toLowerCase().includes(docSearch.toLowerCase())).length === 0 && (
                    <li className={styles.docDropdownEmpty}>No matches</li>
                  )}
                </ul>
              </div>
            )}
          </div>
        )}
      </section>
      <section className={styles.section}>
        <h2 className={styles.subheading}>Ground Truth Answer Comparison</h2>
        <div className={styles.tableWrapper}>
          <table className={styles.answerTable}>
            <thead>
              <tr>
                <th>Question</th>
                <th>Expected Answer</th>
                <th>Answer from Vector Index</th>
                <th>Answer from Knowledge Base</th>
              </tr>
            </thead>
            <tbody>
              {cases.length > 0 ? (
                cases.map((item, index) => (
                  <tr key={`${index}-${item.question}`}>
                    <td>{item.question}</td>
                    <td>{item.expected_answer}</td>
                    <td>{item.vector_answer}</td>
                    <td>{item.graph_answer}</td>
                  </tr>
                ))
              ) : (
                <tr>
                  <td colSpan={4} className={styles.emptyCell}>
                    No question answers generated yet.
                  </td>
                </tr>
              )}
            </tbody>
          </table>
        </div>
      </section>
    </div>
  );
}

function toSessionScores(averages: Awaited<ReturnType<typeof evaluateGroundTruth>>["scores"]): SessionScores {
  const next = structuredClone(EMPTY_AVERAGE_SCORES);

  for (const average of averages) {
    if (!isPipeline(average.pipeline) || !isFramework(average.framework)) continue;

    next[average.framework][average.pipeline] = {
      faithfulness: average.faithfulness,
      answerRelevancy: average.answer_relevancy,
      contextPrecision: average.context_precision,
      contextRecall: average.context_recall,
      contextEntityRecall: average.context_entity_recall,
      answerSimilarity: average.answer_similarity,
      contextualRelevancy: average.contextual_relevancy,
      hallucination: average.hallucination,
      answerCorrectness: average.answer_correctness,
      bias: average.bias,
      toxicity: average.toxicity,
      latencyMs: 0,
    };
  }

  return next;
}

function isPipeline(value: string): value is PipelineId {
  return value === "vector" || value === "graph";
}

function isFramework(value: string): value is "ragas" | "deepeval" {
  return value === "ragas" || value === "deepeval";
}

function formatCsvScore(value: number | null): string {
  return value === null ? "" : value.toFixed(3);
}
