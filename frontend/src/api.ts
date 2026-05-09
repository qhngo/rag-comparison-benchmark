import { API_BASE } from "./constants";

export interface PipelineResult {
  pipeline: string;
  answer: string;
  context: string;
  latency_seconds: number;
  success: boolean;
  error?: string;
}

export interface EvaluationScore {
  turn_id: string;
  pipeline: string;
  framework: string;
  faithfulness: number | null;
  answer_relevancy: number | null;
  context_precision: number | null;
  context_recall: number | null;
  context_entity_recall: number | null;
  answer_similarity: number | null;
  contextual_relevancy: number | null;
  hallucination: number | null;
  answer_correctness: number | null;
  bias: number | null;
  toxicity: number | null;
}

export interface IngestStatusResponse {
  status: string;
  message: string;
  stage?: string | null;
  progress_percent?: number | null;
  current_file?: string | null;
  current_file_index?: number | null;
  total_files?: number | null;
}

export interface QueryResponse {
  turn_id: string;
  vector_result: PipelineResult;
  graph_result: PipelineResult;
}

export interface MetricsResponse {
  turn_id: string;
  scores: EvaluationScore[];
}

export interface AverageEvaluationScore {
  pipeline: string;
  framework: string;
  faithfulness: number | null;
  answer_relevancy: number | null;
  context_precision: number | null;
  context_recall: number | null;
  context_entity_recall: number | null;
  answer_similarity: number | null;
  contextual_relevancy: number | null;
  hallucination: number | null;
  answer_correctness: number | null;
  bias: number | null;
  toxicity: number | null;
}

export interface GroundTruthMetricsResponse {
  question_count: number;
  evaluated_question_count: number;
  documents: string[];
  scores: AverageEvaluationScore[];
  cases: GroundTruthEvaluationCase[];
  is_partial?: boolean;
}

export type QuestionScores = Record<string, number | null>;

export interface GroundTruthEvaluationCase {
  question: string;
  expected_answer: string;
  vector_answer: string;
  graph_answer: string;
  ragas_vector?: QuestionScores | null;
  ragas_graph?: QuestionScores | null;
  deepeval_vector?: QuestionScores | null;
  deepeval_graph?: QuestionScores | null;
}

export interface KnowledgeBaseNode {
  id: string;
  label: string;
  type: string;
  description: string;
  degree: number;
  source_files: string[];
}

export interface KnowledgeBaseRelation {
  id: string;
  source: string;
  target: string;
  predicate: string;
  source_files: string[];
}

export interface KnowledgeBaseResponse {
  documents: string[];
  nodes: KnowledgeBaseNode[];
  relations: KnowledgeBaseRelation[];
}

async function safeFetch(input: string, init?: RequestInit): Promise<Response> {
  try {
    return await fetch(input, init);
  } catch (err) {
    if (err instanceof TypeError) {
      throw new Error(
        "Cannot connect to backend. Is the FastAPI server running on port 8000?\n" +
        "  uvicorn backend.main:app --reload"
      );
    }
    throw err;
  }
}

async function handleResponse<T>(res: Response): Promise<T> {
  if (!res.ok) {
    let detail = `HTTP ${res.status}`;
    try {
      const body = await res.json();
      detail = body.detail ?? detail;
    } catch {
      // non-JSON error body
    }
    throw new Error(detail);
  }
  return res.json() as Promise<T>;
}

export async function uploadPdfs(files: File[], qaFile?: File): Promise<IngestStatusResponse> {
  const form = new FormData();
  for (const file of files) form.append("files", file);
  if (qaFile) form.append("qa_file", qaFile);
  const res = await safeFetch(`${API_BASE}/upload`, { method: "POST", body: form });
  return handleResponse<IngestStatusResponse>(res);
}

export async function getIngestStatus(): Promise<IngestStatusResponse> {
  const res = await safeFetch(`${API_BASE}/ingest-status`);
  return handleResponse<IngestStatusResponse>(res);
}

export async function cancelUpload(): Promise<IngestStatusResponse> {
  const res = await safeFetch(`${API_BASE}/upload/cancel`, { method: "POST" });
  return handleResponse<IngestStatusResponse>(res);
}

export async function queryPipelines(question: string): Promise<QueryResponse> {
  const res = await safeFetch(`${API_BASE}/query`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ question }),
  });
  return handleResponse<QueryResponse>(res);
}

export async function evaluateTurn(turnId: string): Promise<MetricsResponse> {
  const res = await safeFetch(`${API_BASE}/metrics`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ turn_id: turnId }),
  });
  return handleResponse<MetricsResponse>(res);
}

export type EvalProgressEvent =
  | { type: "querying"; current: number; total: number; question: string }
  | { type: "skipped"; current: number; total: number; question: string }
  | { type: "question_answered"; current: number; total: number; case: GroundTruthEvaluationCase }
  | { type: "evaluating"; current: number; total: number }
  | { type: "question_done"; current: number; total: number; elapsed_ms?: number; case?: GroundTruthEvaluationCase }
  | { type: "done"; result: GroundTruthMetricsResponse }
  | { type: "cancelled" }
  | { type: "error"; message: string };

export async function evaluateGroundTruth(
  onEvent: (event: EvalProgressEvent) => void,
  resume = false,
): Promise<GroundTruthMetricsResponse | null> {
  const url = resume ? `${API_BASE}/metrics/ground-truth?resume=true` : `${API_BASE}/metrics/ground-truth`;
  const res = await safeFetch(url, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
  });
  if (!res.ok) throw new Error(`HTTP ${res.status}`);
  if (!res.body) throw new Error("No response body from server");

  const reader = res.body.getReader();
  const decoder = new TextDecoder();
  let buffer = "";
  let result: GroundTruthMetricsResponse | null = null;
  let cancelled = false;

  while (true) {
    const { done, value } = await reader.read();
    if (done) break;
    buffer += decoder.decode(value, { stream: true });

    const parts = buffer.split("\n\n");
    buffer = parts.pop() ?? "";

    for (const part of parts) {
      for (const line of part.split("\n")) {
        if (!line.startsWith("data: ")) continue;
        const event = JSON.parse(line.slice(6)) as EvalProgressEvent;
        onEvent(event);
        if (event.type === "done") result = event.result;
        if (event.type === "cancelled") cancelled = true;
        if (event.type === "error") throw new Error(event.message);
      }
    }
  }

  if (cancelled) return null;
  if (!result) throw new Error("Evaluation stream ended without a result");
  return result;
}

export async function cancelGroundTruth(): Promise<void> {
  await safeFetch(`${API_BASE}/metrics/ground-truth/cancel`, { method: "POST" });
}

export async function fetchMetricsResults(): Promise<GroundTruthMetricsResponse> {
  const res = await safeFetch(`${API_BASE}/metrics/results`);
  return handleResponse<GroundTruthMetricsResponse>(res);
}

export async function getKnowledgeBase(): Promise<KnowledgeBaseResponse> {
  const res = await safeFetch(`${API_BASE}/knowledge-base`);
  return handleResponse<KnowledgeBaseResponse>(res);
}

export async function deleteDocument(filename: string): Promise<IngestStatusResponse> {
  const res = await safeFetch(`${API_BASE}/documents/${encodeURIComponent(filename)}`, {
    method: "DELETE",
  });
  return handleResponse<IngestStatusResponse>(res);
}

export async function exportJson(): Promise<void> {
  const res = await safeFetch(`${API_BASE}/export/json`);
  if (!res.ok) throw new Error(`HTTP ${res.status}`);
  _downloadBlob(await res.blob(), "session_scores.json");
}

export async function exportCsv(): Promise<void> {
  const res = await safeFetch(`${API_BASE}/export/csv`);
  if (!res.ok) throw new Error(`HTTP ${res.status}`);
  _downloadBlob(await res.blob(), "session_scores.csv");
}

function _downloadBlob(blob: Blob, filename: string): void {
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = filename;
  a.click();
  URL.revokeObjectURL(url);
}
