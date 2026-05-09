export type PipelineId = "vector" | "graph";
export type FileStatus = "idle" | "indexing" | "ready";
export type SystemStatus = "checking" | "offline" | "idle" | "indexing" | "ready" | "error";
export type MetricKey =
  | "faithfulness"
  | "answerRelevancy"
  | "contextPrecision"
  | "contextRecall"
  | "contextEntityRecall"
  | "answerSimilarity"
  | "contextualRelevancy"
  | "hallucination"
  | "answerCorrectness"
  | "bias"
  | "toxicity"
  | "latencyMs";

export interface FileEntry {
  id: string;
  name: string;
  sizeBytes: number;
  status: FileStatus;
}

export interface PipelineProgress {
  pipeline: PipelineId;
  percentage: number;
  isShimmering: boolean;
}

export interface IngestionSummary {
  chunks: number;
  entities: number;
  relations: number;
}

export interface QueryResult {
  vectorAnswer: string;
  graphAnswer: string;
  vectorLatencyMs: number;
  graphLatencyMs: number;
  vectorContext: string;
  graphContext: string;
}

export interface MetricScore {
  faithfulness: number | null;
  answerRelevancy: number | null;
  contextPrecision: number | null;
  contextRecall: number | null;
  contextEntityRecall: number | null;
  answerSimilarity: number | null;
  contextualRelevancy: number | null;
  hallucination: number | null;
  answerCorrectness: number | null;
  bias: number | null;
  toxicity: number | null;
  latencyMs: number;
}

export interface FrameworkScores {
  vector: MetricScore;
  graph: MetricScore;
}

export interface SessionScores {
  ragas: FrameworkScores;
  deepeval: FrameworkScores;
}

export interface SessionHistoryEntry {
  id: string;
  question: string;
  timestamp: string;
  scores: SessionScores;
}

export interface GroundTruthPair {
  question: string;
  ground_truth: string;
}
