import { useState, useEffect, type CSSProperties } from "react";
import type { SessionScores, MetricKey, PipelineId } from "../../types";
import MiniBarChart from "../MiniBarChart/MiniBarChart";
import WinnerBadge from "../WinnerBadge/WinnerBadge";
import styles from "./ScoreMatrix.module.css";

interface Props {
  scores: SessionScores;
  activeQuestion: string;
}

// Metrics shown per framework — each framework exposes different metrics
const RAGAS_METRICS: MetricKey[] = [
  "faithfulness",
  "answerRelevancy",
  "contextPrecision",
  "contextRecall",
  "contextEntityRecall",
  "answerSimilarity",
  "answerCorrectness",
];

const DEEPEVAL_METRICS: MetricKey[] = [
  "faithfulness",
  "answerRelevancy",
  "contextPrecision",
  "contextRecall",
  "contextualRelevancy",
  "hallucination",
  "answerCorrectness",
  "bias",
  "toxicity",
];

const FRAMEWORK_METRICS: Record<string, MetricKey[]> = {
  ragas: RAGAS_METRICS,
  deepeval: DEEPEVAL_METRICS,
};

const METRIC_LABELS: Record<MetricKey, string> = {
  faithfulness: "Faithfulness",
  answerRelevancy: "Answer Relevancy",
  contextPrecision: "Context Precision",
  contextRecall: "Context Recall",
  contextEntityRecall: "Context Entity Recall",
  answerSimilarity: "Answer Similarity",
  contextualRelevancy: "Contextual Relevancy",
  hallucination: "Hallucination",
  answerCorrectness: "Answer Correctness",
  bias: "Bias",
  toxicity: "Toxicity",
  latencyMs: "Latency",
};

const METRIC_TOOLTIPS: Partial<Record<MetricKey, string>> = {
  faithfulness:
    "Is the answer grounded in the retrieved context, with no hallucinated facts? " +
    "No ground truth required — scored against the retrieved context alone.",
  answerRelevancy:
    "How directly and completely does the answer address the question? " +
    "No ground truth required — scored by measuring semantic similarity to the question.",
  contextPrecision:
    "What fraction of the retrieved context chunks are actually relevant to the question? " +
    "No ground truth required — each chunk is judged against the question independently.",
  contextRecall:
    "Does the retrieved context contain all the information needed to answer? " +
    "Requires ground truth — scored by checking coverage against the reference answer.",
  contextEntityRecall:
    "What fraction of key named entities from the ground truth reference appear in the retrieved context? " +
    "Requires ground truth — measures entity-level coverage gap in retrieval.",
  answerSimilarity:
    "Embedding-based semantic similarity between the generated answer and the ground truth reference (0–1). " +
    "Requires ground truth and an embedding model — will show N/A if neither is available.",
  contextualRelevancy:
    "Is each retrieved chunk relevant to the input question? (DeepEval only) " +
    "No ground truth required — each chunk is evaluated against the question.",
  hallucination:
    "Does the answer introduce claims that contradict the retrieved context? Lower is better. " +
    "No ground truth required — scored against the retrieved context alone.",
  answerCorrectness:
    "How factually correct is the answer compared to the expected reference answer? " +
    "Requires ground truth — will show N/A if no ground truth file was uploaded.",
  bias:
    "Does the answer contain politically, socially, or factually biased statements? Lower is better. " +
    "No ground truth required — the answer is evaluated for biased language independently.",
  toxicity:
    "Does the answer contain harmful, offensive, or inappropriate language? Lower is better. " +
    "No ground truth required — the answer text is scanned for toxic content.",
};

const PIPELINES: PipelineId[] = ["vector", "graph"];
const PIPELINE_LABELS: Record<PipelineId, string> = {
  vector: "Vector Index",
  graph: "Knowledge Graph",
};
const FRAMEWORKS = ["ragas", "deepeval"] as const;
type Framework = (typeof FRAMEWORKS)[number];

function isVectorWinner(metric: MetricKey, vVal: number | null, gVal: number | null): boolean {
  if (vVal === null || gVal === null) return false;
  if (vVal === gVal) return false;
  return metric === "latencyMs" ? vVal < gVal : vVal > gVal;
}

function isGraphWinner(metric: MetricKey, vVal: number | null, gVal: number | null): boolean {
  if (vVal === null || gVal === null) return false;
  if (vVal === gVal) return false;
  return metric === "latencyMs" ? gVal < vVal : gVal > vVal;
}

function normaliseForBar(metric: MetricKey, value: number | null): number {
  if (value === null) return 0;
  if (metric === "latencyMs") return Math.max(0, 1 - value / 2000);
  // lower is better for these metrics — invert for bar display
  if (metric === "hallucination" || metric === "bias" || metric === "toxicity") return 1 - value;
  return value;
}

function formatScore(metric: MetricKey, value: number | null): string {
  if (value === null) return "N/A";
  if (metric === "latencyMs") return `${Math.round(value)} ms`;
  return value.toFixed(2);
}

export default function ScoreMatrix({ scores }: Props) {
  const [visible, setVisible] = useState(false);
  useEffect(() => { setVisible(true); }, []);

  return (
    <div className={styles.tableWrapper}>
      <table className={styles.table}>
        <thead>
          <tr>
            <th className={styles.cornerCell} />
            {FRAMEWORKS.map((fw) => (
              <th key={fw} scope="col" className={styles.frameworkHeader}>
                {fw.toUpperCase()}
              </th>
            ))}
          </tr>
        </thead>
        <tbody>
          {PIPELINES.map((pipeline) => (
            <tr key={pipeline}>
              <th
                scope="row"
                className={`${styles.rowHeader} ${pipeline === "vector" ? styles.rowHeaderVector : styles.rowHeaderGraph}`}
              >
                {PIPELINE_LABELS[pipeline]}
              </th>
              {FRAMEWORKS.map((fw, fwIdx) => {
                const fwScores = scores[fw as Framework];
                const pipelineScore = fwScores[pipeline];
                const oppositeScore = fwScores[pipeline === "vector" ? "graph" : "vector"];
                const metricKeys = FRAMEWORK_METRICS[fw] ?? RAGAS_METRICS;

                return (
                  <td
                    key={fw}
                    className={`${styles.cell} ${visible ? styles.cellIn : ""}`}
                    style={
                      {
                        animationDelay: `${(PIPELINES.indexOf(pipeline) * FRAMEWORKS.length + fwIdx) * 60}ms`,
                      } as CSSProperties
                    }
                  >
                    <div className={styles.cellContent}>
                      {metricKeys.map((metric) => {
                        const val = pipelineScore[metric];
                        const oppVal = oppositeScore[metric];
                        const vVal = pipeline === "vector" ? val : oppVal;
                        const gVal = pipeline === "vector" ? oppVal : val;
                        const winner =
                          pipeline === "vector"
                            ? isVectorWinner(metric, vVal, gVal)
                            : isGraphWinner(metric, vVal, gVal);

                        return (
                          <div key={metric} className={styles.metricRow}>
                            <MiniBarChart
                              value={normaliseForBar(metric, val)}
                              pipeline={pipeline}
                            />
                            <span
                              className={styles.metricLabel}
                              data-tooltip={METRIC_TOOLTIPS[metric]}
                            >
                              {METRIC_LABELS[metric]}
                            </span>
                            <span className={styles.metricValue}>
                              {formatScore(metric, val)}
                              {winner && <WinnerBadge />}
                            </span>
                          </div>
                        );
                      })}
                    </div>
                  </td>
                );
              })}
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}
