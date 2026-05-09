import { useState } from "react";
import type { PipelineId } from "../../types";
import ContextExpander from "../ContextExpander/ContextExpander";
import styles from "./AnswerCard.module.css";

interface Props {
  pipeline: PipelineId;
  answer: string;
  latencyMs: number;
  context: string;
}

export default function AnswerCard({ pipeline, answer, latencyMs, context }: Props) {
  const [isExpanded, setIsExpanded] = useState(false);

  const label = pipeline === "vector" ? "Vector Index" : "Knowledge Graph";
  const expanderLabel = pipeline === "vector" ? "Show Context" : "Show Subgraph";

  return (
    <div className={`${styles.card} ${styles.cardIn} ${pipeline === "vector" ? styles.vector : styles.graph}`}>
      <div className={styles.stripe} />
      <div className={styles.header}>
        <span className={styles.pipelineLabel}>{label}</span>
        <span className={styles.latencyChip}>{latencyMs} ms</span>
      </div>
      <div className={styles.body}>
        <p className={styles.answer}>{answer}</p>
      </div>
      <div className={styles.expanderRow}>
        <button
          type="button"
          className={styles.expanderBtn}
          onClick={() => setIsExpanded((v) => !v)}
          aria-expanded={isExpanded}
        >
          {expanderLabel}
          <svg
            className={`${styles.chevron} ${isExpanded ? styles.chevronOpen : ""}`}
            width="14"
            height="14"
            viewBox="0 0 14 14"
            fill="none"
            aria-hidden="true"
          >
            <polyline
              points="2,5 7,10 12,5"
              stroke="currentColor"
              strokeWidth="1.5"
              strokeLinecap="round"
              strokeLinejoin="round"
              fill="none"
            />
          </svg>
        </button>
      </div>
      <ContextExpander text={context} isExpanded={isExpanded} />
    </div>
  );
}
