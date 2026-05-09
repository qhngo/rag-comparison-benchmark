import type { IngestionSummary } from "../../types";
import styles from "./IndexSummaryCard.module.css";

interface Props {
  summary: IngestionSummary;
}

export default function IndexSummaryCard({ summary }: Props) {
  return (
    <div className={styles.card}>
      <div className={`${styles.tile} ${styles.tileVector}`}>
        <span className={styles.value}>{summary.chunks}</span>
        <span className={styles.tileLabel}>Chunks</span>
      </div>
      <div className={`${styles.tile} ${styles.tileGraph}`}>
        <span className={styles.value}>{summary.entities}</span>
        <span className={styles.tileLabel}>Entities</span>
      </div>
      <div className={`${styles.tile} ${styles.tileGraph}`}>
        <span className={styles.value}>{summary.relations}</span>
        <span className={styles.tileLabel}>Relations</span>
      </div>
    </div>
  );
}
