import type { SessionHistoryEntry } from "../../types";
import styles from "./SessionHistoryTable.module.css";

interface Props {
  entries: SessionHistoryEntry[];
  onSelect: (entry: SessionHistoryEntry) => void;
}

function avgScore(entry: SessionHistoryEntry, framework: "ragas" | "deepeval", pipeline: "vector" | "graph"): number {
  const s = entry.scores[framework][pipeline];
  const values = [s.faithfulness, s.answerRelevancy, s.contextPrecision, s.contextRecall].filter(
    (value): value is number => value !== null
  );
  return values.length > 0 ? values.reduce((sum, value) => sum + value, 0) / values.length : 0;
}

function scoreClass(avg: number): string {
  if (avg >= 0.75) return styles.scoreHigh;
  if (avg < 0.5) return styles.scoreLow;
  return styles.scoreMid;
}

function truncate(text: string, max: number): string {
  return text.length > max ? text.slice(0, max) + "…" : text;
}

export default function SessionHistoryTable({ entries, onSelect }: Props) {
  if (entries.length === 0) {
    return <p className={styles.empty}>No sessions recorded yet.</p>;
  }

  return (
    <div className={styles.tableWrapper}>
      <table className={styles.table}>
        <thead>
          <tr>
            <th className={styles.th}>Question</th>
            <th className={styles.th}>Timestamp</th>
            <th className={styles.th}>Vector RAGAS</th>
            <th className={styles.th}>Vector DeepEval</th>
            <th className={styles.th}>Graph RAGAS</th>
            <th className={styles.th}>Graph DeepEval</th>
          </tr>
        </thead>
        <tbody>
          {entries.map((entry) => {
            const vRagas = avgScore(entry, "ragas", "vector");
            const vDeep = avgScore(entry, "deepeval", "vector");
            const gRagas = avgScore(entry, "ragas", "graph");
            const gDeep = avgScore(entry, "deepeval", "graph");

            return (
              <tr
                key={entry.id}
                className={styles.row}
                onClick={() => onSelect(entry)}
              >
                <td className={styles.td}>{truncate(entry.question, 80)}</td>
                <td className={`${styles.td} ${styles.timestamp}`}>
                  {new Date(entry.timestamp).toLocaleString()}
                </td>
                <td className={`${styles.td} ${styles.score} ${scoreClass(vRagas)}`}>
                  {vRagas.toFixed(2)}
                </td>
                <td className={`${styles.td} ${styles.score} ${scoreClass(vDeep)}`}>
                  {vDeep.toFixed(2)}
                </td>
                <td className={`${styles.td} ${styles.score} ${scoreClass(gRagas)}`}>
                  {gRagas.toFixed(2)}
                </td>
                <td className={`${styles.td} ${styles.score} ${scoreClass(gDeep)}`}>
                  {gDeep.toFixed(2)}
                </td>
              </tr>
            );
          })}
        </tbody>
      </table>
    </div>
  );
}
