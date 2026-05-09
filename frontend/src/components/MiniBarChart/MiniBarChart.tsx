import type { PipelineId } from "../../types";
import styles from "./MiniBarChart.module.css";

interface Props {
  value: number;
  pipeline: PipelineId;
}

export default function MiniBarChart({ value, pipeline }: Props) {
  const fillPercent = Math.round(Math.max(0, Math.min(1, value)) * 100);

  return (
    <div className={styles.track}>
      <div
        className={`${styles.fill} ${pipeline === "vector" ? styles.vector : styles.graph}`}
        style={{ width: `${fillPercent}%` }}
      />
    </div>
  );
}
