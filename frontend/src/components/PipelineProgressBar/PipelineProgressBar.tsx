import type { PipelineProgress } from "../../types";
import styles from "./PipelineProgressBar.module.css";

interface Props {
  progress: PipelineProgress;
  label: string;
}

export default function PipelineProgressBar({ progress, label }: Props) {
  return (
    <div className={styles.container}>
      <div className={styles.header}>
        <span className={styles.label}>{label}</span>
        <span className={styles.percent}>{progress.percentage}%</span>
      </div>
      <div className={styles.track}>
        <div
          className={`${styles.fill} ${
            progress.pipeline === "vector" ? styles.vector : styles.graph
          } ${progress.isShimmering ? styles.shimmering : ""}`}
          style={{ width: `${progress.percentage}%` }}
        />
      </div>
    </div>
  );
}
