import type { GroundTruthPair } from "../../types";
import styles from "./QAPairPreview.module.css";

interface Props {
  pairs: GroundTruthPair[];
}

export default function QAPairPreview({ pairs }: Props) {
  return (
    <div className={styles.container}>
      <div className={styles.header}>
        <span className={styles.title}>Q&amp;A Ground Truth</span>
        <span className={styles.count}>{pairs.length} pair{pairs.length !== 1 ? "s" : ""}</span>
      </div>
      <ol className={styles.list}>
        {pairs.map((pair, i) => (
          <li key={i} className={styles.item}>
            <p className={styles.question}>{pair.question}</p>
            <p className={styles.answer}>{pair.ground_truth}</p>
          </li>
        ))}
      </ol>
    </div>
  );
}
