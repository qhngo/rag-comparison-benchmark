import type { FileEntry } from "../../types";
import styles from "./FileRow.module.css";

interface Props {
  entry: FileEntry;
}

export default function FileRow({ entry }: Props) {
  const sizeMb = (entry.sizeBytes / 1_048_576).toFixed(1);

  return (
    <div className={styles.row}>
      <div className={styles.left}>
        <span className={styles.pdfBadge}>PDF</span>
        <span className={styles.name}>{entry.name}</span>
        <span className={styles.size}>{sizeMb} MB</span>
      </div>
      <div className={styles.right}>
        {entry.status === "indexing" ? (
          <span className={`${styles.statusBadge} ${styles.indexing}`}>
            <span className={styles.dot} />
            Indexing…
          </span>
        ) : (
          <span className={`${styles.statusBadge} ${styles.ready}`}>
            <span className={styles.dot} />
            Ready
          </span>
        )}
      </div>
    </div>
  );
}
