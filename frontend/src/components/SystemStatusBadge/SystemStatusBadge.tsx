import type { SystemStatus } from "../../types";
import styles from "./SystemStatusBadge.module.css";

interface Props {
  status: SystemStatus;
}

export default function SystemStatusBadge({ status }: Props) {
  const isReady = status === "ready";
  const isBusy = status === "checking" || status === "indexing";

  return (
    <span className={styles.badge}>
      <span
        className={`${styles.dot} ${
          isReady ? styles.dotReady : isBusy ? styles.dotPulse : styles.dotOffline
        }`}
      />
      <span className={styles.label}>{labelForStatus(status)}</span>
    </span>
  );
}

function labelForStatus(status: SystemStatus): string {
  switch (status) {
    case "ready":
      return "System Ready";
    case "indexing":
      return "Indexing...";
    case "idle":
      return "Waiting for Upload";
    case "error":
      return "Backend Error";
    case "offline":
      return "Backend Offline";
    case "checking":
    default:
      return "Checking Backend...";
  }
}
