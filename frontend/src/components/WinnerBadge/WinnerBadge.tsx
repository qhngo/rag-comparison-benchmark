import styles from "./WinnerBadge.module.css";

export default function WinnerBadge() {
  return (
    <span className={styles.badge} title="Winner">
      <svg width="16" height="16" viewBox="0 0 16 16" aria-hidden="true">
        <polyline
          points="3,8 7,12 13,4"
          stroke="var(--green)"
          strokeWidth="2"
          fill="none"
          strokeLinecap="round"
          strokeLinejoin="round"
        />
      </svg>
    </span>
  );
}
