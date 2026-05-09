import styles from "./ContextExpander.module.css";

interface Props {
  text: string;
  isExpanded: boolean;
}

export default function ContextExpander({ text, isExpanded }: Props) {
  return (
    <div className={isExpanded ? styles.open : styles.closed}>
      <pre className={styles.content}>{text}</pre>
    </div>
  );
}
