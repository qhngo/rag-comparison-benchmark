import { useRef, useState } from "react";
import styles from "./DropZone.module.css";

interface Props {
  onFilesAccepted: (files: File[]) => void;
  onInvalidFiles?: () => void;
  errorMessage?: string;
  accept?: string;
  multiple?: boolean;
  validateFile?: (file: File) => boolean;
  hint?: string;
}

const DEFAULT_PDF_VALIDATE = (f: File) => f.type === "application/pdf";

export default function DropZone({
  onFilesAccepted,
  onInvalidFiles,
  errorMessage,
  accept = ".pdf",
  multiple = true,
  validateFile = DEFAULT_PDF_VALIDATE,
  hint = "Drag & drop PDF files here or",
}: Props) {
  const [isDragOver, setIsDragOver] = useState(false);
  const inputRef = useRef<HTMLInputElement>(null);

  function processFiles(raw: File[]) {
    const valid = raw.filter(validateFile);
    if (raw.length > valid.length) onInvalidFiles?.();
    if (valid.length > 0) onFilesAccepted(valid);
  }

  return (
    <div
      className={`${styles.zone} ${isDragOver ? styles.active : ""}`}
      onDragOver={(e) => { e.preventDefault(); setIsDragOver(true); }}
      onDragEnter={(e) => { e.preventDefault(); setIsDragOver(true); }}
      onDragLeave={() => setIsDragOver(false)}
      onDrop={(e) => { e.preventDefault(); setIsDragOver(false); processFiles(Array.from(e.dataTransfer.files)); }}
    >
      <svg className={styles.icon} viewBox="0 0 48 48" fill="none" aria-hidden="true">
        <path
          d="M24 32V16M24 16L18 22M24 16L30 22"
          stroke="currentColor"
          strokeWidth="2"
          strokeLinecap="round"
          strokeLinejoin="round"
        />
        <path
          d="M8 32v4a4 4 0 004 4h24a4 4 0 004-4v-4"
          stroke="currentColor"
          strokeWidth="2"
          strokeLinecap="round"
        />
      </svg>
      <p className={styles.text}>{hint}</p>
      <button
        type="button"
        className={styles.browse}
        onClick={() => inputRef.current?.click()}
      >
        Browse Files
      </button>
      <input
        ref={inputRef}
        type="file"
        accept={accept}
        multiple={multiple}
        className={styles.hiddenInput}
        onChange={(e) => { processFiles(Array.from(e.target.files ?? [])); e.target.value = ""; }}
      />
      {errorMessage && <p className={styles.error}>{errorMessage}</p>}
    </div>
  );
}
