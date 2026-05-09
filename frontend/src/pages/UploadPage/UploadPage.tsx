import { useRef, useState } from "react";
import type { GroundTruthPair, PipelineProgress, SystemStatus } from "../../types";
import { cancelUpload, getIngestStatus, uploadPdfs } from "../../api";
import { POLLING_INTERVAL_MS } from "../../constants";
import { mockIngestionSummary } from "../../mock/mockData";
import IndexSummaryCard from "../../components/IndexSummaryCard/IndexSummaryCard";
import PipelineProgressBar from "../../components/PipelineProgressBar/PipelineProgressBar";
import styles from "./UploadPage.module.css";

// ---------------------------------------------------------------------------
// Types
// ---------------------------------------------------------------------------

type PairStatus = "pending" | "indexing" | "done" | "error";

interface UploadPair {
  id: string;
  pdfFiles: File[];
  qaFile: File | null;
  groundTruth: GroundTruthPair[] | null;
  qaError?: string;
  status: PairStatus;
  errorMessage?: string;
}

function makePair(): UploadPair {
  return { id: crypto.randomUUID(), pdfFiles: [], qaFile: null, groundTruth: null, status: "pending" };
}

function sleep(ms: number) {
  return new Promise<void>((resolve) => setTimeout(resolve, ms));
}

// ---------------------------------------------------------------------------
// Page
// ---------------------------------------------------------------------------

interface Props {
  onStatusChange: (status: SystemStatus) => void;
}

export default function UploadPage({ onStatusChange }: Props) {
  const [pairs, setPairs] = useState<UploadPair[]>([makePair()]);
  const [isIndexing, setIsIndexing] = useState(false);
  const [isCancelling, setIsCancelling] = useState(false);
  const [ingestMessage, setIngestMessage] = useState<string | null>(null);
  const [ingestStage, setIngestStage] = useState<string | null>(null);
  const [ingestProgress, setIngestProgress] = useState(0);
  const [vectorProgress, setVectorProgress] = useState<PipelineProgress>({ pipeline: "vector", percentage: 0, isShimmering: false });
  const [graphProgress, setGraphProgress] = useState<PipelineProgress>({ pipeline: "graph", percentage: 0, isShimmering: false });
  const [summary, setSummary] = useState<typeof mockIngestionSummary | null>(null);
  const cancelRef = useRef(false);

  function updatePair(id: string, patch: Partial<UploadPair>) {
    setPairs((prev) => prev.map((p) => (p.id === id ? { ...p, ...patch } : p)));
  }

  function handleAddPair() {
    setPairs((prev) => [...prev, makePair()]);
  }

  function handleRemovePair(id: string) {
    setPairs((prev) => (prev.length > 1 ? prev.filter((p) => p.id !== id) : prev));
  }

  function handlePdfAccepted(id: string, files: File[]) {
    updatePair(id, { pdfFiles: files, status: "pending", errorMessage: undefined });
  }

  function handleQaAccepted(id: string, files: File[]) {
    if (files.length === 0) {
      updatePair(id, { qaFile: null, groundTruth: null, qaError: undefined });
      return;
    }
    const file = files[0];
    const reader = new FileReader();
    reader.onload = (e) => {
      try {
        const raw = JSON.parse(e.target?.result as string);
        if (!Array.isArray(raw)) throw new Error("JSON root must be an array");
        const gtPairs: GroundTruthPair[] = raw.map((item: unknown, idx: number) => {
          if (
            typeof item !== "object" ||
            item === null ||
            !("question" in item) ||
            !("ground_truth" in item)
          ) throw new Error(`Item ${idx} missing "question" or "ground_truth"`);
          return item as GroundTruthPair;
        });
        updatePair(id, { qaFile: file, groundTruth: gtPairs, qaError: undefined, status: "pending" });
      } catch (err) {
        updatePair(id, {
          qaFile: null,
          groundTruth: null,
          qaError: `Invalid JSON: ${err instanceof Error ? err.message : String(err)}`,
        });
      }
    };
    reader.readAsText(file);
  }

  async function handleStartIndexing() {
    const validPairs = pairs.filter((p) => p.pdfFiles.length > 0 && p.groundTruth !== null);
    if (validPairs.length === 0) return;

    setIsIndexing(true);
    cancelRef.current = false;
    setSummary(null);
    onStatusChange("indexing");

    // Reset statuses
    setPairs((prev) =>
      prev.map((p) =>
        validPairs.some((vp) => vp.id === p.id) ? { ...p, status: "pending", errorMessage: undefined } : p
      )
    );

    let hadError = false;

    for (const pair of validPairs) {
      if (cancelRef.current) break;

      updatePair(pair.id, { status: "indexing" });
      setIngestMessage(`Uploading ${pair.pdfFiles.map((f) => f.name).join(", ")}…`);
      setIngestStage("queued");
      setIngestProgress(0);
      setVectorProgress({ pipeline: "vector", percentage: 0, isShimmering: true });
      setGraphProgress({ pipeline: "graph", percentage: 0, isShimmering: true });

      try {
        await uploadPdfs(pair.pdfFiles, pair.qaFile!);

        while (true) {
          if (cancelRef.current) break;
          await sleep(POLLING_INTERVAL_MS);
          const status = await getIngestStatus();
          setIngestMessage(status.message);
          setIngestStage(status.stage ?? status.status);
          setIngestProgress(status.progress_percent ?? 0);

          const pct = status.progress_percent ?? 0;
          const done = status.status === "ready";
          setVectorProgress((prev) => ({
            pipeline: "vector",
            percentage: Math.min(Math.max(prev.percentage + 5, pct), done ? 100 : 90),
            isShimmering: !done,
          }));
          setGraphProgress((prev) => ({
            pipeline: "graph",
            percentage: Math.min(Math.max(prev.percentage + 5, pct), done ? 100 : 90),
            isShimmering: !done,
          }));

          if (status.status === "ready") { updatePair(pair.id, { status: "done" }); break; }
          if (status.status === "error") throw new Error(status.message);
        }

        if (cancelRef.current) { updatePair(pair.id, { status: "pending" }); break; }
      } catch (err) {
        hadError = true;
        updatePair(pair.id, {
          status: "error",
          errorMessage: err instanceof Error ? err.message : String(err),
        });
      }
    }

    setIsIndexing(false);
    setIsCancelling(false);
    setVectorProgress((prev) => ({ ...prev, isShimmering: false }));
    setGraphProgress((prev) => ({ ...prev, isShimmering: false }));
    onStatusChange(hadError ? "error" : "ready");
    setSummary(mockIngestionSummary);
  }

  async function handleCancel() {
    if (!isIndexing || isCancelling) return;
    setIsCancelling(true);
    cancelRef.current = true;
    try { await cancelUpload(); } catch { /* best-effort */ }
  }

  const validCount = pairs.filter((p) => p.pdfFiles.length > 0 && p.groundTruth !== null).length;
  const doneCount = pairs.filter((p) => p.status === "done").length;

  return (
    <div className={styles.page}>
      <h1 className={styles.heading}>Upload Documents</h1>
      <p className={styles.subheading}>
        Each row pairs PDF files with a Q&amp;A ground truth JSON. Pairs are indexed sequentially.
      </p>

      <div className={styles.grid}>
        <div className={styles.gridHeader}>
          <span />
          <span className={styles.colLabel}>PDF Documents</span>
          <span className={styles.colLabel}>Q&amp;A Ground Truth</span>
          <span />
        </div>

        {pairs.map((pair, idx) => (
          <PairRow
            key={pair.id}
            pair={pair}
            index={idx}
            disabled={isIndexing}
            canRemove={pairs.length > 1}
            onPdfAccepted={(files) => handlePdfAccepted(pair.id, files)}
            onPdfClear={() => updatePair(pair.id, { pdfFiles: [], status: "pending", errorMessage: undefined })}
            onQaAccepted={(files) => handleQaAccepted(pair.id, files)}
            onQaClear={() => updatePair(pair.id, { qaFile: null, groundTruth: null, qaError: undefined, status: "pending" })}
            onRemove={() => handleRemovePair(pair.id)}
          />
        ))}
      </div>

      <div className={styles.actionRow}>
        <button type="button" className={styles.addBtn} onClick={handleAddPair} disabled={isIndexing}>
          + Add Pair
        </button>
        <button
          type="button"
          className={styles.indexBtn}
          onClick={() => void handleStartIndexing()}
          disabled={validCount === 0 || isIndexing}
        >
          {isIndexing
            ? `Indexing… (${doneCount}/${validCount})`
            : `Start Indexing${validCount > 0 ? ` (${validCount} pair${validCount !== 1 ? "s" : ""})` : ""}`}
        </button>
        {isIndexing && (
          <button
            type="button"
            className={styles.cancelBtn}
            onClick={() => void handleCancel()}
            disabled={isCancelling}
          >
            {isCancelling ? "Cancelling…" : "Cancel"}
          </button>
        )}
      </div>

      {isIndexing && (
        <div className={styles.progress}>
          <div className={styles.stagePanel}>
            <div className={styles.stageHeader}>
              <span className={styles.stageLabel}>Current stage</span>
              <span className={styles.stageValue}>{formatStage(ingestStage)}</span>
              <span className={styles.stagePercent}>{Math.round(ingestProgress)}%</span>
            </div>
            <div className={styles.stageTrack}>
              <div className={styles.stageFill} style={{ width: `${Math.min(100, Math.max(0, ingestProgress))}%` }} />
            </div>
            {ingestMessage && <p className={styles.ingestMessage}>{ingestMessage}</p>}
          </div>
          <PipelineProgressBar progress={vectorProgress} label="Vector Index" />
          <PipelineProgressBar progress={graphProgress} label="Knowledge Graph" />
        </div>
      )}

      {summary && <IndexSummaryCard summary={summary} />}
    </div>
  );
}

// ---------------------------------------------------------------------------
// PairRow
// ---------------------------------------------------------------------------

interface PairRowProps {
  pair: UploadPair;
  index: number;
  disabled: boolean;
  canRemove: boolean;
  onPdfAccepted: (files: File[]) => void;
  onPdfClear: () => void;
  onQaAccepted: (files: File[]) => void;
  onQaClear: () => void;
  onRemove: () => void;
}

function PairRow({ pair, index, disabled, canRemove, onPdfAccepted, onPdfClear, onQaAccepted, onQaClear, onRemove }: PairRowProps) {
  const rowClass = [
    styles.pairRow,
    pair.status === "indexing" ? styles.rowIndexing : "",
    pair.status === "done" ? styles.rowDone : "",
    pair.status === "error" ? styles.rowError : "",
  ].filter(Boolean).join(" ");

  return (
    <div className={rowClass}>
      <div className={styles.pairMeta}>
        <span className={styles.pairNum}>{index + 1}</span>
        <StatusDot status={pair.status} />
      </div>

      <div className={styles.pairCell}>
        {pair.pdfFiles.length > 0 ? (
          <FileChip
            label={pair.pdfFiles.length === 1 ? pair.pdfFiles[0].name : `${pair.pdfFiles[0].name} +${pair.pdfFiles.length - 1} more`}
            onClear={onPdfClear}
            disabled={disabled}
          />
        ) : (
          <MiniDropZone
            accept=".pdf"
            multiple
            validate={(f) => f.type === "application/pdf"}
            placeholder="Drop PDFs or"
            onAccepted={onPdfAccepted}
            disabled={disabled}
          />
        )}
      </div>

      <div className={styles.pairCell}>
        {pair.qaFile ? (
          <FileChip
            label={`${pair.qaFile.name}${pair.groundTruth ? ` · ${pair.groundTruth.length} pairs` : ""}`}
            onClear={onQaClear}
            disabled={disabled}
          />
        ) : (
          <MiniDropZone
            accept=".json"
            multiple={false}
            validate={(f) => f.name.toLowerCase().endsWith(".json")}
            placeholder="Drop JSON or"
            onAccepted={onQaAccepted}
            disabled={disabled}
            error={pair.qaError}
          />
        )}
        {pair.errorMessage && <p className={styles.pairError}>{pair.errorMessage}</p>}
      </div>

      <button
        type="button"
        className={styles.removeBtn}
        onClick={onRemove}
        disabled={disabled || !canRemove}
        title="Remove pair"
        aria-label="Remove pair"
      >
        ×
      </button>
    </div>
  );
}

// ---------------------------------------------------------------------------
// StatusDot
// ---------------------------------------------------------------------------

function StatusDot({ status }: { status: PairStatus }) {
  const cls = {
    pending: styles.dotPending,
    indexing: styles.dotIndexing,
    done: styles.dotDone,
    error: styles.dotError,
  }[status];
  return <span className={`${styles.dot} ${cls}`} title={status} />;
}

// ---------------------------------------------------------------------------
// MiniDropZone
// ---------------------------------------------------------------------------

interface MiniDropZoneProps {
  accept: string;
  multiple: boolean;
  validate: (f: File) => boolean;
  placeholder: string;
  onAccepted: (files: File[]) => void;
  disabled?: boolean;
  error?: string;
}

function MiniDropZone({ accept, multiple, validate, placeholder, onAccepted, disabled, error }: MiniDropZoneProps) {
  const [isDragOver, setIsDragOver] = useState(false);
  const inputRef = useRef<HTMLInputElement>(null);

  function process(raw: File[]) {
    const valid = raw.filter(validate);
    if (valid.length > 0) onAccepted(valid);
  }

  return (
    <div
      className={[styles.miniDrop, isDragOver ? styles.miniDropOver : "", disabled ? styles.miniDropDisabled : ""].filter(Boolean).join(" ")}
      onDragOver={(e) => { if (!disabled) { e.preventDefault(); setIsDragOver(true); } }}
      onDragEnter={(e) => { if (!disabled) { e.preventDefault(); setIsDragOver(true); } }}
      onDragLeave={() => setIsDragOver(false)}
      onDrop={(e) => { e.preventDefault(); setIsDragOver(false); if (!disabled) process(Array.from(e.dataTransfer.files)); }}
    >
      <span className={styles.miniDropText}>{placeholder}</span>
      <button
        type="button"
        className={styles.miniDropBtn}
        onClick={() => inputRef.current?.click()}
        disabled={disabled}
      >
        Browse
      </button>
      <input
        ref={inputRef}
        type="file"
        accept={accept}
        multiple={multiple}
        className={styles.hiddenInput}
        onChange={(e) => { process(Array.from(e.target.files ?? [])); e.target.value = ""; }}
        disabled={disabled}
      />
      {error && <span className={styles.miniDropError}>{error}</span>}
    </div>
  );
}

// ---------------------------------------------------------------------------
// FileChip
// ---------------------------------------------------------------------------

function FileChip({ label, onClear, disabled }: { label: string; onClear: () => void; disabled?: boolean }) {
  return (
    <div className={styles.fileChip}>
      <svg className={styles.fileChipIcon} viewBox="0 0 16 16" fill="none" aria-hidden="true">
        <path d="M9 2H4a1 1 0 00-1 1v10a1 1 0 001 1h8a1 1 0 001-1V6L9 2z" stroke="currentColor" strokeWidth="1.2" strokeLinejoin="round" />
        <path d="M9 2v4h4" stroke="currentColor" strokeWidth="1.2" strokeLinejoin="round" />
      </svg>
      <span className={styles.fileChipLabel}>{label}</span>
      {!disabled && (
        <button type="button" className={styles.fileChipClear} onClick={onClear} title="Remove" aria-label="Remove file">
          ×
        </button>
      )}
    </div>
  );
}

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

function formatStage(stage: string | null): string {
  switch (stage) {
    case "queued": return "Queued";
    case "extracting_text": return "Extracting PDF Text";
    case "text_extracted": return "Text Extracted";
    case "building_indexes": return "Building Indexes";
    case "file_indexed": return "File Indexed";
    case "ready": return "Ready";
    case "error": return "Error";
    default: return "Preparing";
  }
}
