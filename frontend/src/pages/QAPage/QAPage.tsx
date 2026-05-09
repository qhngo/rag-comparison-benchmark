import { useEffect, useMemo, useState } from "react";
import {
  deleteDocument,
  getKnowledgeBase,
  type KnowledgeBaseNode,
  type KnowledgeBaseRelation,
} from "../../api";
import styles from "./QAPage.module.css";

const VIEWBOX_WIDTH = 960;
const VIEWBOX_HEIGHT = 520;
const VISUAL_NODE_LIMIT = 80;

interface PositionedNode extends KnowledgeBaseNode {
  x: number;
  y: number;
  radius: number;
}

export default function QAPage() {
  const [documents, setDocuments] = useState<string[]>([]);
  const [nodes, setNodes] = useState<KnowledgeBaseNode[]>([]);
  const [relations, setRelations] = useState<KnowledgeBaseRelation[]>([]);
  const [selectedNodeId, setSelectedNodeId] = useState<string | null>(null);
  const [filterDoc, setFilterDoc] = useState<string | null>(null);
  const [isLoading, setIsLoading] = useState(true);
  const [deletingDocument, setDeletingDocument] = useState<string | null>(null);
  const [errorMessage, setErrorMessage] = useState<string | null>(null);

  useEffect(() => {
    void loadKnowledgeBase();
  }, []);

  async function loadKnowledgeBase() {
    setIsLoading(true);
    setErrorMessage(null);
    try {
      const result = await getKnowledgeBase();
      setDocuments(result.documents);
      setNodes(result.nodes);
      setRelations(result.relations);
      setSelectedNodeId(result.nodes[0]?.id ?? null);
      setFilterDoc(null);
    } catch (err) {
      setErrorMessage(err instanceof Error ? err.message : String(err));
    } finally {
      setIsLoading(false);
    }
  }

  async function handleDeleteDocument(document: string) {
    const confirmed = window.confirm(
      `Delete ${document} and remove its indexed knowledge base data?`
    );
    if (!confirmed) return;

    setDeletingDocument(document);
    setErrorMessage(null);
    try {
      await deleteDocument(document);
      await loadKnowledgeBase();
    } catch (err) {
      setErrorMessage(err instanceof Error ? err.message : String(err));
    } finally {
      setDeletingDocument(null);
    }
  }

  const selectedNode = nodes.find((node) => node.id === selectedNodeId) ?? null;
  const entityTypes = useMemo(
    () => Array.from(new Set(nodes.map((node) => node.type))).sort(),
    [nodes]
  );

  const filteredNodes = useMemo(
    () => filterDoc === null ? nodes : nodes.filter((n) => n.source_files.includes(filterDoc)),
    [nodes, filterDoc]
  );
  const filteredNodeIds = useMemo(
    () => new Set(filteredNodes.map((n) => n.id)),
    [filteredNodes]
  );
  const filteredRelations = useMemo(
    () => relations.filter(
      (r) =>
        filteredNodeIds.has(r.source) &&
        filteredNodeIds.has(r.target) &&
        (filterDoc === null || r.source_files.includes(filterDoc))
    ),
    [relations, filteredNodeIds, filterDoc]
  );

  return (
    <div className={styles.page}>
      <div className={styles.headerRow}>
        <div>
          <h1 className={styles.heading}>Knowledge Base</h1>
          <p className={styles.context}>
            {nodes.length > 0
              ? `${nodes.length} entities and ${relations.length} relations extracted from ${documents.length} document${documents.length === 1 ? "" : "s"}.`
              : "Knowledge base data will appear after document ingestion."}
          </p>
        </div>
        <button
          type="button"
          className={styles.refreshBtn}
          onClick={loadKnowledgeBase}
          disabled={isLoading}
        >
          {isLoading ? "Loading..." : "Refresh"}
        </button>
      </div>

      {errorMessage && <p className={styles.error}>{errorMessage}</p>}

      <div className={styles.summaryGrid}>
        <div className={styles.summaryTile}>
          <span className={styles.summaryValue}>{documents.length}</span>
          <span className={styles.summaryLabel}>Documents</span>
        </div>
        <div className={styles.summaryTile}>
          <span className={styles.summaryValue}>{filteredNodes.length}</span>
          <span className={styles.summaryLabel}>Entities</span>
        </div>
        <div className={styles.summaryTile}>
          <span className={styles.summaryValue}>{filteredRelations.length}</span>
          <span className={styles.summaryLabel}>Relations</span>
        </div>
        <div className={styles.summaryTile}>
          <span className={styles.summaryValue}>{entityTypes.length}</span>
          <span className={styles.summaryLabel}>Types</span>
        </div>
      </div>

      {documents.length > 1 && (
        <div className={styles.filterRow}>
          <span className={styles.filterLabel}>Filter by document:</span>
          <div className={styles.filterPills}>
            <button
              type="button"
              className={`${styles.filterPill} ${filterDoc === null ? styles.filterPillActive : ""}`}
              onClick={() => setFilterDoc(null)}
            >
              All
            </button>
            {documents.map((doc) => (
              <button
                key={doc}
                type="button"
                className={`${styles.filterPill} ${filterDoc === doc ? styles.filterPillActive : ""}`}
                onClick={() => setFilterDoc(filterDoc === doc ? null : doc)}
              >
                {doc}
              </button>
            ))}
          </div>
        </div>
      )}

      <section className={styles.section}>
        <h2 className={styles.subheading}>Graph View</h2>
        <KnowledgeGraph
          nodes={filteredNodes}
          relations={filteredRelations}
          selectedNodeId={selectedNodeId}
          onSelectNode={setSelectedNodeId}
        />
      </section>

      <section className={styles.detailGrid}>
        <div className={styles.section}>
          <h2 className={styles.subheading}>Selected Entity</h2>
          {selectedNode ? (
            <div className={styles.entityPanel}>
              <div className={styles.entityHeader}>
                <span className={styles.entityName}>{selectedNode.label}</span>
                <span className={styles.entityType}>{selectedNode.type}</span>
              </div>
              <p className={styles.entityDescription}>
                {selectedNode.description || "No description captured."}
              </p>
              <div className={styles.entityMeta}>
                <span className={styles.degreeText}>Degree: {selectedNode.degree}</span>
                {selectedNode.source_files.length > 0 && (
                  <div className={styles.sourceTags}>
                    {selectedNode.source_files.map((f) => (
                      <span key={f} className={styles.sourceTag}>{f}</span>
                    ))}
                  </div>
                )}
              </div>
            </div>
          ) : (
            <p className={styles.empty}>No entity selected.</p>
          )}
        </div>

        <div className={styles.section}>
          <h2 className={styles.subheading}>Documents Uploaded</h2>
          {documents.length > 0 ? (
            <ul className={styles.documentList}>
              {documents.map((document) => (
                <li key={document} className={styles.documentItem}>
                  <span className={styles.documentName}>{document}</span>
                  <button
                    type="button"
                    className={styles.deleteBtn}
                    onClick={() => void handleDeleteDocument(document)}
                    disabled={deletingDocument === document}
                    title={`Delete ${document}`}
                  >
                    {deletingDocument === document ? "Deleting..." : "Delete"}
                  </button>
                </li>
              ))}
            </ul>
          ) : (
            <p className={styles.empty}>No documents recorded yet.</p>
          )}
        </div>
      </section>

      <section className={styles.section}>
        <h2 className={styles.subheading}>Entities</h2>
        <div className={styles.tableWrapper}>
          <table className={styles.dataTable}>
            <thead>
              <tr>
                <th>Name</th>
                <th>Type</th>
                <th>Degree</th>
                <th>Sources</th>
                <th>Description</th>
              </tr>
            </thead>
            <tbody>
              {filteredNodes.length > 0 ? (
                filteredNodes.map((node) => (
                  <tr
                    key={node.id}
                    className={node.id === selectedNodeId ? styles.selectedRow : ""}
                    onClick={() => setSelectedNodeId(node.id)}
                  >
                    <td>{node.label}</td>
                    <td>{node.type}</td>
                    <td>{node.degree}</td>
                    <td>
                      <div className={styles.sourceTags}>
                        {node.source_files.map((f) => (
                          <span key={f} className={styles.sourceTag}>{f}</span>
                        ))}
                      </div>
                    </td>
                    <td>{node.description}</td>
                  </tr>
                ))
              ) : (
                <tr>
                  <td colSpan={5} className={styles.emptyCell}>
                    No entities available.
                  </td>
                </tr>
              )}
            </tbody>
          </table>
        </div>
      </section>

      <section className={styles.section}>
        <h2 className={styles.subheading}>Relations</h2>
        <div className={styles.tableWrapper}>
          <table className={styles.dataTable}>
            <thead>
              <tr>
                <th>Source</th>
                <th>Relation</th>
                <th>Target</th>
                <th>Documents</th>
              </tr>
            </thead>
            <tbody>
              {filteredRelations.length > 0 ? (
                filteredRelations.map((relation) => (
                  <tr key={relation.id}>
                    <td>{relation.source}</td>
                    <td>{relation.predicate}</td>
                    <td>{relation.target}</td>
                    <td>
                      <div className={styles.sourceTags}>
                        {relation.source_files.map((f) => (
                          <span key={f} className={styles.sourceTag}>{f}</span>
                        ))}
                      </div>
                    </td>
                  </tr>
                ))
              ) : (
                <tr>
                  <td colSpan={4} className={styles.emptyCell}>
                    No relations available.
                  </td>
                </tr>
              )}
            </tbody>
          </table>
        </div>
      </section>
    </div>
  );
}

function KnowledgeGraph({
  nodes,
  relations,
  selectedNodeId,
  onSelectNode,
}: {
  nodes: KnowledgeBaseNode[];
  relations: KnowledgeBaseRelation[];
  selectedNodeId: string | null;
  onSelectNode: (nodeId: string) => void;
}) {
  const positionedNodes = useMemo(() => positionNodes(nodes), [nodes]);
  const nodeMap = useMemo(
    () => new Map(positionedNodes.map((node) => [node.id, node])),
    [positionedNodes]
  );
  const visibleNodeIds = useMemo(
    () => new Set(positionedNodes.map((node) => node.id)),
    [positionedNodes]
  );
  const visibleRelations = relations.filter(
    (relation) => visibleNodeIds.has(relation.source) && visibleNodeIds.has(relation.target)
  );

  if (nodes.length === 0) {
    return (
      <div className={styles.graphEmpty}>
        <p className={styles.empty}>No graph data available.</p>
      </div>
    );
  }

  return (
    <div className={styles.graphFrame}>
      <svg
        className={styles.graphSvg}
        viewBox={`0 0 ${VIEWBOX_WIDTH} ${VIEWBOX_HEIGHT}`}
        role="img"
        aria-label="Knowledge base entity graph"
      >
        {visibleRelations.map((relation) => {
          const source = nodeMap.get(relation.source);
          const target = nodeMap.get(relation.target);
          if (!source || !target) return null;

          return (
            <g key={relation.id}>
              <line
                className={styles.edge}
                x1={source.x}
                y1={source.y}
                x2={target.x}
                y2={target.y}
              />
              <text
                className={styles.edgeLabel}
                x={(source.x + target.x) / 2}
                y={(source.y + target.y) / 2}
              >
                {truncate(relation.predicate, 18)}
              </text>
            </g>
          );
        })}
        {positionedNodes.map((node) => (
          <g
            key={node.id}
            className={styles.nodeGroup}
            onClick={() => onSelectNode(node.id)}
            role="button"
            tabIndex={0}
            onKeyDown={(event) => {
              if (event.key === "Enter" || event.key === " ") onSelectNode(node.id);
            }}
          >
            <circle
              className={`${styles.nodeCircle} ${node.id === selectedNodeId ? styles.nodeSelected : ""}`}
              cx={node.x}
              cy={node.y}
              r={node.radius}
              style={{ fill: colorForType(node.type) }}
            />
            <text className={styles.nodeLabel} x={node.x} y={node.y + node.radius + 14}>
              {truncate(node.label, 20)}
            </text>
          </g>
        ))}
      </svg>
      {nodes.length > VISUAL_NODE_LIMIT && (
        <p className={styles.limitNote}>
          Showing the {VISUAL_NODE_LIMIT} most connected entities in the graph view.
        </p>
      )}
    </div>
  );
}

function positionNodes(nodes: KnowledgeBaseNode[]): PositionedNode[] {
  const visible = nodes.slice(0, VISUAL_NODE_LIMIT);
  if (visible.length === 0) return [];

  const centerX = VIEWBOX_WIDTH / 2;
  const centerY = VIEWBOX_HEIGHT / 2;
  const ringRadius = Math.min(VIEWBOX_WIDTH, VIEWBOX_HEIGHT) * 0.36;
  const maxDegree = Math.max(...visible.map((node) => node.degree), 1);

  return visible.map((node, index) => {
    const angle = (Math.PI * 2 * index) / visible.length - Math.PI / 2;
    const radiusOffset = 1 - (node.degree / maxDegree) * 0.28;
    const radial = ringRadius * radiusOffset;
    return {
      ...node,
      x: centerX + Math.cos(angle) * radial,
      y: centerY + Math.sin(angle) * radial,
      radius: 8 + (node.degree / maxDegree) * 12,
    };
  });
}

function colorForType(type: string): string {
  const palette = ["#1d4ed8", "#15803d", "#b45309", "#7c3aed", "#be123c", "#0f766e"];
  let hash = 0;
  for (const char of type) hash = (hash + char.charCodeAt(0)) % palette.length;
  return palette[hash];
}

function truncate(value: string, maxLength: number): string {
  if (value.length <= maxLength) return value;
  return `${value.slice(0, maxLength - 1)}...`;
}
