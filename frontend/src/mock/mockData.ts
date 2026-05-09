import type {
  FileEntry,
  GroundTruthPair,
  IngestionSummary,
  PipelineProgress,
  QueryResult,
  SessionHistoryEntry,
  SessionScores,
} from "../types";

export const mockFileEntries: FileEntry[] = [
  { id: "f1", name: "annual-report-2024.pdf", sizeBytes: 3_145_728, status: "ready" },
  { id: "f2", name: "technical-whitepaper.pdf", sizeBytes: 1_572_864, status: "indexing" },
];

export const mockVectorProgress: PipelineProgress = {
  pipeline: "vector",
  percentage: 67,
  isShimmering: true,
};

export const mockGraphProgress: PipelineProgress = {
  pipeline: "graph",
  percentage: 42,
  isShimmering: true,
};

export const mockIngestionSummary: IngestionSummary = {
  chunks: 248,
  entities: 63,
  relations: 91,
};

export const mockQueryResult: QueryResult = {
  vectorAnswer:
    "Based on the retrieved document chunks, the company reported a 23% increase in revenue for fiscal year 2024, driven primarily by growth in the cloud services segment. Operating margins improved to 18.4% compared to 15.2% the previous year, reflecting operational efficiency gains.",
  graphAnswer:
    "The knowledge graph reveals that Company A (entity) is connected to Revenue Growth (relation: reported) → 23% increase (value), and also links to Cloud Services (relation: primary driver) → Q3 2024 expansion. The CEO entity is connected to the Board of Directors through the reports_to relation.",
  vectorLatencyMs: 312,
  graphLatencyMs: 520,
  vectorContext:
    "Page 4: Revenue for FY2024 reached $4.2B, up 23% year-over-year...\n\n---\n\nPage 7: Cloud services segment contributed 61% of total revenue, growing at 38% annually...\n\n---\n\nPage 12: Operating expenses were tightly controlled, resulting in margin expansion to 18.4%.",
  graphContext:
    "[Company A]: A publicly traded technology company founded in 2008.\n[Revenue Growth]: Annual percentage increase in total revenue.\n[Cloud Services]: Primary business segment offering SaaS and IaaS products.\n\nCompany A --[reported]--> Revenue Growth\nRevenue Growth --[value]--> 23% YoY\nCompany A --[primary driver]--> Cloud Services\nCloud Services --[percentage of revenue]--> 61%",
};

export const mockSessionScores: SessionScores = {
  ragas: {
    vector: {
      faithfulness: 0.87,
      answerRelevancy: 0.71,
      contextPrecision: 0.81,
      contextRecall: 0.62,
      latencyMs: 312,
    },
    graph: {
      faithfulness: 0.74,
      answerRelevancy: 0.79,
      contextPrecision: 0.68,
      contextRecall: 0.91,
      latencyMs: 520,
    },
  },
  deepeval: {
    vector: {
      faithfulness: 0.84,
      answerRelevancy: 0.69,
      contextPrecision: 0.78,
      contextRecall: 0.58,
      latencyMs: 312,
    },
    graph: {
      faithfulness: 0.71,
      answerRelevancy: 0.76,
      contextPrecision: 0.65,
      contextRecall: 0.88,
      latencyMs: 520,
    },
  },
};

export const mockGroundTruth: GroundTruthPair[] = [
  {
    question: "What was the revenue growth and what drove it in fiscal year 2024?",
    ground_truth:
      "Revenue grew 18% year-over-year to $4.2B in FY2024, driven primarily by expansion in the cloud services segment (+34%) and new enterprise customer acquisitions in North America and APAC.",
  },
  {
    question: "Who are the key executives and what are their responsibilities?",
    ground_truth:
      "The executive team includes CEO Jane Smith (overall strategy and operations), CTO Dr. Alan Turing (technology roadmap and R&D), and CFO Maria Garcia (financial planning, investor relations, and capital allocation).",
  },
  {
    question: "What are the main risk factors disclosed in the annual report?",
    ground_truth:
      "The primary risk factors include macroeconomic uncertainty affecting enterprise IT spending, concentration of revenue in three key customers representing 40% of total revenue, ongoing regulatory scrutiny in the EU market, and supply chain dependencies for hardware components.",
  },
];

export const mockSessionHistory: SessionHistoryEntry[] = [
  {
    id: "h1",
    question: "What was the revenue growth and what drove it in fiscal year 2024?",
    timestamp: "2026-05-03T08:14:22Z",
    scores: mockSessionScores,
  },
  {
    id: "h2",
    question: "Who are the key executives and what are their responsibilities?",
    timestamp: "2026-05-03T08:21:05Z",
    scores: {
      ragas: {
        vector: { faithfulness: 0.79, answerRelevancy: 0.82, contextPrecision: 0.74, contextRecall: 0.55, latencyMs: 298 },
        graph: { faithfulness: 0.91, answerRelevancy: 0.88, contextPrecision: 0.72, contextRecall: 0.94, latencyMs: 487 },
      },
      deepeval: {
        vector: { faithfulness: 0.76, answerRelevancy: 0.80, contextPrecision: 0.70, contextRecall: 0.52, latencyMs: 298 },
        graph: { faithfulness: 0.88, answerRelevancy: 0.85, contextPrecision: 0.69, contextRecall: 0.91, latencyMs: 487 },
      },
    },
  },
  {
    id: "h3",
    question: "What are the main risk factors disclosed in the annual report?",
    timestamp: "2026-05-03T08:35:47Z",
    scores: {
      ragas: {
        vector: { faithfulness: 0.92, answerRelevancy: 0.76, contextPrecision: 0.88, contextRecall: 0.71, latencyMs: 334 },
        graph: { faithfulness: 0.68, answerRelevancy: 0.63, contextPrecision: 0.59, contextRecall: 0.82, latencyMs: 543 },
      },
      deepeval: {
        vector: { faithfulness: 0.90, answerRelevancy: 0.74, contextPrecision: 0.85, contextRecall: 0.68, latencyMs: 334 },
        graph: { faithfulness: 0.65, answerRelevancy: 0.61, contextPrecision: 0.57, contextRecall: 0.79, latencyMs: 543 },
      },
    },
  },
];
