export interface BoundingBox {
  x: number;
  y: number;
  w: number;
  h: number;
}

export interface HealthResponse {
  status: string;
  database: string;
  document_count: number;
  bm25_loaded: boolean;
  bm25_chunk_count: number;
}

export interface DocumentItem {
  id: string;
  company_slug: string;
  company_name: string;
  doc_name: string;
  doc_type: string;
  fiscal_year: number | null;
  fiscal_quarter: number | null;
  source: string;
  page_count: number;
  parse_tier: string | null;
  parsed_at: string | null;
}

export interface SignedPdfResponse {
  document_id: string;
  doc_name: string;
  url: string;
  expires_in: number;
}

export interface ChunkResponse {
  chunk_id: string;
  document_id: string;
  doc_name: string;
  company_slug: string;
  doc_type: string;
  fiscal_year: number | null;
  fiscal_quarter: number | null;
  page_number: number;
  chunk_type: string;
  section_path: string;
  contextual_header: string;
  content: string;
  bboxes: BoundingBox[];
  token_count: number;
}

export interface CitedChunk {
  id: string;
  chunk_id: string;
  document_id: string;
  doc_name: string;
  page_number: number;
  bboxes: BoundingBox[];
  section_path: string;
  snippet: string;
}

export interface CalculationResult {
  label: string;
  expr: string;
  result: number | null;
  error: string | null;
  description: string;
}

export interface GroundingPayload {
  numbers: number;
  grounded: number;
  valid: boolean;
  grounding_rate: number;
  issues: string[];
}

export interface QueryPlan {
  companies: string[];
  fiscal_years: number[];
  doc_types: string[] | null;
  sub_queries: string[];
  needs_calculation: boolean;
}

export interface QueryPlanPayload {
  plan: QueryPlan;
  matched_company_slugs: string[];
  candidate_document_ids: string[];
  candidate_doc_names: string[];
  used_fallback: boolean;
  resolution_stage: string;
}

export interface AskDonePayload {
  query_id: string;
  answer: string;
  citations: CitedChunk[];
  calculations: CalculationResult[];
  grounding: GroundingPayload;
  insufficient_evidence: boolean;
  retried: boolean;
  latency_ms: number;
  cost_usd: number;
}

export interface QueryResponse {
  id: string;
  question: string;
  plan: QueryPlanPayload | null;
  answer: string | null;
  grounding: GroundingPayload | null;
  calculations: CalculationResult[];
  insufficient_evidence: boolean;
  latency_ms: number | null;
  cost_usd: number | null;
  created_at: string | null;
  citations: CitedChunk[];
}

export interface QueryHistoryItem {
  id: string;
  question: string;
  answer: string | null;
  grounding: GroundingPayload | null;
  insufficient_evidence: boolean;
  latency_ms: number | null;
  cost_usd: number | null;
  created_at: string | null;
  citation_count: number;
  doc_names: string[];
}

export interface DeleteQueryResponse {
  deleted_id: string;
}

export interface ClearHistoryResponse {
  deleted_count: number;
}

export interface EvalSummaryMetrics {
  question_count: number;
  doc_resolution_rate?: number | null;
  narrow_doc_resolution_rate?: number | null;
  recall_at_1?: number;
  recall_at_3?: number;
  recall_at_5?: number;
  recall_at_8?: number;
  hit_at_5?: number;
  mrr?: number;
  answer_accuracy?: number;
  incorrect_rate?: number;
  refusal_rate?: number;
  citation_precision?: number;
  numeric_grounding_rate?: number;
  avg_cost_usd?: number;
  total_cost_usd?: number;
  mean_latency_ms?: number;
  p50_latency_ms?: number;
  p95_latency_ms?: number;
  by_question_type?: Record<string, EvalSummaryMetrics>;
}

export interface EvalRunSummary {
  id: string;
  config_name: string;
  config: Record<string, unknown>;
  git_sha: string | null;
  summary_metrics: EvalSummaryMetrics;
  created_at: string | null;
  result_count: number;
}

export interface EvalResultItem {
  id: string;
  financebench_id: string;
  predicted_answer: string | null;
  correct: boolean | null;
  page_recall_at_5: number | null;
  citation_precision: number | null;
  latency_ms: number | null;
  cost_usd: number | null;
  created_at: string | null;
  doc_name: string | null;
  question_type: string | null;
  question: string | null;
  gold_answer: string | null;
  gold_pages: Array<{ doc_name: string; page_number: number }>;
}

export interface EvalRunDetail {
  id: string;
  config_name: string;
  config: Record<string, unknown>;
  git_sha: string | null;
  summary_metrics: EvalSummaryMetrics;
  created_at: string | null;
  results: EvalResultItem[];
}

export interface AskFilters {
  company?: string;
  company_slug?: string;
  fiscal_year?: number;
  doc_type?: string;
  document_ids?: string[];
}

export interface AskRequestBody {
  question: string;
  filters?: AskFilters;
}

export interface UploadDocumentResponse {
  status: "ingested" | "skipped";
  document: DocumentItem;
  chunk_count: number;
  bm25_chunk_count: number;
}

export interface DeleteDocumentResponse {
  deleted_id: string;
  doc_name: string;
  remaining_documents: number;
  bm25_chunk_count: number;
}
