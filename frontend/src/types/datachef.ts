export type ThemeMode = "dark" | "light";
export type PageRoute = "ingestion" | "investigate" | "discovery" | "audit";
export type ColumnRole = "numeric" | "categorical" | "datetime" | "text" | "id" | "unknown";

export interface NumericStats {
  mean: number | null;
  median: number | null;
  std: number | null;
  min: number | null;
  max: number | null;
  q25: number | null;
  q75: number | null;
  iqr: number | null;
  skewness: number | null;
  kurtosis: number | null;
  n_outliers_iqr: number;
}

export interface CategoricalStats {
  top_values: Array<{ value: string | null; count: number; pct: number }>;
  cardinality: number;
}

export interface ColumnProfile {
  name: string;
  dtype: string;
  inferred_role: ColumnRole;
  null_count: number;
  null_pct: number;
  n_unique: number;
  stats: NumericStats | CategoricalStats | null;
  sample_values: unknown[];
}

export interface DatasetProfile {
  source_path: string;
  dataset_fingerprint: string;
  row_count: number;
  column_count: number;
  columns: ColumnProfile[];
  duplicate_row_count: number;
  correlation_matrix: Record<string, Record<string, number | null>> | null;
  profiled_at: string;
}

export interface SparklineData {
  kind: "histogram" | "bars" | "empty" | "none";
  values: number[];
  labels?: string[];
}

export interface PreviewResponse {
  columns: Array<{ name: string; dtype: string }>;
  rows: Array<Record<string, unknown>>;
  total_rows: number;
  offset: number;
  limit: number;
}

export interface ToolCallRecord {
  call_id: string;
  turn_index: number;
  tool_name: string;
  arguments: Record<string, unknown>;
  result_summary: string;
  result_data: Record<string, unknown>;
  chart_json?: string | null;
  execution_time_ms: number;
  validation_passed?: boolean;
  execution_succeeded: boolean;
  result_truncated?: boolean;
  error_message?: string | null;
  timestamp?: string;
}

export interface Evidence {
  call_id: string;
  turn_index: number;
  tool_name: string;
  arguments: Record<string, unknown>;
  result_summary: string;
  result_data: Record<string, unknown>;
  chart_json?: string | null;
  execution_time_ms: number;
  execution_succeeded: boolean;
  result_truncated?: boolean;
  timestamp?: string | null;
  is_primary?: boolean;
}

export interface NumericalClaim {
  metric_name: string;
  value: number;
  unit?: string | null;
  source_call_id: string;
  result_path: string;
}

export interface Finding {
  finding_id: string;
  session_id: string;
  dataset_fingerprint: string;
  trigger: "conversational" | "discovery";
  question: string;
  conclusion: string;
  evidence: Evidence[];
  tool_call_log: ToolCallRecord[];
  interpretation: string;
  limitations: string[];
  unverified_numerical_claims: string[];
  numerical_claims: NumericalClaim[];
  tool_call_count: number;
  turn_count: number;
  hit_limit: boolean;
  limit_reason?: string | null;
  model_id: string;
  provider: string;
  temperature: number;
  created_at: string;
  error?: string | null;
}

export interface CandidateFinding {
  index: number;
  check_type: string;
  description: string;
  involved_columns: string[];
  heuristic_score: number;
  suggested_tools: string[];
  context_data: Record<string, unknown>;
}

export interface ProviderStatus {
  provider: string;
  model: string;
  ollama_host: string;
  ollama_model: string;
  hf_model_id: string;
  has_hf_api_key: boolean;
  connected: boolean;
  model_available: boolean | null;
  local_models: string[];
  errors: string[];
}

export interface ProviderTestResult {
  ok: boolean;
  reachable: boolean;
  model_available: boolean;
  latency_ms: number;
  local_models: string[];
  message: string;
}

export interface PrivacySettings {
  redact_categorical_values: boolean;
  max_column_name_length: number;
  max_categorical_value_length: number;
}

export interface OutboundPayloadMessage {
  role: "system" | "user" | "assistant" | "tool";
  content: string;
}

export interface OutboundPayloadGuarantees {
  includes_raw_rows: boolean;
  includes_source_path: boolean;
  includes_sample_values: boolean;
  dataset_metadata_format: string;
  system_prompt_contains_dataset_content: boolean;
  categorical_values_redacted: boolean;
}

export interface OutboundPayloadPreview {
  provider: string;
  model: string;
  is_remote_provider: boolean;
  dataset_loaded: boolean;
  messages: OutboundPayloadMessage[];
  tools: Record<string, unknown>[];
  tool_names: string[];
  tool_count: number;
  token_estimate: number;
  privacy_config: PrivacySettings;
  guarantees: OutboundPayloadGuarantees;
  excluded_fields: string[];
}

export interface SessionSummary {
  session_id: string;
  is_active: boolean;
  n_findings: number;
  first_question: string;
  created_at: string;
  dataset_name: string;
}

export type AgentStepName = "planning" | "validating" | "executing" | "evaluating" | "composing";

export interface ProgressStepEntry {
  step: AgentStepName;
  detail: string;
  status: "pending" | "active" | "done" | "error";
  exec_ms?: number;
}
