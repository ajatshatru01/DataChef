import type { components } from "./api.generated";

type Schema = components["schemas"];
export type ThemeMode = "dark" | "light";
export type PageRoute = "ingestion" | "investigate" | "discovery" | "audit";
export type ColumnRole = ColumnProfile["inferred_role"];
export type NumericStats = Schema["NumericStats"];
export type CategoricalStats = Schema["CategoricalStats"];
export type ColumnProfile = Schema["ColumnProfile"];
export type DatasetProfile = Schema["DatasetProfile"];
export type SparklineData = Schema["SparklineData"];
export type NumericalClaim = Schema["NumericalClaim"];
export type Finding = Schema["Finding"];
export type ProviderStatus = Schema["ProviderStatus"];
export type ProviderTestResult = Schema["ProviderTestResult"];
export type PrivacySettings = Schema["PrivacySettings"];
export type OutboundPayloadMessage = Schema["OutboundPayloadMessage"];
export type OutboundPayloadGuarantees = Schema["OutboundPayloadGuarantees"];
export type OutboundPayloadPreview = Schema["OutboundPayloadPreview"];
export type SessionSummary = Schema["SessionSummary"];
export type PreviewResponse = Schema["Preview"];
export type CandidateFinding = Schema["IndexedCandidate"];
export type ToolCallRecord = Schema["ToolCallRecord"];
export type Evidence = Schema["Evidence"];

export type AgentStepName = "planning" | "validating" | "executing" | "evaluating" | "composing";

export interface ProgressStepEntry {
  step: AgentStepName;
  detail: string;
  status: "pending" | "active" | "done" | "error";
  exec_ms?: number;
}
