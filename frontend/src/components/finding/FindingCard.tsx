import { useState } from "react";
import { motion } from "framer-motion";
import {
  ArrowUpRight,
  Binoculars,
  CaretDown,
  CaretRight,
  ChatCenteredText,
  Check,
  Copy,
  SealCheck,
  SidebarSimple,
  Warning,
} from "@phosphor-icons/react";
import { CornerMarks } from "../layout/CornerMarks";
import { Badge, MonoLabel } from "../ui/Primitives";
import { ScientificPlotlyChart } from "../charts/ScientificPlotlyChart";
import { ScientificBarChart, type BarDatum } from "../charts/ScientificBarChart";
import { useAppStore } from "../../store/useAppStore";
import { formatArgs, formatNumber } from "../../lib/format";
import type { Evidence, Finding } from "../../types/datachef";

function extractNativeBars(ev: Evidence): BarDatum[] | null {
  const data = ev.result_data;
  if (!data) return null;
  if (Array.isArray(data.groups)) {
    const rows = data.groups
      .filter((g): g is Record<string, unknown> => Boolean(g && typeof g === "object"))
      .map((g) => ({
        label: String(g.group ?? g.name ?? "—"),
        value: Number(g.mean ?? g.value ?? g.count ?? 0),
      }))
      .filter((d) => Number.isFinite(d.value));
    return rows.length ? rows : null;
  }
  if (Array.isArray(data.counts)) {
    const rows = data.counts
      .filter((g): g is Record<string, unknown> => Boolean(g && typeof g === "object"))
      .map((g) => ({
        label: String(g.value ?? "null"),
        value: Number(g.count ?? 0),
      }))
      .filter((d) => Number.isFinite(d.value));
    return rows.length ? rows.slice(0, 8) : null;
  }
  return null;
}

export function FindingCard({
  finding,
  figureIndex,
  defaultExpanded = false,
}: {
  finding: Finding;
  figureIndex: number;
  defaultExpanded?: boolean;
}) {
  const { openEvidenceDrawer, pushToast } = useAppStore();
  const [hovered, setHovered] = useState(false);
  const [openInterp, setOpenInterp] = useState(defaultExpanded);
  const [openLimits, setOpenLimits] = useState(defaultExpanded);
  const [openTrace, setOpenTrace] = useState(false);
  const [copied, setCopied] = useState(false);

  const isDiscovery = finding.trigger === "discovery";
  const sectionColor = isDiscovery ? "var(--sec-discovery)" : "var(--sec-investigate)";
  const figLabel = `FIG. ${String(figureIndex).padStart(2, "0")}`;
  const primaryEvidence = finding.evidence.find((e) => e.is_primary) ?? finding.evidence[0];
  const nativeBars = primaryEvidence && !primaryEvidence.chart_json ? extractNativeBars(primaryEvidence) : null;

  const handleCopyConclusion = () => {
    if (!finding.conclusion) return;
    navigator.clipboard?.writeText(finding.conclusion);
    setCopied(true);
    pushToast("Conclusion copied to clipboard.", "info");
    setTimeout(() => setCopied(false), 1600);
  };

  return (
    <motion.article
      initial={{ opacity: 0, y: 10 }}
      animate={{ opacity: 1, y: 0 }}
      transition={{ duration: 0.28, ease: [0.22, 1, 0.36, 1] }}
      onMouseEnter={() => setHovered(true)}
      onMouseLeave={() => setHovered(false)}
      className="monograph-card relative rounded-[3px] border border-[var(--border-hairline)] hover:border-[var(--border-strong)] bg-[var(--bg-surface)] p-5 md:p-6 transition-colors"
    >
      <CornerMarks active={hovered} colorVar={sectionColor} />

      {/* Header row */}
      <div className="flex flex-wrap items-center justify-between gap-2 pb-3 mb-3 border-b border-[var(--border-hairline)]">
        <div className="flex items-center gap-2.5 flex-wrap">
          <MonoLabel className="text-[var(--ink-primary)]">{figLabel}</MonoLabel>
          <span className="text-[var(--border-strong)]">·</span>
          <Badge tone={isDiscovery ? "ochre" : "teal"}>
            {isDiscovery ? (
              <Binoculars className="w-3 h-3" weight="duotone" />
            ) : (
              <ChatCenteredText className="w-3 h-3" weight="duotone" />
            )}
            {finding.trigger}
          </Badge>
          {finding.hit_limit && (
            <Badge tone="amber">Limit · {finding.limit_reason || "capped"}</Badge>
          )}
          {finding.error && <Badge tone="rose">Error</Badge>}
        </div>

        <div className="no-print flex items-center gap-1.5">
          <Badge tone="neutral">
            {finding.tool_call_count} {finding.tool_call_count === 1 ? "Tool" : "Tools"}
          </Badge>
          <button
            type="button"
            onClick={handleCopyConclusion}
            title="Copy conclusion"
            className="p-1 rounded-[2px] border border-[var(--border-hairline)] hover:border-[var(--border-strong)] text-[var(--ink-muted)] hover:text-[var(--ink-primary)] cursor-pointer"
          >
            {copied ? (
              <Check className="w-3.5 h-3.5 text-[var(--verify-emerald)]" weight="bold" />
            ) : (
              <Copy className="w-3.5 h-3.5" />
            )}
          </button>
          <button
            type="button"
            onClick={() => openEvidenceDrawer(finding, { tab: "evidence" })}
            className="inline-flex items-center gap-1 px-2 py-1 rounded-[2px] border border-[var(--border-hairline)] hover:border-[var(--border-strong)] font-[family-name:var(--font-mono)] text-[10.5px] uppercase tracking-[0.05em] text-[var(--ink-secondary)] hover:text-[var(--ink-primary)] cursor-pointer transition-colors"
          >
            <SidebarSimple className="w-3 h-3" weight="duotone" />
            Inspect
          </button>
        </div>
      </div>

      {/* Question title */}
      <h2 className="font-[family-name:var(--font-serif)] text-[21px] md:text-[24px] font-medium leading-[1.24] tracking-[-0.015em] text-[var(--ink-primary)] mb-4">
        {finding.question || "Dataset Investigation Finding"}
      </h2>

      {finding.error ? (
        <div className="p-3.5 rounded-[3px] border border-[var(--error-rose)]/40 bg-[var(--error-rose-tint)] text-[13.5px] text-[var(--error-rose)]">
          {finding.error}
        </div>
      ) : (
        <>
          {/* Serif Conclusion with section pigment left rule */}
          {finding.conclusion && (
            <blockquote
              className="pl-4 py-1 border-l-2 mb-4 font-[family-name:var(--font-serif)] text-[17px] leading-[1.6] text-[var(--ink-primary)]"
              style={{ borderColor: sectionColor }}
            >
              {finding.conclusion}
            </blockquote>
          )}

          {/* Unverified claims warning */}
          {finding.unverified_numerical_claims.length > 0 && (
            <div className="flex items-start justify-between gap-3 px-3 py-2 mb-4 rounded-[3px] border border-[var(--warn-amber)]/40 bg-[var(--warn-amber-tint)] text-[12.5px] text-[var(--warn-amber)]">
              <div className="flex items-start gap-2">
                <Warning className="w-4 h-4 shrink-0 mt-0.5" weight="duotone" />
                <span>
                  <strong className="font-medium">Unverified numerical claims:</strong>{" "}
                  <span className="font-[family-name:var(--font-mono)] text-[12px]">
                    {finding.unverified_numerical_claims.join(", ")}
                  </span>
                </span>
              </div>
              <button
                type="button"
                onClick={() => openEvidenceDrawer(finding, { tab: "claims" })}
                className="no-print shrink-0 font-[family-name:var(--font-mono)] text-[10.5px] uppercase tracking-[0.06em] underline underline-offset-2 cursor-pointer"
              >
                Review
              </button>
            </div>
          )}

          {/* Clickable Verified Numerical Claims */}
          {finding.numerical_claims.length > 0 && (
            <div className="mb-4">
              <div className="flex items-center gap-1.5 mb-2">
                <SealCheck className="w-3.5 h-3.5 text-[var(--verify-emerald)]" weight="duotone" />
                <MonoLabel className="text-[var(--verify-emerald)]">
                  Verified Claims ({finding.numerical_claims.length})
                </MonoLabel>
              </div>
              <div className="flex flex-wrap gap-1.5">
                {finding.numerical_claims.map((claim, idx) => (
                  <button
                    key={`${claim.source_call_id}-${claim.result_path}-${idx}`}
                    type="button"
                    onClick={() =>
                      openEvidenceDrawer(finding, {
                        tab: "evidence",
                        callId: claim.source_call_id,
                        resultPath: claim.result_path,
                      })
                    }
                    className="group inline-flex items-center gap-1.5 px-2.5 py-1 rounded-[2px] border border-[var(--verify-emerald)]/35 bg-[var(--verify-emerald-tint)] hover:border-[var(--verify-emerald)] text-[12px] tabular-nums text-[var(--verify-emerald)] cursor-pointer transition-colors"
                    title={`Verified via ${claim.source_call_id} → ${claim.result_path}`}
                  >
                    <span className="opacity-80">{claim.metric_name}:</span>
                    <span className="font-medium">
                      {formatNumber(claim.value)}
                      {claim.unit ? ` ${claim.unit}` : ""}
                    </span>
                    <ArrowUpRight className="w-3 h-3 opacity-70 group-hover:opacity-100" weight="bold" />
                  </button>
                ))}
              </div>
            </div>
          )}

          {/* Primary Figure inline */}
          {primaryEvidence && (primaryEvidence.chart_json || nativeBars) && (
            <div className="mt-4 pt-4 border-t border-[var(--border-hairline)]">
              <div className="flex items-center justify-between gap-2 mb-2.5 flex-wrap">
                <span className="font-[family-name:var(--font-mono)] text-[10.5px] uppercase tracking-[0.06em] text-[var(--ink-muted)]">
                  {figLabel}A · {primaryEvidence.tool_name}({formatArgs(primaryEvidence.arguments)})
                </span>
                <span className="font-[family-name:var(--font-mono)] text-[10.5px] text-[var(--ink-faint)] tabular-nums">
                  {primaryEvidence.execution_time_ms}ms
                </span>
              </div>
              {primaryEvidence.chart_json ? (
                <ScientificPlotlyChart chartJson={primaryEvidence.chart_json} height={280} />
              ) : nativeBars ? (
                <ScientificBarChart
                  data={nativeBars}
                  title={`${primaryEvidence.tool_name} summary`}
                  accentVar={sectionColor}
                />
              ) : null}
            </div>
          )}

          {/* Collapsible Lower Hairline Sections */}
          <div className="mt-5 border-t border-[var(--border-hairline)] divide-y divide-[var(--border-hairline)]">
            {finding.interpretation && (
              <div>
                <button
                  type="button"
                  onClick={() => setOpenInterp((v) => !v)}
                  className="w-full py-2.5 flex items-center justify-between text-left cursor-pointer group"
                >
                  <MonoLabel className="group-hover:text-[var(--ink-primary)] transition-colors">
                    Interpretation
                  </MonoLabel>
                  {openInterp ? (
                    <CaretDown className="w-3.5 h-3.5 text-[var(--ink-muted)]" weight="bold" />
                  ) : (
                    <CaretRight className="w-3.5 h-3.5 text-[var(--ink-muted)]" weight="bold" />
                  )}
                </button>
                {openInterp && (
                  <p className="pb-3.5 text-[14px] leading-[1.68] text-[var(--ink-secondary)]">
                    {finding.interpretation}
                  </p>
                )}
              </div>
            )}

            {finding.limitations.length > 0 && (
              <div>
                <button
                  type="button"
                  onClick={() => setOpenLimits((v) => !v)}
                  className="w-full py-2.5 flex items-center justify-between text-left cursor-pointer group"
                >
                  <MonoLabel className="group-hover:text-[var(--ink-primary)] transition-colors">
                    Limitations ({finding.limitations.length})
                  </MonoLabel>
                  {openLimits ? (
                    <CaretDown className="w-3.5 h-3.5 text-[var(--ink-muted)]" weight="bold" />
                  ) : (
                    <CaretRight className="w-3.5 h-3.5 text-[var(--ink-muted)]" weight="bold" />
                  )}
                </button>
                {openLimits && (
                  <ul className="pb-3.5 pl-4 list-disc space-y-1 text-[13.5px] text-[var(--ink-secondary)]">
                    {finding.limitations.map((lim, i) => (
                      <li key={i}>{lim}</li>
                    ))}
                  </ul>
                )}
              </div>
            )}

            <div>
              <button
                type="button"
                onClick={() => setOpenTrace((v) => !v)}
                className="w-full py-2.5 flex items-center justify-between text-left cursor-pointer group"
              >
                <MonoLabel className="group-hover:text-[var(--ink-primary)] transition-colors">
                  Audit Trace ({finding.tool_call_count} calls · {finding.turn_count} turns)
                </MonoLabel>
                {openTrace ? (
                  <CaretDown className="w-3.5 h-3.5 text-[var(--ink-muted)]" weight="bold" />
                ) : (
                  <CaretRight className="w-3.5 h-3.5 text-[var(--ink-muted)]" weight="bold" />
                )}
              </button>
              {openTrace && (
                <div className="pb-3.5 grid grid-cols-2 sm:grid-cols-4 gap-3 pt-1">
                  <div className="p-2.5 border border-[var(--border-hairline)] bg-[var(--bg-surface-inset)]">
                    <MonoLabel>Tool Calls</MonoLabel>
                    <div className="text-[16px] font-medium text-[var(--ink-primary)] mt-1 tabular-nums">
                      {finding.tool_call_count}
                    </div>
                  </div>
                  <div className="p-2.5 border border-[var(--border-hairline)] bg-[var(--bg-surface-inset)]">
                    <MonoLabel>Turns</MonoLabel>
                    <div className="text-[16px] font-medium text-[var(--ink-primary)] mt-1 tabular-nums">
                      {finding.turn_count}
                    </div>
                  </div>
                  <div className="p-2.5 border border-[var(--border-hairline)] bg-[var(--bg-surface-inset)]">
                    <MonoLabel>Model</MonoLabel>
                    <div className="font-[family-name:var(--font-mono)] text-[12px] text-[var(--ink-primary)] mt-1.5 truncate">
                      {finding.model_id ? finding.model_id.split("/").pop() : "—"}
                    </div>
                  </div>
                  <div className="p-2.5 border border-[var(--border-hairline)] bg-[var(--bg-surface-inset)]">
                    <MonoLabel>Provider</MonoLabel>
                    <div className="font-[family-name:var(--font-mono)] text-[12px] text-[var(--ink-primary)] mt-1.5 uppercase">
                      {finding.provider || "—"}
                    </div>
                  </div>
                </div>
              )}
            </div>
          </div>
        </>
      )}
    </motion.article>
  );
}
