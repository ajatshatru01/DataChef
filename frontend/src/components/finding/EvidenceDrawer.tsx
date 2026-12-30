import { DialogFocus } from "../ui/DialogFocus";
import { AnimatePresence, motion } from "framer-motion";
import { Check, Copy, DownloadSimple, X } from "@phosphor-icons/react";
import { useState } from "react";
import { useAppStore } from "../../store/useAppStore";
import { Badge, MonoLabel } from "../ui/Primitives";
import { ScientificPlotlyChart } from "../charts/ScientificPlotlyChart";
import { downloadTextFile, formatArgs, formatNumber } from "../../lib/format";

export function EvidenceDrawer() {
  const { evidenceDrawer, closeEvidenceDrawer, setEvidenceDrawerTab, pushToast } = useAppStore();
  const { open, finding, activeTab, selectedCallId, selectedResultPath } = evidenceDrawer;
  const [copiedId, setCopiedId] = useState<string | null>(null);

  const copy = (text: string, key: string, msg: string) => {
    navigator.clipboard?.writeText(text);
    setCopiedId(key);
    pushToast(msg, "info");
    setTimeout(() => setCopiedId(null), 1500);
  };

  return (
    <AnimatePresence>
      {open && finding && (
        <DialogFocus close={closeEvidenceDrawer}>
          <motion.div
            initial={{ opacity: 0 }}
            animate={{ opacity: 1 }}
            exit={{ opacity: 0 }}
            transition={{ duration: 0.18 }}
            onClick={closeEvidenceDrawer}
            className="no-print fixed inset-0 z-50"
            style={{ backgroundColor: "var(--backdrop-scrim)" }}
          />

          <motion.div
            role="dialog" aria-modal="true"
            aria-label="Evidence Inspector"
            initial={{ x: "100%" }}
            animate={{ x: 0 }}
            exit={{ x: "100%" }}
            transition={{ type: "spring", stiffness: 380, damping: 36 }}
            className="no-print fixed top-0 right-0 bottom-0 z-50 w-full md:w-[440px] flex flex-col border-l border-[var(--border-strong)] bg-[var(--bg-surface)]"
            style={{ boxShadow: "var(--shadow-float)" }}
          >
            <div className="px-5 py-4 border-b border-[var(--border-hairline)] flex items-start justify-between gap-3">
              <div className="min-w-0">
                <MonoLabel className="text-[var(--verify-emerald)]">Evidence Inspector</MonoLabel>
                <h2 className="font-[family-name:var(--font-serif)] text-[18px] leading-snug text-[var(--ink-primary)] mt-1 line-clamp-2">
                  {finding.question}
                </h2>
              </div>
              <button
                type="button"
                onClick={closeEvidenceDrawer}
                aria-label="Close inspector"
                className="p-1.5 rounded-[3px] border border-[var(--border-hairline)] hover:border-[var(--border-strong)] text-[var(--ink-muted)] hover:text-[var(--ink-primary)] cursor-pointer shrink-0"
              >
                <X className="w-4 h-4" weight="bold" />
              </button>
            </div>

            <div className="px-5 border-b border-[var(--border-hairline)] flex items-center gap-5">
              {(
                [
                  { id: "evidence", label: `Evidence (${finding.evidence.length})` },
                  { id: "claims", label: `Claims (${finding.numerical_claims.length})` },
                  { id: "raw", label: "Raw Record" },
                ] as const
              ).map((tab) => {
                const active = activeTab === tab.id;
                return (
                  <button
                    key={tab.id}
                    type="button"
                    onClick={() => setEvidenceDrawerTab(tab.id)}
                    className={`relative py-2.5 font-[family-name:var(--font-mono)] text-[11px] uppercase tracking-[0.06em] cursor-pointer transition-colors ${
                      active ? "text-[var(--ink-primary)]" : "text-[var(--ink-muted)] hover:text-[var(--ink-primary)]"
                    }`}
                  >
                    {tab.label}
                    {active && (
                      <motion.span
                        layoutId="drawer-tab-underline"
                        transition={{ type: "spring", stiffness: 420, damping: 34 }}
                        className="absolute bottom-0 left-0 right-0 h-[2px] bg-[var(--verify-emerald)]"
                      />
                    )}
                  </button>
                );
              })}
            </div>

            <div className="flex-1 overflow-y-auto p-5 space-y-4">
              {activeTab === "evidence" && (
                <>
                  {finding.evidence.length === 0 ? (
                    <p className="text-[13px] text-[var(--ink-muted)]">No evidence logged for this finding.</p>
                  ) : (
                    finding.evidence.map((ev, i) => {
                      const highlighted = Boolean(selectedCallId && ev.call_id === selectedCallId);
                      return (
                        <div
                          key={`${ev.call_id || i}`}
                          className={`p-3.5 rounded-[3px] border transition-colors ${
                            highlighted
                              ? "border-[var(--verify-emerald)] bg-[var(--verify-emerald-tint)]"
                              : "border-[var(--border-hairline)] bg-[var(--bg-surface-elevated)]"
                          }`}
                        >
                          <div className="flex items-center justify-between gap-2 mb-2">
                            <span className="font-[family-name:var(--font-mono)] text-[12px] font-medium text-[var(--ink-primary)]">
                              {ev.tool_name}
                            </span>
                            <Badge tone={ev.execution_succeeded ? "emerald" : "rose"}>
                              {ev.execution_time_ms}ms
                            </Badge>
                          </div>

                          <div className="font-[family-name:var(--font-mono)] text-[11px] text-[var(--ink-muted)] mb-2 break-all">
                            args: {formatArgs(ev.arguments) || "{}"}
                          </div>

                          {ev.call_id && (
                            <div className="flex items-center gap-2 mb-2">
                              <span className="font-[family-name:var(--font-mono)] text-[10.5px] text-[var(--ink-muted)] truncate">
                                call_id: {ev.call_id}
                              </span>
                              <button
                                type="button"
                                aria-label="Copy call ID"
                                disabled={!ev.call_id}
                                onClick={() => ev.call_id && copy(ev.call_id, ev.call_id, "call_id copied.")}
                                className="text-[var(--ink-muted)] hover:text-[var(--ink-primary)] cursor-pointer"
                              >
                                {copiedId === ev.call_id ? (
                                  <Check className="w-3 h-3 text-[var(--verify-emerald)]" weight="bold" />
                                ) : (
                                  <Copy className="w-3 h-3" />
                                )}
                              </button>
                            </div>
                          )}

                          {highlighted && selectedResultPath && (
                            <div className="mb-2 px-2 py-1 rounded-[2px] border border-[var(--verify-emerald)]/40 bg-[var(--bg-surface)] font-[family-name:var(--font-mono)] text-[11px] text-[var(--verify-emerald)]">
                              matched path: {selectedResultPath}
                            </div>
                          )}

                          {ev.chart_json && (
                            <div className="my-2.5">
                              <ScientificPlotlyChart chartJson={ev.chart_json} height={220} />
                            </div>
                          )}

                          <pre tabIndex={0} role="region" aria-label={`Result from ${ev.tool_name}`}
                            className="p-2.5 rounded-[2px] border border-[var(--border-hairline)] bg-[var(--bg-surface-inset)] font-[family-name:var(--font-mono)] text-[10.5px] leading-relaxed text-[var(--ink-secondary)] overflow-x-auto max-h-56">
                            {ev.result_summary || JSON.stringify(ev.result_data, null, 2)}
                          </pre>
                        </div>
                      );
                    })
                  )}
                </>
              )}

              {activeTab === "claims" && (
                <div className="space-y-4">
                  {finding.unverified_numerical_claims.length > 0 && (
                    <div className="p-3 rounded-[3px] border border-[var(--warn-amber)]/45 bg-[var(--warn-amber-tint)]">
                      <MonoLabel className="text-[var(--warn-amber)]">Unverified Claims</MonoLabel>
                      <ul className="mt-2 space-y-1 font-[family-name:var(--font-mono)] text-[12px] text-[var(--warn-amber)]">
                        {finding.unverified_numerical_claims.map((c, i) => (
                          <li key={i}>• {c}</li>
                        ))}
                      </ul>
                    </div>
                  )}

                  {finding.numerical_claims.length === 0 ? (
                    <p className="text-[13px] text-[var(--ink-muted)]">No structured numerical claims recorded.</p>
                  ) : (
                    <div className="border border-[var(--border-hairline)] divide-y divide-[var(--border-hairline)] rounded-[3px] overflow-hidden">
                      {finding.numerical_claims.map((c, i) => (
                        <div key={i} className="p-3 bg-[var(--bg-surface-elevated)] space-y-1">
                          <div className="flex items-center justify-between gap-2">
                            <span className="text-[12.5px] font-medium text-[var(--ink-primary)]">
                              {c.metric_name}
                            </span>
                            <span className="text-[12.5px] font-semibold text-[var(--verify-emerald)] tabular-nums">
                              {formatNumber(c.value)} {c.unit || ""}
                            </span>
                          </div>
                          <div className="font-[family-name:var(--font-mono)] text-[10.5px] text-[var(--ink-muted)]">
                            {c.source_call_id} → {c.result_path}
                          </div>
                        </div>
                      ))}
                    </div>
                  )}
                </div>
              )}

              {activeTab === "raw" && (
                <div className="space-y-3">
                  <div className="flex items-center gap-2">
                    <button
                      type="button"
                      onClick={() => copy(JSON.stringify(finding, null, 2), "raw-json", "Finding JSON copied.")}
                      className="inline-flex items-center gap-1.5 px-2.5 py-1.5 rounded-[3px] border border-[var(--border-strong)] bg-[var(--bg-surface-elevated)] font-[family-name:var(--font-mono)] text-[11px] text-[var(--ink-primary)] cursor-pointer"
                    >
                      {copiedId === "raw-json" ? (
                        <Check className="w-3.5 h-3.5 text-[var(--verify-emerald)]" weight="bold" />
                      ) : (
                        <Copy className="w-3.5 h-3.5" />
                      )}
                      Copy JSON
                    </button>
                    <button
                      type="button"
                      onClick={() =>
                        downloadTextFile(
                          `datachef_finding_${finding.finding_id.slice(0, 8)}.json`,
                          JSON.stringify(finding, null, 2),
                          "application/json"
                        )
                      }
                      className="inline-flex items-center gap-1.5 px-2.5 py-1.5 rounded-[3px] border border-[var(--border-hairline)] hover:border-[var(--border-strong)] font-[family-name:var(--font-mono)] text-[11px] text-[var(--ink-secondary)] cursor-pointer"
                    >
                      <DownloadSimple className="w-3.5 h-3.5" />
                      Download
                    </button>
                  </div>
                  <pre tabIndex={0} role="region" aria-label="Finding JSON"
                    className="p-3 rounded-[3px] border border-[var(--border-hairline)] bg-[var(--bg-surface-inset)] font-[family-name:var(--font-mono)] text-[10.5px] leading-relaxed text-[var(--ink-secondary)] overflow-x-auto">
                    {JSON.stringify(finding, null, 2)}
                  </pre>
                </div>
              )}
            </div>
          </motion.div>
        </DialogFocus>
      )}
    </AnimatePresence>
  );
}
