import { DialogFocus } from "../ui/DialogFocus";
import { useCallback, useEffect, useRef, useState } from "react";
import { AnimatePresence, motion } from "framer-motion";
import {
  ArrowClockwise,
  CaretDown,
  CaretRight,
  CheckCircle,
  CircleNotch,
  ShieldCheck,
  X,
} from "@phosphor-icons/react";
import { fetchOutboundPayloadPreview } from "../../lib/api";
import type { OutboundPayloadPreview } from "../../types/datachef";
import { Badge, Button, MonoLabel } from "../ui/Primitives";

interface PayloadInspectorModalProps {
  open: boolean;
  onClose: () => void;
  initialQuestion?: string;
}

export function PayloadInspectorModal({
  open,
  onClose,
  initialQuestion = "",
}: PayloadInspectorModalProps) {
  const [question, setQuestion] = useState(initialQuestion);
  const [discoveryMode, setDiscoveryMode] = useState(false);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [preview, setPreview] = useState<OutboundPayloadPreview | null>(null);
  const [expandedIndices, setExpandedIndices] = useState<Set<number>>(new Set([1, 2]));

  const requestId = useRef(0);
  const loadPreview = useCallback(async (q: string, disc: boolean) => {
    const id = ++requestId.current;
    setPreview(null);
    setLoading(true);
    setError(null);
    try {
      const data = await fetchOutboundPayloadPreview({
        question: disc ? undefined : q.trim() || undefined,
        discovery_mode: disc,
      });
      if (id === requestId.current) setPreview(data);
    } catch (err) {
      if (id === requestId.current) setError(err instanceof Error ? err.message : "Failed to load payload preview.");
    } finally {
      if (id === requestId.current) setLoading(false);
    }
  }, []);

  useEffect(() => {
    if (!open) return;
    setQuestion(initialQuestion);
    void loadPreview(initialQuestion, false);
    setDiscoveryMode(false);
  }, [open, initialQuestion, loadPreview]);

  const handleModeChange = (nextDiscovery: boolean) => {
    setDiscoveryMode(nextDiscovery);
    void loadPreview(question, nextDiscovery);
  };

  const toggleIndex = (idx: number) => {
    setExpandedIndices((prev) => {
      const next = new Set(prev);
      if (next.has(idx)) next.delete(idx);
      else next.add(idx);
      return next;
    });
  };

  return (
    <AnimatePresence>
      {open && (
        <DialogFocus close={onClose}>
          <motion.div
            initial={{ opacity: 0 }}
            animate={{ opacity: 1 }}
            exit={{ opacity: 0 }}
            transition={{ duration: 0.16 }}
            onClick={onClose}
            className="no-print fixed inset-0 z-[60]"
            style={{ backgroundColor: "var(--backdrop-scrim)" }}
          />
          <motion.div
            role="dialog" aria-modal="true"
            aria-label="Outbound Model Payload Inspector"
            initial={{ opacity: 0, y: 10 }}
            animate={{ opacity: 1, y: 0 }}
            exit={{ opacity: 0, y: 10 }}
            transition={{ duration: 0.18, ease: [0.22, 1, 0.36, 1] }}
            className="no-print fixed inset-4 md:inset-x-auto md:left-1/2 md:-translate-x-1/2 md:top-10 md:bottom-10 md:w-[820px] z-[61] flex flex-col rounded-[3px] border border-[var(--border-strong)] bg-[var(--bg-surface)]"
            style={{ boxShadow: "var(--shadow-float)" }}
          >
            <div className="px-5 py-4 border-b border-[var(--border-hairline)] flex items-start justify-between gap-3">
              <div>
                <div className="flex items-center gap-2">
                  <ShieldCheck className="w-4 h-4 text-[var(--verify-emerald)]" weight="duotone" />
                  <MonoLabel>Outbound Transparency</MonoLabel>
                </div>
                <h2 className="font-[family-name:var(--font-serif)] text-[22px] text-[var(--ink-primary)] mt-0.5 leading-tight">
                  First Request Preview
                </h2>
                <p className="text-xs text-[var(--ink-secondary)]">
                  Uses saved settings. Questions and prior replies may contain sensitive text.
                  Later requests can include tool results and model replies.
                </p>
              </div>
              <button
                type="button"
                onClick={onClose}
                aria-label="Close payload inspector"
                className="p-1.5 rounded-[3px] border border-[var(--border-hairline)] hover:border-[var(--border-strong)] text-[var(--ink-muted)] hover:text-[var(--ink-primary)] cursor-pointer"
              >
                <X className="w-4 h-4" weight="bold" />
              </button>
            </div>

            <div className="px-5 py-3 border-b border-[var(--border-hairline)] bg-[var(--bg-surface-elevated)] flex flex-wrap items-center gap-2">
              <div className="inline-flex p-0.5 rounded-[3px] border border-[var(--border-strong)] bg-[var(--bg-surface-inset)]">
                <button
                  type="button"
                  onClick={() => handleModeChange(false)}
                  className={`px-2.5 py-1 text-[11.5px] font-medium rounded-[2px] cursor-pointer ${
                    !discoveryMode
                      ? "bg-[var(--bg-surface)] text-[var(--ink-primary)] border border-[var(--border-hairline)]"
                      : "text-[var(--ink-muted)]"
                  }`}
                >
                  Investigation
                </button>
                <button
                  type="button"
                  onClick={() => handleModeChange(true)}
                  className={`px-2.5 py-1 text-[11.5px] font-medium rounded-[2px] cursor-pointer ${
                    discoveryMode
                      ? "bg-[var(--bg-surface)] text-[var(--ink-primary)] border border-[var(--border-hairline)]"
                      : "text-[var(--ink-muted)]"
                  }`}
                >
                  Discovery
                </button>
              </div>
              {!discoveryMode && (
                <input aria-label="Optional question for payload preview"
                  value={question}
                  onChange={(e) => {
                    ++requestId.current;
                    setQuestion(e.target.value);
                    setLoading(false);
                    setPreview(null);
                    setError(null);
                  }}
                  placeholder="Optional question to preview exact turn prompt…"
                  className="flex-1 min-w-[200px] px-2.5 py-1.5 rounded-[3px] border border-[var(--border-strong)] bg-[var(--bg-surface)] text-[12.5px] text-[var(--ink-primary)]"
                />
              )}
              <Button
                variant="secondary"
                size="sm"
                disabled={loading}
                onClick={() => void loadPreview(question, discoveryMode)}
              >
                {loading ? (
                  <CircleNotch className="w-3.5 h-3.5 animate-spin" />
                ) : (
                  <ArrowClockwise className="w-3.5 h-3.5" weight="bold" />
                )}
                Refresh
              </Button>
            </div>

            <div className="flex-1 overflow-y-auto p-5 space-y-4">
              {!loading && !error && !preview && (
                <p className="text-sm">Refresh to preview the edited question.</p>
              )}
              {error && (
                <div className="p-3 rounded-[3px] border border-[var(--error-rose)]/40 bg-[var(--error-rose-tint)] text-[12.5px] text-[var(--error-rose)]">
                  {error}
                </div>
              )}

              {preview && (
                <>
                  <div className="flex flex-wrap items-center gap-2 text-[12px]">
                    <Badge tone={preview.is_remote_provider ? "ochre" : "emerald"}>
                      {preview.is_remote_provider ? "REMOTE" : "LOCAL"} · {preview.provider} /{" "}
                      {preview.model}
                    </Badge>
                    <Badge tone="neutral">~{preview.token_estimate} message tokens</Badge>
                    <Badge tone="neutral">{preview.tool_count} tools</Badge>
                    <Badge
                      tone={preview.guarantees.categorical_values_redacted ? "emerald" : "steel"}
                    >
                      Categorical redaction:{" "}
                      {preview.guarantees.categorical_values_redacted ? "ON" : "OFF"}
                    </Badge>
                  </div>

                  <div className="grid grid-cols-1 sm:grid-cols-2 gap-2 p-3 rounded-[3px] border border-[var(--border-hairline)] bg-[var(--bg-surface-inset)] text-[12px]">
                    {[
                      ["Raw rows excluded", !preview.guarantees.includes_raw_rows],
                      ["Local source paths excluded", !preview.guarantees.includes_source_path],
                      ["Row preview samples excluded", !preview.guarantees.includes_sample_values],
                      [
                        "System prompt isolated from dataset",
                        !preview.guarantees.system_prompt_contains_dataset_content,
                      ],
                    ].map(([label, ok]) => (
                      <div key={String(label)} className="flex items-center gap-2 text-[var(--ink-secondary)]">
                        <CheckCircle
                          className={`w-3.5 h-3.5 shrink-0 ${
                            ok ? "text-[var(--verify-emerald)]" : "text-[var(--warn-amber)]"
                          }`}
                          weight="duotone"
                        />
                        <span>{String(label)}</span>
                      </div>
                    ))}
                  </div>

                  {preview.tools.length > 0 && (
                    <details className="text-xs text-[var(--ink-secondary)]">
                      <summary className="cursor-pointer">Tool schemas sent with this request</summary>
                      <pre tabIndex={0} className="mt-2 max-h-64 overflow-auto whitespace-pre-wrap break-words">
                        {JSON.stringify(preview.tools, null, 2)}
                      </pre>
                    </details>
                  )}

                  {!preview.dataset_loaded && (
                    <div className="p-3 rounded-[3px] border border-[var(--border-hairline)] bg-[var(--bg-surface-elevated)] text-[12.5px] text-[var(--ink-secondary)]">
                      No dataset is currently loaded. Showing the trusted system prompt only. Load a
                      CSV or Parquet file to inspect the exact sanitized JSON dataset metadata.
                    </div>
                  )}

                  <div className="space-y-2.5">
                    {preview.messages.map((msg, idx) => {
                      const isExpanded = expandedIndices.has(idx) || preview.messages.length === 1;
                      const label =
                        idx === 0 && msg.role === "system"
                          ? "Trusted System Instructions"
                          : idx === 1
                            ? "Untrusted Dataset Metadata (JSON)"
                            : idx < preview.messages.length - 1 || msg.role === "assistant"
                              ? "Conversation History"
                              : "Turn Prompt";
                      return (
                        <div
                          key={`${idx}-${msg.role}`}
                          className="rounded-[3px] border border-[var(--border-hairline)] bg-[var(--bg-surface-inset)]"
                        >
                          <button
                            type="button"
                            onClick={() => toggleIndex(idx)}
                            className="w-full px-3.5 py-2.5 flex items-center justify-between gap-2 text-left cursor-pointer hover:bg-[var(--bg-surface-elevated)]"
                          >
                            <div className="flex items-center gap-2 min-w-0">
                              {isExpanded ? (
                                <CaretDown className="w-3.5 h-3.5 text-[var(--ink-muted)] shrink-0" weight="bold" />
                              ) : (
                                <CaretRight className="w-3.5 h-3.5 text-[var(--ink-muted)] shrink-0" weight="bold" />
                              )}
                              <Badge tone={msg.role === "system" ? "steel" : "ochre"}>
                                {msg.role}
                              </Badge>
                              <span className="text-[12.5px] font-medium text-[var(--ink-primary)] truncate">
                                {label}
                              </span>
                            </div>
                            <span className="font-[family-name:var(--font-mono)] text-[10.5px] text-[var(--ink-faint)] shrink-0">
                              {msg.content.length} chars
                            </span>
                          </button>
                          {isExpanded && (
                            <pre tabIndex={0} className="px-3.5 py-3 border-t border-[var(--border-hairline)] font-[family-name:var(--font-mono)] text-[11px] leading-[1.55] text-[var(--ink-secondary)] whitespace-pre-wrap break-words max-h-[360px] overflow-auto">
                              {msg.content}
                            </pre>
                          )}
                        </div>
                      );
                    })}
                  </div>
                </>
              )}
            </div>
          </motion.div>
        </DialogFocus>
      )}
    </AnimatePresence>
  );
}
