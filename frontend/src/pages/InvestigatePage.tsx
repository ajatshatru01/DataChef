import React, { useMemo, useState } from "react";
import { useWorkspaceChanging } from "../hooks/queries";
import {
  ChartBar,
  ChartScatter,
  ChatCenteredText,
  Drop,
  PaperPlaneRight,
  ShieldCheck,
  Stop,
  Warning,
} from "@phosphor-icons/react";
import { FindingCard } from "../components/finding/FindingCard";
import { CornerMarks } from "../components/layout/CornerMarks";
import { PayloadInspectorModal } from "../components/settings/PayloadInspectorModal";
import { Button, MonoLabel } from "../components/ui/Primitives";
import { streamInvestigate } from "../lib/api";
import { createMockConversationalFinding, replayMockInvestigation } from "../lib/mockData";
import { formatInt } from "../lib/format";
import { useAppStore } from "../store/useAppStore";
import type { AgentStepName } from "../types/datachef";

function formatProviderError(raw: string | undefined): string {
  if (!raw) return "Configure an inference provider or enable Design Preview.";
  const ollamaMatch = raw.match(/Cannot reach Ollama at (https?:\/\/[^\s:]+(?::\d+)?)/i);
  if (ollamaMatch) {
    return `Cannot reach Ollama at ${ollamaMatch[1]} (connection refused).`;
  }
  return raw.length > 130 ? `${raw.slice(0, 127)}…` : raw;
}

export function InvestigatePage() {
  const {
    profile,
    sessionId,
    findings: liveFindings,
    previewFindings,
    runController,
    addFinding,
    providerStatus,
    mockMode,
    setMockMode,
    setSettingsOpen,
    activeRun,
    startRun,
    pushRunStep,
    finishRun,
    failRun,
    pushToast,
  } = useAppStore();

  const [input, setInput] = useState("");
  const changing = useWorkspaceChanging();
  const [inspectorOpen, setInspectorOpen] = useState(false);
  const findings = mockMode ? previewFindings : liveFindings;

  const conversationalFindings = useMemo(
    () => findings.filter((f) => f.trigger === "conversational"),
    [findings]
  );

  const suggestions = useMemo(() => {
    const numCol = profile?.columns.find((c) => c.inferred_role === "numeric")?.name ?? "sales";
    const catCol = profile?.columns.find((c) => c.inferred_role === "categorical")?.name ?? "category";
    return [
      {
        tag: "Missingness",
        text: "Which columns have missing values and what are their distributions?",
        icon: Drop,
        colorVar: "var(--sec-discovery)",
        tintVar: "var(--sec-discovery-tint)",
      },
      {
        tag: "Correlations",
        text: "What are the strongest pairwise correlations among numeric columns?",
        icon: ChartScatter,
        colorVar: "var(--sec-ingestion)",
        tintVar: "var(--sec-ingestion-tint)",
      },
      {
        tag: "Group Comparison",
        text: `Compare ${numCol} across different ${catCol} groups.`,
        icon: ChartBar,
        colorVar: "var(--sec-investigate)",
        tintVar: "var(--sec-investigate-tint)",
      },
      {
        tag: "Outliers",
        text: `Are there any statistical outliers in ${numCol}?`,
        icon: Warning,
        colorVar: "var(--error-rose)",
        tintVar: "var(--error-rose-tint)",
      },
    ];
  }, [profile]);

  if (!profile) return null;

  const providerDisconnected = Boolean(!mockMode && providerStatus && !providerStatus.connected);

  const submitQuestion = async (raw: string) => {
    const question = raw.trim();
    if (!question || changing || activeRun.running || providerDisconnected) return;
    setInput("");

    const controller = startRun(question);

    try {
      if (mockMode) {
        await replayMockInvestigation((step, payload) => pushRunStep(step, payload), controller.signal);
        if (useAppStore.getState().runController !== controller) return;
        if (controller.signal.aborted) {
          failRun("Stopped by user.");
          return;
        }
        const mockFinding = createMockConversationalFinding(question, sessionId || "preview");
        addFinding(mockFinding);
        finishRun("Preview investigation complete");
      } else {
        let received = false;
        await streamInvestigate(
          question,
          {
            onStep: (step, payload) => pushRunStep(step as AgentStepName, payload),
            onFinding: (finding) => {
              received = true;
              addFinding(finding);
            },
          },
          controller.signal
        );
        if (!received) throw new Error("The agent returned no finding.");
        finishRun("Investigation complete");
      }
    } catch (err) {
      if (useAppStore.getState().runController !== controller) return;
      if ((err as Error).name === "AbortError") {
        failRun("Investigation stopped.");
      } else {
        const msg = err instanceof Error ? err.message : "Investigation failed.";
        failRun(msg);
        pushToast(msg, "error");
      }
    }
  };

  const handleStop = () => {
    runController?.abort();
  };

  const onKeyDown = (e: React.KeyboardEvent<HTMLTextAreaElement>) => {
    if ((e.key === "Enter" && !e.shiftKey) || (e.key === "Enter" && (e.metaKey || e.ctrlKey))) {
      e.preventDefault();
      submitQuestion(input);
    }
  };

  return (
    <div className="max-w-4xl mx-auto px-4 md:px-6 pt-5 pb-32 space-y-6">
      {/* Quiet dataset context line */}
      <div className="flex flex-wrap items-center gap-x-4 gap-y-1 text-[12px] text-[var(--ink-muted)] pb-3 border-b border-[var(--border-hairline)]">
        <span className="inline-flex items-center gap-1.5 font-medium text-[var(--sec-investigate)]">
          <span className="w-2 h-2 rounded-[1px] bg-[var(--sec-investigate)]" aria-hidden="true" />
          <ChatCenteredText className="w-3.5 h-3.5" weight="duotone" />
          Active Table
        </span>
        <strong className="text-[var(--ink-primary)] font-medium">{profile.source_path}</strong>
        <span className="tabular-nums">{formatInt(profile.row_count)} rows</span>
        <span className="tabular-nums">{formatInt(profile.column_count)} columns</span>
        <button
          type="button"
          onClick={() => setInspectorOpen(true)}
          className="ml-auto inline-flex items-center gap-1.5 text-[11.5px] font-medium text-[var(--ink-secondary)] hover:text-[var(--verify-emerald)] cursor-pointer transition-colors"
        >
          <ShieldCheck className="w-3.5 h-3.5" weight="duotone" />
          Inspect Payload
        </button>
      </div>

      {/* Empty State Suggestion Grid (eyebrow removed, warning moved down into composer slot) */}
      {conversationalFindings.length === 0 ? (
        <div className="pt-6 pb-4 space-y-6">
          <div>
            <h1 className="font-[family-name:var(--font-serif)] text-[30px] md:text-[36px] font-medium tracking-[-0.02em] text-[var(--ink-primary)] leading-tight">
              What should we verify in this dataset?
            </h1>
            <p className="text-[14.5px] text-[var(--ink-secondary)] mt-1.5">
              Ask a question in plain English. Every numerical claim is checked against local Polars &amp; SciPy tool outputs.
            </p>
          </div>

          <div className="grid grid-cols-1 sm:grid-cols-2 gap-3">
            {suggestions.map((s) => {
              const Icon = s.icon;
              return (
                <button
                  key={s.tag}
                  type="button"
                  disabled={changing || activeRun.running || providerDisconnected}
                  onClick={() => submitQuestion(s.text)}
                  className="relative group text-left p-4 rounded-[3px] border border-[var(--border-hairline)] hover:border-[var(--border-strong)] bg-[var(--bg-surface)] cursor-pointer transition-colors disabled:opacity-45 disabled:cursor-not-allowed"
                >
                  <CornerMarks colorVar={s.colorVar} />
                  <div className="flex items-center gap-2 mb-2">
                    <span
                      className="w-6 h-6 rounded-[2px] flex items-center justify-center shrink-0"
                      style={{ backgroundColor: s.tintVar, color: s.colorVar }}
                    >
                      <Icon className="w-3.5 h-3.5" weight="duotone" />
                    </span>
                    <MonoLabel style={{ color: s.colorVar } as React.CSSProperties}>
                      {s.tag}
                    </MonoLabel>
                  </div>
                  <p className="text-[13.5px] text-[var(--ink-primary)] leading-snug">{s.text}</p>
                </button>
              );
            })}
          </div>
        </div>
      ) : (
        <div className="space-y-6">
          {conversationalFindings.map((finding, idx) => (
            <FindingCard
              key={finding.finding_id}
              finding={finding}
              figureIndex={idx + 1}
              defaultExpanded={idx === conversationalFindings.length - 1}
            />
          ))}
        </div>
      )}

      {/* Pinned Bottom Slot: either composer OR unreachable-model replacement card */}
      <div className="no-print fixed bottom-5 left-0 right-0 z-30 px-4 md:px-6 pointer-events-none">
        {providerDisconnected && providerStatus ? (
          <div
            className="pointer-events-auto relative max-w-4xl mx-auto px-4 py-3 rounded-[3px] border border-[var(--warn-amber)]/45 bg-[var(--bg-surface)] flex flex-wrap items-center justify-between gap-3"
            style={{ boxShadow: "var(--shadow-float)" }}
          >
            <CornerMarks colorVar="var(--warn-amber)" />
            <div className="flex items-start sm:items-center gap-2.5 text-[13px] text-[var(--ink-primary)] min-w-0 flex-1">
              <Warning className="w-4 h-4 text-[var(--warn-amber)] shrink-0 mt-0.5 sm:mt-0" weight="duotone" />
              <div className="min-w-0">
                <span className="font-medium text-[var(--warn-amber)] mr-1.5">Model unreachable.</span>
                <span
                  className="text-[var(--ink-secondary)]"
                  title={providerStatus.errors[0]}
                >
                  {formatProviderError(providerStatus.errors[0])}
                </span>
              </div>
            </div>
            <div className="flex items-center gap-2 shrink-0">
              <Button
                size="sm"
                variant="secondary"
                onClick={() => {
                  setMockMode(true);
                  pushToast("Design preview enabled.", "info");
                }}
              >
                Use Preview
              </Button>
              <Button size="sm" variant="ghost" onClick={() => setSettingsOpen(true)}>
                Settings
              </Button>
            </div>
          </div>
        ) : (
          <div
            className="pointer-events-auto relative max-w-4xl mx-auto p-1.5 pl-4 rounded-[3px] border border-[var(--border-strong)] flex items-center gap-2 bg-[var(--bg-surface)] focus-within:border-[var(--sec-investigate)] transition-colors"
            style={{
              boxShadow: "var(--shadow-float)",
            }}
          >
            <CornerMarks active={Boolean(input.trim())} colorVar="var(--sec-investigate)" />
            <textarea aria-label="Ask a question about this dataset"
              rows={1}
              value={input}
              onChange={(e) => setInput(e.target.value)}
              onKeyDown={onKeyDown}
              placeholder="Ask a question about this dataset… (e.g., 'Are there outliers in sales?')"
              className="flex-1 resize-none border-0 bg-transparent py-2 text-[14.5px] text-[var(--ink-primary)] placeholder:text-[var(--ink-faint)] outline-none focus:outline-none focus-visible:outline-none max-h-32 leading-snug"
            />
            {activeRun.running ? (
              <Button variant="danger" size="sm" onClick={handleStop} className="shrink-0">
                <Stop className="w-3.5 h-3.5" weight="fill" />
                Stop
              </Button>
            ) : (
              <Button
                variant="teal"
                size="sm"
                disabled={changing || !input.trim()}
                onClick={() => submitQuestion(input)}
                className="shrink-0"
              >
                <PaperPlaneRight className="w-3.5 h-3.5" weight="duotone" />
                Investigate
              </Button>
            )}
          </div>
        )}
      </div>
      <PayloadInspectorModal
        open={inspectorOpen}
        onClose={() => setInspectorOpen(false)}
        initialQuestion={input}
      />
    </div>
  );
}
