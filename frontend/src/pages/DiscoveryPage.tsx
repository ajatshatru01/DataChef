import { useDatasetQuery, useWorkspaceChanging } from "../hooks/queries";
import { useMemo, useState } from "react";
import {
  ChartBar,
  ChartScatter,
  Check,
  Copy,
  Drop,
  Hash,
  Play,
  Stop,
  TrendUp,
  Warning,
} from "@phosphor-icons/react";
import { CornerMarks } from "../components/layout/CornerMarks";
import { FindingCard } from "../components/finding/FindingCard";
import { Badge, Button, MonoLabel, type BadgeTone } from "../components/ui/Primitives";
import { fetchDiscoveryCandidates, streamDiscovery } from "../lib/api";
import { createMockDiscoveryFinding, replayMockInvestigation } from "../lib/mockData";
import { useAppStore } from "../store/useAppStore";
import type { AgentStepName } from "../types/datachef";

const ALL_CHECKS = [
  "all",
  "missingness",
  "outliers",
  "correlation",
  "group_difference",
  "trend",
  "duplicates",
  "cardinality",
];

const CHECK_META: Record<string, { tone: BadgeTone; colorVar: string; icon: typeof Hash }> = {
  missingness: { tone: "ochre", colorVar: "var(--sec-discovery)", icon: Drop },
  outliers: { tone: "rose", colorVar: "var(--error-rose)", icon: Warning },
  correlation: { tone: "steel", colorVar: "var(--sec-ingestion)", icon: ChartScatter },
  group_difference: { tone: "teal", colorVar: "var(--sec-investigate)", icon: ChartBar },
  trend: { tone: "emerald", colorVar: "var(--verify-emerald)", icon: TrendUp },
  duplicates: { tone: "plum", colorVar: "var(--sec-audit)", icon: Copy },
  cardinality: { tone: "neutral", colorVar: "var(--ink-muted)", icon: Hash },
};

export function DiscoveryPage() {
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

  const [checkFilter, setCheckFilter] = useState("all");
  const changing = useWorkspaceChanging();
  const [selected, setSelected] = useState<Set<number>>(new Set());
  const findings = mockMode ? previewFindings : liveFindings;
  const { data, isLoading: loadingCandidates, isError } = useDatasetQuery(["candidates"], fetchDiscoveryCandidates);
  const candidates = useMemo(() => data?.candidates ?? [], [data]);
  const limit = data?.max_candidates ?? 0;

  const checkCounts = useMemo(() => {
    const counts: Record<string, number> = { all: candidates.length };
    for (const c of candidates) {
      counts[c.check_type] = (counts[c.check_type] || 0) + 1;
    }
    return counts;
  }, [candidates]);

  const visibleCandidates = useMemo(() => {
    if (checkFilter === "all") return candidates;
    return candidates.filter((c) => c.check_type === checkFilter);
  }, [candidates, checkFilter]);

  const discoveryFindings = useMemo(
    () => findings.filter((f) => f.trigger === "discovery"),
    [findings]
  );

  if (!profile) return null;

  const toggle = (idx: number) => {
    setSelected((prev) => {
      const next = new Set(prev);
      if (next.has(idx)) next.delete(idx);
      else if (next.size < limit) next.add(idx);
      return next;
    });
  };

  const providerDisconnected = Boolean(!mockMode && providerStatus && !providerStatus.connected);

  const runDiscovery = async (indices: number[] | null) => {
    if (changing || activeRun.running || providerDisconnected || !limit) return;
    const controller = startRun(indices ? `Discovery (${indices.length} selected)` : "Autonomous discovery");

    try {
      if (mockMode) {
        const chosen = indices ? candidates.filter((c) => indices.includes(c.index)) : candidates.slice(0, limit);
        for (const cand of chosen) {
          if (controller.signal.aborted) break;
          await replayMockInvestigation((step, payload) => pushRunStep(step, payload), controller.signal);
          if (controller.signal.aborted) break;
          addFinding(createMockDiscoveryFinding(cand, sessionId || "preview"));
        }
        if (useAppStore.getState().runController !== controller) return;
        if (controller.signal.aborted) failRun("Stopped by user.");
        else finishRun(`Discovered ${chosen.length} monograph findings`);
      } else {
        let count = 0;
        await streamDiscovery(
          indices,
          limit,
          {
            onStep: (step, payload) => pushRunStep(step as AgentStepName, payload),
            onFinding: (finding) => {
              count += 1;
              addFinding(finding);
            },
          },
          controller.signal
        );
        finishRun(`Discovered ${count} insight${count === 1 ? "" : "s"}`);
      }
    } catch (err) {
      if (useAppStore.getState().runController !== controller) return;
      if ((err as Error).name === "AbortError") {
        failRun("Discovery stopped.");
      } else {
        const msg = err instanceof Error ? err.message : "Discovery failed.";
        failRun(msg);
        pushToast(msg, "error");
      }
    }
  };

  return (
    <div className="max-w-7xl mx-auto px-4 md:px-6 pt-5 pb-20 space-y-6">
      {/* Header (eyebrow removed) */}
      <div className="flex flex-wrap items-end justify-between gap-4">
        <div>
          <h1 className="font-[family-name:var(--font-serif)] text-[28px] md:text-[34px] font-medium tracking-[-0.02em] text-[var(--ink-primary)] leading-tight">
            Autonomous Discovery
          </h1>
          <p className="text-[14px] text-[var(--ink-secondary)] mt-1">
            Seven local checks identify patterns. Let the model rank them or select up to {limit} yourself.
          </p>
        </div>

        <div className="flex items-center gap-2">
          {activeRun.running ? (
            <Button variant="danger" size="sm" onClick={() => runController?.abort()}>
              <Stop className="w-3.5 h-3.5" weight="fill" />
              Stop Run
            </Button>
          ) : (
            <>
              <Button
                variant="secondary"
                size="sm"
                disabled={changing || !limit || !candidates.length || providerDisconnected}
                title={providerDisconnected ? "Model unreachable — enable Preview Mode or configure a provider to run deep-dives" : undefined}
                onClick={() => runDiscovery(null)}
              >
                Run Autonomous Discovery
              </Button>
              <Button
                variant="ochre"
                size="sm"
                disabled={changing || selected.size === 0 || selected.size > limit || providerDisconnected}
                title={providerDisconnected ? "Model unreachable — enable Preview Mode or configure a provider to run deep-dives" : undefined}
                onClick={() => runDiscovery(Array.from(selected))}
              >
                <Play className="w-3.5 h-3.5" weight="fill" />
                Run Selected ({selected.size})
              </Button>
            </>
          )}
        </div>
      </div>

      {/* Filter Chip Strip */}
      <div className="flex flex-wrap items-center gap-1.5">
        {ALL_CHECKS.map((ct) => {
          const count = checkCounts[ct] || 0;
          const active = checkFilter === ct;
          const meta = ct === "all" ? null : CHECK_META[ct];
          return (
            <button
              key={ct}
              type="button"
              disabled={ct !== "all" && count === 0}
              onClick={() => setCheckFilter(ct)}
              className={`inline-flex items-center gap-1.5 px-2.5 py-1 rounded-[2px] border text-[12px] font-medium capitalize tabular-nums cursor-pointer disabled:opacity-35 disabled:cursor-not-allowed transition-colors ${
                active
                  ? "border-[var(--sec-discovery)] bg-[var(--sec-discovery-tint)] text-[var(--ink-primary)]"
                  : "border-[var(--border-hairline)] bg-[var(--bg-surface)] text-[var(--ink-muted)] hover:border-[var(--border-strong)]"
              }`}
            >
              {meta && (
                <span
                  className="w-1.5 h-1.5 rounded-full shrink-0"
                  style={{ backgroundColor: meta.colorVar }}
                />
              )}
              {ct.replace("_", " ")} ({count})
            </button>
          );
        })}
      </div>

      {/* Candidate Queue Ledger */}
      <div className="relative rounded-[3px] border border-[var(--border-strong)] bg-[var(--bg-surface)]">
        <CornerMarks colorVar="var(--sec-discovery)" />
        <div className="px-4 py-2.5 border-b border-[var(--border-hairline)] bg-[var(--bg-surface-elevated)] flex flex-wrap items-center justify-between gap-2">
          <div className="flex flex-wrap items-center gap-3">
            <MonoLabel>Candidate Queue · {visibleCandidates.length} Shown</MonoLabel>
            {providerDisconnected && (
              <span className="inline-flex items-center gap-2 text-[12px] text-[var(--ink-muted)]">
                <span className="w-1.5 h-1.5 rounded-full bg-[var(--warn-amber)] shrink-0" />
                Deep-dives disabled (no model reachable).
                <button
                  type="button"
                  onClick={() => setMockMode(true)}
                  className="text-[var(--ink-primary)] underline underline-offset-2 cursor-pointer"
                >
                  Use Preview
                </button>
                <button
                  type="button"
                  onClick={() => setSettingsOpen(true)}
                  className="text-[var(--ink-primary)] underline underline-offset-2 cursor-pointer"
                >
                  Settings
                </button>
              </span>
            )}
          </div>
          <div className="flex items-center gap-3 text-[12px] font-medium">
            <button
              type="button"
              onClick={() => setSelected(new Set(visibleCandidates.slice(0, limit).map((c) => c.index)))}
              className="text-[var(--ink-secondary)] hover:text-[var(--sec-discovery)] cursor-pointer"
            >
              Select {Math.min(visibleCandidates.length, limit)} visible
            </button>
            <button
              type="button"
              onClick={() => setSelected(new Set(candidates.slice(0, limit).map((c) => c.index)))}
              className="text-[var(--ink-secondary)] hover:text-[var(--sec-discovery)] cursor-pointer"
            >
              Top {Math.min(limit, candidates.length)}
            </button>
            <button
              type="button"
              onClick={() => setSelected(new Set())}
              className="text-[var(--ink-muted)] hover:text-[var(--ink-primary)] cursor-pointer"
            >
              Clear
            </button>
          </div>
        </div>

        {loadingCandidates ? (
          <div className="p-8 text-center text-[13px] text-[var(--ink-muted)]">
            Running deterministic heuristic checks…
          </div>
        ) : visibleCandidates.length === 0 ? (
          <div className="p-8 text-center text-[13.5px] text-[var(--ink-muted)]">
            {isError ? "Could not load candidates." : "No candidates matched the active filter."}
          </div>
        ) : (
          <div className="divide-y divide-[var(--border-hairline)]">
            {visibleCandidates.map((cand, i) => {
              const checked = selected.has(cand.index);
              const scorePct = Math.round(cand.heuristic_score * 100);
              const meta = CHECK_META[cand.check_type] || CHECK_META.cardinality;
              const CheckIcon = meta.icon;
              return (
                <div
                  key={`${cand.index}-${cand.check_type}`}
                  role="checkbox"
                  aria-checked={checked}
                  tabIndex={0}
                  onKeyDown={event => {
                    if (event.key === " " || event.key === "Enter") {
                      event.preventDefault();
                      toggle(cand.index);
                    }
                  }}
                  onClick={() => toggle(cand.index)}
                  className={`px-4 py-3.5 flex flex-wrap sm:flex-nowrap items-start sm:items-center gap-3.5 cursor-pointer transition-colors ${
                    checked ? "bg-[var(--sec-discovery-tint)]/60" : "hover:bg-[var(--bg-surface-elevated)]"
                  }`}
                >
                  {/* Sharp Square Checkbox */}
                  <span
                    className={`w-4 h-4 mt-0.5 sm:mt-0 rounded-[2px] border flex items-center justify-center shrink-0 transition-colors ${
                      checked
                        ? "bg-[var(--sec-discovery)] border-[var(--sec-discovery)] text-[var(--on-accent)]"
                        : "border-[var(--border-strong)] bg-[var(--bg-surface-inset)]"
                    }`}
                  >
                    {checked && <Check className="w-3 h-3" weight="bold" />}
                  </span>

                  <span className="text-[12px] text-[var(--ink-faint)] tabular-nums w-6 shrink-0">
                    {String(i + 1).padStart(2, "0")}
                  </span>

                  <Badge tone={meta.tone} className="shrink-0">
                    <CheckIcon className="w-3 h-3" weight="duotone" />
                    {cand.check_type.replace("_", " ")}
                  </Badge>

                  <div className="flex-1 min-w-[200px]">
                    <p className="text-[13.5px] text-[var(--ink-primary)] leading-snug">{cand.description}</p>
                    <div className="flex flex-wrap items-center gap-x-2 gap-y-0.5 mt-1">
                      {cand.involved_columns.map((col) => (
                        <span
                          key={col}
                          className="text-[12px] font-medium text-[var(--ink-muted)]"
                        >
                          {col}
                        </span>
                      ))}
                      {cand.suggested_tools.length > 0 && (
                        <span className="font-[family-name:var(--font-mono)] text-[10.5px] text-[var(--ink-faint)]">
                          → {cand.suggested_tools.join(", ")}
                        </span>
                      )}
                    </div>
                  </div>

                  {/* Score Meter */}
                  <div className="flex items-center gap-2.5 shrink-0 ml-auto">
                    <div className="w-20 h-[5px] bg-[var(--bg-surface-elevated)] border border-[var(--border-hairline)] overflow-hidden">
                      <div
                        className="h-full"
                        style={{
                          width: `${Math.min(100, scorePct)}%`,
                          backgroundColor: meta.colorVar,
                        }}
                      />
                    </div>
                    <span className="text-[13px] font-medium text-[var(--ink-primary)] tabular-nums w-10 text-right">
                      {cand.heuristic_score.toFixed(2)}
                    </span>
                  </div>
                </div>
              );
            })}
          </div>
        )}
      </div>

      {/* Discovered Findings Stream */}
      {discoveryFindings.length > 0 && (
        <div className="space-y-4 pt-4">
          <div className="flex items-center gap-3">
            <MonoLabel className="text-[var(--sec-discovery)]">
              Discovered Monograph Findings · {discoveryFindings.length}
            </MonoLabel>
            <span className="h-[1px] flex-1 bg-[var(--border-hairline)]" />
          </div>
          <div className="space-y-5">
            {discoveryFindings.map((f, idx) => (
              <FindingCard key={f.finding_id} finding={f} figureIndex={idx + 1} defaultExpanded={idx === 0} />
            ))}
          </div>
        </div>
      )}
    </div>
  );
}
