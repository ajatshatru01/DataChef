import { useEffect, useMemo, useRef, useState } from "react";
import { AnimatePresence, motion } from "framer-motion";
import {
  ArrowsDownUp,
  Binoculars,
  ChatCenteredText,
  DownloadSimple,
  MagnifyingGlass,
  Notebook,
  Printer,
  X,
} from "@phosphor-icons/react";
import { FindingCard } from "../components/finding/FindingCard";
import { Badge, Button, MonoLabel } from "../components/ui/Primitives";
import { fetchSessionFindings, fetchSessions } from "../lib/api";
import { formatTimestamp, shortId } from "../lib/format";
import { useAppStore } from "../store/useAppStore";
import type { Finding, SessionSummary } from "../types/datachef";

type SortKey = "created_at" | "tool_call_count" | "claims";

export function AuditPage() {
  const { sessionId, findings: liveFindings, auditPreferPast, pushToast } = useAppStore();
  const [sessions, setSessions] = useState<SessionSummary[]>([]);
  const [selectedSession, setSelectedSession] = useState<string>("active");
  const [diskFindings, setDiskFindings] = useState<Finding[]>([]);
  const [loading, setLoading] = useState(false);
  const autoSelectedRef = useRef(false);

  const [query, setQuery] = useState("");
  const [triggerFilter, setTriggerFilter] = useState<"all" | "conversational" | "discovery">("all");
  const [verifyFilter, setVerifyFilter] = useState<"all" | "verified" | "warnings">("all");
  const [sortKey, setSortKey] = useState<SortKey>("created_at");
  const [sortAsc, setSortAsc] = useState(false);
  const [activeDetail, setActiveDetail] = useState<Finding | null>(null);

  useEffect(() => {
    fetchSessions()
      .then((res) => {
        setSessions(res.sessions);
        // When entering via "Past Sessions" or when the active session has no findings yet,
        // open the most recent archived session immediately instead of an empty Active screen.
        if (!autoSelectedRef.current) {
          const archived = res.sessions.filter((s) => !s.is_active);
          if (archived.length > 0 && (auditPreferPast || liveFindings.length === 0)) {
            setSelectedSession(archived[0].session_id);
          }
          autoSelectedRef.current = true;
        }
      })
      .catch(() => {});
  }, [liveFindings.length, auditPreferPast]);

  useEffect(() => {
    if (selectedSession === "active") {
      setDiskFindings([]);
      return;
    }
    setLoading(true);
    fetchSessionFindings(selectedSession)
      .then((res) => setDiskFindings(res.findings))
      .catch((err) => pushToast(err.message, "error"))
      .finally(() => setLoading(false));
  }, [selectedSession, pushToast]);

  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if (e.key === "Escape") setActiveDetail(null);
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, []);

  const sourceFindings = selectedSession === "active" ? liveFindings : diskFindings;

  const filtered = useMemo(() => {
    const q = query.trim().toLowerCase();
    const list = sourceFindings.filter((f) => {
      if (triggerFilter !== "all" && f.trigger !== triggerFilter) return false;
      if (verifyFilter === "verified" && f.unverified_numerical_claims.length > 0) return false;
      if (verifyFilter === "warnings" && f.unverified_numerical_claims.length === 0) return false;
      if (q) {
        const hay = `${f.question} ${f.conclusion} ${f.session_id}`.toLowerCase();
        if (!hay.includes(q)) return false;
      }
      return true;
    });

    list.sort((a, b) => {
      let cmp = 0;
      if (sortKey === "created_at") cmp = (a.created_at || "").localeCompare(b.created_at || "");
      else if (sortKey === "tool_call_count") cmp = a.tool_call_count - b.tool_call_count;
      else cmp = a.numerical_claims.length - b.numerical_claims.length;
      return sortAsc ? cmp : -cmp;
    });
    return list;
  }, [sourceFindings, query, triggerFilter, verifyFilter, sortKey, sortAsc]);

  const toggleSort = (key: SortKey) => {
    if (sortKey === key) setSortAsc((v) => !v);
    else {
      setSortKey(key);
      setSortAsc(false);
    }
  };

  const exportSid = selectedSession === "active" ? sessionId : selectedSession;

  return (
    <div className="max-w-7xl mx-auto px-4 md:px-6 pt-5 pb-20 space-y-6">
      {/* Header (eyebrow removed) */}
      <div className="flex flex-wrap items-end justify-between gap-4 no-print">
        <div>
          <h1 className="font-[family-name:var(--font-serif)] text-[28px] md:text-[34px] font-medium tracking-[-0.02em] text-[var(--ink-primary)] leading-tight">
            {auditPreferPast && selectedSession !== "active" ? "Past Sessions" : "Investigation Audit Log"}
          </h1>
          <p className="text-[14px] text-[var(--ink-secondary)] mt-1">
            Immutable step-by-step records saved locally under ~/.datachef/investigations/.
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-2">
          <a
            href={exportSid ? `/api/sessions/${encodeURIComponent(exportSid)}/export?format=json` : undefined}
            className={`inline-flex items-center gap-1.5 px-3 py-1.5 rounded-[3px] border border-[var(--border-hairline)] hover:border-[var(--border-strong)] bg-[var(--bg-surface)] text-[12px] font-medium text-[var(--ink-primary)] ${!exportSid || !filtered.length ? "opacity-45 pointer-events-none" : ""}`}
          >
            <DownloadSimple className="w-3.5 h-3.5" />
            JSON
          </a>
          <a
            href={exportSid ? `/api/sessions/${encodeURIComponent(exportSid)}/export?format=md` : undefined}
            className={`inline-flex items-center gap-1.5 px-3 py-1.5 rounded-[3px] border border-[var(--border-hairline)] hover:border-[var(--border-strong)] bg-[var(--bg-surface)] text-[12px] font-medium text-[var(--ink-primary)] ${!exportSid || !filtered.length ? "opacity-45 pointer-events-none" : ""}`}
          >
            <DownloadSimple className="w-3.5 h-3.5" />
            Markdown
          </a>
          <Button variant="plum" size="sm" disabled={!filtered.length} onClick={() => window.print()}>
            <Printer className="w-3.5 h-3.5" weight="duotone" />
            Print Monograph PDF
          </Button>
        </div>
      </div>

      {/* Filters */}
      <div className="no-print flex flex-wrap items-center justify-between gap-3">
        <div className="flex flex-wrap items-center gap-2">
          <label className="inline-flex items-center gap-2">
            <span className="text-[12px] font-medium text-[var(--ink-muted)]">Session</span>
            <select
              value={selectedSession}
              onChange={(e) => setSelectedSession(e.target.value)}
              className="pl-2.5 pr-7 py-1.5 rounded-[3px] border border-[var(--border-strong)] bg-[var(--bg-surface)] text-[12.5px] text-[var(--ink-primary)] tabular-nums"
            >
              {sessions
                .filter((s) => !s.is_active)
                .map((s) => (
                  <option key={s.session_id} value={s.session_id}>
                    Archived {shortId(s.session_id)} · {s.n_findings} {s.n_findings === 1 ? "finding" : "findings"} · {formatTimestamp(s.created_at)}
                  </option>
                ))}
              <option value="active">Active Session ({liveFindings.length})</option>
            </select>
          </label>

          <div className="flex items-center gap-1">
            {(["all", "conversational", "discovery"] as const).map((t) => {
              const active = triggerFilter === t;
              const activeStyle =
                t === "conversational"
                  ? "border-[var(--sec-investigate)] bg-[var(--sec-investigate-tint)] text-[var(--sec-investigate)]"
                  : t === "discovery"
                    ? "border-[var(--sec-discovery)] bg-[var(--sec-discovery-tint)] text-[var(--sec-discovery)]"
                    : "border-[var(--sec-audit)] bg-[var(--sec-audit-tint)] text-[var(--ink-primary)]";
              return (
                <button
                  key={t}
                  type="button"
                  onClick={() => setTriggerFilter(t)}
                  className={`px-2.5 py-1 rounded-[2px] border text-[12px] font-medium capitalize cursor-pointer ${
                    active
                      ? activeStyle
                      : "border-[var(--border-hairline)] bg-[var(--bg-surface)] text-[var(--ink-muted)] hover:border-[var(--border-strong)]"
                  }`}
                >
                  {t}
                </button>
              );
            })}
          </div>

          <div className="flex items-center gap-1">
            {(
              [
                { id: "all", label: "All Claims" },
                { id: "verified", label: "Verified Only" },
                { id: "warnings", label: "Has Warnings" },
              ] as const
            ).map((v) => (
              <button
                key={v.id}
                type="button"
                onClick={() => setVerifyFilter(v.id)}
                className={`px-2.5 py-1 rounded-[2px] border text-[12px] font-medium cursor-pointer ${
                  verifyFilter === v.id
                    ? "border-[var(--sec-audit)] bg-[var(--sec-audit-tint)] text-[var(--ink-primary)]"
                    : "border-[var(--border-hairline)] bg-[var(--bg-surface)] text-[var(--ink-muted)] hover:border-[var(--border-strong)]"
                }`}
              >
                {v.label}
              </button>
            ))}
          </div>
        </div>

        <div className="relative">
          <MagnifyingGlass className="w-3.5 h-3.5 absolute left-2.5 top-2.5 text-[var(--ink-muted)]" />
          <input
            value={query}
            onChange={(e) => setQuery(e.target.value)}
            placeholder="Search inquiries…"
            className="pl-8 pr-3 py-1.5 w-56 rounded-[3px] border border-[var(--border-hairline)] focus:border-[var(--sec-audit)] focus-visible:outline-none bg-[var(--bg-surface)] text-[13px] text-[var(--ink-primary)]"
          />
        </div>
      </div>

      {/* Chronological Audit Table */}
      <div className="no-print rounded-[3px] border border-[var(--border-strong)] bg-[var(--bg-surface)] overflow-x-auto">
        {loading ? (
          <div className="p-10 text-center text-[13px] text-[var(--ink-muted)]">
            Loading archived records…
          </div>
        ) : filtered.length === 0 ? (
          <div className="p-10 text-center space-y-2">
            <Notebook className="w-7 h-7 mx-auto text-[var(--sec-audit)] opacity-65" weight="duotone" />
            <div>
              <MonoLabel>No Audit Records</MonoLabel>
            </div>
            <p className="text-[13.5px] text-[var(--ink-muted)]">
              Run an investigation or select an archived session above to inspect tool traces.
            </p>
          </div>
        ) : (
          <table className="w-full border-collapse text-left min-w-[820px]">
            <thead>
              <tr className="border-b border-[var(--border-strong)] bg-[var(--bg-surface-elevated)]">
                <th className="px-4 py-2.5">
                  <button
                    type="button"
                    onClick={() => toggleSort("created_at")}
                    className="inline-flex items-center gap-1 text-[11.5px] font-semibold tracking-[0.02em] text-[var(--ink-muted)] hover:text-[var(--ink-primary)] cursor-pointer"
                  >
                    Timestamp <ArrowsDownUp className="w-3 h-3" />
                  </button>
                </th>
                <th className="px-4 py-2.5 text-[11.5px] font-semibold tracking-[0.02em] text-[var(--ink-muted)]">
                  Session
                </th>
                <th className="px-4 py-2.5 text-[11.5px] font-semibold tracking-[0.02em] text-[var(--ink-muted)]">
                  Trigger
                </th>
                <th className="px-4 py-2.5 text-[11.5px] font-semibold tracking-[0.02em] text-[var(--ink-muted)]">
                  Inquiry / Question
                </th>
                <th className="px-4 py-2.5">
                  <button
                    type="button"
                    onClick={() => toggleSort("tool_call_count")}
                    className="inline-flex items-center gap-1 text-[11.5px] font-semibold tracking-[0.02em] text-[var(--ink-muted)] hover:text-[var(--ink-primary)] cursor-pointer"
                  >
                    Tools <ArrowsDownUp className="w-3 h-3" />
                  </button>
                </th>
                <th className="px-4 py-2.5">
                  <button
                    type="button"
                    onClick={() => toggleSort("claims")}
                    className="inline-flex items-center gap-1 text-[11.5px] font-semibold tracking-[0.02em] text-[var(--ink-muted)] hover:text-[var(--ink-primary)] cursor-pointer"
                  >
                    Claims <ArrowsDownUp className="w-3 h-3" />
                  </button>
                </th>
                <th className="px-4 py-2.5 text-[11.5px] font-semibold tracking-[0.02em] text-[var(--ink-muted)]">
                  Status
                </th>
              </tr>
            </thead>
            <tbody className="divide-y divide-[var(--border-hairline)]">
              {filtered.map((f) => (
                <tr
                  key={f.finding_id}
                  onClick={() => setActiveDetail(f)}
                  className="hover:bg-[var(--bg-surface-elevated)] cursor-pointer transition-colors"
                >
                  <td className="px-4 py-3 text-[12.5px] text-[var(--ink-muted)] whitespace-nowrap tabular-nums">
                    {formatTimestamp(f.created_at)}
                  </td>
                  <td className="px-4 py-3 font-[family-name:var(--font-mono)] text-[11.5px] text-[var(--ink-secondary)]">
                    {shortId(f.session_id)}
                  </td>
                  <td className="px-4 py-3">
                    <Badge tone={f.trigger === "discovery" ? "ochre" : "teal"}>
                      {f.trigger === "discovery" ? (
                        <Binoculars className="w-3 h-3" weight="duotone" />
                      ) : (
                        <ChatCenteredText className="w-3 h-3" weight="duotone" />
                      )}
                      {f.trigger}
                    </Badge>
                  </td>
                  <td className="px-4 py-3 text-[13.5px] text-[var(--ink-primary)] max-w-[360px] truncate">
                    {f.question}
                  </td>
                  <td className="px-4 py-3 text-[13px] text-[var(--ink-secondary)] tabular-nums">
                    {f.tool_call_count}
                  </td>
                  <td className="px-4 py-3 text-[12.5px] tabular-nums whitespace-nowrap">
                    <span className="text-[var(--verify-emerald)] font-medium">{f.numerical_claims.length} verified</span>
                    {f.unverified_numerical_claims.length > 0 && (
                      <span className="text-[var(--warn-amber)] ml-2 font-medium">
                        +{f.unverified_numerical_claims.length} flagged
                      </span>
                    )}
                  </td>
                  <td className="px-4 py-3">
                    {f.error ? (
                      <Badge tone="rose">Err</Badge>
                    ) : f.hit_limit ? (
                      <Badge tone="amber">Limit</Badge>
                    ) : (
                      <Badge tone="emerald">OK</Badge>
                    )}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        )}
      </div>

      {/* Print-only Full Monograph Output */}
      <div className="print-only space-y-6">
        <div className="border-b border-black pb-4 mb-6">
          <h1 className="font-[family-name:var(--font-serif)] text-[32px] font-semibold">
            DataChef Investigation Monograph
          </h1>
          <p className="font-[family-name:var(--font-mono)] text-[11px] uppercase tracking-[0.06em] mt-1">
            Session {shortId(exportSid, 12)} · {filtered.length} Findings
          </p>
        </div>
        {filtered.map((f, idx) => (
          <FindingCard key={f.finding_id} finding={f} figureIndex={idx + 1} defaultExpanded />
        ))}
      </div>

      {/* Detail Sheet Drawer on Row Click */}
      <AnimatePresence>
        {activeDetail && (
          <>
            <motion.div
              initial={{ opacity: 0 }}
              animate={{ opacity: 1 }}
              exit={{ opacity: 0 }}
              onClick={() => setActiveDetail(null)}
              className="no-print fixed inset-0 z-40"
              style={{ backgroundColor: "var(--backdrop-scrim)" }}
            />
            <motion.div
              initial={{ x: "100%" }}
              animate={{ x: 0 }}
              exit={{ x: "100%" }}
              transition={{ type: "spring", stiffness: 360, damping: 36 }}
              className="no-print fixed top-0 right-0 bottom-0 z-40 w-full max-w-[780px] overflow-y-auto border-l border-[var(--border-strong)] bg-[var(--bg-canvas)] p-5 md:p-6"
              style={{ boxShadow: "var(--shadow-float)" }}
            >
              <div className="flex items-center justify-between mb-4">
                <MonoLabel className="text-[var(--sec-audit)]">Archived Finding Detail</MonoLabel>
                <button
                  type="button"
                  onClick={() => setActiveDetail(null)}
                  className="p-1.5 rounded-[3px] border border-[var(--border-hairline)] hover:border-[var(--border-strong)] text-[var(--ink-muted)] hover:text-[var(--ink-primary)] cursor-pointer"
                >
                  <X className="w-4 h-4" weight="bold" />
                </button>
              </div>
              <FindingCard finding={activeDetail} figureIndex={1} defaultExpanded />
            </motion.div>
          </>
        )}
      </AnimatePresence>
    </div>
  );
}
