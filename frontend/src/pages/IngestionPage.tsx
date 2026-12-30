import { useDatasetQuery, useReplaceDataset } from "../hooks/queries";
import { useNavigation } from "../hooks/navigation";
import React, { useMemo, useRef, useState } from "react";
import { AnimatePresence, motion } from "framer-motion";
import {
  ArrowLeft,
  ArrowRight,
  Binoculars,
  Boat,
  CalendarBlank,
  CaretDown,
  CaretLeft,
  CaretRight,
  ChartBar,
  ChatCenteredText,
  Copy,
  FileArrowUp,
  Fingerprint,
  Hash,
  Info,
  MagnifyingGlass,
  SealCheck,
  Stack,
  TextT,
} from "@phosphor-icons/react";
import { CornerMarks } from "../components/layout/CornerMarks";
import { Badge, Button, MonoLabel, type BadgeTone } from "../components/ui/Primitives";
import { MiniSparkline } from "../components/charts/MiniSparkline";
import { fetchPreview, fetchSparklines } from "../lib/api";
import { formatInt, formatNumber, formatPct, isNumericStats, shortId } from "../lib/format";
import { useAppStore } from "../store/useAppStore";
import type { ColumnRole } from "../types/datachef";

const ROLE_META: Record<ColumnRole, { tone: BadgeTone; colorVar: string; icon: typeof Hash }> = {
  numeric: { tone: "steel", colorVar: "var(--sec-ingestion)", icon: Hash },
  categorical: { tone: "teal", colorVar: "var(--sec-investigate)", icon: Stack },
  datetime: { tone: "ochre", colorVar: "var(--sec-discovery)", icon: CalendarBlank },
  text: { tone: "plum", colorVar: "var(--sec-audit)", icon: TextT },
  id: { tone: "neutral", colorVar: "var(--ink-muted)", icon: Fingerprint },
  unknown: { tone: "neutral", colorVar: "var(--ink-muted)", icon: Hash },
};

export function IngestionPage() {
  const { setRoute } = useNavigation();
  const { profile, pushToast } = useAppStore();
  const [dragging, setDragging] = useState(false);
  const [loadingLabel, setLoadingLabel] = useState<string | null>(null);
  const [activeTab, setActiveTab] = useState<"schema" | "preview">("schema");
  const [roleFilter, setRoleFilter] = useState<"all" | ColumnRole>("all");
  const [colSearch, setColSearch] = useState("");
  const [expandedCol, setExpandedCol] = useState<string | null>(null);

  const [previewPage, setPreviewPage] = useState(0);
  const [showUploader, setShowUploader] = useState(false);
  const [infoHover, setInfoHover] = useState(false);
  const fileInputRef = useRef<HTMLInputElement | null>(null);

  const PAGE_SIZE = 25;

  const { mutateAsync: replaceDataset } = useReplaceDataset();
  const { data: sparklines = {} } = useDatasetQuery(["sparklines"], fetchSparklines);
  const { data: preview, isError: previewFailed } = useDatasetQuery(
    ["preview", previewPage], () => fetchPreview(previewPage * PAGE_SIZE, PAGE_SIZE), activeTab === "preview",
  );

  const handleFile = async (file: File) => {
    setLoadingLabel(`Parsing & profiling ${file.name}…`);
    try {
      const res = await replaceDataset(file);
      setPreviewPage(0);
      setActiveTab("schema");
      setShowUploader(false);
      pushToast(`Profiled ${res.profile.source_path} (${formatInt(res.profile.row_count)} rows).`, "success");
    } catch (err) {
      pushToast(err instanceof Error ? err.message : "Upload failed.", "error");
    } finally {
      setLoadingLabel(null);
    }
  };

  const handleSample = async (name: "ecommerce" | "titanic") => {
    setLoadingLabel(`Generating ${name} sample dataset…`);
    try {
      const res = await replaceDataset(name);
      setPreviewPage(0);
      setActiveTab("schema");
      setShowUploader(false);
      pushToast(`Loaded ${res.profile.source_path}.`, "success");
    } catch (err) {
      pushToast(err instanceof Error ? err.message : "Failed to load sample.", "error");
    } finally {
      setLoadingLabel(null);
    }
  };

  const onDrop = (e: React.DragEvent) => {
    e.preventDefault();
    setDragging(false);
    const file = e.dataTransfer.files?.[0];
    if (file && !loadingLabel) handleFile(file);
  };

  const filteredColumns = useMemo(() => {
    if (!profile) return [];
    const q = colSearch.trim().toLowerCase();
    return profile.columns.filter((c) => {
      const matchRole = roleFilter === "all" || c.inferred_role === roleFilter;
      const matchQ = !q || c.name.toLowerCase().includes(q) || c.dtype.toLowerCase().includes(q);
      return matchRole && matchQ;
    });
  }, [profile, roleFilter, colSearch]);

  const roleCounts = useMemo(() => {
    const counts: Record<string, number> = {};
    if (!profile) return counts;
    for (const c of profile.columns) {
      counts[c.inferred_role] = (counts[c.inferred_role] || 0) + 1;
    }
    return counts;
  }, [profile]);

  const totalNullPct = useMemo(() => {
    if (!profile || profile.row_count === 0 || profile.column_count === 0) return 0;
    const totalNulls = profile.columns.reduce((sum, c) => sum + c.null_count, 0);
    return (totalNulls / (profile.row_count * profile.column_count)) * 100;
  }, [profile]);

  // Empty Onboarding / Switch-Dataset View — fits cleanly in viewport with zero scroll
  if (!profile || showUploader) {
    return (
      <div className="min-h-[calc(100vh-64px)] flex flex-col justify-center max-w-[760px] mx-auto px-4 md:px-6 py-4">
        <input
          ref={fileInputRef}
          type="file" aria-label="Dataset file"
          accept=".csv,.parquet"
          className="hidden"
          onChange={(e) => {
            const f = e.target.files?.[0];
            if (f) handleFile(f);
            e.target.value = "";
          }}
        />

        {profile && (
          <div className="flex justify-center mb-4">
            <button
              type="button"
              onClick={() => setShowUploader(false)}
              className="inline-flex items-center gap-1.5 text-[12.5px] font-medium text-[var(--ink-muted)] hover:text-[var(--ink-primary)] cursor-pointer transition-colors"
            >
              <ArrowLeft className="w-3.5 h-3.5" weight="bold" />
              Back to {profile.source_path}
            </button>
          </div>
        )}

        <motion.div
          initial={{ opacity: 0, y: 6 }}
          animate={{ opacity: 1, y: 0 }}
          transition={{ duration: 0.22, ease: [0.22, 1, 0.36, 1] }}
          className="relative z-30 text-center mb-7"
        >
          <h1 className="font-[family-name:var(--font-serif)] text-[28px] md:text-[34px] font-medium leading-[1.18] tracking-[-0.02em] text-[var(--ink-primary)]">
            Upload a table to begin investigation.
            {/* Small inline hoverable Local-First privacy boundary icon glued right next to the title text */}
            <span
              className="relative inline-flex items-center justify-center align-middle ml-1.5 -translate-y-[2px]"
              onMouseEnter={() => setInfoHover(true)}
              onMouseLeave={() => setInfoHover(false)}
            >
              <button
                type="button"
                aria-label="Local-first data boundary information"
                aria-expanded={infoHover}
                onFocus={() => setInfoHover(true)}
                onBlur={() => setInfoHover(false)}
                className="w-6 h-6 flex items-center justify-center rounded-full text-[var(--ink-muted)] hover:text-[var(--ink-primary)] hover:bg-[var(--bg-surface-elevated)] transition-colors cursor-default"
              >
                <Info className="w-[16px] h-[16px]" weight="regular" />
              </button>

              <AnimatePresence>
                {infoHover && (
                  <motion.span
                    role="tooltip"
                    initial={{ opacity: 0, y: 4 }}
                    animate={{ opacity: 1, y: 0 }}
                    exit={{ opacity: 0, y: 4 }}
                    transition={{ duration: 0.14, ease: [0.22, 1, 0.36, 1] }}
                    className="block absolute right-0 sm:left-1/2 sm:right-auto sm:-translate-x-1/2 bottom-full mb-2.5 w-[280px] p-3 rounded-[3px] border border-[var(--border-strong)] bg-[var(--bg-surface)] z-50 text-left font-[family-name:var(--font-sans)] font-normal tracking-normal"
                    style={{ boxShadow: "var(--shadow-float)" }}
                  >
                    <span className="flex items-start gap-2">
                      <SealCheck className="w-4 h-4 text-[var(--verify-emerald)] shrink-0 mt-0.5" weight="duotone" />
                      <span className="block space-y-1">
                        <span className="block text-[11px] font-semibold uppercase tracking-[0.05em] text-[var(--verify-emerald)]">
                          Local-first boundary
                        </span>
                        <span className="block text-[12px] leading-[1.48] text-[var(--ink-secondary)]">
                          Raw rows stay strictly in local memory. Only schemas, aggregate stats, and bounded tool summaries are sent to an inference model.
                        </span>
                      </span>
                    </span>
                  </motion.span>
                )}
              </AnimatePresence>
            </span>
          </h1>

          <p className="text-[14.5px] text-[var(--ink-secondary)] max-w-xl mx-auto leading-relaxed mt-2">
            Polars &amp; SciPy profiling, with every figure cited to its computation.
          </p>
        </motion.div>

        {/* Architectural Dropzone */}
        <motion.div
          initial={{ opacity: 0, y: 8 }}
          animate={{ opacity: 1, y: 0 }}
          transition={{ duration: 0.24, delay: 0.04, ease: [0.22, 1, 0.36, 1] }}
          onDragOver={(e) => {
            e.preventDefault();
            setDragging(true);
          }}
          onDragLeave={() => setDragging(false)}
          onDrop={onDrop}
          onClick={() => !loadingLabel && fileInputRef.current?.click()}
          role="button"
          aria-busy={!!loadingLabel}
          tabIndex={0}
          onKeyDown={(e) => {
            if ((e.key === "Enter" || e.key === " ") && !loadingLabel) {
              e.preventDefault();
              fileInputRef.current?.click();
            }
          }}
          className={`relative w-full max-w-[640px] mx-auto h-[196px] px-6 flex flex-col items-center justify-center rounded-[3px] border border-dashed cursor-pointer transition-colors ${
            dragging
              ? "border-[var(--sec-ingestion)] bg-[var(--sec-ingestion-tint)]"
              : "border-[var(--border-strong)] bg-[var(--bg-surface)] hover:border-[var(--sec-ingestion)]"
          }`}
        >
          <CornerMarks active={dragging} colorVar="var(--sec-ingestion)" />

          <div
            className="w-11 h-11 rounded-[3px] border flex items-center justify-center mb-3.5 transition-colors"
            style={{
              borderColor: dragging ? "var(--sec-ingestion)" : "var(--border-strong)",
              backgroundColor: "var(--bg-surface-elevated)",
              color: dragging ? "var(--sec-ingestion)" : "var(--ink-primary)",
            }}
          >
            <FileArrowUp className="w-[22px] h-[22px]" weight="regular" />
          </div>

          {loadingLabel ? (
            <div className="text-center space-y-1.5">
              <p className="text-[13px] font-medium text-[var(--sec-ingestion)] animate-pulse">
                {loadingLabel}
              </p>
              <p className="text-[11.5px] text-[var(--ink-muted)]">
                Parsing table · Inferring roles · Computing moments
              </p>
            </div>
          ) : (
            <>
              <p className="text-[15px] text-[var(--ink-primary)] font-medium">
                Drop a CSV or Parquet file here, or{" "}
                <span className="text-[var(--sec-ingestion)] underline underline-offset-4">browse disk</span>
              </p>
              <p className="text-[12px] text-[var(--ink-muted)] mt-1.5 tabular-nums">
                CSV or Parquet · up to 200 MB
              </p>
            </>
          )}
        </motion.div>

        {/* Reference Dataset Cards */}
        <motion.div
          initial={{ opacity: 0, y: 8 }}
          animate={{ opacity: 1, y: 0 }}
          transition={{ duration: 0.26, delay: 0.08, ease: [0.22, 1, 0.36, 1] }}
          className="mt-6 w-full max-w-[640px] mx-auto"
        >
          <div className="flex items-center gap-3 mb-3">
            <span className="h-[1px] flex-1 bg-[var(--border-hairline)]" />
            <MonoLabel>Or open a reference table</MonoLabel>
            <span className="h-[1px] flex-1 bg-[var(--border-hairline)]" />
          </div>
          <div className="grid grid-cols-1 sm:grid-cols-2 gap-3">
            {(
              [
                {
                  id: "ecommerce" as const,
                  title: "Ecommerce Orders",
                  meta: "600 rows · 9 cols",
                  cols: "order_date, region, category, sales, profit",
                  icon: ChartBar,
                  colorVar: "var(--sec-investigate)",
                  tintVar: "var(--sec-investigate-tint)",
                },
                {
                  id: "titanic" as const,
                  title: "Titanic Passengers",
                  meta: "500 rows · 7 cols",
                  cols: "survived, pclass, sex, age, fare, embark_town",
                  icon: Boat,
                  colorVar: "var(--sec-discovery)",
                  tintVar: "var(--sec-discovery-tint)",
                },
              ]
            ).map((s) => {
              const Icon = s.icon;
              return (
                <button
                  key={s.id}
                  type="button"
                  disabled={Boolean(loadingLabel)}
                  onClick={() => handleSample(s.id)}
                  className="group relative text-left p-3.5 rounded-[3px] border border-[var(--border-hairline)] hover:border-[var(--border-strong)] bg-[var(--bg-surface)] cursor-pointer transition-colors disabled:opacity-50"
                >
                  <CornerMarks colorVar={s.colorVar} />
                  <div className="flex items-start gap-3">
                    <span
                      className="w-8 h-8 rounded-[3px] border border-[var(--border-hairline)] flex items-center justify-center shrink-0 mt-0.5"
                      style={{ backgroundColor: s.tintVar, color: s.colorVar }}
                    >
                      <Icon className="w-[18px] h-[18px]" weight="duotone" />
                    </span>
                    <div className="min-w-0 flex-1">
                      <div className="flex items-center justify-between gap-2">
                        <span className="font-[family-name:var(--font-serif)] text-[16.5px] font-medium text-[var(--ink-primary)] leading-tight">
                          {s.title}
                        </span>
                        <ArrowRight
                          className="w-3.5 h-3.5 group-hover:translate-x-0.5 transition-transform shrink-0"
                          weight="bold"
                          style={{ color: s.colorVar }}
                        />
                      </div>
                      <div
                        className="text-[12px] font-medium tabular-nums mt-0.5"
                        style={{ color: s.colorVar }}
                      >
                        {s.meta}
                      </div>
                      <div className="text-[11.5px] text-[var(--ink-muted)] truncate mt-0.5">
                        {s.cols}
                      </div>
                    </div>
                  </div>
                </button>
              );
            })}
          </div>
        </motion.div>
      </div>
    );
  }

  // Loaded Profile Dashboard
  const totalPages = preview ? Math.max(1, Math.ceil(preview.total_rows / PAGE_SIZE)) : 1;

  return (
    <div className="max-w-7xl mx-auto px-4 md:px-6 pt-5 pb-20 space-y-6">
      <input
        ref={fileInputRef}
        type="file" aria-label="Dataset file"
        accept=".csv,.parquet"
        className="hidden"
        onChange={(e) => {
          const f = e.target.files?.[0];
          if (f) handleFile(f);
          e.target.value = "";
        }}
      />

      {/* Context Header (eyebrow removed) */}
      <div className="flex flex-wrap items-end justify-between gap-4">
        <div>
          <h1 className="font-[family-name:var(--font-serif)] text-[28px] md:text-[34px] font-medium tracking-[-0.02em] text-[var(--ink-primary)] leading-tight">
            {profile.source_path}
          </h1>
          {profile.dataset_fingerprint && (
            <button
              type="button"
              onClick={() => {
                navigator.clipboard?.writeText(profile.dataset_fingerprint);
                pushToast("Dataset fingerprint copied.", "info");
              }}
              className="mt-1 inline-flex items-center gap-1.5 font-[family-name:var(--font-mono)] text-[11px] text-[var(--ink-muted)] hover:text-[var(--ink-primary)] cursor-pointer"
            >
              {profile.dataset_fingerprint.startsWith("sha")
                ? shortId(profile.dataset_fingerprint, 16)
                : `sha:${shortId(profile.dataset_fingerprint, 12)}`}
              <Copy className="w-3 h-3" />
            </button>
          )}
        </div>

        <div className="flex flex-wrap items-center gap-2">
          <Button variant="ghost" size="sm" onClick={() => setShowUploader(true)}>
            <FileArrowUp className="w-3.5 h-3.5" weight="regular" />
            Upload New
          </Button>
          <Button variant="ochre" size="sm" onClick={() => setRoute("discovery")}>
            <Binoculars className="w-3.5 h-3.5" weight="duotone" />
            Run Discovery
          </Button>
          <Button variant="teal" size="sm" onClick={() => setRoute("investigate")}>
            <ChatCenteredText className="w-3.5 h-3.5" weight="duotone" />
            Start Investigation
          </Button>
        </div>
      </div>

      {/* 4-KPI Architectural Strip */}
      <div className="relative grid grid-cols-2 lg:grid-cols-4 rounded-[3px] border border-[var(--border-strong)] bg-[var(--bg-surface)] divide-y lg:divide-y-0 lg:divide-x divide-[var(--border-hairline)]">
        <CornerMarks colorVar="var(--sec-ingestion)" />
        {[
          { label: "Total Rows", value: formatInt(profile.row_count), tone: "var(--sec-ingestion)" },
          { label: "Total Columns", value: formatInt(profile.column_count), tone: "var(--ink-primary)" },
          {
            label: "Duplicate Rows",
            value: formatInt(profile.duplicate_row_count),
            tone: profile.duplicate_row_count > 0 ? "var(--warn-amber)" : "var(--ink-primary)",
          },
          {
            label: "Overall Missingness",
            value: formatPct(totalNullPct, 1),
            tone: totalNullPct >= 5 ? "var(--warn-amber)" : "var(--verify-emerald)",
            meter: totalNullPct,
          },
        ].map((kpi) => (
          <div key={kpi.label} className="p-5">
            <MonoLabel>{kpi.label}</MonoLabel>
            <div
              className="font-[family-name:var(--font-sans)] text-[30px] font-semibold tracking-[-0.025em] tabular-nums mt-1.5 leading-none"
              style={{ color: kpi.tone }}
            >
              {kpi.value}
            </div>
            {"meter" in kpi && typeof kpi.meter === "number" && (
              <div className="mt-3 h-[4px] w-full bg-[var(--bg-surface-elevated)] rounded-[1px] overflow-hidden">
                <div
                  className="h-full transition-all"
                  style={{
                    width: `${Math.max(kpi.meter > 0 ? 3 : 0, Math.min(100, kpi.meter))}%`,
                    backgroundColor: kpi.meter >= 5 ? "var(--warn-amber)" : "var(--verify-emerald)",
                  }}
                />
              </div>
            )}
          </div>
        ))}
      </div>

      {/* Underline Tabs */}
      <div className="border-b border-[var(--border-hairline)] flex items-center gap-6">
        {(
          [
            { id: "schema", label: `Schema & Roles (${profile.column_count})` },
            { id: "preview", label: `Row Preview (${formatInt(profile.row_count)})` },
          ] as const
        ).map((tab) => {
          const active = activeTab === tab.id;
          return (
            <button
              key={tab.id}
              aria-pressed={active}
              type="button"
              onClick={() => setActiveTab(tab.id)}
              className={`relative py-2.5 text-[13px] font-medium cursor-pointer transition-colors ${
                active ? "text-[var(--ink-primary)]" : "text-[var(--ink-muted)] hover:text-[var(--ink-primary)]"
              }`}
            >
              {tab.label}
              {active && (
                <motion.span
                  layoutId="ingestion-tab-line"
                  transition={{ type: "spring", stiffness: 420, damping: 34 }}
                  className="absolute bottom-0 left-0 right-0 h-[2px] bg-[var(--sec-ingestion)]"
                />
              )}
            </button>
          );
        })}
      </div>

      {/* Tab 1: Schema & Roles */}
      {activeTab === "schema" && (
        <div className="space-y-3">
          <div className="flex flex-wrap items-center justify-between gap-3">
            <div className="flex flex-wrap items-center gap-1.5">
              {(["all", "numeric", "categorical", "datetime", "text", "id"] as const).map((r) => {
                const count = r === "all" ? profile.column_count : roleCounts[r] || 0;
                const active = roleFilter === r;
                const meta = r === "all" ? null : ROLE_META[r];
                return (
                  <button
                    key={r}
                    type="button"
                    disabled={r !== "all" && count === 0}
                    onClick={() => setRoleFilter(r)}
                    className={`inline-flex items-center gap-1.5 px-2.5 py-1 rounded-[2px] border text-[12px] font-medium capitalize tabular-nums cursor-pointer disabled:opacity-35 disabled:cursor-not-allowed transition-colors ${
                      active
                        ? "border-[var(--sec-ingestion)] bg-[var(--sec-ingestion-tint)] text-[var(--ink-primary)]"
                        : "border-[var(--border-hairline)] bg-[var(--bg-surface)] text-[var(--ink-muted)] hover:border-[var(--border-strong)]"
                    }`}
                  >
                    {meta && (
                      <span
                        className="w-1.5 h-1.5 rounded-full shrink-0"
                        style={{ backgroundColor: meta.colorVar }}
                      />
                    )}
                    {r} ({count})
                  </button>
                );
              })}
            </div>

            <div className="relative">
              <MagnifyingGlass className="w-3.5 h-3.5 absolute left-2.5 top-2.5 text-[var(--ink-muted)]" />
              <input
                aria-label="Search columns" value={colSearch}
                onChange={(e) => setColSearch(e.target.value)}
                placeholder="Filter columns…"
                className="pl-8 pr-3 py-1.5 w-52 rounded-[3px] border border-[var(--border-hairline)] focus:border-[var(--sec-ingestion)] focus-visible:outline-none bg-[var(--bg-surface)] text-[13px] text-[var(--ink-primary)]"
              />
            </div>
          </div>

          <div className="relative rounded-[3px] border border-[var(--border-hairline)] bg-[var(--bg-surface)] overflow-x-auto">
            <table className="w-full border-collapse text-left min-w-[780px]">
              <thead>
                <tr className="border-b border-[var(--border-strong)] bg-[var(--bg-surface-elevated)]">
                  {["Column", "Type", "Role", "Missing", "Unique", "Distribution", "Sample Values"].map((h) => (
                    <th key={h} className="px-4 py-2.5 text-[11.5px] font-semibold text-[var(--ink-muted)] tracking-[0.02em]">
                      {h}
                    </th>
                  ))}
                </tr>
              </thead>
              <tbody className="divide-y divide-[var(--border-hairline)]">
                {filteredColumns.map((col) => {
                  const isExp = expandedCol === col.name;
                  const canExpand = isNumericStats(col.stats);
                  const meta = ROLE_META[col.inferred_role] || ROLE_META.unknown;
                  const RoleIcon = meta.icon;
                  return (
                    <React.Fragment key={col.name}>
                      <tr
                        onClick={() => canExpand && setExpandedCol(isExp ? null : col.name)}
                        className={`transition-colors ${canExpand ? "cursor-pointer hover:bg-[var(--bg-surface-elevated)]" : ""}`}
                      >
                        <td className="px-4 py-3 text-[13px] font-medium text-[var(--ink-primary)]">
                          <span className="inline-flex items-center gap-1.5">
                            {canExpand ? (
                              isExp ? (
                                <CaretDown className="w-3.5 h-3.5 text-[var(--sec-ingestion)]" weight="bold" />
                              ) : (
                                <CaretRight className="w-3.5 h-3.5 text-[var(--ink-faint)]" weight="bold" />
                              )
                            ) : (
                              <span className="w-3.5" />
                            )}
                            {canExpand ? (
                              <button type="button" aria-expanded={isExp} onClick={event => {
                                event.stopPropagation();
                                setExpandedCol(isExp ? null : col.name);
                              }}>{col.name}</button>
                            ) : col.name}
                          </span>
                        </td>
                        <td className="px-4 py-3">
                          <span className="text-[12.5px] text-[var(--ink-muted)]">
                            {col.dtype}
                          </span>
                        </td>
                        <td className="px-4 py-3">
                          <Badge tone={meta.tone}>
                            <RoleIcon className="w-3 h-3" weight="duotone" />
                            {col.inferred_role}
                          </Badge>
                        </td>
                        <td className="px-4 py-3">
                          <div className="flex items-center gap-2.5">
                            <div className="w-16 h-[4px] bg-[var(--bg-surface-elevated)] border border-[var(--border-hairline)]">
                              <div
                                className="h-full"
                                style={{
                                  width: `${Math.min(100, col.null_pct)}%`,
                                  backgroundColor: col.null_pct >= 5 ? "var(--warn-amber)" : "var(--sec-ingestion)",
                                }}
                              />
                            </div>
                            <span className="text-[12.5px] text-[var(--ink-secondary)] tabular-nums">
                              {formatPct(col.null_pct, 1)}
                            </span>
                          </div>
                        </td>
                        <td className="px-4 py-3 text-[13px] text-[var(--ink-secondary)] tabular-nums">
                          {formatInt(col.n_unique)}
                        </td>
                        <td className="px-4 py-3">
                          <MiniSparkline data={sparklines[col.name]} colorVar={meta.colorVar} />
                        </td>
                        <td className="px-4 py-3 text-[12.5px] text-[var(--ink-muted)] max-w-[230px] truncate tabular-nums">
                          {col.sample_values.slice(0, 3).map(String).join(" · ") || "—"}
                        </td>
                      </tr>
                      {isExp && isNumericStats(col.stats) && (
                        <tr className="bg-[var(--bg-surface-inset)]">
                          <td colSpan={7} className="px-8 py-3.5">
                            <div className="grid grid-cols-3 sm:grid-cols-5 lg:grid-cols-10 gap-3">
                              {[
                                ["Mean", formatNumber(col.stats.mean)],
                                ["Median", formatNumber(col.stats.median)],
                                ["Std", formatNumber(col.stats.std)],
                                ["Min", formatNumber(col.stats.min)],
                                ["Q25", formatNumber(col.stats.q25)],
                                ["Q75", formatNumber(col.stats.q75)],
                                ["Max", formatNumber(col.stats.max)],
                                ["Skew", formatNumber(col.stats.skewness)],
                                ["Kurt", formatNumber(col.stats.kurtosis)],
                                ["Outliers", formatInt(col.stats.n_outliers_iqr)],
                              ].map(([k, v]) => (
                                <div key={k}>
                                  <MonoLabel>{k}</MonoLabel>
                                  <div className="text-[13px] font-medium text-[var(--ink-primary)] tabular-nums mt-0.5">
                                    {v}
                                  </div>
                                </div>
                              ))}
                            </div>
                          </td>
                        </tr>
                      )}
                    </React.Fragment>
                  );
                })}
              </tbody>
            </table>
          </div>
        </div>
      )}

      {/* Tab 2: Row Preview (paginated 25 rows/page) */}
      {activeTab === "preview" && (
        <div className="space-y-3">
          <div role="region" aria-label="Dataset preview" tabIndex={0}
            className="rounded-[3px] border border-[var(--border-hairline)] bg-[var(--bg-surface)] overflow-auto max-h-[540px]">
            {!preview ? (
              <div className="p-8 text-center text-[13px] text-[var(--ink-muted)]">
                {previewFailed ? "Could not load preview." : "Loading preview rows…"}
              </div>
            ) : (
              <table className="w-full border-collapse text-left min-w-[700px]">
                <thead className="sticky top-0 z-10 bg-[var(--bg-surface-elevated)] border-b border-[var(--border-strong)]">
                  <tr>
                    <th className="px-3 py-2 text-[11px] font-semibold text-[var(--ink-faint)] w-12">
                      #
                    </th>
                    {preview.columns.map((c) => (
                      <th key={c.name} className="px-3 py-2 whitespace-nowrap">
                        <div className="text-[12.5px] font-semibold text-[var(--ink-primary)]">
                          {c.name}
                        </div>
                        <div className="text-[11px] font-normal text-[var(--ink-muted)]">
                          {c.dtype}
                        </div>
                      </th>
                    ))}
                  </tr>
                </thead>
                <tbody className="divide-y divide-[var(--border-hairline)]">
                  {preview.rows.map((row, rIdx) => (
                    <tr key={rIdx} className="hover:bg-[var(--bg-surface-elevated)]">
                      <td className="px-3 py-2 text-[12px] text-[var(--ink-faint)] tabular-nums">
                        {preview.offset + rIdx + 1}
                      </td>
                      {preview.columns.map((c) => {
                        const val = row[c.name];
                        return (
                          <td
                            key={c.name}
                            className="px-3 py-2 text-[13px] text-[var(--ink-secondary)] whitespace-nowrap tabular-nums"
                          >
                            {val === null || val === undefined ? (
                              <span className="italic text-[var(--ink-faint)]">null</span>
                            ) : (
                              String(val)
                            )}
                          </td>
                        );
                      })}
                    </tr>
                  ))}
                </tbody>
              </table>
            )}
          </div>

          {preview && (
            <div className="flex items-center justify-between text-[12.5px] text-[var(--ink-muted)] tabular-nums">
              <span>
                Rows {preview.offset + 1}–{Math.min(preview.offset + preview.rows.length, preview.total_rows)} of{" "}
                {formatInt(preview.total_rows)}
              </span>
              <div className="flex items-center gap-2">
                <Button
                  variant="ghost"
                  size="sm"
                  disabled={previewPage === 0}
                  onClick={() => setPreviewPage((p) => Math.max(0, p - 1))}
                >
                  <CaretLeft className="w-3.5 h-3.5" weight="bold" />
                  Prev
                </Button>
                <span>
                  Page {previewPage + 1} / {totalPages}
                </span>
                <Button
                  variant="ghost"
                  size="sm"
                  disabled={previewPage + 1 >= totalPages}
                  onClick={() => setPreviewPage((p) => Math.min(totalPages - 1, p + 1))}
                >
                  Next
                  <CaretRight className="w-3.5 h-3.5" weight="bold" />
                </Button>
              </div>
            </div>
          )}
        </div>
      )}
    </div>
  );
}
