import { useNavigation } from "../../hooks/navigation";
import { useState } from "react";
import { motion } from "framer-motion";
import {
  ArrowCounterClockwise,
  Binoculars,
  ChatCenteredText,
  ClockCounterClockwise,
  Moon,
  Notebook,
  SlidersHorizontal,
  Sun,
  Table,
} from "@phosphor-icons/react";
import { BrandMark } from "./BrandMark";
import { useAppStore } from "../../store/useAppStore";
import type { PageRoute } from "../../types/datachef";

interface NavItem {
  id: PageRoute;
  label: string;
  colorVar: string;
  tintVar: string;
  icon: typeof Table;
}

const NAV_ITEMS: NavItem[] = [
  { id: "ingestion", label: "Ingestion", colorVar: "var(--sec-ingestion)", tintVar: "var(--sec-ingestion-tint)", icon: Table },
  { id: "investigate", label: "Investigate", colorVar: "var(--sec-investigate)", tintVar: "var(--sec-investigate-tint)", icon: ChatCenteredText },
  { id: "discovery", label: "Discovery", colorVar: "var(--sec-discovery)", tintVar: "var(--sec-discovery-tint)", icon: Binoculars },
  { id: "audit", label: "Audit", colorVar: "var(--sec-audit)", tintVar: "var(--sec-audit-tint)", icon: Notebook },
];

export function FloatingDock({ onReset, resetting, providerFailed }: {
  onReset: () => void;
  resetting: boolean;
  providerFailed: boolean;
}) {
  const { route, setRoute } = useNavigation();
  const {
    setAuditPreferPast,
    profile,
    theme,
    toggleTheme,
    providerStatus,
    mockMode,
    setSettingsOpen,
  } = useAppStore();
  const [confirmReset, setConfirmReset] = useState(false);
  const [brandHover, setBrandHover] = useState(false);

  const engineTone = mockMode
    ? "var(--warn-amber)"
    : providerStatus?.connected
      ? "var(--verify-emerald)"
      : "var(--error-rose)";

  const engineShort = mockMode
    ? "Preview"
    : providerStatus
      ? providerStatus.provider === "ollama"
        ? `Ollama · ${providerStatus.model.split("/").pop() || "—"}`
        : `HF · ${providerStatus.model.split("/").pop() || "—"}`
      : providerFailed ? "Status unavailable" : "Checking…";

  return (
    <header className="no-print fixed top-0 left-0 right-0 z-40 h-16 px-4 md:px-6 flex items-center justify-between pointer-events-none">
      {/* Left: Brand */}
      <div className="pointer-events-auto flex items-center">
        <button
          type="button"
          onClick={() => setRoute("ingestion")}
          onMouseEnter={() => setBrandHover(true)}
          onMouseLeave={() => setBrandHover(false)}
          onFocus={() => setBrandHover(true)}
          onBlur={() => setBrandHover(false)}
          className="cursor-pointer transition-opacity hover:opacity-90 flex items-center"
          title="Return to Dataset Ingestion"
        >
          <BrandMark hovered={brandHover} />
        </button>
      </div>

      {/* Center: Floating Mineral-Coded Dock (only once dataset is loaded) */}
      {profile && (
        <motion.nav
          initial={{ opacity: 0, y: -8 }}
          animate={{ opacity: 1, y: 0 }}
          transition={{ duration: 0.22, ease: [0.22, 1, 0.36, 1] }}
          aria-label="Primary navigation"
          className="pointer-events-auto flex items-center gap-0.5 p-[3px] rounded-[3px] border border-[var(--border-strong)]"
          style={{
            backgroundColor: "var(--dock-glass)",
            backdropFilter: "blur(12px)",
            boxShadow: "var(--shadow-float)",
          }}
        >
          {NAV_ITEMS.map((item) => {
            const Icon = item.icon;
            const active = route === item.id;
            return (
              <button
                key={item.id}
                aria-label={item.label}
                aria-current={active ? "page" : undefined}
                type="button"
                onClick={() => {
                  if (item.id === "audit") setAuditPreferPast(false);
                  setRoute(item.id);
                }}
                className={`relative px-2.5 sm:px-3.5 py-1.5 flex items-center gap-1.5 text-[12.5px] font-medium rounded-[2px] cursor-pointer transition-colors ${
                  active ? "text-[var(--ink-primary)]" : "text-[var(--ink-muted)] hover:text-[var(--ink-primary)]"
                }`}
              >
                {active && (
                  <motion.span
                    layoutId="dock-active-tab"
                    transition={{ type: "spring", stiffness: 420, damping: 34 }}
                    className="absolute inset-0 rounded-[2px]"
                    style={{
                      backgroundColor: item.tintVar,
                      borderBottom: `2px solid ${item.colorVar}`,
                    }}
                  />
                )}
                <Icon
                  className="relative z-10 w-[15px] h-[15px] shrink-0"
                  weight={active ? "duotone" : "regular"}
                  style={{ color: active ? item.colorVar : undefined }}
                />
                <span className={`relative z-10 ${active ? "inline" : "hidden sm:inline"}`}>{item.label}</span>
              </button>
            );
          })}
        </motion.nav>
      )}

      {/* Right: Past Sessions (with history icon), Single Engine/Config Trigger, Theme, Reset */}
      <div className="pointer-events-auto flex items-center gap-2">
        {!profile && (
          <button
            type="button"
            aria-label={route === "audit" ? "Back to Upload" : "Past Sessions"}
            onClick={() => {
              if (route === "audit") {
                setRoute("ingestion");
              } else {
                setAuditPreferPast(true);
                setRoute("audit");
              }
            }}
            className={`inline-flex items-center gap-1.5 px-2.5 py-1.5 rounded-[3px] border text-[12px] font-medium cursor-pointer transition-colors ${
              route === "audit"
                ? "border-[var(--sec-audit)] bg-[var(--sec-audit-tint)] text-[var(--sec-audit)]"
                : "border-transparent hover:border-[var(--border-hairline)] text-[var(--ink-secondary)] hover:text-[var(--sec-audit)]"
            }`}
          >
            <ClockCounterClockwise
              className="w-[15px] h-[15px] shrink-0"
              weight={route === "audit" ? "duotone" : "regular"}
            />
            <span className="hidden sm:inline">
              {route === "audit" ? "Back to Upload" : "Past Sessions"}
            </span>
          </button>
        )}

        {/* Single unified configuration & engine status button */}
        <button
          type="button"
          onClick={() => setSettingsOpen(true)}
          aria-label={`${engineShort} — Engine and preview settings`}
          title="Configure provider and preview mode"
          className="inline-flex items-center gap-2 px-2.5 py-1.5 rounded-[3px] border border-[var(--border-hairline)] hover:border-[var(--border-strong)] text-[11.5px] font-[family-name:var(--font-sans)] font-medium text-[var(--ink-secondary)] hover:text-[var(--ink-primary)] cursor-pointer transition-colors"
          style={{ backgroundColor: "var(--dock-glass)", backdropFilter: "blur(10px)" }}
        >
          <span
            className="w-[6px] h-[6px] rounded-full shrink-0"
            style={{ backgroundColor: engineTone }}
          />
          <span className="hidden sm:inline max-w-[148px] truncate">{engineShort}</span>
          <SlidersHorizontal className="w-[14px] h-[14px] opacity-75 shrink-0" weight="regular" />
        </button>

        <button
          type="button"
          onClick={toggleTheme}
          aria-label="Toggle color theme"
          title={theme === "light" ? "Switch to Dark Charcoal" : "Switch to Archival Paper"}
          className="p-1.5 rounded-[3px] border border-[var(--border-hairline)] hover:border-[var(--border-strong)] text-[var(--ink-secondary)] hover:text-[var(--ink-primary)] cursor-pointer transition-colors"
          style={{ backgroundColor: "var(--dock-glass)", backdropFilter: "blur(10px)" }}
        >
          {theme === "light" ? (
            <Moon className="w-[15px] h-[15px]" weight="duotone" />
          ) : (
            <Sun className="w-[15px] h-[15px]" weight="duotone" />
          )}
        </button>

        {profile && (
          <div className="relative">
            <button
              type="button"
              onClick={() => setConfirmReset((v) => !v)}
              disabled={resetting}
              aria-label="Reset session"
              title="Reset current session"
              className="p-1.5 rounded-[3px] border border-[var(--border-hairline)] hover:border-[var(--error-rose)]/50 text-[var(--ink-secondary)] hover:text-[var(--error-rose)] cursor-pointer transition-colors"
              style={{ backgroundColor: "var(--dock-glass)", backdropFilter: "blur(10px)" }}
            >
              <ArrowCounterClockwise className="w-[15px] h-[15px]" weight="regular" />
            </button>
            {confirmReset && (
              <div
                className="absolute right-0 top-10 w-56 p-3 rounded-[3px] border border-[var(--border-strong)] bg-[var(--bg-surface)] z-50"
                style={{ boxShadow: "var(--shadow-float)" }}
              >
                <p className="text-[12.5px] text-[var(--ink-secondary)] mb-2.5 leading-snug">
                  Clear the active workspace? Completed investigations remain saved on disk.
                </p>
                <div className="flex justify-end gap-1.5">
                  <button
                    type="button"
                    onClick={() => setConfirmReset(false)}
                    className="px-2 py-1 text-[11px] font-[family-name:var(--font-mono)] border border-[var(--border-hairline)] rounded-[2px] text-[var(--ink-secondary)] hover:text-[var(--ink-primary)] cursor-pointer"
                  >
                    Cancel
                  </button>
                  <button
                    type="button"
                    onClick={() => {
                      setConfirmReset(false);
                      onReset();
                    }}
                    className="px-2 py-1 text-[11px] font-[family-name:var(--font-mono)] bg-[var(--error-rose)] text-[var(--on-accent)] rounded-[2px] cursor-pointer hover:opacity-90"
                  >
                    Reset
                  </button>
                </div>
              </div>
            )}
          </div>
        )}
      </div>
    </header>
  );
}
