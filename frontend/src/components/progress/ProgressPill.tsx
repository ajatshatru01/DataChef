import { useNavigation } from "../../hooks/navigation";
import { useEffect, useState } from "react";
import { AnimatePresence, motion } from "framer-motion";
import { CaretDown, CaretUp, Check, X } from "@phosphor-icons/react";
import { useAppStore } from "../../store/useAppStore";

const LABELS: Record<string, string> = {
  planning: "01 PLAN",
  validating: "02 VALIDATE",
  executing: "03 EXECUTE",
  evaluating: "04 EVALUATE",
  composing: "05 COMPOSE",
};

export function ProgressPill() {
  const { route } = useNavigation();
  const { activeRun, dismissRun } = useAppStore();
  const [expanded, setExpanded] = useState(false);
  const [elapsed, setElapsed] = useState(0);

  const visible = activeRun.running || activeRun.completed || Boolean(activeRun.error);

  useEffect(() => {
    if (!activeRun.running) return;
    setElapsed((Date.now() - activeRun.startedAt) / 1000);
    const id = setInterval(() => {
      setElapsed((Date.now() - activeRun.startedAt) / 1000);
    }, 100);
    return () => clearInterval(id);
  }, [activeRun.running, activeRun.startedAt]);

  useEffect(() => {
    if (activeRun.error) setExpanded(true);
  }, [activeRun.error]);

  useEffect(() => {
    if (!activeRun.completed) return;
    const id = setTimeout(() => {
      dismissRun();
      setExpanded(false);
    }, 4000);
    return () => clearTimeout(id);
  }, [activeRun.completed, dismissRun]);

  const activeStep = activeRun.steps.find((s) => s.status === "active") ?? activeRun.steps[activeRun.steps.length - 1];
  const sectionTone =
    route === "discovery"
      ? "var(--sec-discovery)"
      : route === "investigate"
        ? "var(--sec-investigate)"
        : "var(--sec-ingestion)";

  const dotColor = activeRun.error
    ? "var(--error-rose)"
    : activeRun.completed
      ? "var(--verify-emerald)"
      : sectionTone;

  return (
    <AnimatePresence>
      {visible && (
        <motion.div
          layout
          initial={{ opacity: 0, x: 16 }}
          animate={{ opacity: 1, x: 0 }}
          exit={{ opacity: 0, x: 16 }}
          transition={{ duration: 0.2, ease: [0.22, 1, 0.36, 1] }}
          className="pointer-events-auto flex flex-col-reverse rounded-[3px] border border-[var(--border-strong)] overflow-hidden"
          style={{
            backgroundColor: "var(--dock-glass)",
            backdropFilter: "blur(12px)",
            boxShadow: "var(--shadow-float)",
            width: expanded ? "340px" : "auto",
            maxWidth: "calc(100vw - 40px)",
          }}
        >
          <button
            type="button"
            aria-expanded={expanded}
            onClick={() => setExpanded((v) => !v)}
            className="w-full px-3 py-2 flex items-center gap-2.5 cursor-pointer"
          >
            <span
              className={`w-[6px] h-[6px] rounded-full shrink-0 ${activeRun.running ? "animate-pulse" : ""}`}
              style={{ backgroundColor: dotColor }}
            />
            <span className="font-[family-name:var(--font-mono)] text-[11px] uppercase tracking-[0.05em] text-[var(--ink-primary)] whitespace-nowrap">
              {activeRun.error
                ? "RUN HALTED"
                : activeRun.completed
                  ? "COMPLETE"
                  : activeStep
                    ? LABELS[activeStep.step]
                    : "RUNNING"}
            </span>
            <span className="font-[family-name:var(--font-mono)] text-[11px] text-[var(--ink-muted)] tabular-nums">
              {elapsed.toFixed(1)}s
            </span>
            {expanded ? (
              <CaretDown className="w-3.5 h-3.5 text-[var(--ink-muted)] ml-auto" weight="bold" />
            ) : (
              <CaretUp className="w-3.5 h-3.5 text-[var(--ink-muted)] ml-auto" weight="bold" />
            )}
          </button>

          <AnimatePresence>
            {expanded && (
              <motion.div
                initial={{ opacity: 0, height: 0 }}
                animate={{ opacity: 1, height: "auto" }}
                exit={{ opacity: 0, height: 0 }}
                className="px-4 py-3 border-b border-[var(--border-hairline)] space-y-2.5"
              >
                <div className="flex items-center justify-between gap-2">
                  <span className="font-[family-name:var(--font-mono)] text-[10.5px] uppercase tracking-[0.07em] text-[var(--ink-muted)] truncate">
                    {activeRun.label || "Protocol Run"}
                  </span>
                  {!activeRun.running && (
                    <button
                      type="button"
                      onClick={() => {
                        setExpanded(false);
                        dismissRun();
                      }}
                      className="text-[var(--ink-muted)] hover:text-[var(--ink-primary)] cursor-pointer"
                    >
                      <X className="w-3.5 h-3.5" weight="bold" />
                    </button>
                  )}
                </div>

                {activeRun.steps.map((s) => (
                  <div key={s.step} className="flex items-start gap-2.5">
                    <span className="mt-0.5 w-4 h-4 flex items-center justify-center shrink-0">
                      {s.status === "done" ? (
                        <Check className="w-3.5 h-3.5 text-[var(--verify-emerald)]" weight="bold" />
                      ) : s.status === "error" ? (
                        <X className="w-3.5 h-3.5 text-[var(--error-rose)]" weight="bold" />
                      ) : s.status === "active" ? (
                        <span
                          className="w-2 h-2 rounded-full animate-pulse"
                          style={{ backgroundColor: sectionTone }}
                        />
                      ) : (
                        <span className="w-2 h-2 rounded-full border border-[var(--ink-faint)]" />
                      )}
                    </span>
                    <div className="min-w-0 flex-1">
                      <div className="flex items-center justify-between gap-2">
                        <span
                          className={`font-[family-name:var(--font-mono)] text-[11px] tracking-[0.05em] ${
                            s.status === "pending" ? "text-[var(--ink-faint)]" : "text-[var(--ink-primary)]"
                          }`}
                        >
                          {LABELS[s.step] ?? s.step}
                        </span>
                        {typeof s.exec_ms === "number" && (
                          <span className="font-[family-name:var(--font-mono)] text-[10px] text-[var(--ink-muted)] tabular-nums">
                            {s.exec_ms}ms
                          </span>
                        )}
                      </div>
                      {s.detail && (
                        <p className="text-[11px] text-[var(--ink-muted)] truncate mt-0.5">{s.detail}</p>
                      )}
                    </div>
                  </div>
                ))}
              </motion.div>
            )}
          </AnimatePresence>
        </motion.div>
      )}
    </AnimatePresence>
  );
}
