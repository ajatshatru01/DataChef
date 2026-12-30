import type { ButtonHTMLAttributes, CSSProperties, ReactNode } from "react";
import { AnimatePresence, motion } from "framer-motion";
import { X } from "@phosphor-icons/react";
import { useAppStore } from "../../store/useAppStore";

interface ButtonProps extends ButtonHTMLAttributes<HTMLButtonElement> {
  variant?: "primary" | "teal" | "ochre" | "plum" | "secondary" | "ghost" | "danger";
  size?: "sm" | "md";
}

export function Button({ variant = "secondary", size = "md", className = "", ...props }: ButtonProps) {
  const base =
    "inline-flex items-center justify-center gap-1.5 rounded-[3px] font-medium transition-colors cursor-pointer disabled:opacity-45 disabled:cursor-not-allowed whitespace-nowrap";
  const sizes = {
    sm: "px-2.5 py-1.5 text-[12px]",
    md: "px-3.5 py-2 text-[13px]",
  };
  const variants = {
    primary: "bg-[var(--sec-ingestion)] hover:bg-[var(--sec-ingestion-hover)] text-[var(--on-accent)] border border-transparent",
    teal: "bg-[var(--sec-investigate)] hover:bg-[var(--sec-investigate-hover)] text-[var(--on-accent)] border border-transparent",
    ochre: "bg-[var(--sec-discovery)] hover:bg-[var(--sec-discovery-hover)] text-[var(--on-accent)] border border-transparent",
    plum: "bg-[var(--sec-audit)] hover:bg-[var(--sec-audit-hover)] text-[var(--on-accent)] border border-transparent",
    secondary:
      "bg-[var(--bg-surface)] hover:bg-[var(--bg-surface-elevated)] text-[var(--ink-primary)] border border-[var(--border-strong)]",
    ghost:
      "bg-transparent hover:bg-[var(--bg-surface-elevated)] text-[var(--ink-secondary)] hover:text-[var(--ink-primary)] border border-[var(--border-hairline)]",
    danger: "bg-[var(--error-rose-tint)] hover:opacity-90 text-[var(--error-rose)] border border-[var(--error-rose)]/40",
  };
  return <button className={`${base} ${sizes[size]} ${variants[variant]} ${className}`} {...props} />;
}

export function MonoLabel({
  children,
  className = "",
  style,
}: {
  children: ReactNode;
  className?: string;
  style?: CSSProperties;
}) {
  return (
    <span
      style={style}
      className={`font-[family-name:var(--font-mono)] text-[10.5px] font-medium uppercase tracking-[0.07em] text-[var(--ink-muted)] ${className}`}
    >
      {children}
    </span>
  );
}

export type BadgeTone = "neutral" | "accent" | "steel" | "teal" | "ochre" | "plum" | "emerald" | "amber" | "rose";

export function Badge({
  children,
  tone = "neutral",
  className = "",
}: {
  children: ReactNode;
  tone?: BadgeTone;
  className?: string;
}) {
  const styles: Record<BadgeTone, string> = {
    neutral: "text-[var(--ink-secondary)] border-[var(--border-hairline)] bg-[var(--bg-surface-elevated)]",
    accent: "text-[var(--sec-ingestion)] border-[var(--sec-ingestion)]/35 bg-[var(--sec-ingestion-tint)]",
    steel: "text-[var(--sec-ingestion)] border-[var(--sec-ingestion)]/35 bg-[var(--sec-ingestion-tint)]",
    teal: "text-[var(--sec-investigate)] border-[var(--sec-investigate)]/35 bg-[var(--sec-investigate-tint)]",
    ochre: "text-[var(--sec-discovery)] border-[var(--sec-discovery)]/35 bg-[var(--sec-discovery-tint)]",
    plum: "text-[var(--sec-audit)] border-[var(--sec-audit)]/35 bg-[var(--sec-audit-tint)]",
    emerald: "text-[var(--verify-emerald)] border-[var(--verify-emerald)]/35 bg-[var(--verify-emerald-tint)]",
    amber: "text-[var(--warn-amber)] border-[var(--warn-amber)]/35 bg-[var(--warn-amber-tint)]",
    rose: "text-[var(--error-rose)] border-[var(--error-rose)]/35 bg-[var(--error-rose-tint)]",
  };
  return (
    <span
      className={`inline-flex items-center gap-1 px-1.5 py-0.5 rounded-[2px] border font-[family-name:var(--font-sans)] text-[11px] font-medium tracking-[0.01em] capitalize tabular-nums ${styles[tone]} ${className}`}
    >
      {children}
    </span>
  );
}

export function ToastHost() {
  const { toasts, removeToast } = useAppStore();
  return (
    <div role="status" aria-live="polite" aria-relevant="additions text" className="flex flex-col items-end gap-2 max-w-sm">
      <AnimatePresence>
        {toasts.map((t) => {
          const borderTone =
            t.tone === "success"
              ? "border-l-[var(--verify-emerald)]"
              : t.tone === "warn"
                ? "border-l-[var(--warn-amber)]"
                : t.tone === "error"
                  ? "border-l-[var(--error-rose)]"
                  : "border-l-[var(--sec-ingestion)]";
          return (
            <motion.div
              key={t.id}
              initial={{ opacity: 0, x: 16 }}
              animate={{ opacity: 1, x: 0 }}
              exit={{ opacity: 0, x: 16 }}
              transition={{ duration: 0.18 }}
              className={`pointer-events-auto flex items-start gap-2.5 px-3 py-2.5 rounded-[3px] border border-[var(--border-strong)] border-l-2 ${borderTone} bg-[var(--bg-surface)] text-[12.5px] text-[var(--ink-primary)]`}
              style={{ boxShadow: "var(--shadow-float)" }}
            >
              <span className="flex-1 leading-snug">{t.message}</span>
              <button
                type="button"
                onClick={() => removeToast(t.id)}
                className="text-[var(--ink-muted)] hover:text-[var(--ink-primary)] cursor-pointer mt-0.5"
                aria-label="Dismiss notification"
              >
                <X className="w-3.5 h-3.5" weight="bold" />
              </button>
            </motion.div>
          );
        })}
      </AnimatePresence>
    </div>
  );
}
