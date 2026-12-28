import { useState } from "react";
import { formatNumber } from "../../lib/format";

export interface BarDatum {
  label: string;
  value: number;
  sublabel?: string;
}

export function ScientificBarChart({
  data,
  title,
  unit = "",
  highlightFirst = true,
  accentVar = "var(--sec-ingestion)",
}: {
  data: BarDatum[];
  title?: string;
  unit?: string;
  highlightFirst?: boolean;
  accentVar?: string;
}) {
  const [hoverIdx, setHoverIdx] = useState<number | null>(null);
  if (!data.length) return null;

  const max = Math.max(...data.map((d) => Math.abs(d.value)), 1e-6);

  return (
    <div className="w-full p-4 rounded-[3px] border border-[var(--border-hairline)] bg-[var(--bg-surface-inset)]">
      {title && (
        <div className="flex items-center justify-between mb-3">
          <span className="text-[11px] font-semibold uppercase tracking-[0.05em] text-[var(--ink-muted)]">
            {title}
          </span>
          {hoverIdx !== null && data[hoverIdx] && (
            <span className="text-[12px] font-medium text-[var(--ink-primary)] tabular-nums">
              {data[hoverIdx].label}: {formatNumber(data[hoverIdx].value)}
              {unit ? ` ${unit}` : ""}
            </span>
          )}
        </div>
      )}
      <div className="flex flex-col gap-2" onMouseLeave={() => setHoverIdx(null)}>
        {data.map((item, idx) => {
          const pct = Math.max(2, (Math.abs(item.value) / max) * 100);
          const isActive = hoverIdx === idx || (hoverIdx === null && highlightFirst && idx === 0);
          return (
            <div
              key={`${item.label}-${idx}`}
              onMouseEnter={() => setHoverIdx(idx)}
              className="grid grid-cols-[120px_1fr_76px] items-center gap-3 text-[12px] cursor-default"
            >
              <span className="truncate text-[12.5px] text-[var(--ink-secondary)]">
                {item.label}
              </span>
              <div className="relative h-4 bg-[var(--bg-surface)] border border-[var(--border-hairline)]">
                <div
                  className="h-full transition-all duration-200"
                  style={{
                    width: `${pct}%`,
                    backgroundColor: isActive ? accentVar : "var(--ink-muted)",
                    opacity: isActive ? 0.9 : 0.35,
                  }}
                />
              </div>
              <span className="text-right text-[12.5px] font-medium text-[var(--ink-primary)] tabular-nums">
                {formatNumber(item.value)}
              </span>
            </div>
          );
        })}
      </div>
    </div>
  );
}
