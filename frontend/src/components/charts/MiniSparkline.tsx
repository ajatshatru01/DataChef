import { useState } from "react";
import type { SparklineData } from "../../types/datachef";

export function MiniSparkline({
  data,
  colorVar = "var(--sec-ingestion)",
}: {
  data?: SparklineData;
  colorVar?: string;
}) {
  const [hoverIdx, setHoverIdx] = useState<number | null>(null);

  if (!data || !data.values.length || data.kind === "empty" || data.kind === "none") {
    return (
      <span className="font-[family-name:var(--font-mono)] text-[10.5px] text-[var(--ink-faint)]">
        —
      </span>
    );
  }

  const max = Math.max(...data.values, 1);
  const w = 88;
  const h = 22;
  const gap = 2;
  const count = data.values.length;
  const barW = Math.max(4, (w - gap * (count - 1)) / count);
  const hoveredLabel =
    hoverIdx !== null && data.labels?.[hoverIdx]
      ? `${data.labels[hoverIdx]}: ${data.values[hoverIdx]}`
      : hoverIdx !== null
        ? `${data.values[hoverIdx]}`
        : "";

  return (
    <div className="relative inline-flex items-center group" onMouseLeave={() => setHoverIdx(null)}>
      <svg width={w} height={h} viewBox={`0 0 ${w} ${h}`} aria-hidden="true">
        <line x1="0" y1={h - 0.5} x2={w} y2={h - 0.5} stroke="var(--border-hairline)" strokeWidth="1" />
        {data.values.map((val, idx) => {
          const barH = Math.max(2, (val / max) * (h - 3));
          const x = idx * (barW + gap);
          const y = h - 1 - barH;
          const isHover = hoverIdx === idx;
          return (
            <rect
              key={idx}
              x={x}
              y={y}
              width={barW}
              height={barH}
              fill={colorVar}
              fillOpacity={isHover ? 1 : 0.42}
              onMouseEnter={() => setHoverIdx(idx)}
              className="transition-opacity duration-100"
            />
          );
        })}
      </svg>
      {hoveredLabel && (
        <span className="pointer-events-none absolute -top-7 left-0 whitespace-nowrap px-1.5 py-0.5 rounded-[2px] border border-[var(--border-strong)] bg-[var(--bg-surface)] text-[11px] font-medium text-[var(--ink-primary)] z-20 tabular-nums">
          {hoveredLabel}
        </span>
      )}
    </div>
  );
}
