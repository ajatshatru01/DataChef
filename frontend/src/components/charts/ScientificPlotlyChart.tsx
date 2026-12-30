import React, { Suspense, useMemo } from "react";
import { useAppStore } from "../../store/useAppStore";

const LazyPlot = React.lazy(async () => {
  const [{ default: createPlotlyComponent }, { default: Plotly }] = await Promise.all([
    import("react-plotly.js/factory"),
    import("plotly.js-dist-min"),
  ]);
  return { default: createPlotlyComponent(Plotly) };
});

function readVar(name: string, fallback: string): string {
  if (typeof window === "undefined") return fallback;
  return getComputedStyle(document.documentElement).getPropertyValue(name).trim() || fallback;
}

const CHART_MONO = "IBM Plex Mono, ui-monospace, monospace";

export function ScientificPlotlyChart({ chartJson, height = 300 }: { chartJson: string; height?: number }) {
  const theme = useAppStore((s) => s.theme);

  const parsed = useMemo(() => {
    try {
      const fig = JSON.parse(chartJson);
      const isDark = theme === "dark";
      const inkPrimary = readVar("--ink-primary", isDark ? "#f2f0ea" : "#181614");
      const inkMuted = readVar("--ink-muted", isDark ? "#84817a" : "#6f6a61");
      const gridColor = readVar("--grid-major", isDark ? "rgba(242,240,234,0.068)" : "rgba(24,22,20,0.072)");
      const insetBg = readVar("--bg-surface-inset", isDark ? "#0a0b0d" : "#ece8df");
      const steel = readVar("--sec-ingestion", isDark ? "#66a0c7" : "#28587b");
      const teal = readVar("--sec-investigate", isDark ? "#4eb0aa" : "#1d6b67");
      const ochre = readVar("--sec-discovery", isDark ? "#e09648" : "#a35b16");
      const plum = readVar("--sec-audit", isDark ? "#bc82aa" : "#6d3b5e");

      const rawLayout = fig.layout || {};
      const extraAnnotations: Array<Record<string, unknown>> = [];

      const data = Array.isArray(fig.data)
        ? fig.data.map((trace: Record<string, unknown>) => {
            if (trace.type === "heatmap") {
              const xVals = Array.isArray(trace.x) ? trace.x : [];
              const yVals = Array.isArray(trace.y) ? trace.y : [];
              const zRows = Array.isArray(trace.z) ? trace.z : [];
              const tRows = Array.isArray(trace.text) ? trace.text : [];

              // Build contrast-aware per-cell annotations so dark steel squares get crisp light numerals
              const canAnnotate = xVals.length > 0 && yVals.length > 0 && zRows.length > 0 && xVals.length <= 12 && yVals.length <= 12;
              if (canAnnotate) {
                for (let r = 0; r < zRows.length; r++) {
                  const row = zRows[r];
                  if (!Array.isArray(row)) continue;
                  for (let c = 0; c < row.length; c++) {
                    const val = Number(row[c]);
                    if (!Number.isFinite(val)) continue;
                    const label =
                      Array.isArray(tRows[r]) && tRows[r][c] !== undefined
                        ? String(tRows[r][c])
                        : val.toFixed(2);
                    const highPositive = val >= 0.52;
                    const highNegative = isDark && val <= -0.6;
                    const textColor = highPositive
                      ? isDark
                        ? "#0d0e10"
                        : "#f8f6f1"
                      : highNegative
                        ? "#0d0e10"
                        : inkPrimary;
                    extraAnnotations.push({
                      x: xVals[c],
                      y: yVals[r],
                      text: label,
                      showarrow: false,
                      xref: "x",
                      yref: "y",
                      font: {
                        family: CHART_MONO,
                        size: 11,
                        color: textColor,
                      },
                    });
                  }
                }
              }

              return {
                ...trace,
                texttemplate: canAnnotate ? undefined : trace.texttemplate,
                colorscale: isDark
                  ? [
                      [0, ochre],
                      [0.5, "#1b1d22"],
                      [1, steel],
                    ]
                  : [
                      [0, "#dfb88d"],
                      [0.5, "#f8f6f1"],
                      [1, steel],
                    ],
                colorbar: {
                  tickfont: { family: CHART_MONO, size: 10, color: inkMuted },
                  outlinecolor: gridColor,
                  thickness: 10,
                },
                textfont: { family: CHART_MONO, size: 11, color: inkPrimary },
              };
            }
            if (trace.type === "box") {
              return {
                ...trace,
                marker: { color: ochre, size: 6 },
                line: { color: steel, width: 1.5 },
              };
            }
            return trace;
          })
        : [];

      const existingAnnotations = Array.isArray(rawLayout.annotations) ? rawLayout.annotations : [];
      const layout = {
        ...rawLayout,
        height,
        autosize: true,
        paper_bgcolor: "rgba(0,0,0,0)",
        plot_bgcolor: insetBg,
        colorway: [steel, teal, ochre, plum, inkMuted],
        font: {
          family: CHART_MONO,
          size: 11,
          color: inkMuted,
        },
        title: rawLayout.title
          ? {
              ...(typeof rawLayout.title === "string" ? { text: rawLayout.title } : rawLayout.title),
              font: { family: CHART_MONO, size: 11, color: inkMuted },
              x: 0.01,
              xanchor: "left",
            }
          : undefined,
        margin: { l: 82, r: 28, t: rawLayout.title ? 40 : 20, b: 52 },
        annotations: [...existingAnnotations, ...extraAnnotations],
        xaxis: {
          ...(rawLayout.xaxis || {}),
          automargin: true,
          gridcolor: gridColor,
          linecolor: gridColor,
          zerolinecolor: gridColor,
          tickfont: { family: CHART_MONO, size: 10.5, color: inkMuted },
        },
        yaxis: {
          ...(rawLayout.yaxis || {}),
          automargin: true,
          gridcolor: gridColor,
          linecolor: gridColor,
          zerolinecolor: gridColor,
          tickfont: { family: CHART_MONO, size: 10.5, color: inkMuted },
        },
        legend: {
          bgcolor: "rgba(0,0,0,0)",
          font: { family: CHART_MONO, size: 10.5, color: inkMuted },
        },
      };

      return { data, layout };
    } catch {
      return null;
    }
  }, [chartJson, theme, height]);

  if (!parsed) {
    return (
      <div className="p-4 border border-[var(--border-hairline)] bg-[var(--bg-surface-inset)] font-[family-name:var(--font-mono)] text-[11px] text-[var(--ink-muted)]">
        Chart payload could not be rendered.
      </div>
    );
  }

  return (
    <div role="figure" aria-label={`Evidence chart with ${parsed.data.length} data series`} className="w-full rounded-[3px] border border-[var(--border-hairline)] bg-[var(--bg-surface-inset)] overflow-hidden p-1">
      <Suspense
        fallback={
          <div
            className="flex items-center justify-center font-[family-name:var(--font-mono)] text-[11px] text-[var(--ink-muted)]"
            style={{ height }}
          >
            Rendering figure…
          </div>
        }
      >
        <LazyPlot
          data={parsed.data}
          layout={parsed.layout}
          useResizeHandler
          style={{ width: "100%", height: `${height}px` }}
          config={{ displayModeBar: false, responsive: true }}
        />
      </Suspense>
    </div>
  );
}
