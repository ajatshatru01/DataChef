import type { NumericStats, ColumnProfile } from "../types/datachef";

export function formatNumber(value: number | null | undefined, digits = 2): string {
  if (value === null || value === undefined || !Number.isFinite(value)) return "—";
  if (Math.abs(value) >= 1000 && Number.isInteger(value)) {
    return value.toLocaleString("en-US");
  }
  if (Math.abs(value) >= 100) {
    return value.toLocaleString("en-US", { maximumFractionDigits: digits });
  }
  if (Math.abs(value) > 0 && Math.abs(value) < 0.001) {
    return value.toExponential(2);
  }
  return value.toFixed(digits).replace(/\.?0+$/, "");
}

export function formatInt(value: number | null | undefined): string {
  if (value === null || value === undefined || !Number.isFinite(value)) return "—";
  return Math.round(value).toLocaleString("en-US");
}

export function formatPct(value: number | null | undefined, digits = 1): string {
  if (value === null || value === undefined || !Number.isFinite(value)) return "—";
  return `${value.toFixed(digits)}%`;
}

export function formatTimestamp(iso: string | null | undefined): string {
  if (!iso) return "—";
  const d = new Date(iso);
  if (Number.isNaN(d.getTime())) return iso.slice(0, 16);
  return d.toISOString().replace("T", " ").slice(0, 16);
}

export function shortId(id: string | null | undefined, len = 8): string {
  if (!id) return "—";
  return id.length > len ? id.slice(0, len) : id;
}

export function isNumericStats(stats: ColumnProfile["stats"]): stats is NumericStats {
  return Boolean(stats && "mean" in stats && "q25" in stats);
}

export function formatArgs(args: Record<string, unknown>): string {
  const entries = Object.entries(args || {});
  if (!entries.length) return "";
  return entries
    .map(([k, v]) => {
      const rendered = Array.isArray(v) ? `[${v.join(", ")}]` : String(v);
      return `${k}=${rendered}`;
    })
    .join(", ");
}

export function downloadTextFile(filename: string, content: string, mime: string): void {
  const blob = new Blob([content], { type: mime });
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = filename;
  document.body.appendChild(a);
  a.click();
  document.body.removeChild(a);
  URL.revokeObjectURL(url);
}
