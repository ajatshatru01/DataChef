import type {
  CandidateFinding,
  DatasetProfile,
  Finding,
  OutboundPayloadPreview,
  PreviewResponse,
  PrivacySettings,
  ProviderStatus,
  ProviderTestResult,
  SessionSummary,
  SparklineData,
} from "../types/datachef";

const API_BASE = "/api";

function workspaceId(key: "browser" | "tab", fresh = false): string {
  const id = crypto.randomUUID();
  try {
    const storage = key === "browser" ? localStorage : sessionStorage;
    const name = `datachef.${key}`;
    const saved = storage.getItem(name);
    if (saved && !fresh) return saved;
    storage.setItem(name, id);
  } catch {
    // Storage may be unavailable in private browsing.
  }
  return id;
}

// Duplicating a tab can copy sessionStorage. Only the tab holding the lock
// may resume this ID. Reloading releases the previous document's lock.
function claimTab(id: string): Promise<string> {
  if (!navigator.locks) return Promise.resolve(id);
  return new Promise((resolve) => {
    navigator.locks.request(`datachef.${id}`, { ifAvailable: true }, (lock) => {
      if (!lock) {
        resolve(claimTab(workspaceId("tab", true)));
        return;
      }
      resolve(id);
      return new Promise<void>((release) => {
        window.addEventListener("pagehide", () => release(), { once: true });
      });
    }).catch(() => resolve(id));
  });
}

const browserId = workspaceId("browser");
const tabId = claimTab(workspaceId("tab"));

async function apiFetch(url: string, init?: RequestInit): Promise<Response> {
  const headers = new Headers(init?.headers);
  headers.set("X-DataChef-Browser", browserId);
  headers.set("X-DataChef-Tab", await tabId);
  return fetch(`${API_BASE}${url}`, { ...init, headers });
}

async function requestJson<T>(url: string, init?: RequestInit): Promise<T> {
  const res = await apiFetch(url, init);
  if (!res.ok) {
    let detail = `Request failed (${res.status})`;
    try {
      const body = await res.json();
      detail = body.detail || body.message || detail;
    } catch {
      // ignore non-json error bodies
    }
    throw new Error(detail);
  }
  return res.json() as Promise<T>;
}

export async function fetchProviderStatus(): Promise<ProviderStatus> {
  return requestJson<ProviderStatus>("/provider/status");
}

export async function updateProviderSettings(payload: {
  provider: string;
  ollama_host?: string;
  ollama_model?: string;
  hf_api_key?: string;
  hf_model_id?: string;
}): Promise<ProviderStatus> {
  return requestJson<ProviderStatus>("/provider/settings", {
    method: "PUT",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
}

export async function testProviderConnection(payload: {
  provider: string;
  ollama_host?: string;
  ollama_model?: string;
  hf_api_key?: string;
  hf_model_id?: string;
}): Promise<ProviderTestResult> {
  return requestJson<ProviderTestResult>("/provider/test", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
}

export async function fetchPrivacySettings(): Promise<PrivacySettings> {
  return requestJson<PrivacySettings>("/privacy/settings");
}

export async function updatePrivacySettings(
  payload: Partial<PrivacySettings>
): Promise<PrivacySettings> {
  return requestJson<PrivacySettings>("/privacy/settings", {
    method: "PUT",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
}

export async function fetchOutboundPayloadPreview(payload?: {
  question?: string;
  discovery_mode?: boolean;
}): Promise<OutboundPayloadPreview> {
  return requestJson<OutboundPayloadPreview>("/privacy/preview", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload ?? {}),
  });
}

export async function uploadDatasetFile(file: File): Promise<{ profile: DatasetProfile; session_id: string }> {
  const form = new FormData();
  form.append("file", file);
  return requestJson("/dataset/upload", { method: "POST", body: form });
}

export async function loadSampleDataset(name: "ecommerce" | "titanic"): Promise<{ profile: DatasetProfile; session_id: string }> {
  return requestJson(`/dataset/sample/${name}`, { method: "POST" });
}

export async function fetchProfile(): Promise<{ profile: DatasetProfile; session_id: string } | null> {
  const res = await apiFetch("/dataset/profile");
  if (res.status === 404) return null;
  if (!res.ok) throw new Error(`Failed to fetch profile (${res.status})`);
  return res.json();
}

export async function fetchPreview(offset = 0, limit = 25): Promise<PreviewResponse> {
  return requestJson<PreviewResponse>(`/dataset/preview?offset=${offset}&limit=${limit}`);
}

export async function fetchSparklines(): Promise<Record<string, SparklineData>> {
  return requestJson<Record<string, SparklineData>>("/dataset/sparklines");
}

export async function fetchDiscoveryCandidates(): Promise<{ candidates: CandidateFinding[]; max_candidates: number }> {
  return requestJson("/discovery/candidates");
}

export async function fetchSessions(): Promise<{ active_session_id: string; sessions: SessionSummary[] }> {
  return requestJson("/sessions");
}

export async function fetchSessionFindings(sessionId: string): Promise<{ session_id: string; is_active: boolean; findings: Finding[] }> {
  return requestJson(`/sessions/${encodeURIComponent(sessionId)}`);
}

export async function resetServerSession(): Promise<{ session_id: string }> {
  return requestJson("/session/reset", { method: "POST" });
}

export async function exportSession(sessionId: string, format: "json" | "md"): Promise<void> {
  const res = await apiFetch(`/sessions/${encodeURIComponent(sessionId)}/export?format=${format}`);
  if (!res.ok) throw new Error(`Export failed (${res.status})`);
  const link = document.createElement("a");
  link.href = URL.createObjectURL(await res.blob());
  link.download = `datachef_${sessionId.slice(0, 8)}.${format}`;
  link.click();
  setTimeout(() => URL.revokeObjectURL(link.href), 1000);
}

export interface StreamCallbacks {
  onStep?: (step: string, payload: Record<string, unknown>) => void;
  onCandidateStart?: (payload: { position: number; total: number; description: string }) => void;
  onFinding?: (finding: Finding) => void;
}

async function consumeSse(url: string, body: object, callbacks: StreamCallbacks, signal?: AbortSignal): Promise<void> {
  const runId = crypto.randomUUID();
  const cancel = () => {
    // A proxy can keep the upstream stream open after fetch is aborted.
    void apiFetch(`/runs/${runId}/cancel`, { method: "POST", keepalive: true }).catch(() => {});
  };
  signal?.throwIfAborted();
  signal?.addEventListener("abort", cancel, { once: true });
  try {
    await readStream(url, { ...body, run_id: runId }, callbacks, signal);
  } finally {
    signal?.removeEventListener("abort", cancel);
  }
}

async function readStream(url: string, body: object, callbacks: StreamCallbacks, signal?: AbortSignal): Promise<void> {
  const res = await apiFetch(url, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
    signal,
  });

  if (!res.ok || !res.body) {
    let message = `Stream failed (${res.status})`;
    try {
      const err = await res.json();
      message = err.detail || message;
    } catch {
      // ignore
    }
    throw new Error(message);
  }

  const reader = res.body.getReader();
  const decoder = new TextDecoder();
  let buffer = "";

  while (true) {
    const { done, value } = await reader.read();
    signal?.throwIfAborted();
    if (done) throw new Error("Connection closed before the run finished.");
    buffer += decoder.decode(value, { stream: true });

    const chunks = buffer.split("\n\n");
    buffer = chunks.pop() || "";

    for (const chunk of chunks) {
      if (!chunk.trim()) continue;
      let eventName = "message";
      let dataStr = "";
      for (const line of chunk.split("\n")) {
        if (line.startsWith("event:")) eventName = line.slice(6).trim();
        else if (line.startsWith("data:")) dataStr += line.slice(5).trim();
      }
      if (!dataStr) continue;
      const parsed = JSON.parse(dataStr);
      if (eventName === "step") callbacks.onStep?.(parsed.step, parsed.payload || {});
      else if (eventName === "candidate_start") callbacks.onCandidateStart?.(parsed);
      else if (eventName === "finding") callbacks.onFinding?.(parsed as Finding);
      else if (eventName === "error") throw new Error(parsed.message || "Unknown stream error");
      else if (eventName === "done") {
        if (!parsed.ok) throw new Error("Run failed.");
        return;
      }
    }
  }
}

export function streamInvestigate(question: string, callbacks: StreamCallbacks, signal?: AbortSignal): Promise<void> {
  return consumeSse("/investigate", { question }, callbacks, signal);
}

export function streamDiscovery(indices: number[] | null, maxCandidates: number, callbacks: StreamCallbacks, signal?: AbortSignal): Promise<void> {
  return consumeSse("/discovery/run", { indices, max_candidates: maxCandidates }, callbacks, signal);
}
