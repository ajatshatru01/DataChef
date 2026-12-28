import type {
  CandidateFinding,
  DatasetProfile,
  Finding,
  PreviewResponse,
  ProviderStatus,
  ProviderTestResult,
  SessionSummary,
  SparklineData,
} from "../types/datachef";

const API_BASE = "/api";

async function requestJson<T>(url: string, init?: RequestInit): Promise<T> {
  const res = await fetch(`${API_BASE}${url}`, init);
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

export async function uploadDatasetFile(file: File): Promise<{ profile: DatasetProfile; session_id: string }> {
  const form = new FormData();
  form.append("file", file);
  return requestJson("/dataset/upload", { method: "POST", body: form });
}

export async function loadSampleDataset(name: "ecommerce" | "titanic"): Promise<{ profile: DatasetProfile; session_id: string }> {
  return requestJson(`/dataset/sample/${name}`, { method: "POST" });
}

export async function fetchProfile(): Promise<{ profile: DatasetProfile; session_id: string } | null> {
  const res = await fetch(`${API_BASE}/dataset/profile`);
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

export async function fetchDiscoveryCandidates(): Promise<CandidateFinding[]> {
  const data = await requestJson<{ candidates: CandidateFinding[] }>("/discovery/candidates");
  return data.candidates;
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

export interface StreamCallbacks {
  onStep?: (step: string, payload: Record<string, unknown>) => void;
  onCandidateStart?: (payload: { position: number; total: number; description: string }) => void;
  onFinding?: (finding: Finding) => void;
  onError?: (message: string) => void;
}

async function consumeSse(url: string, body: unknown, callbacks: StreamCallbacks, signal?: AbortSignal): Promise<void> {
  const res = await fetch(`${API_BASE}${url}`, {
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
    if (done) break;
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
      else if (eventName === "error") callbacks.onError?.(parsed.message || "Unknown stream error");
    }
  }
}

export function streamInvestigate(question: string, callbacks: StreamCallbacks, signal?: AbortSignal): Promise<void> {
  return consumeSse("/investigate", { question }, callbacks, signal);
}

export function streamDiscovery(indices: number[] | null, maxCandidates: number, callbacks: StreamCallbacks, signal?: AbortSignal): Promise<void> {
  return consumeSse("/discovery/run", { indices, max_candidates: maxCandidates }, callbacks, signal);
}
