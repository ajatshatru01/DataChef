import createClient from "openapi-fetch";
import type { components, paths } from "../types/api.generated";
import type { Finding } from "../types/datachef";

const API_ORIGIN = (import.meta.env.VITE_API_ORIGIN || "").replace(/\/$/, "");
const API_BASE = API_ORIGIN + "/api";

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

async function workspaceHeaders(init?: HeadersInit) {
  const headers = new Headers(init);
  headers.set("X-DataChef-Browser", browserId);
  headers.set("X-DataChef-Tab", await tabId);
  return headers;
}

async function send(input: RequestInfo, init?: RequestInit) {
  try {
    return await fetch(input, init);
  } catch (error) {
    if (init?.signal?.aborted || (input instanceof Request && input.signal.aborted)) throw error;
    throw new Error("Cannot reach DataChef. Check that the backend is running.", { cause: error });
  }
}

async function apiFetch(url: string, init?: RequestInit) {
  return send(API_BASE + url, { ...init, headers: await workspaceHeaders(init?.headers) });
}

const client = createClient<paths>({
  baseUrl: API_ORIGIN || window.location.origin,
  fetch: async (request) => send(request, { headers: await workspaceHeaders(request.headers) }),
});

type Schema = components["schemas"];

function failure(status: number, error: unknown) {
  if (status >= 500) return new Error("DataChef could not complete the request. Try again.");
  if (error && typeof error === "object" && "detail" in error && typeof error.detail === "string") {
    return new Error(error.detail);
  }
  return new Error(status === 422 ? "Check the submitted values." : `Request failed (${status}).`);
}

function json<T>(result: { data?: T; response: Response; error?: unknown }): T {
  if (!result.response.ok || result.data === undefined) throw failure(result.response.status, result.error);
  return result.data;
}

export async function fetchProviderStatus() {
  return json(await client.GET("/api/provider/status"));
}

export async function updateProviderSettings(body: Schema["ProviderUpdateRequest"]) {
  return json(await client.PUT("/api/provider/settings", { body }));
}

export async function testProviderConnection(body: Schema["ProviderUpdateRequest"]) {
  return json(await client.POST("/api/provider/test", { body }));
}

export async function fetchPrivacySettings() {
  return json(await client.GET("/api/privacy/settings"));
}

export async function updatePrivacySettings(body: Schema["PrivacyUpdateRequest"]) {
  return json(await client.PUT("/api/privacy/settings", { body }));
}

export async function fetchOutboundPayloadPreview(body: Schema["PayloadPreviewRequest"] = {}) {
  return json(await client.POST("/api/privacy/preview", { body }));
}

export async function uploadDatasetFile(file: File) {
  const form = new FormData();
  form.append("file", file);
  return json(await client.POST("/api/dataset/upload", {
    body: { file }, bodySerializer: () => form,
  }));
}

export async function loadSampleDataset(name: "ecommerce" | "titanic") {
  return json(await client.POST("/api/dataset/sample/{name}", { params: { path: { name } } }));
}

export async function fetchProfile() {
  const result = await client.GET("/api/dataset/profile");
  return result.response.status === 404 ? null : json(result);
}

export async function fetchPreview(offset = 0, limit = 25) {
  return json(await client.GET("/api/dataset/preview", { params: { query: { offset, limit } } }));
}

export async function fetchSparklines() {
  return json(await client.GET("/api/dataset/sparklines"));
}

export async function fetchDiscoveryCandidates() {
  return json(await client.GET("/api/discovery/candidates"));
}

export async function fetchSessions() {
  return json(await client.GET("/api/sessions"));
}

export async function fetchSessionFindings(session_id: string) {
  return json(await client.GET("/api/sessions/{session_id}", { params: { path: { session_id } } }));
}

export async function resetServerSession() {
  return json(await client.POST("/api/session/reset"));
}

export async function exportSession(sessionId: string, format: "json" | "md"): Promise<void> {
  const res = await apiFetch(`/sessions/${encodeURIComponent(sessionId)}/export?format=${format}`);
  if (!res.ok) throw failure(res.status, await res.json().catch(() => null));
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

async function consumeSse(url: string, body: Schema["InvestigateRequest"] | Schema["DiscoveryRunRequest"], callbacks: StreamCallbacks, signal?: AbortSignal): Promise<void> {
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
    throw failure(res.status, await res.json().catch(() => null));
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
