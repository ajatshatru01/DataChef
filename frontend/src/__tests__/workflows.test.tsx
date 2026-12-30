import { QueryClientProvider } from "@tanstack/react-query";
import { createQueryClient } from "../hooks/queries";
import { fireEvent, render, screen, waitFor } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import App from "../App";
import { exportSession, streamInvestigate } from "../lib/api";
import { createMockConversationalFinding } from "../lib/mockData";
import { DiscoveryPage } from "../pages/DiscoveryPage";
import { useAppStore } from "../store/useAppStore";
import type { DatasetProfile } from "../types/datachef";

// Skip WebGL and rendering large charts in jsdom.
vi.mock("../components/layout/FloatingDock", () => ({ FloatingDock: () => null }));
vi.mock("../pages/IngestionPage", () => ({ IngestionPage: () => null }));
vi.mock("../components/finding/FindingCard", () => ({ FindingCard: () => null }));

const profile: DatasetProfile = {
  source_path: "orders.csv", dataset_fingerprint: "orders", columns: [],
  row_count: 2, column_count: 1, duplicate_row_count: 0, correlation_matrix: null, profiled_at: "",
};
const preview = createMockConversationalFinding("Preview", "active");
const live = { ...preview, provider: "ollama", question: "Live", finding_id: "real" };
const store = useAppStore.getState;
const request = vi.fn<typeof fetch>();

beforeEach(() => {
  useAppStore.setState(useAppStore.getInitialState(), true);
  vi.stubGlobal("fetch", request);
});

afterEach(() => {
  vi.unstubAllGlobals();
  vi.restoreAllMocks();
  request.mockReset();
});

describe("workspace state", () => {
  it("rehydrates active findings and profile on mount using the same workspace headers", async () => {
    request.mockImplementation(async (input) => {
      const url = new URL((input as Request).url).pathname;
      if (url === "/api/provider/status") return Response.json({ connected: true });
      if (url === "/api/dataset/profile") return Response.json({ profile, session_id: "active" });
      if (url === "/api/sessions/active") return Response.json({ findings: [live] });
      throw new Error(String(url));
    });
    render(<App />);
    await waitFor(() => expect(store().findings).toEqual([live]));
    expect(store().profile).toEqual(profile);
    for (const header of ["X-DataChef-Browser", "X-DataChef-Tab"]) {
      const ids = request.mock.calls.map(([, init]) => new Headers(init?.headers).get(header));
      expect(ids[0]).toBeTruthy();
      expect(new Set(ids).size).toBe(1);
    }
  });

  it("keeps previews out of the live audit log and rejects late findings after replacement", () => {
    store().setDataset(profile, "active", [live]);
    store().setMockMode(true);
    store().addFinding(preview);
    store().setMockMode(false);
    expect(store().findings).toEqual([live]);
    expect(store().previewFindings).toEqual([preview]);
    const run = store().startRun("Working");
    store().setDataset(profile, "replacement");
    store().addFinding(live);
    expect(run.signal.aborted).toBe(true);
    expect(store().activeRun.running).toBe(false);
    expect(store().findings).toEqual([]);
    expect(store().previewFindings).toEqual([]);
  });

  it("exports through the scoped API and downloads the returned file", async () => {
    request.mockResolvedValue(Response.json([live]));
    const click = vi.spyOn(HTMLAnchorElement.prototype, "click").mockImplementation(() => {});
    vi.stubGlobal("URL", { createObjectURL: () => "blob:test", revokeObjectURL: vi.fn() });
    await exportSession("active", "json");
    const [url, init] = request.mock.calls[0];
    expect(url).toBe("/api/sessions/active/export?format=json");
    expect(new Headers(init?.headers).get("X-DataChef-Tab")).toBeTruthy();
    expect(click).toHaveBeenCalledOnce();
  });
});

describe("investigation streams", () => {
  it("does not report partial discovery as success and delegates ranking to the model", async () => {
    store().setDataset(profile, "active");
    const candidate = {
      description: "Missing values", index: 0, heuristic_score: 0.5, check_type: "missingness",
      involved_columns: [], suggested_tools: [], context_data: {},
    };
    request.mockResolvedValueOnce(Response.json({ candidates: [candidate], max_candidates: 1 }));
    request.mockResolvedValueOnce(new Response(
      `event: finding\ndata: ${JSON.stringify({ ...live, trigger: "discovery" })}\n\n` +
      'event: error\ndata: {"message":"Offline"}\n\nevent: done\ndata: {"ok":false}\n\n'
    ));
    render(<QueryClientProvider client={createQueryClient()}><DiscoveryPage /></QueryClientProvider>);
    const button = screen.getByRole("button", { name: "Run Autonomous Discovery" });
    await waitFor(() => expect(button).toBeEnabled());
    fireEvent.click(button);
    await waitFor(() => expect(store().activeRun.error).toBe("Offline"));
    expect(store().activeRun.completed).toBe(false);
    expect(store().findings).toHaveLength(1);
    expect(JSON.parse(String(request.mock.calls[1][1]?.body))).toMatchObject({
      indices: null, max_candidates: 1,
    });
  });

  it("rejects a truncated stream", async () => {
    request.mockResolvedValue(new Response('event: step\ndata: {"step":"planning"}\n\n'));
    await expect(streamInvestigate("Question", {})).rejects.toThrow("Connection closed");
  });

  it("sends cancellation for the exact run when the user stops", async () => {
    request.mockImplementationOnce((_url, init) => new Promise((_resolve, reject) => {
      init?.signal?.addEventListener("abort", () => reject(init.signal?.reason));
    }));
    request.mockResolvedValueOnce(Response.json({ ok: true }));
    const controller = new AbortController();
    const pending = streamInvestigate("Question", {}, controller.signal);
    await waitFor(() => expect(request).toHaveBeenCalledOnce());
    controller.abort();
    await expect(pending).rejects.toMatchObject({ name: "AbortError" });
    const runId = JSON.parse(String(request.mock.calls[0][1]?.body)).run_id;
    expect(runId).toBeTruthy();
    expect(request.mock.calls[1][0]).toBe(`/api/runs/${runId}/cancel`);
  });
});
