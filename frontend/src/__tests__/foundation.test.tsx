import { QueryClientProvider } from "@tanstack/react-query";
import { act, fireEvent, render, renderHook, screen, waitFor } from "@testing-library/react";
import axe from "axe-core";
import { afterEach, beforeEach, expect, it, vi } from "vitest";
import App from "../App";
import { ErrorBoundary } from "../components/ui/ErrorBoundary";
import { createQueryClient, useReplaceDataset, useResetWorkspace } from "../hooks/queries";
import { fetchProviderStatus, uploadDatasetFile } from "../lib/api";
import { createMockConversationalFinding } from "../lib/mockData";
import { useAppStore } from "../store/useAppStore";

const icon = vi.hoisted(() => vi.fn(() => null));
vi.mock("../components/layout/MagnifierIcon3D", () => ({ MagnifierIcon3D: icon }));

const request = vi.fn<typeof fetch>();
const profile = {
  source_path: "orders.csv", dataset_fingerprint: "orders", columns: [],
  row_count: 2, column_count: 1, duplicate_row_count: 0, correlation_matrix: null, profiled_at: "",
};
const provider = { provider: "ollama", model: "example", connected: true, ollama_host: "localhost", ollama_model: "example", hf_model_id: "test", errors: [], local_models: [] };

beforeEach(() => {
  useAppStore.setState(useAppStore.getInitialState(), true);
  window.history.replaceState(null, "", "/");
  vi.stubGlobal("fetch", request);
  request.mockImplementation(async input => {
    switch (new URL((input as Request).url).pathname) {
      case "/api/provider/status": return Response.json(provider);
      case "/api/dataset/profile": return Response.json({ detail: "No dataset" }, { status: 404 });
      case "/api/sessions": return Response.json({ sessions: [] });
      case "/api/privacy/settings": return Response.json({
        redact_categorical_values: false, max_column_name_length: 128, max_categorical_value_length: 200,
      });
      default: throw new Error("Unexpected URL");
    }
  });
});

afterEach(() => {
  icon.mockReset();
  vi.restoreAllMocks();
  vi.unstubAllGlobals();
  request.mockReset();
  localStorage.clear();
});

it.each(["/missing", "/discovery", "/investigate"])("returns %s to ingestion without a dataset", async path => {
  window.history.replaceState(null, "", path);
  render(<App />);
  await screen.findByRole("button", { name: /browse disk/ });
  expect(location.pathname).toBe("/");
});

it("waits for session restoration on a direct investigation link", async () => {
  window.history.replaceState(null, "", "/investigate");
  request.mockImplementation(async input => {
    const path = new URL((input as Request).url).pathname;
    if (path.endsWith("/profile")) return Response.json({ profile, session_id: "active" });
    if (path.endsWith("/active")) return Response.json({ findings: [] });
    return Response.json(provider);
  });
  render(<App />);
  expect(screen.getByRole("status")).toHaveTextContent("Restoring");
  await screen.findByRole("textbox", { name: /Ask a question/ });
  expect(location.pathname).toBe("/investigate");
});

it("navigates to audit and responds to browser history", async () => {
  render(<App />);
  fireEvent.click(await screen.findByRole("button", { name: "Past Sessions" }));
  expect(location.pathname).toBe("/audit");
  expect(screen.getByRole("button", { name: "Back to Upload" })).toBeInTheDocument();
  history.back();
  await screen.findByRole("button", { name: "Past Sessions" });
  expect(location.pathname).toBe("/");
});

it("opens the upload picker from the keyboard and passes basic axe checks", async () => {
  const { container } = render(<App />);
  await screen.findByRole("button", { name: /Ollama/ });
  const upload = await screen.findByRole("button", { name: /browse disk/ });
  const open = vi.spyOn(HTMLInputElement.prototype, "click").mockImplementation(() => {});
  fireEvent.keyDown(upload, { key: " " });
  expect(open).toHaveBeenCalledOnce();
  vi.spyOn(HTMLCanvasElement.prototype, "getContext").mockReturnValue(null);
  const result = await axe.run(container, { rules: { "color-contrast": { enabled: false } } });
  expect(result.violations.map(v => [v.id, v.nodes.map(n => n.target)])).toEqual([]);
});

it("restores focus to the settings button on Escape", async () => {
  render(<App />);
  const button = await screen.findByRole("button", { name: /Engine and preview settings/ });
  button.focus();
  fireEvent.click(button);
  const dialog = await screen.findByRole("dialog");
  await waitFor(() => expect(dialog).toContainElement(document.activeElement as HTMLElement));
  fireEvent.keyDown(document.activeElement!, { key: "Escape" });
  await waitFor(() => expect(button).toHaveFocus());
});

it("persists theme changes and announces notifications", async () => {
  render(<App />);
  fireEvent.click(await screen.findByRole("button", { name: "Toggle color theme" }));
  expect(document.documentElement.dataset.theme).toBe("light");
  expect(localStorage.getItem("datachef.theme.v3")).toBe("light");
  act(() => useAppStore.getState().pushToast("Saved", "success"));
  expect(screen.getByRole("status")).toHaveTextContent("Saved");
});

it("offers retry without exposing render errors", () => {
  vi.spyOn(console, "error").mockImplementation(() => {});
  let failing = true;
  function Child() {
    if (failing) throw new Error("private diagnostic");
    return <div>Recovered</div>;
  }
  render(<ErrorBoundary><Child /></ErrorBoundary>);
  expect(screen.getByRole("alert")).not.toHaveTextContent("private diagnostic");
  failing = false;
  fireEvent.click(screen.getByText("Try again"));
  expect(screen.getByText("Recovered")).toBeVisible();
});

it("preserves cached previews on failure and clears them on replacement", async () => {
  const client = createQueryClient();
  useAppStore.getState().setDataset(profile, "old");
  const key = ["dataset", "old", "orders", "preview", 0];
  client.setQueryData(key, ["old row"]);
  const { result } = renderHook(useReplaceDataset, {
    wrapper: ({ children }) => <QueryClientProvider client={client}>{children}</QueryClientProvider>,
  });
  request.mockResolvedValueOnce(Response.json({ detail: "Bad file" }, { status: 400 }));
  await act(async () => {
    await expect(result.current.mutateAsync("titanic")).rejects.toThrow("Bad file");
  });
  expect(request).toHaveBeenCalledOnce();
  expect(client.getQueryData(key)).toEqual(["old row"]);
  expect(useAppStore.getState().sessionId).toBe("old");
  request.mockResolvedValueOnce(Response.json({ profile, session_id: "new" }));
  await act(async () => { await result.current.mutateAsync("ecommerce"); });
  expect(client.getQueryData(key)).toBeUndefined();
  expect(useAppStore.getState().sessionId).toBe("new");
});

it("sends multipart data with the workspace headers", async () => {
  request.mockResolvedValueOnce(Response.json({ profile, session_id: "active" }));
  await uploadDatasetFile(new File(["a,b"], "test.csv"));
  const [input, init] = request.mock.calls[0];
  expect((input as Request).headers.get("content-type")).toMatch(/^multipart\/form-data; boundary=/);
  expect(new Headers(init?.headers).get("X-DataChef-Tab")).toBeTruthy();
});

it("hides server diagnostics and reports network failures", async () => {
  request.mockResolvedValueOnce(Response.json({ detail: "private" }, { status: 500 }));
  await expect(fetchProviderStatus()).rejects.toThrow("could not complete");
  request.mockRejectedValueOnce(new TypeError("fetch failed"));
  await expect(fetchProviderStatus()).rejects.toThrow("Cannot reach DataChef");
});

it("recovers provider status after retrying an offline startup", async () => {
  const online = request.getMockImplementation()!;
  request.mockImplementation(async () => Response.json({}, { status: 503 }));
  render(<App />);
  const retry = await screen.findByRole("button", { name: "Retry" });
  request.mockImplementation(online);
  fireEvent.click(retry);
  expect(await screen.findByRole("button", { name: /Ollama · example/ })).toBeVisible();
});

it("keeps the workspace usable when the optional 3D icon fails", async () => {
  vi.spyOn(console, "error").mockImplementation(() => {});
  icon.mockImplementation(() => { throw new Error("WebGL unavailable"); });
  render(<App />);
  await waitFor(() => expect(icon).toHaveBeenCalled());
  expect(screen.getByRole("button", { name: "DataChef" })).toBeVisible();
  fireEvent.click(screen.getByRole("button", { name: "Past Sessions" }));
  expect(location.pathname).toBe("/audit");
});

it("queues a reset behind a delayed dataset response and clears the workspace last", async () => {
  const client = createQueryClient();
  useAppStore.getState().setDataset(profile, "original");
  let release!: (value: Response) => void;
  const delayed = new Promise<Response>(resolve => { release = resolve; });
  request.mockReturnValueOnce(delayed).mockResolvedValueOnce(Response.json({ session_id: "reset" }));
  const { result } = renderHook(() => ({ load: useReplaceDataset(), reset: useResetWorkspace() }), {
    wrapper: ({ children }) => <QueryClientProvider client={client}>{children}</QueryClientProvider>,
  });
  act(() => result.current.load.mutate("titanic"));
  await waitFor(() => expect(request).toHaveBeenCalledOnce());
  act(() => result.current.reset.mutate());
  await waitFor(() => expect(result.current.reset.isPaused).toBe(true));
  expect(request).toHaveBeenCalledOnce();
  release(Response.json({ profile, session_id: "replaced" }));
  await waitFor(() => expect(result.current.reset.isSuccess).toBe(true));
  expect(useAppStore.getState()).toMatchObject({ sessionId: "reset", profile: null });
});

it("clears selected candidate indices when the session changes on Discovery", async () => {
  window.history.replaceState(null, "", "/discovery");
  useAppStore.getState().setDataset(profile, "original");
  const fallback = request.getMockImplementation()!;
  request.mockImplementation(async input => {
    if (!(input as Request).url.endsWith("/candidates")) return fallback(input);
    return Response.json({ max_candidates: 1, candidates: [{
      description: useAppStore.getState().sessionId, index: 0, check_type: "correlation",
      heuristic_score: 0.8, involved_columns: [], suggested_tools: [],
    }] });
  });
  render(<App />);
  fireEvent.keyDown(await screen.findByRole("checkbox", { name: /original/ }), { key: " " });
  expect(screen.getByRole("checkbox")).toHaveAttribute("aria-checked", "true");
  act(() => useAppStore.getState().setDataset(profile, "replacement"));
  expect(await screen.findByRole("checkbox", { name: /replacement/ })).toHaveAttribute("aria-checked", "false");
  expect(screen.getByRole("button", { name: /Run Selected/ })).toBeDisabled();
});

it("keeps active audit findings visible when fetching session history fails", async () => {
  window.history.replaceState(null, "", "/audit");
  const finding = createMockConversationalFinding("Active question", "active");
  useAppStore.getState().setDataset(profile, "active", [finding]);
  const fallback = request.getMockImplementation()!;
  request.mockImplementation(async input => (input as Request).url.endsWith("/sessions")
    ? Response.json({}, { status: 503 }) : fallback(input));
  render(<App />);
  expect(await screen.findByRole("alert")).toHaveTextContent("Could not load the session list");
  await waitFor(() => expect(screen.getByRole("button", { name: "Active question" })).toBeVisible());
  request.mockImplementation(fallback);
  fireEvent.click(screen.getByRole("button", { name: "Retry" }));
  await waitFor(() => expect(screen.queryByRole("alert")).toBeNull());
});

it("makes preview rows, evidence and raw records keyboard scrollable", async () => {
  useAppStore.getState().setDataset(profile, "active");
  const fallback = request.getMockImplementation()!;
  request.mockImplementation(async input => {
    const path = new URL((input as Request).url).pathname;
    if (path.endsWith("/sparklines")) return Response.json({});
    if (path.endsWith("/preview")) return Response.json({ columns: [], rows: [], offset: 0, total_rows: 2 });
    return fallback(input);
  });
  render(<App />);
  fireEvent.click(await screen.findByRole("button", { name: /Row Preview/ }));
  expect(screen.getByRole("region", { name: "Dataset preview" }).tabIndex).toBe(0);
  const finding = createMockConversationalFinding("Active question", "active");
  act(() => useAppStore.getState().openEvidenceDrawer(finding));
  expect(screen.getByRole("region", { name: /Result from/ }).tabIndex).toBe(0);
  fireEvent.click(screen.getByRole("button", { name: "Raw Record" }));
  expect(screen.getByRole("region", { name: "Finding JSON" }).tabIndex).toBe(0);
});
