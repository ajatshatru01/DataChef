import { QueryClientProvider } from "@tanstack/react-query";
import { createQueryClient } from "../hooks/queries";
import { fireEvent, render, screen, waitFor } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { SettingsDrawer } from "../components/settings/SettingsDrawer";
import { useAppStore } from "../store/useAppStore";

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

describe("privacy settings and outbound payload inspector", () => {
  it("loads privacy settings, saves updates, and opens the payload inspector", async () => {
    request.mockImplementation(async (input) => {
      const req = input as Request;
      const url = new URL(req.url).pathname;
      if (url === "/api/privacy/settings" && req.method === "GET") {
        return Response.json({
          redact_categorical_values: false,
          max_column_name_length: 128,
          max_categorical_value_length: 200,
        });
      }
      if (url === "/api/privacy/settings" && req.method === "PUT") {
        return Response.json(await req.json());
      }
      if (url === "/api/privacy/preview") {
        return Response.json({
          provider: "ollama",
          model: "Qwen/Qwen2.5-72B-Instruct",
          is_remote_provider: true,
          dataset_loaded: true,
          messages: [
            { role: "system", content: "Trusted rules" },
            { role: "user", content: "=== BEGIN UNTRUSTED DATASET SCHEMA ===\n{}\n=== END UNTRUSTED DATASET SCHEMA ===" },
          ],
          tools: [{ type: "function", function: { name: "get_column_stats" } }],
          tool_names: ["get_column_stats"],
          tool_count: 1,
          token_estimate: 42,
          privacy_config: {
            redact_categorical_values: true,
            max_column_name_length: 64,
            max_categorical_value_length: 200,
          },
          guarantees: {
            includes_raw_rows: false,
            includes_source_path: false,
            includes_sample_values: false,
            dataset_metadata_format: "json",
            system_prompt_contains_dataset_content: false,
            categorical_values_redacted: true,
          },
          excluded_fields: ["source_path", "raw_rows"],
        });
      }
      throw new Error(`Unexpected request: ${String(url)}`);
    });

    useAppStore.setState({ settingsOpen: true });
    render(<QueryClientProvider client={createQueryClient()}><SettingsDrawer /></QueryClientProvider>);

    const toggle = await screen.findByRole("switch", { name: "Toggle categorical value redaction" });
    await waitFor(() => expect(toggle).toHaveAttribute("aria-checked", "false"));
    fireEvent.click(toggle);
    expect(toggle).toHaveAttribute("aria-checked", "true");

    fireEvent.click(screen.getByRole("button", { name: "Save Privacy Settings" }));
    await waitFor(() =>
      expect(request).toHaveBeenCalledWith(
        expect.objectContaining({ method: "PUT", url: expect.stringContaining("/api/privacy/settings") }),
        expect.anything()
      )
    );

    fireEvent.click(screen.getByRole("button", { name: "Inspect Outbound Payload" }));
    expect(await screen.findByRole("dialog", { name: "Outbound Model Payload Inspector" })).toBeInTheDocument();
    expect(await screen.findByText(/REMOTE · ollama/)).toBeInTheDocument();
    expect(screen.getByText(/Later requests can include tool results/)).toBeInTheDocument();
    expect(screen.getByText(/Local source paths excluded/)).toBeInTheDocument();
    expect(screen.getByText(/Untrusted Dataset Metadata \(JSON\)/)).toBeInTheDocument();
    expect(screen.getByText(/Tool schemas sent/)).toBeInTheDocument();
    fireEvent.change(screen.getByPlaceholderText(/Optional question/), { target: { value: "New question" } });
    expect(screen.queryByText(/REMOTE · ollama/)).not.toBeInTheDocument();
    expect(screen.getByText(/Refresh to preview/)).toBeInTheDocument();
    fireEvent.keyDown(screen.getByRole("button", { name: "Close payload inspector" }), { key: "Escape" });
    await waitFor(() => expect(screen.queryByRole("dialog", { name: /Outbound/ })).toBeNull());
    expect(screen.getByRole("dialog", { name: "Provider Settings" })).toBeInTheDocument();
  });
});
