import { useQuery, useQueryClient, useMutation } from "@tanstack/react-query";
import { DialogFocus } from "../ui/DialogFocus";
import { useEffect, useState } from "react";
import { AnimatePresence, motion } from "framer-motion";
import {
  Check,
  CircleNotch,
  Eye,
  EyeSlash,
  ShieldCheck,
  X,
} from "@phosphor-icons/react";
import { useAppStore } from "../../store/useAppStore";
import {
  fetchPrivacySettings,
  testProviderConnection,
  updatePrivacySettings,
  updateProviderSettings,
} from "../../lib/api";
import { Button, MonoLabel } from "../ui/Primitives";
import { PayloadInspectorModal } from "./PayloadInspectorModal";
import type { ProviderTestResult } from "../../types/datachef";

export function SettingsDrawer() {
  const {
    settingsOpen,
    setSettingsOpen,
    providerStatus,
    setProviderStatus,
    mockMode,
    setMockMode,
    pushToast,
  } = useAppStore();

  const [provider, setProvider] = useState<"ollama" | "huggingface">("ollama");
  const [ollamaHost, setOllamaHost] = useState("http://localhost:11434");
  const [ollamaModel, setOllamaModel] = useState("gemma4");
  const [hfKey, setHfKey] = useState("");
  const [hfModel, setHfModel] = useState("Qwen/Qwen2.5-72B-Instruct");
  const [showKey, setShowKey] = useState(false);
  const [testing, setTesting] = useState(false);
  const [saving, setSaving] = useState(false);
  const [testResult, setTestResult] = useState<ProviderTestResult | null>(null);
  const [redactValues, setRedactValues] = useState(false);
  const [maxColLen, setMaxColLen] = useState(128);
  const [maxValLen, setMaxValLen] = useState(200);
  const [savingPrivacy, setSavingPrivacy] = useState(false);
  const [inspectorOpen, setInspectorOpen] = useState(false);

  useEffect(() => {
    if (settingsOpen && providerStatus) {
      setProvider(providerStatus.provider === "huggingface" ? "huggingface" : "ollama");
      setOllamaHost(providerStatus.ollama_host);
      setOllamaModel(providerStatus.ollama_model);
      setHfModel(providerStatus.hf_model_id);
      setTestResult(null);
    }
  }, [settingsOpen, providerStatus]);

  const cache = useQueryClient();
  const privacy = useQuery({
    queryKey: ["privacy"], queryFn: fetchPrivacySettings, enabled: settingsOpen,
  });
  const savePrivacy = useMutation({
    mutationFn: updatePrivacySettings,
    onSuccess: data => cache.setQueryData(["privacy"], data),
  });

  useEffect(() => {
    if (!settingsOpen || !privacy.data) return;
    setRedactValues(privacy.data.redact_categorical_values);
    setMaxColLen(privacy.data.max_column_name_length);
    setMaxValLen(privacy.data.max_categorical_value_length);
  }, [settingsOpen, privacy.data]);

  const handleSavePrivacy = async () => {
    setSavingPrivacy(true);
    try {
      const updated = await savePrivacy.mutateAsync({
        redact_categorical_values: redactValues,
        max_column_name_length: Math.max(4, Math.min(1024, Math.trunc(maxColLen) || 128)),
        max_categorical_value_length: Math.max(4, Math.min(4096, Math.trunc(maxValLen) || 200)),
      });
      setRedactValues(updated.redact_categorical_values);
      setMaxColLen(updated.max_column_name_length);
      setMaxValLen(updated.max_categorical_value_length);
      pushToast("Privacy settings saved. Changes reset model conversation history.", "success");
    } catch (err) {
      pushToast(err instanceof Error ? err.message : "Failed to save privacy settings", "error");
    } finally {
      setSavingPrivacy(false);
    }
  };

  const handleTest = async () => {
    setTesting(true);
    setTestResult(null);
    try {
      const res = await testProviderConnection({
        provider,
        ollama_host: ollamaHost,
        ollama_model: ollamaModel,
        hf_api_key: hfKey || undefined,
        hf_model_id: hfModel,
      });
      setTestResult(res);
    } catch (err) {
      setTestResult({
        ok: false,
        reachable: false,
        model_available: false,
        latency_ms: 0,
        local_models: [],
        message: err instanceof Error ? err.message : "Test failed.",
      });
    } finally {
      setTesting(false);
    }
  };

  const handleApply = async () => {
    setSaving(true);
    try {
      const status = await updateProviderSettings({
        provider,
        ollama_host: ollamaHost,
        ollama_model: ollamaModel,
        hf_api_key: hfKey || undefined,
        hf_model_id: hfModel,
      });
      await cache.cancelQueries({ queryKey: ["provider"] });
      cache.setQueryData(["provider"], status);
      setProviderStatus(status);
      pushToast(`Provider updated to ${status.provider.toUpperCase()} · ${status.model}`, "success");
      setHfKey("");
    } catch (err) {
      pushToast(err instanceof Error ? err.message : "Failed to save settings", "error");
    } finally {
      setSaving(false);
    }
  };

  const localModels = testResult?.local_models?.length
    ? testResult.local_models
    : providerStatus?.local_models || [];

  return (
    <>
    <AnimatePresence>
      {settingsOpen && (
        <DialogFocus close={() => setSettingsOpen(false)}>
          <motion.div
            initial={{ opacity: 0 }}
            animate={{ opacity: 1 }}
            exit={{ opacity: 0 }}
            transition={{ duration: 0.18 }}
            onClick={() => setSettingsOpen(false)}
            className="no-print fixed inset-0 z-50"
            style={{ backgroundColor: "var(--backdrop-scrim)" }}
          />
          <motion.div
            role="dialog" aria-modal="true"
            aria-label="Provider Settings"
            initial={{ x: "100%" }}
            animate={{ x: 0 }}
            exit={{ x: "100%" }}
            transition={{ type: "spring", stiffness: 380, damping: 36 }}
            className="no-print fixed top-0 right-0 bottom-0 z-50 w-full md:w-[400px] flex flex-col border-l border-[var(--border-strong)] bg-[var(--bg-surface)]"
            style={{ boxShadow: "var(--shadow-float)" }}
          >
            <div className="px-5 py-4 border-b border-[var(--border-hairline)] flex items-center justify-between">
              <div>
                <MonoLabel>Configuration</MonoLabel>
                <h2 className="font-[family-name:var(--font-serif)] text-[20px] text-[var(--ink-primary)] mt-0.5">
                  Engine &amp; Preview
                </h2>
              </div>
              <button
                type="button"
                onClick={() => setSettingsOpen(false)}
                className="p-1.5 rounded-[3px] border border-[var(--border-hairline)] hover:border-[var(--border-strong)] text-[var(--ink-muted)] hover:text-[var(--ink-primary)] cursor-pointer"
                aria-label="Close settings"
              >
                <X className="w-4 h-4" weight="bold" />
              </button>
            </div>

            <div className="flex-1 overflow-y-auto p-5 space-y-6">
              {/* Inference Provider */}
              <div className="space-y-3">
                <MonoLabel>Inference Provider</MonoLabel>
                <div className="grid grid-cols-2 p-0.5 rounded-[3px] border border-[var(--border-strong)] bg-[var(--bg-surface-inset)]">
                  <button
                    type="button"
                    onClick={() => setProvider("ollama")}
                    className={`py-1.5 text-[12px] font-medium rounded-[2px] cursor-pointer transition-colors ${
                      provider === "ollama"
                        ? "bg-[var(--bg-surface)] text-[var(--ink-primary)] border border-[var(--border-hairline)]"
                        : "text-[var(--ink-muted)]"
                    }`}
                  >
                    Ollama
                  </button>
                  <button
                    type="button"
                    onClick={() => setProvider("huggingface")}
                    className={`py-1.5 text-[12px] font-medium rounded-[2px] cursor-pointer transition-colors ${
                      provider === "huggingface"
                        ? "bg-[var(--bg-surface)] text-[var(--ink-primary)] border border-[var(--border-hairline)]"
                        : "text-[var(--ink-muted)]"
                    }`}
                  >
                    Hugging Face
                  </button>
                </div>

                {provider === "ollama" ? (
                  <div className="space-y-3">
                    <label className="block space-y-1">
                      <MonoLabel>Host URL</MonoLabel>
                      <input
                        value={ollamaHost}
                        onChange={(e) => setOllamaHost(e.target.value)}
                        className="w-full px-2.5 py-2 rounded-[3px] border border-[var(--border-strong)] bg-[var(--bg-surface-inset)] font-[family-name:var(--font-mono)] text-[12.5px] text-[var(--ink-primary)]"
                      />
                    </label>
                    <label className="block space-y-1">
                      <MonoLabel>Model Name</MonoLabel>
                      <input
                        value={ollamaModel}
                        onChange={(e) => setOllamaModel(e.target.value)}
                        className="w-full px-2.5 py-2 rounded-[3px] border border-[var(--border-strong)] bg-[var(--bg-surface-inset)] font-[family-name:var(--font-mono)] text-[12.5px] text-[var(--ink-primary)]"
                      />
                    </label>
                    {localModels.length > 0 && (
                      <div className="flex flex-wrap gap-1.5">
                        {localModels.map((m) => (
                          <button
                            key={m}
                            type="button"
                            onClick={() => setOllamaModel(m)}
                            className="px-2 py-0.5 rounded-[2px] border border-[var(--border-hairline)] hover:border-[var(--sec-ingestion)] font-[family-name:var(--font-mono)] text-[10.5px] text-[var(--ink-secondary)] cursor-pointer"
                          >
                            {m}
                          </button>
                        ))}
                      </div>
                    )}
                  </div>
                ) : (
                  <div className="space-y-3">
                    <label className="block space-y-1">
                      <MonoLabel>
                        API Key {providerStatus?.has_hf_api_key ? "(configured)" : ""}
                      </MonoLabel>
                      <div className="relative">
                        <input
                          type={showKey ? "text" : "password"}
                          value={hfKey}
                          onChange={(e) => setHfKey(e.target.value)}
                          placeholder="hf_..."
                          className="w-full px-2.5 py-2 pr-9 rounded-[3px] border border-[var(--border-strong)] bg-[var(--bg-surface-inset)] font-[family-name:var(--font-mono)] text-[12.5px] text-[var(--ink-primary)]"
                        />
                        <button
                          type="button"
                          aria-label={showKey ? "Hide API key" : "Show API key"}
                          onClick={() => setShowKey((v) => !v)}
                          className="absolute right-2.5 top-2.5 text-[var(--ink-muted)] hover:text-[var(--ink-primary)] cursor-pointer"
                        >
                          {showKey ? <EyeSlash className="w-3.5 h-3.5" /> : <Eye className="w-3.5 h-3.5" />}
                        </button>
                      </div>
                    </label>
                    <label className="block space-y-1">
                      <MonoLabel>Model ID</MonoLabel>
                      <input
                        value={hfModel}
                        onChange={(e) => setHfModel(e.target.value)}
                        className="w-full px-2.5 py-2 rounded-[3px] border border-[var(--border-strong)] bg-[var(--bg-surface-inset)] font-[family-name:var(--font-mono)] text-[12.5px] text-[var(--ink-primary)]"
                      />
                    </label>
                  </div>
                )}

                {testResult && (
                  <div
                    className={`p-2.5 rounded-[3px] border font-[family-name:var(--font-mono)] text-[11.5px] ${
                      testResult.ok
                        ? "border-[var(--verify-emerald)]/40 bg-[var(--verify-emerald-tint)] text-[var(--verify-emerald)]"
                        : testResult.reachable
                          ? "border-[var(--warn-amber)]/40 bg-[var(--warn-amber-tint)] text-[var(--warn-amber)]"
                          : "border-[var(--error-rose)]/40 bg-[var(--error-rose-tint)] text-[var(--error-rose)]"
                    }`}
                  >
                    {testResult.message}
                    {testResult.latency_ms > 0 ? ` (${testResult.latency_ms}ms)` : ""}
                  </div>
                )}

                <div className="flex items-center gap-2 pt-1">
                  <Button variant="secondary" onClick={handleTest} disabled={testing} className="flex-1">
                    {testing ? <CircleNotch className="w-3.5 h-3.5 animate-spin" /> : null}
                    Test Connection
                  </Button>
                  <Button variant="primary" onClick={handleApply} disabled={saving} className="flex-1">
                    {saving ? <CircleNotch className="w-3.5 h-3.5 animate-spin" /> : <Check className="w-3.5 h-3.5" weight="bold" />}
                    Apply
                  </Button>
                </div>
              </div>

              {/* Privacy & Prompt Sanitization */}
              <div className="pt-4 border-t border-[var(--border-hairline)] space-y-3">
                <div className="flex items-center gap-2">
                  <ShieldCheck className="w-4 h-4 text-[var(--verify-emerald)]" weight="duotone" />
                  <MonoLabel>Privacy &amp; Sanitization</MonoLabel>
                </div>

                <div className="flex items-center justify-between gap-4">
                  <div className="min-w-0">
                    <div className="text-[12.5px] font-medium text-[var(--ink-primary)]">
                      Redact categorical values
                    </div>
                    <p className="text-[11.5px] text-[var(--ink-muted)] mt-0.5 leading-snug">
                      Replace category labels with [REDACTED] before sending metadata or tool results.
                    </p>
                  </div>
                  <button
                    type="button"
                    role="switch"
                    aria-label="Toggle categorical value redaction"
                    aria-checked={redactValues}
                    onClick={() => setRedactValues((v) => !v)}
                    className={`relative w-8 h-[18px] rounded-[2px] border transition-colors cursor-pointer shrink-0 ${
                      redactValues
                        ? "bg-[var(--verify-emerald)] border-[var(--verify-emerald)]"
                        : "bg-[var(--bg-surface-inset)] border-[var(--border-strong)]"
                    }`}
                  >
                    <span
                      className={`block w-3 h-3 rounded-[1px] transition-transform ${
                        redactValues
                          ? "bg-[var(--on-accent)] translate-x-[15px]"
                          : "bg-[var(--ink-secondary)] translate-x-[2px]"
                      }`}
                    />
                  </button>
                </div>

                <div className="grid grid-cols-2 gap-2.5">
                  <label className="block space-y-1">
                    <MonoLabel>Max Col Len</MonoLabel>
                    <input
                      type="number"
                      min={4}
                      max={1024}
                      value={maxColLen}
                      onChange={(e) => setMaxColLen(Number(e.target.value))}
                      className="w-full px-2.5 py-1.5 rounded-[3px] border border-[var(--border-strong)] bg-[var(--bg-surface-inset)] font-[family-name:var(--font-mono)] text-[12px] text-[var(--ink-primary)]"
                    />
                  </label>
                  <label className="block space-y-1">
                    <MonoLabel>Max Value Len</MonoLabel>
                    <input
                      type="number"
                      min={4}
                      max={4096}
                      value={maxValLen}
                      onChange={(e) => setMaxValLen(Number(e.target.value))}
                      className="w-full px-2.5 py-1.5 rounded-[3px] border border-[var(--border-strong)] bg-[var(--bg-surface-inset)] font-[family-name:var(--font-mono)] text-[12px] text-[var(--ink-primary)]"
                    />
                  </label>
                </div>

                <p className="text-[11.5px] text-[var(--ink-muted)]">
                  Changing privacy settings clears the model’s conversation history.
                  Saved findings stay available.
                </p>
                <div className="flex flex-col gap-2 pt-0.5">
                  <Button
                    variant="secondary"
                    onClick={handleSavePrivacy}
                    disabled={savingPrivacy || !privacy.data || privacy.isFetching}
                    className="w-full"
                  >
                    {savingPrivacy ? (
                      <CircleNotch className="w-3.5 h-3.5 animate-spin" />
                    ) : (
                      <Check className="w-3.5 h-3.5" weight="bold" />
                    )}
                    Save Privacy Settings
                  </Button>
                  <Button
                    variant="ghost"
                    onClick={() => setInspectorOpen(true)}
                    className="w-full"
                  >
                    <ShieldCheck className="w-3.5 h-3.5" weight="duotone" />
                    Inspect Outbound Payload
                  </Button>
                </div>
              </div>

              {/* Compact Design Preview toggle matching sibling settings style */}
              <div className="pt-4 border-t border-[var(--border-hairline)] flex items-center justify-between gap-4">
                <div className="min-w-0">
                  <MonoLabel>Design Preview</MonoLabel>
                  <p className="text-[12px] text-[var(--ink-secondary)] mt-0.5 leading-snug">
                    Simulate findings locally without a live model.
                  </p>
                </div>
                <button
                  type="button"
                  role="switch"
                  aria-label="Toggle design preview mode"
                  aria-checked={mockMode}
                  onClick={() => {
                    setMockMode(!mockMode);
                    pushToast(
                      !mockMode
                        ? "Design preview enabled."
                        : "Design preview disabled.",
                      "info"
                    );
                  }}
                  className={`relative w-8 h-[18px] rounded-[2px] border transition-colors cursor-pointer shrink-0 ${
                    mockMode
                      ? "bg-[var(--sec-ingestion)] border-[var(--sec-ingestion)]"
                      : "bg-[var(--bg-surface-inset)] border-[var(--border-strong)]"
                  }`}
                >
                  <span
                    className={`block w-3 h-3 rounded-[1px] transition-transform ${
                      mockMode
                        ? "bg-[var(--on-accent)] translate-x-[15px]"
                        : "bg-[var(--ink-secondary)] translate-x-[2px]"
                    }`}
                  />
                </button>
              </div>
            </div>
          </motion.div>
        </DialogFocus>
      )}
    </AnimatePresence>
    <PayloadInspectorModal open={inspectorOpen} onClose={() => setInspectorOpen(false)} />
  </>
  );
}
