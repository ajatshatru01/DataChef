import { create } from "zustand";
import type {
  AgentStepName,
  CandidateFinding,
  DatasetProfile,
  Finding,
  PageRoute,
  ProgressStepEntry,
  ProviderStatus,
  SparklineData,
  ThemeMode,
} from "../types/datachef";

export interface ToastItem {
  id: string;
  tone: "info" | "success" | "warn" | "error";
  message: string;
}

interface EvidenceDrawerState {
  open: boolean;
  finding: Finding | null;
  activeTab: "evidence" | "claims" | "raw";
  selectedCallId: string | null;
  selectedResultPath: string | null;
}

interface ActiveRunState {
  running: boolean;
  label: string;
  startedAt: number;
  steps: ProgressStepEntry[];
  error: string | null;
  completed: boolean;
}

interface AppStore {
  theme: ThemeMode;
  toggleTheme: () => void;
  route: PageRoute;
  setRoute: (route: PageRoute) => void;
  auditPreferPast: boolean;
  setAuditPreferPast: (prefer: boolean) => void;
  mockMode: boolean;
  setMockMode: (enabled: boolean) => void;

  sessionId: string;
  profile: DatasetProfile | null;
  sparklines: Record<string, SparklineData>;
  setDataset: (profile: DatasetProfile, sessionId: string, findings?: Finding[]) => void;
  setSparklines: (sparklines: Record<string, SparklineData>) => void;
  clearDataset: (newSessionId: string) => void;

  providerStatus: ProviderStatus | null;
  setProviderStatus: (status: ProviderStatus) => void;

  candidates: CandidateFinding[];
  setCandidates: (candidates: CandidateFinding[]) => void;

  findings: Finding[];
  previewFindings: Finding[];
  addFinding: (finding: Finding) => void;

  evidenceDrawer: EvidenceDrawerState;
  openEvidenceDrawer: (finding: Finding, opts?: { tab?: "evidence" | "claims" | "raw"; callId?: string | null; resultPath?: string | null }) => void;
  closeEvidenceDrawer: () => void;
  setEvidenceDrawerTab: (tab: "evidence" | "claims" | "raw") => void;

  settingsOpen: boolean;
  setSettingsOpen: (open: boolean) => void;

  activeRun: ActiveRunState;
  runController: AbortController | null;
  startRun: (label: string) => AbortController;
  pushRunStep: (step: AgentStepName, payload: Record<string, unknown>) => void;
  finishRun: (label?: string) => void;
  failRun: (message: string) => void;
  dismissRun: () => void;

  toasts: ToastItem[];
  pushToast: (message: string, tone?: ToastItem["tone"]) => void;
  removeToast: (id: string) => void;
}

const STEP_ORDER: AgentStepName[] = ["planning", "validating", "executing", "evaluating", "composing"];

const THEME_STORAGE_KEY = "datachef.theme.v3";

function loadStoredTheme(): ThemeMode {
  try {
    const val = localStorage.getItem(THEME_STORAGE_KEY);
    return val === "light" ? "light" : "dark";
  } catch {
    return "dark";
  }
}

function loadStoredMockMode(): boolean {
  try {
    return localStorage.getItem("datachef.mockMode") === "true";
  } catch {
    return false;
  }
}

function applyThemeAttr(theme: ThemeMode): void {
  if (typeof document !== "undefined") {
    document.documentElement.setAttribute("data-theme", theme);
  }
}

function formatStepDetail(step: AgentStepName, payload: Record<string, unknown>): string {
  if (step === "planning") return `Turn ${payload.turn ?? 1} · formulating plan`;
  if (step === "validating") return `Schema check · ${payload.tool ?? "tool"}`;
  if (step === "executing") return `Running ${payload.tool ?? "analytics"} on Polars`;
  if (step === "evaluating") return `${payload.tool ?? "tool"} returned in ${payload.exec_ms ?? 0}ms`;
  return "Verifying numerical claims & composing monograph";
}

const idleRun: ActiveRunState = { running: false, label: "", startedAt: 0, steps: [], error: null, completed: false };
const initialTheme = loadStoredTheme();
applyThemeAttr(initialTheme);

export const useAppStore = create<AppStore>((set) => ({
  theme: initialTheme,
  toggleTheme: () =>
    set((s) => {
      const next: ThemeMode = s.theme === "dark" ? "light" : "dark";
      applyThemeAttr(next);
      try {
        localStorage.setItem(THEME_STORAGE_KEY, next);
      } catch {
        // ignore
      }
      return { theme: next };
    }),

  route: "ingestion",
  setRoute: (route) => set({ route }),
  auditPreferPast: false,
  setAuditPreferPast: (auditPreferPast) => set({ auditPreferPast }),

  mockMode: loadStoredMockMode(),
  setMockMode: (mockMode) => {
    try {
      localStorage.setItem("datachef.mockMode", String(mockMode));
    } catch {
      // ignore
    }
    set({ mockMode });
  },

  sessionId: "",
  profile: null,
  sparklines: {},
  setDataset: (profile, sessionId, findings = []) =>
    set((s) => {
      s.runController?.abort();
      return {
        profile, sessionId, findings, previewFindings: [], candidates: [], sparklines: {},
        runController: null, activeRun: idleRun,
        evidenceDrawer: { ...s.evidenceDrawer, open: false, finding: null },
      };
    }),
  setSparklines: (sparklines) => set({ sparklines }),
  clearDataset: (newSessionId) => {
    useAppStore.getState().runController?.abort();
    set({
      runController: null,
      activeRun: idleRun,
      previewFindings: [],
      profile: null,
      sessionId: newSessionId,
      findings: [],
      candidates: [],
      sparklines: {},
      route: "ingestion",
      evidenceDrawer: { open: false, finding: null, activeTab: "evidence", selectedCallId: null, selectedResultPath: null },
    });
  },

  providerStatus: null,
  setProviderStatus: (providerStatus) => set({ providerStatus }),

  candidates: [],
  setCandidates: (candidates) => set({ candidates }),

  findings: [],
  previewFindings: [],
  addFinding: (finding) => set((s) => {
    if (finding.session_id !== s.sessionId) return s;
    return finding.provider === "preview"
      ? { previewFindings: [...s.previewFindings, finding] }
      : { findings: [...s.findings, finding] };
  }),

  evidenceDrawer: { open: false, finding: null, activeTab: "evidence", selectedCallId: null, selectedResultPath: null },
  openEvidenceDrawer: (finding, opts) =>
    set({
      evidenceDrawer: {
        open: true,
        finding,
        activeTab: opts?.tab ?? "evidence",
        selectedCallId: opts?.callId ?? finding.evidence[0]?.call_id ?? null,
        selectedResultPath: opts?.resultPath ?? null,
      },
    }),
  closeEvidenceDrawer: () =>
    set((s) => ({ evidenceDrawer: { ...s.evidenceDrawer, open: false } })),
  setEvidenceDrawerTab: (activeTab) =>
    set((s) => ({ evidenceDrawer: { ...s.evidenceDrawer, activeTab } })),

  settingsOpen: false,
  setSettingsOpen: (settingsOpen) => set({ settingsOpen }),

  activeRun: idleRun,
  runController: null,
  startRun: (label) => {
    const controller = new AbortController();
    set({
      runController: controller,
      activeRun: {
        running: true,
        label,
        startedAt: Date.now(),
        steps: STEP_ORDER.map((step) => ({ step, detail: "", status: "pending" })),
        error: null,
        completed: false,
      },
    });
    return controller;
  },
  pushRunStep: (step, payload) =>
    set((s) => {
      const idx = STEP_ORDER.indexOf(step);
      const nextSteps: ProgressStepEntry[] = s.activeRun.steps.map((entry, i) => {
        if (i < idx) return { ...entry, status: "done" };
        if (i === idx) {
          return {
            ...entry,
            status: "active",
            detail: formatStepDetail(step, payload),
            exec_ms: typeof payload.exec_ms === "number" ? payload.exec_ms : entry.exec_ms,
          };
        }
        return entry;
      });
      return { activeRun: { ...s.activeRun, steps: nextSteps } };
    }),
  finishRun: (label) =>
    set((s) => ({
      runController: null,
      activeRun: {
        ...s.activeRun,
        running: false,
        completed: true,
        label: label || s.activeRun.label,
        steps: s.activeRun.steps.map((st) => ({ ...st, status: "done" })),
      },
    })),
  failRun: (message) =>
    set((s) => ({
      runController: null,
      activeRun: {
        ...s.activeRun,
        running: false,
        completed: false,
        error: message,
        steps: s.activeRun.steps.map((st) => (st.status === "active" ? { ...st, status: "error", detail: message } : st)),
      },
    })),
  dismissRun: () =>
    set({ activeRun: idleRun }),

  toasts: [],
  pushToast: (message, tone = "info") => {
    const id = `${Date.now()}-${Math.random().toString(36).slice(2, 7)}`;
    set((s) => ({ toasts: [...s.toasts, { id, tone, message }] }));
    setTimeout(() => {
      set((s) => ({ toasts: s.toasts.filter((t) => t.id !== id) }));
    }, 3600);
  },
  removeToast: (id) => set((s) => ({ toasts: s.toasts.filter((t) => t.id !== id) })),
}));
