import { useEffect } from "react";
import { AnimatePresence, MotionConfig, motion } from "framer-motion";
import { FloatingDock } from "./components/layout/FloatingDock";
import { EvidenceDrawer } from "./components/finding/EvidenceDrawer";
import { SettingsDrawer } from "./components/settings/SettingsDrawer";
import { ProgressPill } from "./components/progress/ProgressPill";
import { ToastHost } from "./components/ui/Primitives";
import { IngestionPage } from "./pages/IngestionPage";
import { InvestigatePage } from "./pages/InvestigatePage";
import { DiscoveryPage } from "./pages/DiscoveryPage";
import { AuditPage } from "./pages/AuditPage";
import { fetchSessionFindings, fetchProfile, fetchProviderStatus, resetServerSession } from "./lib/api";
import { useAppStore } from "./store/useAppStore";

export default function App() {
  const {
    route,
    setRoute,
    profile,
    setDataset,
    clearDataset,
    setProviderStatus,
    closeEvidenceDrawer,
    setSettingsOpen,
    pushToast,
  } = useAppStore();

  // Hydrate provider status + existing server dataset on mount
  useEffect(() => {
    let cancelled = false;
    fetchProviderStatus()
      .then((status) => { if (!cancelled) setProviderStatus(status); })
      .catch(() => {});

    fetchProfile()
      .then(async (res) => {
        if (!res || cancelled) return;
        const { findings } = await fetchSessionFindings(res.session_id);
        if (!cancelled && !useAppStore.getState().sessionId) {
          setDataset(res.profile, res.session_id, findings);
        }
      })
      .catch((err) => { if (!cancelled) pushToast(err.message, "error"); });
    return () => { cancelled = true; };
  }, [setProviderStatus, setDataset, pushToast]);

  // Hard gate: redirect investigate/discovery back to ingestion if no dataset loaded
  useEffect(() => {
    if (!profile && (route === "investigate" || route === "discovery")) {
      setRoute("ingestion");
    }
  }, [profile, route, setRoute]);

  // Minimal shortcut: Escape closes drawers
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if (e.key === "Escape") {
        closeEvidenceDrawer();
        setSettingsOpen(false);
      }
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [closeEvidenceDrawer, setSettingsOpen]);

  const handleReset = async () => {
    try {
      const res = await resetServerSession();
      clearDataset(res.session_id);
      pushToast("Session reset.", "info");
    } catch (err) {
      pushToast(err instanceof Error ? err.message : "Reset failed.", "error");
    }
  };

  return (
    <MotionConfig reducedMotion="user">
      <div className="min-h-screen relative">
        <FloatingDock onReset={handleReset} />

        <main className="pt-16">
          <AnimatePresence mode="wait">
            <motion.div
              key={route}
              initial={{ opacity: 0, y: 6 }}
              animate={{ opacity: 1, y: 0 }}
              exit={{ opacity: 0, y: -4 }}
              transition={{ duration: 0.2, ease: [0.22, 1, 0.36, 1] }}
            >
              {route === "ingestion" && <IngestionPage />}
              {route === "investigate" && <InvestigatePage />}
              {route === "discovery" && <DiscoveryPage />}
              {route === "audit" && <AuditPage />}
            </motion.div>
          </AnimatePresence>
        </main>

        <EvidenceDrawer />
        <SettingsDrawer />

        {/* Single fixed notification & run-status anchor across every page */}
        <div className="no-print fixed bottom-5 right-5 z-[60] flex flex-col-reverse items-end gap-2 pointer-events-none max-w-[calc(100vw-40px)]">
          <ProgressPill />
          <ToastHost />
        </div>
      </div>
    </MotionConfig>
  );
}
