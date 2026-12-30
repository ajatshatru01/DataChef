import { BrowserRouter, Navigate } from "react-router";
import { QueryClientProvider, useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { useEffect, useState } from "react";
import { ErrorBoundary } from "./components/ui/ErrorBoundary";
import { useNavigation, routes } from "./hooks/navigation";
import { createQueryClient, useRestoreWorkspace } from "./hooks/queries";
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
import { fetchProviderStatus, resetServerSession } from "./lib/api";
import { useAppStore } from "./store/useAppStore";

export default function App() {
  const [client] = useState(createQueryClient);
  return (
    <ErrorBoundary>
      <QueryClientProvider client={client}>
        <BrowserRouter><Workspace /></BrowserRouter>
      </QueryClientProvider>
    </ErrorBoundary>
  );
}

function Workspace() {
  const { route, setRoute } = useNavigation();
  const { profile, clearDataset, setProviderStatus, pushToast } = useAppStore();
  const cache = useQueryClient();
  const restore = useRestoreWorkspace();
  const provider = useQuery({ queryKey: ["provider"], queryFn: fetchProviderStatus });
  useEffect(() => {
    if (provider.data) setProviderStatus(provider.data);
  }, [provider.data, setProviderStatus]);

  const reset = useMutation({ mutationFn: resetServerSession });
  const handleReset = async () => {
    try {
      const res = await reset.mutateAsync();
      cache.removeQueries({ queryKey: ["dataset"] });
      void cache.invalidateQueries({ queryKey: ["sessions"] });
      clearDataset(res.session_id);
      setRoute("ingestion");
      pushToast("Session reset.", "info");
    } catch (err) {
      pushToast(err instanceof Error ? err.message : "Reset failed.", "error");
    }
  };

  if (!route) return <Navigate to={routes.ingestion} replace />;
  if (restore.isPending) return <main role="status">Restoring workspace…</main>;
  if (restore.isError) return (
    <main className="p-8">
      <p role="alert">Could not restore your workspace.</p>
      <button className="underline" onClick={() => restore.refetch()}>Retry</button>
    </main>
  );
  if (!profile && (route === "investigate" || route === "discovery")) {
    return <Navigate to={routes.ingestion} replace />;
  }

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
