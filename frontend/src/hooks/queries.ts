import { QueryCache, QueryClient, useIsMutating, useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import * as api from "../lib/api";
import { useAppStore } from "../store/useAppStore";

// One in-memory client per browser tab. Never persist data or replay mutations.
export function createQueryClient() {
  return new QueryClient({
    queryCache: new QueryCache({
      onError: error => useAppStore.getState().pushToast(error.message, "error"),
    }),
    defaultOptions: {
      queries: { networkMode: "always", retry: false, refetchOnWindowFocus: false, refetchOnReconnect: false, gcTime: 300_000 },
      mutations: { retry: false, gcTime: 0, networkMode: "always" },
    },
  });
}

export function useDatasetQuery<T>(key: readonly unknown[], queryFn: () => Promise<T>, enabled = true) {
  const { profile, sessionId } = useAppStore();
  return useQuery({
    queryKey: ["dataset", sessionId, profile?.dataset_fingerprint, ...key],
    queryFn, enabled: enabled && !!profile, staleTime: Infinity,
  });
}

// Upload, sample and reset all write to the same server workspace. Keep their
// requests and cache updates in order, even when the initiating page unmounts.
const workspaceWrite = {
  scope: { id: "workspace" },
  mutationKey: ["workspace"],
};

export function useWorkspaceChanging() {
  return useIsMutating({ mutationKey: workspaceWrite.mutationKey }) > 0;
}

export function useResetWorkspace() {
  const cache = useQueryClient();
  return useMutation({
    ...workspaceWrite,
    mutationFn: api.resetServerSession,
    onSuccess: ({ session_id }) => {
      cache.removeQueries({ queryKey: ["dataset"] });
      useAppStore.getState().clearDataset(session_id);
      void cache.invalidateQueries({ queryKey: ["sessions"] });
    },
  });
}

export function useReplaceDataset() {
  const cache = useQueryClient();
  return useMutation({
    ...workspaceWrite,
    mutationFn: (source: File | "ecommerce" | "titanic") =>
      typeof source === "string" ? api.loadSampleDataset(source) : api.uploadDatasetFile(source),
    onSuccess: ({ profile, session_id }) => {
      cache.removeQueries({ queryKey: ["dataset"] });
      useAppStore.getState().setDataset(profile, session_id);
      void cache.invalidateQueries({ queryKey: ["sessions"] });
    },
  });
}

export function useRestoreWorkspace() {
  return useQuery({
    queryKey: ["restore"],
    staleTime: Infinity,
    queryFn: async () => {
      const current = await api.fetchProfile();
      if (current) {
        const { findings } = await api.fetchSessionFindings(current.session_id);
        const state = useAppStore.getState();
        if (!state.sessionId) state.setDataset(current.profile, current.session_id, findings);
      }
      return true;
    },
  });
}
