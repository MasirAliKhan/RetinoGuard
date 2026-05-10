import { create } from "zustand";
import { persist } from "zustand/middleware";
import type { AnalysisRecord, InferenceResponse } from "@/lib/types";

interface AnalysisState {
  // current workspace
  selectedModelId: string | null;
  uploadId: string | null;
  filename: string | null;
  previewDataUrl: string | null;
  result: InferenceResponse | null;

  // history
  history: AnalysisRecord[];

  setModel: (id: string | null) => void;
  setUpload: (data: { uploadId: string; filename: string; previewDataUrl: string }) => void;
  clearUpload: () => void;
  setResult: (r: InferenceResponse | null) => void;
  pushHistory: (r: AnalysisRecord) => void;
  clearHistory: () => void;
}

export const useAnalysisStore = create<AnalysisState>()(
  persist(
    (set) => ({
      selectedModelId: null,
      uploadId: null,
      filename: null,
      previewDataUrl: null,
      result: null,
      history: [],
      setModel: (selectedModelId) => set({ selectedModelId }),
      setUpload: ({ uploadId, filename, previewDataUrl }) =>
        set({ uploadId, filename, previewDataUrl, result: null }),
      clearUpload: () =>
        set({ uploadId: null, filename: null, previewDataUrl: null, result: null }),
      setResult: (result) => set({ result }),
      pushHistory: (r) =>
        set((s) => ({ history: [r, ...s.history].slice(0, 25) })),
      clearHistory: () => set({ history: [] }),
    }),
    {
      name: "dr-analysis",
      partialize: (s) => ({
        // Persist a compact history to avoid localStorage quota errors.
        history: s.history.map(({ previewDataUrl, ...rest }) => rest),
        selectedModelId: s.selectedModelId,
      }),
    },
  ),
);
