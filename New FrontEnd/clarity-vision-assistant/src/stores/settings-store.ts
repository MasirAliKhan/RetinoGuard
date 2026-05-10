import { create } from "zustand";
import { persist } from "zustand/middleware";

export type Theme = "dark" | "light";

interface SettingsState {
  apiBaseUrl: string;
  defaultModelId: string | null;
  theme: Theme;
  setApiBaseUrl: (url: string) => void;
  setDefaultModelId: (id: string | null) => void;
  setTheme: (t: Theme) => void;
}

const envBase =
  typeof import.meta !== "undefined"
    ? import.meta.env.VITE_API_BASE_URL
    : undefined;

const inferredBase =
  typeof window !== "undefined"
    ? `http://${window.location.hostname}:8000`
    : "http://127.0.0.1:8000";

const defaultBase = (envBase as string | undefined)?.trim()
  || inferredBase;

function normalizeApiBaseUrl(raw: string): string {
  const trimmed = raw.trim().replace(/\/+$/, "");
  if (typeof window === "undefined") return trimmed;

  // If app is opened from phone/LAN and an old localhost URL was persisted,
  // auto-point API to the same host on backend port 8000.
  const host = window.location.hostname;
  const isAppOnLanHost = host !== "localhost" && host !== "127.0.0.1";
  const isLocalApi =
    trimmed.includes("://127.0.0.1")
    || trimmed.includes("://localhost");

  if (isAppOnLanHost && isLocalApi) {
    return `http://${host}:8000`;
  }

  return trimmed;
}

export const useSettingsStore = create<SettingsState>()(
  persist(
    (set) => ({
      apiBaseUrl: defaultBase,
      defaultModelId: null,
      theme: "dark",
      setApiBaseUrl: (apiBaseUrl) =>
        set({ apiBaseUrl: normalizeApiBaseUrl(apiBaseUrl) }),
      setDefaultModelId: (defaultModelId) => set({ defaultModelId }),
      setTheme: (theme) => {
        if (typeof document !== "undefined") {
          document.documentElement.classList.toggle("light", theme === "light");
          document.documentElement.classList.toggle("dark", theme === "dark");
        }
        set({ theme });
      },
    }),
    {
      name: "dr-settings",
      onRehydrateStorage: () => (state) => {
        if (state) {
          state.apiBaseUrl = normalizeApiBaseUrl(state.apiBaseUrl || defaultBase);
        }
        if (state && typeof document !== "undefined") {
          document.documentElement.classList.toggle("light", state.theme === "light");
          document.documentElement.classList.toggle("dark", state.theme === "dark");
        }
      },
    },
  ),
);
