import type {
  InferenceResponse,
  ModelsResponse,
  QueryResponse,
  UploadResponse,
} from "./types";
import { useSettingsStore } from "@/stores/settings-store";

function getBase(): string {
  // Read at call time so settings changes apply immediately
  try {
    return useSettingsStore.getState().apiBaseUrl.replace(/\/+$/, "");
  } catch {
    return "";
  }
}

class ApiError extends Error {
  constructor(public status: number, message: string) {
    super(message);
    this.name = "ApiError";
  }
}

async function handle<T>(res: Response): Promise<T> {
  if (!res.ok) {
    let msg = `Request failed (${res.status})`;
    try {
      const data = await res.json();
      msg = (data as { detail?: string; message?: string }).detail
        ?? (data as { message?: string }).message
        ?? msg;
    } catch {
      try { msg = await res.text() || msg; } catch { /* noop */ }
    }
    throw new ApiError(res.status, msg);
  }
  return (await res.json()) as T;
}

export const api = {
  async health(): Promise<{ status: string }> {
    const res = await fetch(`${getBase()}/api/health`, { method: "GET" });
    return handle(res);
  },
  async models(): Promise<ModelsResponse> {
    const res = await fetch(`${getBase()}/api/models`);
    return handle(res);
  },
  async uploadImage(file: File): Promise<UploadResponse> {
    const fd = new FormData();
    fd.append("file", file);
    const res = await fetch(`${getBase()}/api/upload-image`, {
      method: "POST",
      body: fd,
    });
    return handle(res);
  },
  async inference(payload: {
    upload_id: string;
    checkpoint_path?: string;
  }): Promise<InferenceResponse> {
    const res = await fetch(`${getBase()}/api/inference`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    return handle(res);
  },
  async query(message: string): Promise<QueryResponse> {
    const res = await fetch(`${getBase()}/api/query-generation`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ message }),
    });
    return handle(res);
  },
};

export { ApiError };
