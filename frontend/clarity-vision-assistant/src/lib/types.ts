export type DRStage =
  | "No DR"
  | "Mild DR"
  | "Moderate DR"
  | "Severe DR"
  | "Proliferative DR";

export const DR_STAGES: DRStage[] = [
  "No DR",
  "Mild DR",
  "Moderate DR",
  "Severe DR",
  "Proliferative DR",
];

export interface ModelInfo {
  id: string;
  name: string;
  checkpoint_path: string;
  is_default: boolean;
}

export interface ModelsResponse {
  models: ModelInfo[];
  default_checkpoint_path: string | null;
}

export interface UploadResponse {
  upload_id: string;
  filename: string;
}

export interface InferenceResponse {
  predicted_stage: DRStage;
  confidence: number;
  probabilities: Record<DRStage, number>;
  upload_id: string;
}

export interface QueryResponse {
  answer: string;
}

export interface ChatMessage {
  id: string;
  role: "user" | "assistant" | "system";
  content: string;
  createdAt: number;
  status?: "sending" | "ok" | "error";
}

export interface AnalysisRecord {
  id: string;
  createdAt: number;
  filename: string;
  previewDataUrl?: string;
  upload_id: string;
  model: string;
  result: InferenceResponse;
}
