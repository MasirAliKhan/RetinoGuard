import { useEffect } from "react";
import { useQuery } from "@tanstack/react-query";
import { api } from "@/lib/api";
import { useAnalysisStore } from "@/stores/analysis-store";
import { useSettingsStore } from "@/stores/settings-store";
import {
  Select,
  SelectContent,
  SelectItem,
  SelectTrigger,
  SelectValue,
} from "@/components/ui/select";
import { Cpu } from "lucide-react";
import type { ModelInfo } from "@/lib/types";

export function ModelSelector() {
  const selected = useAnalysisStore((s) => s.selectedModelId);
  const setModel = useAnalysisStore((s) => s.setModel);
  const defaultModelId = useSettingsStore((s) => s.defaultModelId);

  const { data, isLoading, error } = useQuery({
    queryKey: ["models"],
    queryFn: () => api.models(),
    staleTime: 60_000,
  });

  const models: ModelInfo[] = data?.models ?? [];

  useEffect(() => {
    if (!selected && models.length > 0) {
      const fallback =
        models.find((m) => m.id === defaultModelId) ??
        models.find((m) => m.is_default) ??
        models[0];
      setModel(fallback.id);
    }
  }, [models, selected, defaultModelId, setModel]);

  return (
    <div className="space-y-2">
      <label className="flex items-center gap-2 text-xs uppercase tracking-wider text-muted-foreground">
        <Cpu className="h-3.5 w-3.5" /> Model
      </label>
      {error ? (
        <div className="text-xs text-destructive">Failed to load models</div>
      ) : (
        <Select value={selected ?? ""} onValueChange={setModel} disabled={isLoading || models.length === 0}>
          <SelectTrigger className="glass border-white/10 h-11">
            <SelectValue placeholder={isLoading ? "Loading models…" : "Select a model"} />
          </SelectTrigger>
          <SelectContent>
            {models.map((m) => (
              <SelectItem key={m.id} value={m.id}>
                <div className="flex items-center gap-2">
                  <span>{m.name}</span>
                  {m.is_default && (
                    <span className="text-[10px] px-1.5 py-0.5 rounded bg-primary/20 text-primary">
                      default
                    </span>
                  )}
                </div>
              </SelectItem>
            ))}
          </SelectContent>
        </Select>
      )}
    </div>
  );
}
