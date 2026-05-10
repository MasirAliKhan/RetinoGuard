import { BarChart3, Sparkles } from "lucide-react";
import type { InferenceResponse } from "@/lib/types";
import { ConfidenceBadge, ProbabilityChart } from "./probability-chart";
import { Button } from "@/components/ui/button";

export function InferenceResultCard({
  result,
  onExplain,
  explaining,
}: {
  result: InferenceResponse;
  onExplain: () => void;
  explaining?: boolean;
}) {
  return (
    <div className="glass p-5 space-y-5">
      <div className="flex items-start justify-between gap-4">
        <div>
          <div className="flex items-center gap-2 text-xs uppercase tracking-wider text-muted-foreground">
            <BarChart3 className="h-3.5 w-3.5" /> Analysis Result
          </div>
          <div className="mt-1 text-2xl font-semibold">{result.predicted_stage}</div>
          <div className="text-xs text-muted-foreground mt-1">
            Upload <span className="font-mono">{result.upload_id.slice(0, 8)}…</span>
          </div>
        </div>
        <ConfidenceBadge value={result.confidence} />
      </div>
      <div className="h-px bg-white/10" />
      <ProbabilityChart result={result} />
      <Button onClick={onExplain} disabled={explaining} variant="glow" className="w-full h-11">
        <Sparkles className="h-4 w-4" />
        {explaining ? "Asking assistant…" : "Explain with Assistant"}
      </Button>
    </div>
  );
}
