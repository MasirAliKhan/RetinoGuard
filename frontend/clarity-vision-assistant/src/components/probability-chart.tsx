import { DR_STAGES, type DRStage, type InferenceResponse } from "@/lib/types";
import { cn } from "@/lib/utils";

const STAGE_TONE: Record<DRStage, string> = {
  "No DR": "from-emerald-400 to-lime-300",
  "Mild DR": "from-lime-300 to-yellow-300",
  "Moderate DR": "from-yellow-300 to-orange-400",
  "Severe DR": "from-orange-400 to-red-500",
  "Proliferative DR": "from-red-500 to-rose-600",
};

export function ProbabilityChart({ result }: { result: InferenceResponse }) {
  return (
    <div className="space-y-3" role="list" aria-label="Stage probabilities">
      {DR_STAGES.map((stage) => {
        const p = result.probabilities[stage] ?? 0;
        const pct = Math.round(p * 1000) / 10;
        const isPredicted = stage === result.predicted_stage;
        return (
          <div key={stage} role="listitem" className="space-y-1">
            <div className="flex justify-between items-center text-xs">
              <span className={cn("font-medium", isPredicted && "text-primary")}>
                {stage}
                {isPredicted && (
                  <span className="ml-2 text-[10px] uppercase tracking-wider text-primary/80">
                    predicted
                  </span>
                )}
              </span>
              <span className="tabular-nums text-muted-foreground">{pct.toFixed(1)}%</span>
            </div>
            <div className="h-2 w-full rounded-full bg-white/5 overflow-hidden">
              <div
                className={cn(
                  "h-full rounded-full bg-gradient-to-r transition-all",
                  STAGE_TONE[stage],
                  isPredicted && "shadow-[0_0_12px_rgba(183,243,107,0.5)]",
                )}
                style={{ width: `${Math.max(2, pct)}%` }}
              />
            </div>
          </div>
        );
      })}
    </div>
  );
}

export function ConfidenceBadge({ value }: { value: number }) {
  const pct = (value * 100).toFixed(1);
  return (
    <div className="text-right">
      <div className="text-3xl font-bold text-gradient-accent tabular-nums">{pct}%</div>
      <div className="text-[10px] uppercase tracking-widest text-muted-foreground">Confidence</div>
    </div>
  );
}
