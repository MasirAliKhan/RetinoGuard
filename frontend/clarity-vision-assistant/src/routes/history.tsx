import { createFileRoute, Link } from "@tanstack/react-router";
import { AppShell } from "@/components/app-shell";
import { useAnalysisStore } from "@/stores/analysis-store";
import { EmptyState } from "@/components/states";
import { History as HistoryIcon, Trash2 } from "lucide-react";
import { Button } from "@/components/ui/button";

export const Route = createFileRoute("/history")({
  component: HistoryPage,
});

function HistoryPage() {
  const history = useAnalysisStore((s) => s.history);
  const clear = useAnalysisStore((s) => s.clearHistory);

  return (
    <AppShell
      title="History"
      subtitle={`${history.length} analyses on this device`}
      actions={
        history.length > 0 && (
          <Button variant="glass" size="sm" onClick={clear}>
            <Trash2 className="h-3.5 w-3.5" /> Clear
          </Button>
        )
      }
    >
      {history.length === 0 ? (
        <EmptyState
          icon={<HistoryIcon className="h-5 w-5" />}
          title="No analyses yet"
          description="Past analyses will appear here once you run inference."
        />
      ) : (
        <div className="grid gap-3 md:grid-cols-2 lg:grid-cols-3">
          {history.map((h) => (
            <Link
              key={h.id}
              to="/analysis/$id"
              params={{ id: h.id }}
              className="glass p-4 hover:bg-white/10 transition flex gap-3"
            >
              {h.previewDataUrl && (
                <img src={h.previewDataUrl} alt="" className="h-20 w-20 rounded-lg object-cover ring-1 ring-white/10" />
              )}
              <div className="min-w-0 flex-1">
                <p className="text-sm font-medium truncate">{h.filename}</p>
                <p className="text-xs text-primary mt-1">{h.result.predicted_stage}</p>
                <p className="text-[11px] text-muted-foreground mt-0.5">
                  {(h.result.confidence * 100).toFixed(1)}% confidence
                </p>
                <p className="text-[10px] text-muted-foreground mt-2">
                  {new Date(h.createdAt).toLocaleString()} · {h.model}
                </p>
              </div>
            </Link>
          ))}
        </div>
      )}
    </AppShell>
  );
}
