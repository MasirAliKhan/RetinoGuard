import { createFileRoute, Link } from "@tanstack/react-router";
import { AppShell } from "@/components/app-shell";
import { useAnalysisStore } from "@/stores/analysis-store";
import { ProbabilityChart, ConfidenceBadge } from "@/components/probability-chart";
import { Button } from "@/components/ui/button";
import { ChatPanel, useChatSend } from "@/components/chat-panel";
import { ArrowLeft, Sparkles } from "lucide-react";


export const Route = createFileRoute("/analysis/$id")({
  component: AnalysisDetails,
  notFoundComponent: () => (
    <AppShell title="Not found">
      <div className="glass p-8 text-center">
        <p>This analysis doesn't exist.</p>
        <Button asChild variant="glow" className="mt-4">
          <Link to="/history">Back to history</Link>
        </Button>
      </div>
    </AppShell>
  ),
});

const STAGE_INFO: Record<string, string> = {
  "No DR": "No visible signs of diabetic retinopathy. Continue routine annual screening.",
  "Mild DR": "Microaneurysms only. Re-screening in 6–12 months is typically advised.",
  "Moderate DR": "More than just microaneurysms but less than severe NPDR. Closer monitoring recommended.",
  "Severe DR": "Significant intraretinal hemorrhages, venous beading, or IRMA. Specialist referral indicated.",
  "Proliferative DR": "Neovascularization or vitreous/preretinal hemorrhage. Urgent ophthalmology referral.",
};

function AnalysisDetails() {
  const { id } = Route.useParams();
  const record = useAnalysisStore((s) => s.history.find((h) => h.id === id));
  const send = useChatSend();

  if (!record) {
    return (
      <AppShell title="Not found">
        <div className="glass p-8 text-center">
          <p>This analysis doesn't exist on this device.</p>
          <Button asChild variant="glow" className="mt-4">
            <Link to="/history">Back to history</Link>
          </Button>
        </div>
      </AppShell>
    );
  }

  return (
    <AppShell
      title={record.filename}
      subtitle={`${record.result.predicted_stage} · ${new Date(record.createdAt).toLocaleString()}`}
      actions={
        <Button asChild variant="glass" size="sm">
          <Link to="/history"><ArrowLeft className="h-3.5 w-3.5" /> Back</Link>
        </Button>
      }
    >
      <div className="grid lg:grid-cols-12 gap-6">
        <div className="lg:col-span-7 space-y-4">
          {record.previewDataUrl && (
            <div className="glass overflow-hidden">
              <img src={record.previewDataUrl} alt={record.filename} className="w-full max-h-[480px] object-contain bg-black/30" />
            </div>
          )}
          <div className="glass p-5">
            <div className="flex items-start justify-between gap-4">
              <div>
                <p className="text-xs uppercase tracking-wider text-muted-foreground">Predicted stage</p>
                <h2 className="text-2xl font-semibold mt-1">{record.result.predicted_stage}</h2>
              </div>
              <ConfidenceBadge value={record.result.confidence} />
            </div>
            <div className="h-px bg-white/10 my-4" />
            <ProbabilityChart result={record.result} />
          </div>
          <div className="glass p-5">
            <p className="text-xs uppercase tracking-wider text-muted-foreground mb-2">Stage explanation</p>
            <p className="text-sm leading-relaxed">{STAGE_INFO[record.result.predicted_stage]}</p>
            <Button
              variant="glow"
              className="mt-4"
              onClick={() => send.mutate(`Explain ${record.result.predicted_stage} in detail, including pathophysiology, recommended follow-up, and patient education points.`)}
              disabled={send.isPending}
            >
              <Sparkles className="h-4 w-4" /> Discuss with assistant
            </Button>
          </div>
        </div>
        <div className="lg:col-span-5 h-[700px]">
          <ChatPanel className="h-full" />
        </div>
      </div>
    </AppShell>
  );
}
