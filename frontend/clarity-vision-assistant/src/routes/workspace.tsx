import { createFileRoute, Link } from "@tanstack/react-router";
import { useMutation } from "@tanstack/react-query";
import { useState } from "react";
import { Play, Loader2, BarChart3, MessagesSquare, Microscope } from "lucide-react";
import { toast } from "sonner";
import { AppShell } from "@/components/app-shell";
import { ModelSelector } from "@/components/model-selector";
import { ImageUploadDropzone } from "@/components/image-upload-dropzone";
import { InferenceResultCard } from "@/components/inference-result-card";
import { ChatPanel, useChatSend } from "@/components/chat-panel";
import { EmptyState } from "@/components/states";
import { Button } from "@/components/ui/button";
import { Tabs, TabsList, TabsTrigger, TabsContent } from "@/components/ui/tabs";
import { api } from "@/lib/api";
import { useAnalysisStore } from "@/stores/analysis-store";
import { useQuery } from "@tanstack/react-query";

export const Route = createFileRoute("/workspace")({
  component: Workspace,
});

function buildExplainPrompt(stage: string, confidence: number, probs: Record<string, number>): string {
  const sorted = Object.entries(probs).sort((a, b) => b[1] - a[1]).slice(0, 3)
    .map(([k, v]) => `${k}: ${(v * 100).toFixed(1)}%`).join(", ");
  return `My fundus image was classified as **${stage}** with ${(confidence * 100).toFixed(1)}% confidence (top probabilities: ${sorted}). Please explain in clinical-but-clear terms what this stage means, what changes are typically seen on the retina, recommended next steps, and any warning signs the patient should watch for.`;
}

function AnalysisPanel({ onExplain }: { onExplain: () => void }) {
  const uploadId = useAnalysisStore((s) => s.uploadId);
  const selectedModelId = useAnalysisStore((s) => s.selectedModelId);
  const result = useAnalysisStore((s) => s.result);
  const setResult = useAnalysisStore((s) => s.setResult);
  const pushHistory = useAnalysisStore((s) => s.pushHistory);
  const filename = useAnalysisStore((s) => s.filename);
  const previewDataUrl = useAnalysisStore((s) => s.previewDataUrl);
  const send = useChatSend();

  const { data: modelsData } = useQuery({ queryKey: ["models"], queryFn: () => api.models() });

  const inference = useMutation({
    mutationFn: async () => {
      if (!uploadId) throw new Error("Upload an image first");
      const checkpoint = modelsData?.models.find((m) => m.id === selectedModelId)?.checkpoint_path;
      return api.inference({ upload_id: uploadId, checkpoint_path: checkpoint });
    },
    onSuccess: (r) => {
      setResult(r);
      const modelName = modelsData?.models.find((m) => m.id === selectedModelId)?.name ?? "default";
      pushHistory({
        id: `${Date.now()}-${r.upload_id}`,
        createdAt: Date.now(),
        filename: filename ?? "fundus.png",
        previewDataUrl: previewDataUrl ?? undefined,
        upload_id: r.upload_id,
        model: modelName,
        result: r,
      });
      toast.success(`Predicted: ${r.predicted_stage}`);
    },
    onError: (e: Error) => toast.error(e.message || "Inference failed"),
  });

  return (
    <div className="space-y-4">
      <div className="glass p-5 space-y-4">
        <div className="flex items-center gap-2 text-xs uppercase tracking-wider text-muted-foreground">
          <Microscope className="h-3.5 w-3.5" /> Analysis Workspace
        </div>
        <ModelSelector />
        <ImageUploadDropzone />
        <Button
          onClick={() => inference.mutate()}
          disabled={!uploadId || inference.isPending}
          variant="glow"
          className="w-full h-12"
        >
          {inference.isPending ? (
            <><Loader2 className="h-4 w-4 animate-spin" /> Running classification…</>
          ) : (
            <><Play className="h-4 w-4" /> Run classification</>
          )}
        </Button>
      </div>

      {result ? (
        <InferenceResultCard
          result={result}
          explaining={send.isPending}
          onExplain={() => {
            const prompt = buildExplainPrompt(result.predicted_stage, result.confidence, result.probabilities);
            send.mutate(prompt);
            onExplain();
            toast.success("Sent to assistant");
          }}
        />
      ) : (
        <EmptyState
          icon={<BarChart3 className="h-5 w-5" />}
          title="No results yet"
          description="Upload a fundus image and run classification to see stage probabilities and confidence."
        />
      )}
    </div>
  );
}

function Workspace() {
  const [mobileTab, setMobileTab] = useState<"analysis" | "assistant" | "history">("analysis");
  const history = useAnalysisStore((s) => s.history);

  return (
    <AppShell
      title="Workspace"
      subtitle="Run inference and consult the assistant in one screen"
    >
      {/* Desktop: split layout */}
      <div className="hidden lg:grid grid-cols-12 gap-6 h-[calc(100vh-9rem)]">
        <section className="col-span-12 xl:col-span-7 overflow-y-auto scrollbar-thin pr-2" aria-label="Analysis">
          <AnalysisPanel onExplain={() => { /* desktop: chat already visible */ }} />
        </section>
        <section className="col-span-12 xl:col-span-5 min-h-0" aria-label="Clinical Assistant">
          <ChatPanel className="h-full" />
        </section>
      </div>

      {/* Mobile / tablet: tabs */}
      <div className="lg:hidden">
        <Tabs value={mobileTab} onValueChange={(v) => setMobileTab(v as typeof mobileTab)}>
          <TabsList className="grid grid-cols-3 w-full glass border-white/10 h-11">
            <TabsTrigger value="analysis">Analysis</TabsTrigger>
            <TabsTrigger value="assistant">Assistant</TabsTrigger>
            <TabsTrigger value="history">History</TabsTrigger>
          </TabsList>
          <TabsContent value="analysis" className="mt-4">
            <AnalysisPanel onExplain={() => setMobileTab("assistant")} />
          </TabsContent>
          <TabsContent value="assistant" className="mt-4">
            <div className="h-[calc(100vh-16rem)]">
              <ChatPanel className="h-full" />
            </div>
          </TabsContent>
          <TabsContent value="history" className="mt-4 space-y-2">
            {history.length === 0 ? (
              <EmptyState title="No history" description="Past analyses will appear here." />
            ) : (
              history.map((h) => (
                <Link key={h.id} to="/analysis/$id" params={{ id: h.id }} className="glass p-3 flex gap-3 items-center hover:bg-white/5">
                  {h.previewDataUrl && <img src={h.previewDataUrl} alt="" className="h-12 w-12 rounded-lg object-cover" />}
                  <div className="min-w-0 flex-1">
                    <p className="text-sm font-medium truncate">{h.filename}</p>
                    <p className="text-xs text-primary">{h.result.predicted_stage}</p>
                  </div>
                  <MessagesSquare className="h-4 w-4 text-muted-foreground" />
                </Link>
              ))
            )}
          </TabsContent>
        </Tabs>
      </div>
    </AppShell>
  );
}
