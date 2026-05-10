import { createFileRoute } from "@tanstack/react-router";
import { AppShell } from "@/components/app-shell";
import { ChatPanel } from "@/components/chat-panel";

export const Route = createFileRoute("/assistant")({
  component: AssistantPage,
});

function AssistantPage() {
  return (
    <AppShell title="Clinical Assistant" subtitle="Ask anything about diabetic retinopathy">
      <div className="max-w-3xl mx-auto h-[calc(100vh-12rem)]">
        <ChatPanel className="h-full" />
      </div>
    </AppShell>
  );
}
