import { createFileRoute, Link } from "@tanstack/react-router";
import { Microscope, MessagesSquare, History, ArrowRight, Activity, ShieldCheck } from "lucide-react";
import { AppShell } from "@/components/app-shell";
import { useAnalysisStore } from "@/stores/analysis-store";
import { Button } from "@/components/ui/button";
import { EmptyState, MedicalDisclaimer } from "@/components/states";

export const Route = createFileRoute("/dashboard")({
  component: Dashboard,
});

function Dashboard() {
  const history = useAnalysisStore((s) => s.history);
  const totals = history.length;
  const lastResult = history[0];

  return (
    <AppShell title="Dashboard" subtitle="Overview of your clinical workspace">
      <div className="grid gap-4 md:grid-cols-3">
        <StatCard icon={<Activity className="h-4 w-4" />} label="Total analyses" value={String(totals)} />
        <StatCard icon={<ShieldCheck className="h-4 w-4" />} label="Last stage" value={lastResult?.result.predicted_stage ?? "—"} />
        <StatCard icon={<MessagesSquare className="h-4 w-4" />} label="Assistant" value="Online" tone="primary" />
      </div>

      <div className="mt-6 grid gap-4 md:grid-cols-2">
        <CtaCard
          to="/workspace"
          icon={<Microscope className="h-5 w-5" />}
          title="Start new analysis"
          description="Upload a fundus image and run DR stage classification with the assistant beside you."
          cta="Open workspace"
        />
        <CtaCard
          to="/assistant"
          icon={<MessagesSquare className="h-5 w-5" />}
          title="Open clinical assistant"
          description="Ask any diabetic-retinopathy question to the RAG-powered clinical assistant."
          cta="Chat now"
        />
      </div>

      <section className="mt-8">
        <div className="flex items-center justify-between mb-3">
          <h2 className="text-sm uppercase tracking-wider text-muted-foreground flex items-center gap-2">
            <History className="h-3.5 w-3.5" /> Recent analyses
          </h2>
          <Link to="/history" className="text-xs text-primary hover:underline">View all</Link>
        </div>
        {history.length === 0 ? (
          <EmptyState
            icon={<Microscope className="h-5 w-5" />}
            title="No analyses yet"
            description="Run your first DR classification to see it here."
            action={
              <Button asChild variant="glow">
                <Link to="/workspace">Start analysis</Link>
              </Button>
            }
          />
        ) : (
          <div className="grid gap-3 md:grid-cols-2 lg:grid-cols-3">
            {history.slice(0, 6).map((h) => (
              <Link
                key={h.id}
                to="/analysis/$id"
                params={{ id: h.id }}
                className="glass p-4 hover:bg-white/10 transition group"
              >
                <div className="flex gap-3">
                  {h.previewDataUrl && (
                    <img
                      src={h.previewDataUrl}
                      alt=""
                      className="h-16 w-16 rounded-lg object-cover ring-1 ring-white/10"
                    />
                  )}
                  <div className="min-w-0 flex-1">
                    <p className="text-sm font-medium truncate">{h.filename}</p>
                    <p className="text-xs text-primary mt-0.5">{h.result.predicted_stage}</p>
                    <p className="text-[11px] text-muted-foreground">
                      {(h.result.confidence * 100).toFixed(1)}% · {new Date(h.createdAt).toLocaleString()}
                    </p>
                  </div>
                </div>
              </Link>
            ))}
          </div>
        )}
      </section>

      <div className="mt-8">
        <MedicalDisclaimer />
      </div>
    </AppShell>
  );
}

function StatCard({ icon, label, value, tone }: { icon: React.ReactNode; label: string; value: string; tone?: "primary" }) {
  return (
    <div className="glass p-4">
      <div className="flex items-center gap-2 text-xs uppercase tracking-wider text-muted-foreground">
        <span className={tone === "primary" ? "text-primary" : ""}>{icon}</span>
        {label}
      </div>
      <div className={`mt-2 text-2xl font-semibold ${tone === "primary" ? "text-gradient-accent" : ""}`}>{value}</div>
    </div>
  );
}

function CtaCard({ to, icon, title, description, cta }: { to: "/workspace" | "/assistant"; icon: React.ReactNode; title: string; description: string; cta: string }) {
  return (
    <Link to={to} className="glass p-6 group hover:bg-white/8 transition relative overflow-hidden">
      <div className="absolute -right-12 -top-12 h-40 w-40 rounded-full bg-primary/10 blur-3xl group-hover:bg-primary/20 transition" />
      <div className="relative">
        <div className="grid place-items-center h-10 w-10 rounded-xl bg-primary/15 ring-1 ring-primary/30 text-primary">
          {icon}
        </div>
        <h3 className="mt-3 font-semibold">{title}</h3>
        <p className="text-sm text-muted-foreground mt-1">{description}</p>
        <div className="mt-4 inline-flex items-center gap-1.5 text-sm text-primary">
          {cta} <ArrowRight className="h-3.5 w-3.5 group-hover:translate-x-1 transition" />
        </div>
      </div>
    </Link>
  );
}
