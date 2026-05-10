import { createFileRoute } from "@tanstack/react-router";
import { useQuery } from "@tanstack/react-query";
import { useState } from "react";
import { toast } from "sonner";
import { AppShell } from "@/components/app-shell";
import { useSettingsStore, type Theme } from "@/stores/settings-store";
import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";
import { Label } from "@/components/ui/label";
import { Switch } from "@/components/ui/switch";
import { api } from "@/lib/api";
import {
  Select,
  SelectContent,
  SelectItem,
  SelectTrigger,
  SelectValue,
} from "@/components/ui/select";
import { Server, Palette, Cpu, Save } from "lucide-react";

export const Route = createFileRoute("/settings")({
  component: SettingsPage,
});

function SettingsPage() {
  const apiBaseUrl = useSettingsStore((s) => s.apiBaseUrl);
  const setApiBaseUrl = useSettingsStore((s) => s.setApiBaseUrl);
  const defaultModelId = useSettingsStore((s) => s.defaultModelId);
  const setDefaultModelId = useSettingsStore((s) => s.setDefaultModelId);
  const theme = useSettingsStore((s) => s.theme);
  const setTheme = useSettingsStore((s) => s.setTheme);

  const [draftUrl, setDraftUrl] = useState(apiBaseUrl);

  const { data, isLoading } = useQuery({
    queryKey: ["models", apiBaseUrl],
    queryFn: () => api.models(),
  });

  const onSaveUrl = () => {
    try {
      new URL(draftUrl);
    } catch {
      toast.error("Invalid URL");
      return;
    }
    setApiBaseUrl(draftUrl);
    toast.success("API base URL saved");
  };

  return (
    <AppShell title="Settings" subtitle="Configure API, models and appearance">
      <div className="max-w-2xl space-y-6">
        <Section icon={<Server className="h-4 w-4" />} title="API" description="Base URL of the FastAPI backend">
          <div className="space-y-3">
            <Label htmlFor="api-url" className="text-xs uppercase tracking-wider text-muted-foreground">Base URL</Label>
            <div className="flex gap-2">
              <Input
                id="api-url"
                value={draftUrl}
                onChange={(e) => setDraftUrl(e.target.value)}
                placeholder="https://api.example.com"
                className="bg-white/5 border-white/10 h-11"
              />
              <Button onClick={onSaveUrl} variant="glow"><Save className="h-4 w-4" /> Save</Button>
            </div>
          </div>
        </Section>

        <Section icon={<Cpu className="h-4 w-4" />} title="Default model" description="Used when starting a new analysis">
          <Select
            value={defaultModelId ?? ""}
            onValueChange={(v) => { setDefaultModelId(v || null); toast.success("Default model updated"); }}
            disabled={isLoading || !data?.models.length}
          >
            <SelectTrigger className="bg-white/5 border-white/10 h-11">
              <SelectValue placeholder={isLoading ? "Loading…" : "Select default model"} />
            </SelectTrigger>
            <SelectContent>
              {data?.models.map((m) => (
                <SelectItem key={m.id} value={m.id}>{m.name}</SelectItem>
              ))}
            </SelectContent>
          </Select>
        </Section>

        <Section icon={<Palette className="h-4 w-4" />} title="Appearance" description="Switch between dark and light mode">
          <div className="flex items-center justify-between">
            <div>
              <p className="text-sm">Dark mode</p>
              <p className="text-xs text-muted-foreground">Recommended for clinical environments</p>
            </div>
            <Switch
              checked={theme === "dark"}
              onCheckedChange={(c) => setTheme((c ? "dark" : "light") as Theme)}
            />
          </div>
        </Section>
      </div>
    </AppShell>
  );
}

function Section({ icon, title, description, children }: { icon: React.ReactNode; title: string; description?: string; children: React.ReactNode }) {
  return (
    <section className="glass p-5 space-y-4">
      <div>
        <div className="flex items-center gap-2 text-xs uppercase tracking-wider text-muted-foreground">
          {icon}{title}
        </div>
        {description && <p className="text-sm text-muted-foreground mt-1">{description}</p>}
      </div>
      {children}
    </section>
  );
}
