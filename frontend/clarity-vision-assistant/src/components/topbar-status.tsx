import { useEffect, useState } from "react";
import { Activity } from "lucide-react";
import { api } from "@/lib/api";
import { cn } from "@/lib/utils";
import { useSettingsStore } from "@/stores/settings-store";

export function TopbarStatus() {
  const [status, setStatus] = useState<"loading" | "ok" | "down">("loading");
  const apiBaseUrl = useSettingsStore((s) => s.apiBaseUrl);

  useEffect(() => {
    let cancelled = false;
    const ping = async () => {
      try {
        const r = await api.health();
        if (!cancelled) setStatus(r.status === "ok" ? "ok" : "down");
      } catch {
        if (!cancelled) setStatus("down");
      }
    };
    ping();
    const i = setInterval(ping, 30_000);
    return () => {
      cancelled = true;
      clearInterval(i);
    };
  }, [apiBaseUrl]);

  const environment = apiBaseUrl.includes("localhost") || apiBaseUrl.includes("127.0.0.1")
    ? "Local"
    : "Remote";

  const color =
    status === "ok"
      ? "bg-primary shadow-[0_0_8px_rgba(183,243,107,0.8)]"
      : status === "down"
        ? "bg-destructive"
        : "bg-muted-foreground";

  return (
    <div className="flex items-center gap-3">
      <div className="hidden sm:flex items-center gap-2 glass px-3 py-1.5 text-xs">
        <span className={cn("h-2 w-2 rounded-full", color)} aria-hidden />
        <span className="text-muted-foreground">API</span>
        <span className="font-medium">
          {status === "loading" ? "Checking…" : status === "ok" ? "Online" : "Unreachable"}
        </span>
      </div>
      <div className="hidden md:flex items-center gap-1.5 glass px-3 py-1.5 text-xs text-muted-foreground">
        <Activity className="h-3.5 w-3.5 text-primary" />
        <span>{environment}</span>
      </div>
    </div>
  );
}
