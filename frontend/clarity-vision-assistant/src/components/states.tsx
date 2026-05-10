import type { ReactNode } from "react";
import { AlertTriangle, Inbox, Loader2 } from "lucide-react";
import { Button } from "@/components/ui/button";

export function EmptyState({
  icon,
  title,
  description,
  action,
}: {
  icon?: ReactNode;
  title: string;
  description?: string;
  action?: ReactNode;
}) {
  return (
    <div className="glass p-8 text-center flex flex-col items-center gap-3">
      <div className="grid place-items-center h-12 w-12 rounded-2xl bg-primary/10 ring-1 ring-primary/20 text-primary">
        {icon ?? <Inbox className="h-5 w-5" />}
      </div>
      <div>
        <h3 className="font-medium">{title}</h3>
        {description && <p className="text-sm text-muted-foreground mt-1">{description}</p>}
      </div>
      {action}
    </div>
  );
}

export function ErrorState({
  title = "Something went wrong",
  message,
  onRetry,
}: {
  title?: string;
  message?: string;
  onRetry?: () => void;
}) {
  return (
    <div className="glass p-6 text-center flex flex-col items-center gap-3 ring-1 ring-destructive/20">
      <div className="grid place-items-center h-12 w-12 rounded-2xl bg-destructive/10 text-destructive">
        <AlertTriangle className="h-5 w-5" />
      </div>
      <div>
        <h3 className="font-medium">{title}</h3>
        {message && <p className="text-sm text-muted-foreground mt-1">{message}</p>}
      </div>
      {onRetry && (
        <Button variant="glass" onClick={onRetry}>
          Try again
        </Button>
      )}
    </div>
  );
}

export function LoadingSkeleton({ lines = 3 }: { lines?: number }) {
  return (
    <div className="glass p-5 space-y-3">
      <div className="flex items-center gap-2 text-xs text-muted-foreground">
        <Loader2 className="h-3.5 w-3.5 animate-spin text-primary" /> Loading…
      </div>
      {Array.from({ length: lines }).map((_, i) => (
        <div key={i} className="h-3 rounded bg-white/5 animate-pulse" style={{ width: `${100 - i * 12}%` }} />
      ))}
    </div>
  );
}

export function MedicalDisclaimer({ compact = false }: { compact?: boolean }) {
  return (
    <div className={`glass ${compact ? "p-3 text-[11px]" : "p-4 text-xs"} text-muted-foreground leading-relaxed`}>
      <span className="text-foreground font-medium">Medical disclaimer:</span> RetinoGuard provides
      AI-generated decision support and educational information. It is not a substitute for
      diagnosis, treatment, or advice from a licensed clinician.
    </div>
  );
}
