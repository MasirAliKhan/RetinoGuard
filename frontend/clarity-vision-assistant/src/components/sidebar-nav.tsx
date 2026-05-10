import { Link, useLocation } from "@tanstack/react-router";
import { LayoutDashboard, Microscope, MessagesSquare, History, Settings, Eye } from "lucide-react";
import { cn } from "@/lib/utils";

const items = [
  { to: "/dashboard", label: "Dashboard", icon: LayoutDashboard },
  { to: "/workspace", label: "Workspace", icon: Microscope },
  { to: "/assistant", label: "Assistant", icon: MessagesSquare },
  { to: "/history", label: "History", icon: History },
  { to: "/settings", label: "Settings", icon: Settings },
] as const;

export function SidebarNav() {
  const location = useLocation();

  return (
    <aside className="hidden lg:flex w-64 shrink-0 flex-col gap-2 p-4 border-r border-border/40 bg-sidebar/40 backdrop-blur-xl">
      <Link to="/dashboard" className="flex items-center gap-2 px-2 py-3">
        <div className="grid place-items-center h-10 w-10 rounded-xl bg-primary/15 ring-1 ring-primary/30">
          <Eye className="h-5 w-5 text-primary" />
        </div>
        <div className="leading-tight">
          <div className="font-semibold">Retino<span className="text-primary">Guard</span></div>
          <div className="text-[10px] uppercase tracking-wider text-muted-foreground">Diabetic Retinopathy Assistant</div>
        </div>
      </Link>
      <nav className="flex flex-col gap-1 mt-2" aria-label="Primary">
        {items.map(({ to, label, icon: Icon }) => {
          const active = location.pathname === to || (to !== "/dashboard" && location.pathname.startsWith(to));
          return (
            <Link
              key={to}
              to={to}
              className={cn(
                "flex items-center gap-3 rounded-xl px-3 py-2.5 text-sm transition-colors",
                "text-muted-foreground hover:text-foreground hover:bg-white/5",
                active && "bg-primary/10 text-foreground ring-1 ring-primary/20",
              )}
            >
              <Icon className={cn("h-4 w-4", active && "text-primary")} />
              <span>{label}</span>
            </Link>
          );
        })}
      </nav>
      <div className="mt-auto glass p-3 text-[11px] leading-relaxed text-muted-foreground">
        <p>
          <span className="text-foreground font-medium">Clinical disclaimer:</span> AI predictions
          are decision-support, not a diagnosis.
        </p>
      </div>
    </aside>
  );
}

export function MobileBottomNav() {
  const location = useLocation();
  return (
    <nav className="lg:hidden fixed bottom-3 inset-x-3 z-40 glass-strong rounded-2xl flex items-center justify-around p-1.5">
      {items.slice(0, 5).map(({ to, label, icon: Icon }) => {
        const active = location.pathname === to;
        return (
          <Link
            key={to}
            to={to}
            className={cn(
              "flex flex-col items-center gap-0.5 rounded-xl px-3 py-1.5 text-[10px] flex-1",
              active ? "text-primary" : "text-muted-foreground",
            )}
          >
            <Icon className="h-4 w-4" />
            <span>{label}</span>
          </Link>
        );
      })}
    </nav>
  );
}
