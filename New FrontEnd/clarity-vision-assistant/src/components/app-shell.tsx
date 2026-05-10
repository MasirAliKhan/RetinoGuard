import type { ReactNode } from "react";
import { SidebarNav, MobileBottomNav } from "./sidebar-nav";
import { TopbarStatus } from "./topbar-status";
import { Toaster } from "@/components/ui/sonner";

export function AppShell({
  children,
  title,
  subtitle,
  actions,
}: {
  children: ReactNode;
  title?: string;
  subtitle?: string;
  actions?: ReactNode;
}) {
  return (
    <div className="min-h-screen flex">
      <SidebarNav />
      <div className="flex-1 flex flex-col min-w-0">
        <header className="sticky top-0 z-30 flex items-center justify-between gap-4 px-4 lg:px-8 py-4 border-b border-border/40 backdrop-blur-xl bg-background/40">
          <div className="min-w-0">
            {title && <h1 className="text-lg lg:text-xl font-semibold truncate">{title}</h1>}
            {subtitle && (
              <p className="text-xs lg:text-sm text-muted-foreground truncate">{subtitle}</p>
            )}
          </div>
          <div className="flex items-center gap-3">
            {actions}
            <TopbarStatus />
          </div>
        </header>
        <main className="flex-1 px-4 lg:px-8 py-6 pb-28 lg:pb-8">{children}</main>
      </div>
      <MobileBottomNav />
      <Toaster richColors position="top-right" />
    </div>
  );
}
