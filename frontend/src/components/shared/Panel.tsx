import { Download } from "lucide-react";
import { Button } from "@/components/ui/button";
import { cn } from "@/lib/utils";

interface PanelProps {
  title: string;
  subtitle?: string;
  units?: string;
  action?: React.ReactNode;
  onExport?: () => void;
  className?: string;
  children: React.ReactNode;
  noPadding?: boolean;
}

export function Panel({
  title,
  subtitle,
  units,
  action,
  onExport,
  className,
  children,
  noPadding,
}: PanelProps) {
  return (
    <section className={cn("panel flex flex-col animate-fade-in", className)}>
      <header className="panel-header min-h-[52px]">
        <div className="min-w-0 space-y-0.5">
          <h2 className="text-sm font-medium text-foreground">{title}</h2>
          {(subtitle || units) && (
            <p className="text-xs text-muted-foreground">
              {[subtitle, units].filter(Boolean).join(" · ")}
            </p>
          )}
        </div>
        <div className="flex shrink-0 items-center gap-2">
          {action}
          {onExport && (
            <Button variant="ghost" size="sm" onClick={onExport} aria-label="Export data">
              <Download className="h-3.5 w-3.5" />
              Export
            </Button>
          )}
        </div>
      </header>
      <div className={cn(!noPadding && "panel-body flex-1")}>{children}</div>
    </section>
  );
}

interface KpiCardProps {
  title: string;
  subtitle: string;
  primary: React.ReactNode;
  secondary?: React.ReactNode;
  footer?: React.ReactNode;
  className?: string;
}

export function KpiCard({ title, subtitle, primary, secondary, footer, className }: KpiCardProps) {
  return (
    <div className={cn("panel p-4 animate-slide-up", className)}>
      <p className="metric-label">{title}</p>
      <p className="mt-1 text-xs text-muted-foreground">{subtitle}</p>
      <div className="mt-3 flex items-end justify-between gap-3">
        <div>{primary}</div>
        {secondary}
      </div>
      {footer && <div className="mt-3 border-t border-border pt-3">{footer}</div>}
    </div>
  );
}
