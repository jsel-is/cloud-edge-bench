import { Moon, Sun } from "lucide-react";
import { Button } from "@/components/ui/button";
import { cn } from "@/lib/utils";
import type { Theme } from "@/hooks/useTheme";

interface ThemeToggleProps {
  theme: Theme;
  onToggle: () => void;
  className?: string;
  compact?: boolean;
}

export function ThemeToggle({ theme, onToggle, className, compact }: ThemeToggleProps) {
  const isDark = theme === "dark";

  return (
    <Button
      type="button"
      variant="outline"
      size={compact ? "sm" : "default"}
      onClick={onToggle}
      className={cn("gap-2 border-border/80 bg-surface/50 hover:bg-surface-hover", className)}
      aria-label={isDark ? "Switch to light theme" : "Switch to dark theme"}
    >
      {isDark ? (
        <>
          <Sun className="h-3.5 w-3.5 text-warning" />
          {!compact && <span>Light</span>}
        </>
      ) : (
        <>
          <Moon className="h-3.5 w-3.5 text-info" />
          {!compact && <span>Dark</span>}
        </>
      )}
    </Button>
  );
}

interface ThemeSelectorProps {
  theme: Theme;
  onChange: (theme: Theme) => void;
}

export function ThemeSelector({ theme, onChange }: ThemeSelectorProps) {
  return (
    <div className="grid grid-cols-2 gap-3">
      <button
        type="button"
        onClick={() => onChange("dark")}
        className={cn(
          "group relative overflow-hidden rounded-lg border p-4 text-left transition-all duration-200",
          theme === "dark"
            ? "border-accent/50 bg-accent/5 ring-1 ring-accent/30"
            : "border-border bg-surface hover:border-accent/30 hover:bg-surface-hover",
        )}
      >
        <div className="mb-3 flex gap-1.5">
          <span className="h-2 w-2 rounded-full bg-muted-foreground/40" />
          <span className="h-2 w-2 rounded-full bg-muted-foreground/25" />
          <span className="h-2 w-2 rounded-full bg-muted-foreground/15" />
        </div>
        <div className="space-y-1.5 rounded-md bg-[hsl(220_13%_11%)] p-2.5">
          <div className="h-1.5 w-3/4 rounded bg-[hsl(215_10%_55%)]/40" />
          <div className="h-1.5 w-1/2 rounded bg-[hsl(142_55%_45%)]/60" />
          <div className="h-1.5 w-2/3 rounded bg-[hsl(217_91%_60%)]/50" />
        </div>
        <p className="mt-3 text-sm font-medium">Dark Gray</p>
        <p className="text-xs text-muted-foreground">Charcoal · default</p>
      </button>

      <button
        type="button"
        onClick={() => onChange("light")}
        className={cn(
          "group relative overflow-hidden rounded-lg border p-4 text-left transition-all duration-200",
          theme === "light"
            ? "border-accent/50 bg-accent/5 ring-1 ring-accent/30"
            : "border-border bg-surface hover:border-accent/30 hover:bg-surface-hover",
        )}
      >
        <div className="mb-3 flex gap-1.5">
          <span className="h-2 w-2 rounded-full bg-muted-foreground/30" />
          <span className="h-2 w-2 rounded-full bg-muted-foreground/20" />
          <span className="h-2 w-2 rounded-full bg-muted-foreground/10" />
        </div>
        <div className="space-y-1.5 rounded-md border border-[hsl(214_15%_88%)] bg-white p-2.5 shadow-sm">
          <div className="h-1.5 w-3/4 rounded bg-[hsl(215_12%_42%)]/25" />
          <div className="h-1.5 w-1/2 rounded bg-[hsl(142_55%_38%)]/50" />
          <div className="h-1.5 w-2/3 rounded bg-[hsl(217_91%_50%)]/45" />
        </div>
        <p className="mt-3 text-sm font-medium">Light White</p>
        <p className="text-xs text-muted-foreground">Clean · high contrast</p>
      </button>
    </div>
  );
}
