import {
  Beaker,
  Bot,
  Database,
  LayoutDashboard,
  Network,
  Settings,
  SlidersHorizontal,
} from "lucide-react";
import { cn } from "@/lib/utils";

export type AppPage =
  | "overview"
  | "topology"
  | "controllers"
  | "experiments"
  | "datasets"
  | "advisor"
  | "settings";

interface NavItem {
  id: AppPage;
  label: string;
  icon: React.ComponentType<{ className?: string }>;
}

const NAV: NavItem[] = [
  { id: "overview", label: "Overview", icon: LayoutDashboard },
  { id: "topology", label: "Topology", icon: Network },
  { id: "controllers", label: "Controllers", icon: SlidersHorizontal },
  { id: "experiments", label: "Experiments", icon: Beaker },
  { id: "datasets", label: "Datasets", icon: Database },
  { id: "advisor", label: "Advisor", icon: Bot },
  { id: "settings", label: "Settings", icon: Settings },
];

interface AppNavProps {
  active: AppPage;
  onChange: (page: AppPage) => void;
}

export function AppNav({ active, onChange }: AppNavProps) {
  return (
    <nav
      className="sticky top-0 z-20 flex items-center gap-1 overflow-x-auto border-b border-border bg-background/90 px-4 backdrop-blur-sm sm:px-6"
      aria-label="Primary"
    >
      {NAV.map((item) => {
        const Icon = item.icon;
        const isActive = active === item.id;
        return (
          <button
            key={item.id}
            type="button"
            onClick={() => onChange(item.id)}
            className={cn(
              "group relative flex shrink-0 items-center gap-2 rounded-md px-3 py-2.5 text-sm font-medium transition-all duration-200",
              isActive
                ? "nav-pill-active text-foreground"
                : "text-muted-foreground hover:bg-surface hover:text-foreground",
            )}
          >
            <Icon
              className={cn(
                "h-4 w-4 transition-colors",
                isActive ? "text-accent" : "text-muted-foreground group-hover:text-info",
              )}
            />
            {item.label}
            {isActive && (
              <span className="absolute inset-x-3 -bottom-[1px] h-0.5 rounded-full bg-accent" aria-hidden />
            )}
          </button>
        );
      })}
    </nav>
  );
}
