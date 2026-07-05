export type AppPage = "overview" | "topology" | "controllers" | "experiments" | "datasets" | "settings";

interface NavItem {
  id: AppPage;
  label: string;
}

const NAV: NavItem[] = [
  { id: "overview", label: "Overview" },
  { id: "topology", label: "Topology" },
  { id: "controllers", label: "Controllers" },
  { id: "experiments", label: "Experiments" },
  { id: "datasets", label: "Datasets" },
  { id: "settings", label: "Settings" },
];

interface AppNavProps {
  active: AppPage;
  onChange: (page: AppPage) => void;
}

export function AppNav({ active, onChange }: AppNavProps) {
  return (
    <nav
      className="flex items-center gap-1 overflow-x-auto border-b border-border px-4 sm:px-6"
      aria-label="Primary"
    >
      {NAV.map((item) => (
        <button
          key={item.id}
          type="button"
          onClick={() => onChange(item.id)}
          className={[
            "relative shrink-0 px-3 py-2.5 text-sm font-medium transition-colors",
            active === item.id
              ? "text-foreground after:absolute after:inset-x-3 after:bottom-0 after:h-px after:bg-accent"
              : "text-muted-foreground hover:text-foreground",
          ].join(" ")}
        >
          {item.label}
        </button>
      ))}
    </nav>
  );
}
