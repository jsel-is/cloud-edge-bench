import { ChevronDown, X } from "lucide-react";
import { useMemo } from "react";
import { Badge } from "@/components/ui/badge";
import { cn } from "@/lib/utils";
import type { WorkloadCatalogEntry } from "@/lib/types";

/** Workloads enabled in the default local deploy path. */
const PRIMARY_WORKLOAD_IDS = new Set(["online-boutique", "teastore"]);

interface WorkloadPickerProps {
  catalog: WorkloadCatalogEntry[];
  selected: string[];
  onChange: (workloadIds: string[]) => void;
  /** Service names with running pods in the cluster (from dashboard snapshot). */
  deployedServices?: string[];
}

function workloadIsDeployed(entry: WorkloadCatalogEntry, deployedServices: Set<string>): boolean {
  if (deployedServices.size === 0) return PRIMARY_WORKLOAD_IDS.has(entry.id);
  return entry.services.some((service) => deployedServices.has(service));
}

function sortCatalog(catalog: WorkloadCatalogEntry[]): WorkloadCatalogEntry[] {
  return [...catalog].sort((a, b) => {
    const aPrimary = PRIMARY_WORKLOAD_IDS.has(a.id);
    const bPrimary = PRIMARY_WORKLOAD_IDS.has(b.id);
    if (aPrimary !== bPrimary) return aPrimary ? -1 : 1;
    return a.label.localeCompare(b.label);
  });
}

export function WorkloadPicker({ catalog, selected, onChange, deployedServices = [] }: WorkloadPickerProps) {
  const deployedSet = useMemo(() => new Set(deployedServices), [deployedServices]);
  const sorted = sortCatalog(catalog);
  const selectable = sorted.filter(
    (entry) => selected.includes(entry.id) || workloadIsDeployed(entry, deployedSet),
  );
  const selectedSet = new Set(selected);
  const available = selectable.filter((entry) => !selectedSet.has(entry.id));

  const addWorkload = (id: string) => {
    if (!id || selectedSet.has(id)) return;
    onChange([...selected, id]);
  };

  const removeWorkload = (id: string) => {
    onChange(selected.filter((item) => item !== id));
  };

  const selectedEntries = selected
    .map((id) => sorted.find((entry) => entry.id === id))
    .filter((entry): entry is WorkloadCatalogEntry => Boolean(entry));

  const showDeployedHint = deployedSet.size > 0;

  return (
    <div className="col-span-full space-y-3 rounded-md border border-border bg-muted/20 p-3">
      <div className="flex flex-col gap-2 sm:flex-row sm:items-end">
        <label className="min-w-0 flex-1 space-y-1">
          <span className="text-[11px] text-muted-foreground">Add target workload</span>
          <div className="relative">
            <select
              className={cn(
                "h-9 w-full appearance-none rounded-md border border-border bg-background",
                "px-3 pr-8 text-sm text-foreground",
                "focus-visible:outline-none focus-visible:ring-1 focus-visible:ring-border",
              )}
              defaultValue=""
              onChange={(e) => {
                addWorkload(e.target.value);
                e.target.value = "";
              }}
              disabled={available.length === 0}
            >
              <option value="" disabled>
                {selected.length === 0 ? "Whole cluster (none selected)" : "Select a workload…"}
              </option>
              {available.map((entry) => (
                <option key={entry.id} value={entry.id}>
                  {entry.label}
                  {!PRIMARY_WORKLOAD_IDS.has(entry.id) ? " (optional)" : ""}
                  {" · "}
                  {entry.services.length} services
                </option>
              ))}
            </select>
            <ChevronDown className="pointer-events-none absolute right-2 top-1/2 h-4 w-4 -translate-y-1/2 text-muted-foreground" />
          </div>
        </label>
      </div>

      <div className="flex flex-wrap gap-2">
        {selected.length === 0 ? (
          <Badge variant="edge">Whole cluster</Badge>
        ) : (
          selected.map((id) => {
            const entry = sorted.find((item) => item.id === id);
            return (
              <Badge key={id} variant="cloud" className="gap-1 pr-1">
                {entry?.label ?? id}
                <button
                  type="button"
                  className="rounded-sm p-0.5 hover:bg-background/40"
                  aria-label={`Remove ${entry?.label ?? id}`}
                  onClick={() => removeWorkload(id)}
                >
                  <X className="h-3 w-3" />
                </button>
              </Badge>
            );
          })
        )}
      </div>

      {selectedEntries.length > 0 && (
        <div className="space-y-3 border-t border-border pt-3">
          <p className="text-[11px] font-medium text-muted-foreground">Services by workload</p>
          {selectedEntries.map((entry) => (
            <div key={entry.id} className="space-y-1.5">
              <p className="text-xs font-medium text-foreground">{entry.label}</p>
              <div className="flex flex-wrap gap-1.5">
                {entry.services.map((service) => (
                  <span
                    key={service}
                    className="rounded-md border border-border bg-background px-2 py-0.5 font-mono text-[10px] text-muted-foreground"
                  >
                    {service}
                  </span>
                ))}
              </div>
              {entry.entry_pods.length > 0 && (
                <p className="text-[10px] text-muted-foreground">
                  Entry: {entry.entry_pods.join(", ")}
                </p>
              )}
            </div>
          ))}
        </div>
      )}

      <p className="text-[10px] text-muted-foreground">
        {showDeployedHint
          ? "Only workloads with running pods in your cluster are listed."
          : "Pick one or more workloads. The controller scales services from the selected bundles that are running in the cluster."}{" "}
        Leave empty for whole-cluster scope.
      </p>
    </div>
  );
}

export const FALLBACK_WORKLOAD_CATALOG: WorkloadCatalogEntry[] = [
  {
    id: "online-boutique",
    label: "Online Boutique",
    entry_pods: ["frontend"],
    services: [
      "frontend",
      "cartservice",
      "checkoutservice",
      "productcatalogservice",
      "currencyservice",
      "paymentservice",
      "shippingservice",
      "emailservice",
      "recommendationservice",
      "adservice",
      "redis",
    ],
    aliases: ["booking", "boutique"],
  },
  {
    id: "teastore",
    label: "TeaStore",
    entry_pods: ["teastore-recommender"],
    services: [
      "teastore-registry",
      "teastore-auth",
      "teastore-persistence",
      "teastore-recommender",
      "teastore-image",
    ],
    aliases: [],
  },
];
