import { Database, FileSpreadsheet, FolderOpen } from "lucide-react";
import { Panel } from "@/components/shared/Panel";

const DATASETS = [
  {
    name: "Experiment Metrics",
    path: "storage/logs/experiments/{id}/",
    files: ["node_utilization.csv", "replica_utilization.csv", "latency.csv", "success_rate.csv"],
    icon: FileSpreadsheet,
  },
  {
    name: "Controller Actions",
    path: "storage/logs/controllers/",
    files: ["action_history.csv", "dry_run_history.csv", "state.json"],
    icon: Database,
  },
  {
    name: "Telemetry Archives",
    path: "storage/logs/telemetry/",
    files: ["telemetry_*.csv"],
    icon: FolderOpen,
  },
];

export function DatasetsPage() {
  return (
    <div className="space-y-2 animate-fade-in">
      <Panel title="Research Datasets" subtitle="CSV-first experiment outputs">
        <p className="text-sm text-muted-foreground">
          Metrics are persisted under the storage layer during experiment runs. Export charts from
          Overview panels or collect raw CSV files from the paths below.
        </p>
      </Panel>

      <div className="grid grid-cols-1 gap-2 md:grid-cols-3">
        {DATASETS.map((dataset) => (
          <div key={dataset.name} className="panel p-4">
            <div className="flex items-center gap-2">
              <dataset.icon className="h-4 w-4 text-info" />
              <h3 className="text-sm font-medium">{dataset.name}</h3>
            </div>
            <p className="mt-2 font-mono text-xs text-muted-foreground">{dataset.path}</p>
            <ul className="mt-3 space-y-1 text-xs text-muted-foreground">
              {dataset.files.map((f) => (
                <li key={f}>· {f}</li>
              ))}
            </ul>
          </div>
        ))}
      </div>
    </div>
  );
}
