import { useCallback, useEffect, useMemo, useState } from "react";
import { AppNav, type AppPage } from "@/layout/AppNav";
import { TopBar } from "@/layout/TopBar";
import { ControllersPage } from "@/pages/ControllersPage";
import { DatasetsPage } from "@/pages/DatasetsPage";
import { ExperimentsPage } from "@/pages/ExperimentsPage";
import { OverviewPage } from "@/pages/OverviewPage";
import { SettingsPage } from "@/pages/SettingsPage";
import { TopologyPage } from "@/pages/TopologyPage";
import { useDashboardWebSocket } from "@/hooks/useDashboardWebSocket";

async function startExperiment(experimentId: string): Promise<void> {
  const response = await fetch(`/api/run/${experimentId}`, { method: "POST" });
  if (!response.ok) {
    const body = await response.json().catch(() => ({}));
    throw new Error(body.detail ?? `HTTP ${response.status}`);
  }
}

async function stopExperiment(): Promise<void> {
  const response = await fetch("/api/stop", { method: "POST" });
  if (!response.ok) {
    const body = await response.json().catch(() => ({}));
    throw new Error(body.detail ?? `HTTP ${response.status}`);
  }
}

export function Dashboard() {
  const { data, connected } = useDashboardWebSocket();
  const [now, setNow] = useState(() => Date.now() / 1000);
  const [page, setPage] = useState<AppPage>("overview");

  useEffect(() => {
    const timer = window.setInterval(() => setNow(Date.now() / 1000), 1000);
    return () => window.clearInterval(timer);
  }, []);

  const handleRun = useCallback(async (experimentId: string) => {
    await startExperiment(experimentId);
  }, []);

  const handleStop = useCallback(async () => {
    await stopExperiment();
  }, []);

  const experiments = useMemo(() => data?.experiments ?? [], [data?.experiments]);

  return (
    <div className="min-h-screen bg-background">
      <TopBar data={data} connected={connected} now={now} />
      <AppNav active={page} onChange={setPage} />

      <main className="mx-auto max-w-[1680px] space-y-2 p-2 sm:p-4">
        {page === "overview" && <OverviewPage data={data} now={now} />}
        {page === "topology" && <TopologyPage data={data} />}
        {page === "controllers" && (
          <ControllersPage data={data?.controllers} clusterRows={data?.cluster_table} />
        )}
        {page === "experiments" && (
          <ExperimentsPage
            experiments={experiments}
            activeJob={data?.active_job ?? null}
            experimentStatus={data?.experiment?.status ?? "idle"}
            onRun={handleRun}
            onStop={handleStop}
          />
        )}
        {page === "datasets" && <DatasetsPage />}
        {page === "settings" && <SettingsPage />}
      </main>
    </div>
  );
}
