import { useCallback, useEffect, useMemo, useState } from "react";
import { useDashboardWebSocket } from "@/hooks/useDashboardWebSocket";
import { useTheme } from "@/hooks/useTheme";
import { TopBar } from "@/layout/TopBar";
import { AppNav, type AppPage } from "@/layout/AppNav";
import { OverviewPage } from "@/pages/OverviewPage";
import { TopologyPage } from "@/pages/TopologyPage";
import { ControllersPage } from "@/pages/ControllersPage";
import { ExperimentsPage } from "@/pages/ExperimentsPage";
import { DatasetsPage } from "@/pages/DatasetsPage";
import { AdvisorPage } from "@/pages/AdvisorPage";
import { SettingsPage } from "@/pages/SettingsPage";
import { cn } from "@/lib/utils";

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
  const { theme, setTheme, toggleTheme } = useTheme();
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
    <div
      className={cn(
        "bg-background",
        page === "datasets" || page === "advisor"
          ? "flex h-screen flex-col overflow-hidden"
          : "min-h-screen",
      )}
    >
      <TopBar
        data={data}
        connected={connected}
        now={now}
        theme={theme}
        onToggleTheme={toggleTheme}
      />
      <AppNav active={page} onChange={setPage} />

      <main
        className={cn(
          "mx-auto max-w-[1680px] p-2 sm:p-4",
          page === "datasets" || page === "advisor"
            ? "flex h-[calc(100vh-8.25rem)] flex-col overflow-hidden"
            : "space-y-2",
        )}
      >
        <div
          key={page}
          className={cn(
            "animate-slide-up",
            (page === "datasets" || page === "advisor") && "flex min-h-0 flex-1 flex-col overflow-hidden",
          )}
        >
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
          {page === "advisor" && (
            <AdvisorPage
              data={data}
              onNavigate={(target) => setPage(target)}
            />
          )}
          {page === "settings" && <SettingsPage theme={theme} onThemeChange={setTheme} />}
        </div>
      </main>
    </div>
  );
}
