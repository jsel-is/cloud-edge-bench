import { useCallback, useEffect, useMemo, useState } from "react";
import { BrainCircuit, Loader2, RefreshCw } from "lucide-react";
import { DatasetSpreadsheet } from "@/components/datasets/DatasetSpreadsheet";
import { Panel } from "@/components/shared/Panel";
import { Button } from "@/components/ui/button";
import type { DatasetCatalog, DatasetGroup, DatasetPayload } from "@/lib/types";
import { downloadResponseFile, exportCsv } from "@/lib/utils";

function filesForSelection(group: DatasetGroup | undefined, itemId: string | null): string[] {
  if (!group) return [];
  if (group.id === "controllers" || group.id === "offline_training") return group.files ?? [];
  const item = group.items?.find((entry) => entry.id === itemId);
  return item?.files ?? [];
}

export function DatasetsPage() {
  const [catalog, setCatalog] = useState<DatasetCatalog | null>(null);
  const [catalogError, setCatalogError] = useState<string | null>(null);
  const [groupId, setGroupId] = useState<string>("experiments");
  const [itemId, setItemId] = useState<string | null>(null);
  const [fileName, setFileName] = useState<string>("");
  const [payload, setPayload] = useState<DatasetPayload | null>(null);
  const [loading, setLoading] = useState(false);
  const [loadError, setLoadError] = useState<string | null>(null);
  const [exportingOffline, setExportingOffline] = useState(false);
  const [offlineMessage, setOfflineMessage] = useState<string | null>(null);

  const selectedGroup = useMemo(
    () => catalog?.groups.find((group) => group.id === groupId),
    [catalog, groupId],
  );

  const availableFiles = useMemo(
    () => filesForSelection(selectedGroup, itemId),
    [selectedGroup, itemId],
  );

  const loadCatalog = useCallback(async () => {
    setCatalogError(null);
    try {
      const response = await fetch("/api/datasets/catalog");
      if (!response.ok) throw new Error(`Catalog request failed (${response.status})`);
      const data = (await response.json()) as DatasetCatalog;
      setCatalog(data);

      const experiments = data.groups.find((group) => group.id === "experiments");
      const firstExperiment = experiments?.items?.[0]?.id ?? null;
      setGroupId("experiments");
      setItemId(firstExperiment);
      setFileName(experiments?.items?.[0]?.files?.[0] ?? "action_history.csv");
    } catch (error) {
      setCatalogError(error instanceof Error ? error.message : "Failed to load catalog");
    }
  }, []);

  const loadDataset = useCallback(async () => {
    if (!fileName) return;
    setLoading(true);
    setLoadError(null);
    try {
      const params = new URLSearchParams({ group: groupId, file: fileName, limit: "2000" });
      if (itemId && groupId !== "controllers" && groupId !== "offline_training") {
        params.set("item", itemId);
      }
      const response = await fetch(`/api/datasets/load?${params.toString()}`);
      if (!response.ok) {
        const detail = (await response.json().catch(() => null)) as { detail?: string } | null;
        throw new Error(detail?.detail ?? `Load failed (${response.status})`);
      }
      setPayload((await response.json()) as DatasetPayload);
    } catch (error) {
      setPayload(null);
      setLoadError(error instanceof Error ? error.message : "Failed to load dataset");
    } finally {
      setLoading(false);
    }
  }, [fileName, groupId, itemId]);

  useEffect(() => {
    void loadCatalog();
  }, [loadCatalog]);

  useEffect(() => {
    if (!catalog || !fileName) return;
    void loadDataset();
  }, [catalog, fileName, groupId, itemId, loadDataset]);

  useEffect(() => {
    if (!selectedGroup) return;
    if (groupId === "controllers" || groupId === "offline_training") {
      setItemId(null);
      setFileName(selectedGroup.files?.[0] ?? "");
      return;
    }
    const nextItem = selectedGroup.items?.[0]?.id ?? null;
    setItemId(nextItem);
    setFileName(selectedGroup.items?.[0]?.files?.[0] ?? "");
  }, [groupId, selectedGroup]);

  const handleExport = () => {
    if (!payload) return;
    exportCsv(payload.file, payload.rows as Record<string, unknown>[]);
  };

  const handleOfflineExport = async () => {
    setExportingOffline(true);
    setOfflineMessage(null);
    setLoadError(null);
    try {
      const response = await fetch("/api/datasets/export-offline?include_dry_run=true", {
        method: "POST",
      });
      if (!response.ok) {
        const detail = (await response.json().catch(() => null)) as { detail?: string } | null;
        throw new Error(detail?.detail ?? `Export failed (${response.status})`);
      }
      const count = response.headers.get("X-Export-Transitions") ?? "?";
      await downloadResponseFile(response, "offline_transitions.csv");
      setOfflineMessage(`Exported ${count} transitions to offline_transitions.csv`);
      await loadCatalog();
      setGroupId("offline_training");
      setFileName("transitions_latest.csv");
    } catch (error) {
      setLoadError(error instanceof Error ? error.message : "Offline export failed");
    } finally {
      setExportingOffline(false);
    }
  };

  return (
    <div className="flex h-full min-h-0 flex-col gap-2 overflow-hidden animate-fade-in">
      <Panel
        title="CSV Datasets"
        subtitle="Open saved CSV files like a spreadsheet"
        onExport={payload ? handleExport : undefined}
        className="shrink-0"
      >
        <div className="flex flex-wrap items-end gap-3">
          <label className="space-y-1 text-xs">
            <span className="text-muted-foreground">Category</span>
            <select
              className="block min-w-[180px] rounded-md border border-border bg-card px-3 py-2 text-sm"
              value={groupId}
              onChange={(event) => setGroupId(event.target.value)}
            >
              {catalog?.groups.map((group) => (
                <option key={group.id} value={group.id}>
                  {group.name}
                </option>
              ))}
            </select>
          </label>

          {groupId !== "controllers" && groupId !== "offline_training" && (
            <label className="space-y-1 text-xs">
              <span className="text-muted-foreground">
                {groupId === "experiments" ? "Experiment" : "Archive"}
              </span>
              <select
                className="block min-w-[180px] rounded-md border border-border bg-card px-3 py-2 text-sm"
                value={itemId ?? ""}
                onChange={(event) => {
                  const nextItem = event.target.value;
                  setItemId(nextItem);
                  const item = selectedGroup?.items?.find((entry) => entry.id === nextItem);
                  setFileName(item?.files?.[0] ?? "");
                }}
                disabled={!selectedGroup?.items?.length}
              >
                {(selectedGroup?.items ?? []).map((item) => (
                  <option key={item.id} value={item.id}>
                    {item.label}
                  </option>
                ))}
              </select>
            </label>
          )}

          <label className="space-y-1 text-xs">
            <span className="text-muted-foreground">File</span>
            <select
              className="block min-w-[220px] rounded-md border border-border bg-card px-3 py-2 text-sm"
              value={fileName}
              onChange={(event) => setFileName(event.target.value)}
              disabled={!availableFiles.length}
            >
              {availableFiles.map((file) => (
                <option key={file} value={file}>
                  {file}
                </option>
              ))}
            </select>
          </label>

          <Button variant="secondary" size="sm" onClick={() => void loadDataset()} disabled={loading}>
            {loading ? <Loader2 className="h-4 w-4 animate-spin" /> : <RefreshCw className="h-4 w-4" />}
            Refresh
          </Button>

          <Button
            variant="default"
            size="sm"
            onClick={() => void handleOfflineExport()}
            disabled={exportingOffline}
          >
            {exportingOffline ? (
              <Loader2 className="h-4 w-4 animate-spin" />
            ) : (
              <BrainCircuit className="h-4 w-4" />
            )}
            Export for offline training
          </Button>
        </div>

        {offlineMessage && <p className="mt-3 text-sm text-healthy">{offlineMessage}</p>}

        {(catalogError || loadError) && (
          <p className="mt-3 text-sm text-critical">{catalogError ?? loadError}</p>
        )}
      </Panel>

      <Panel
        fill
        noPadding
        title={payload?.file ?? "Spreadsheet"}
        subtitle={
          payload
            ? `${payload.path} · ${payload.row_count} rows · ${payload.columns.length} columns${
                payload.truncated ? " · showing first 2000" : ""
              }`
            : "Select a file to view"
        }
      >
        <div className="flex h-full min-h-0 flex-col overflow-hidden p-2">
          {loading && !payload ? (
            <div className="flex flex-1 items-center justify-center text-sm text-muted-foreground">
              <Loader2 className="mr-2 h-4 w-4 animate-spin" />
              Loading CSV…
            </div>
          ) : payload ? (
            <DatasetSpreadsheet columns={payload.columns} rows={payload.rows} />
          ) : (
            <div className="flex flex-1 items-center justify-center text-sm text-muted-foreground">
              No dataset loaded.
            </div>
          )}
        </div>
      </Panel>
    </div>
  );
}
