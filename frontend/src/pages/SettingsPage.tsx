import { useState } from "react";
import { Panel } from "@/components/shared/Panel";
import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";

export function SettingsPage() {
  const [refreshMs, setRefreshMs] = useState("1000");
  const [prometheusUrl, setPrometheusUrl] = useState("http://localhost:9090");

  return (
    <div className="max-w-2xl space-y-2 animate-fade-in">
      <Panel title="Display" subtitle="Dashboard preferences">
        <div className="space-y-3">
          <label className="block space-y-1">
            <span className="text-xs text-muted-foreground">WebSocket refresh interval (ms)</span>
            <Input value={refreshMs} onChange={(e) => setRefreshMs(e.target.value)} className="h-8" />
          </label>
          <p className="text-xs text-muted-foreground">
            Live updates are server-driven at 1s. Client-side throttling can be added for large clusters.
          </p>
        </div>
      </Panel>

      <Panel title="Telemetry" subtitle="Data sources">
        <label className="block space-y-1">
          <span className="text-xs text-muted-foreground">Prometheus URL</span>
          <Input value={prometheusUrl} onChange={(e) => setPrometheusUrl(e.target.value)} className="h-8" />
        </label>
        <p className="mt-2 text-xs text-muted-foreground">
          Set via <code className="text-foreground">CEB_PROMETHEUS_URL</code> environment variable on the API server.
        </p>
      </Panel>

      <Panel title="Appearance" subtitle="Visual system">
        <ul className="space-y-2 text-sm text-muted-foreground">
          <li>Dark charcoal theme · Inter typography</li>
          <li>Accent reserved for selection states</li>
          <li>Green / blue / red for health and metrics</li>
        </ul>
        <Button variant="outline" size="sm" className="mt-4" disabled>
          Save (server-managed)
        </Button>
      </Panel>
    </div>
  );
}
