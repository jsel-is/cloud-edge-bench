import { useState } from "react";
import { Panel } from "@/components/shared/Panel";
import { ThemeSelector } from "@/components/shared/ThemeToggle";
import { Input } from "@/components/ui/input";
import type { Theme } from "@/hooks/useTheme";

interface SettingsPageProps {
  theme: Theme;
  onThemeChange: (theme: Theme) => void;
}

export function SettingsPage({ theme, onThemeChange }: SettingsPageProps) {
  const [refreshMs, setRefreshMs] = useState("1000");
  const [prometheusUrl, setPrometheusUrl] = useState("http://localhost:9090");

  return (
    <div className="max-w-2xl space-y-2 animate-fade-in">
      <Panel title="Appearance" subtitle="Theme and visual preferences">
        <ThemeSelector theme={theme} onChange={onThemeChange} />
        <ul className="mt-4 space-y-2 text-sm text-muted-foreground">
          <li className="flex items-center gap-2">
            <span className="h-2 w-2 rounded-full bg-accent" />
            Dark gray — charcoal panels, colored metric accents
          </li>
          <li className="flex items-center gap-2">
            <span className="h-2 w-2 rounded-full bg-info" />
            Light white — clean background, same accent palette
          </li>
        </ul>
      </Panel>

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
          Set via <code className="rounded bg-muted px-1 py-0.5 text-foreground">CEB_PROMETHEUS_URL</code> on the API server.
        </p>
      </Panel>

      <Panel title="Cluster Advisor (LLM)" subtitle="Ollama or SGLang — restart GUI after changing">
        <ul className="space-y-2 text-xs text-muted-foreground">
          <li>
            <code className="rounded bg-muted px-1 py-0.5 text-foreground">CEB_LLM_PROVIDER</code> —{" "}
            <code className="text-foreground">ollama</code> or <code className="text-foreground">sglang</code>
          </li>
          <li>
            <code className="rounded bg-muted px-1 py-0.5 text-foreground">CEB_LLM_BASE_URL</code> — default{" "}
            <code className="text-foreground">http://localhost:11434</code> (Ollama)
          </li>
          <li>
            <code className="rounded bg-muted px-1 py-0.5 text-foreground">CEB_LLM_MODEL</code> — e.g.{" "}
            <code className="text-foreground">llama3.2</code>
          </li>
        </ul>
      </Panel>
    </div>
  );
}
