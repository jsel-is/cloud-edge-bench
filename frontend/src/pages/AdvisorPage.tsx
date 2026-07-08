import { useCallback, useEffect, useRef, useState } from "react";
import {
  AlertTriangle,
  Bot,
  CheckCircle2,
  Loader2,
  Play,
  Send,
  Sparkles,
  Square,
  Stethoscope,
  Trash2,
} from "lucide-react";
import { Panel } from "@/components/shared/Panel";
import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";
import type {
  AdvisorAnalysis,
  AdvisorChatMessage,
  AdvisorHealth,
  AdvisorOllamaStatus,
  DashboardSnapshot,
  Remediation,
} from "@/lib/types";
import { cn, slaColor } from "@/lib/utils";

interface AdvisorPageProps {
  data: DashboardSnapshot | null;
  onNavigate?: (page: "controllers" | "experiments") => void;
}

function severityIcon(severity: string) {
  if (severity === "healthy") return <CheckCircle2 className="h-4 w-4 text-healthy" />;
  if (severity === "critical") return <AlertTriangle className="h-4 w-4 text-critical" />;
  return <AlertTriangle className="h-4 w-4 text-warning" />;
}

function RemediationCard({
  item,
  onNavigate,
}: {
  item: Remediation;
  onNavigate?: AdvisorPageProps["onNavigate"];
}) {
  const actionLabel =
    item.action_type === "scale_up"
      ? "Scale up"
      : item.action_type === "scale_down"
        ? "Scale down"
        : item.action_type === "stop_experiment"
          ? "Stop experiment"
          : item.action_type === "inspect"
            ? "Inspect"
            : "Suggestion";

  return (
    <div className="rounded-lg border border-border bg-card p-3">
      <div className="flex items-start justify-between gap-2">
        <div>
          <p className="text-sm font-medium text-foreground">{item.title}</p>
          <p className="mt-1 text-xs text-muted-foreground">{item.reason}</p>
        </div>
        <span className="shrink-0 rounded-full border border-border px-2 py-0.5 text-[10px] text-muted-foreground">
          {Math.round(item.confidence * 100)}%
        </span>
      </div>
      <div className="mt-2 flex flex-wrap gap-2">
        <span className="rounded bg-muted px-2 py-0.5 text-[10px] font-medium uppercase tracking-wide text-muted-foreground">
          {actionLabel}
        </span>
        {item.target_service && (
          <span className="rounded bg-accent/10 px-2 py-0.5 text-[10px] text-accent">
            {item.target_service}
          </span>
        )}
      </div>
      {item.manual_steps.length > 0 && (
        <ol className="mt-3 list-decimal space-y-1 pl-4 text-xs text-muted-foreground">
          {item.manual_steps.map((step) => (
            <li key={step}>{step}</li>
          ))}
        </ol>
      )}
      <div className="mt-3 flex gap-2">
        {item.action_type === "stop_experiment" && onNavigate && (
          <Button variant="secondary" size="sm" onClick={() => onNavigate("experiments")}>
            Go to Experiments
          </Button>
        )}
        {(item.action_type === "scale_up" ||
          item.action_type === "scale_down" ||
          item.action_type === "maintain") &&
          onNavigate && (
            <Button variant="secondary" size="sm" onClick={() => onNavigate("controllers")}>
              Go to Controllers
            </Button>
          )}
      </div>
    </div>
  );
}

function parseChatMessages(raw: unknown): AdvisorChatMessage[] {
  if (!Array.isArray(raw)) return [];
  return raw
    .filter((msg): msg is AdvisorChatMessage => {
      if (!msg || typeof msg !== "object") return false;
      const role = (msg as AdvisorChatMessage).role;
      return role === "user" || role === "assistant";
    })
    .map((msg) => ({
      role: msg.role,
      content: String(msg.content ?? ""),
      analysis: msg.analysis,
      timestamp: Number(msg.timestamp ?? Date.now() / 1000),
    }));
}

export function AdvisorPage({ data, onNavigate }: AdvisorPageProps) {
  const [health, setHealth] = useState<AdvisorHealth | null>(null);
  const [messages, setMessages] = useState<AdvisorChatMessage[]>([]);
  const [input, setInput] = useState("");
  const [loading, setLoading] = useState(false);
  const [startingOllama, setStartingOllama] = useState(false);
  const [stoppingOllama, setStoppingOllama] = useState(false);
  const [savingModel, setSavingModel] = useState(false);
  const [selectedModel, setSelectedModel] = useState("");
  const [error, setError] = useState<string | null>(null);
  const [lastAnalysis, setLastAnalysis] = useState<AdvisorAnalysis | null>(null);
  const scrollRef = useRef<HTMLDivElement>(null);

  const loadHealth = useCallback(async () => {
    try {
      const response = await fetch("/api/advisor/health");
      if (response.ok) {
        const payload = (await response.json()) as AdvisorHealth;
        setHealth(payload);
        setSelectedModel((current) => current || payload.model);
      }
    } catch {
      setHealth(null);
    }
  }, []);

  const loadChat = useCallback(async () => {
    try {
      const response = await fetch("/api/advisor/chat");
      if (!response.ok) return;
      const payload = (await response.json()) as { messages?: unknown };
      const loaded = parseChatMessages(payload.messages);
      setMessages(loaded);
      const lastAssistant = [...loaded].reverse().find((msg) => msg.role === "assistant" && msg.analysis);
      if (lastAssistant?.analysis) setLastAnalysis(lastAssistant.analysis);
    } catch {
      // keep in-memory messages on transient errors
    }
  }, []);

  useEffect(() => {
    void loadHealth();
    void loadChat();
  }, [loadHealth, loadChat]);

  useEffect(() => {
    scrollRef.current?.scrollTo({ top: scrollRef.current.scrollHeight, behavior: "smooth" });
  }, [messages, loading]);

  const startOllama = async () => {
    setStartingOllama(true);
    setError(null);
    try {
      const response = await fetch("/api/advisor/ollama/start", { method: "POST" });
      const payload = (await response.json()) as AdvisorOllamaStatus & { error?: string };
      if (!response.ok) {
        throw new Error(payload.error ?? "Failed to start Ollama");
      }
      if (!payload.reachable) {
        throw new Error(payload.error ?? "Ollama did not become reachable");
      }
      await loadHealth();
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to start Ollama");
    } finally {
      setStartingOllama(false);
    }
  };

  const stopOllama = async () => {
    setStoppingOllama(true);
    setError(null);
    try {
      const response = await fetch("/api/advisor/ollama/stop", { method: "POST" });
      const payload = (await response.json()) as AdvisorOllamaStatus & {
        stopped?: boolean;
        error?: string;
      };
      if (!response.ok) {
        throw new Error(payload.error ?? "Failed to stop Ollama");
      }
      if (!payload.stopped && payload.reachable) {
        throw new Error(payload.error ?? "Ollama is still running");
      }
      await loadHealth();
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to stop Ollama");
    } finally {
      setStoppingOllama(false);
    }
  };

  const changeModel = async (model: string) => {
    setSelectedModel(model);
    setSavingModel(true);
    setError(null);
    try {
      const response = await fetch("/api/advisor/model", {
        method: "PUT",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ model }),
      });
      if (!response.ok) {
        const detail = (await response.json().catch(() => null)) as { detail?: string } | null;
        throw new Error(detail?.detail ?? "Failed to save model");
      }
      await loadHealth();
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to save model");
    } finally {
      setSavingModel(false);
    }
  };

  const clearChat = async () => {
    setError(null);
    try {
      const response = await fetch("/api/advisor/chat", { method: "DELETE" });
      if (!response.ok) throw new Error("Failed to clear chat");
      setMessages([]);
      setLastAnalysis(null);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to clear chat");
    }
  };

  const runAnalyze = async (userMessage?: string) => {
    const text = (userMessage ?? input).trim();
    if (loading) return;

    if (text) {
      setMessages((prev) => [...prev, { role: "user", content: text, timestamp: Date.now() / 1000 }]);
      setInput("");
    }

    setLoading(true);
    setError(null);
    try {
      const response = await fetch("/api/advisor/analyze", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ message: text || "Analyze the cluster and suggest remediations." }),
      });
      if (!response.ok) {
        const detail = (await response.json().catch(() => null)) as { detail?: string } | null;
        throw new Error(detail?.detail ?? `Analysis failed (${response.status})`);
      }
      const payload = (await response.json()) as {
        analysis: AdvisorAnalysis;
        messages?: unknown;
      };
      const analysis = payload.analysis;
      setLastAnalysis(analysis);
      if (payload.messages) {
        setMessages(parseChatMessages(payload.messages));
      } else {
        const reply = analysis.fallback
          ? `${analysis.summary}\n\n(Using rule-based fallback — LLM was unavailable.)`
          : analysis.summary;
        setMessages((prev) => [
          ...prev,
          { role: "assistant", content: reply, analysis, timestamp: Date.now() / 1000 },
        ]);
      }
    } catch (err) {
      setError(err instanceof Error ? err.message : "Analysis failed");
    } finally {
      setLoading(false);
    }
  };

  const sla = data?.success_rate?.sla_status ?? "healthy";
  const p95 = data?.latency?.p95_ms ?? 0;
  const modelOptions = health?.models?.length
    ? health.models
    : selectedModel
      ? [selectedModel]
      : [];

  return (
    <div className="flex h-[calc(100vh-8.25rem)] min-h-[520px] flex-col gap-2 overflow-hidden animate-fade-in">
      <Panel
        title="Cluster Advisor"
        subtitle="LLM-powered diagnosis and remediation suggestions (Ollama / SGLang)"
        className="shrink-0"
        action={
          <div className="flex flex-wrap items-center gap-2">
            {!health?.reachable && health?.provider === "ollama" && (
              <Button size="sm" onClick={() => void startOllama()} disabled={startingOllama || stoppingOllama}>
                {startingOllama ? <Loader2 className="h-4 w-4 animate-spin" /> : <Play className="h-4 w-4" />}
                Start Ollama
              </Button>
            )}
            {health?.reachable && health?.managed && health?.provider === "ollama" && (
              <Button size="sm" onClick={() => void stopOllama()} disabled={startingOllama || stoppingOllama}>
                {stoppingOllama ? <Loader2 className="h-4 w-4 animate-spin" /> : <Square className="h-4 w-4" />}
                Stop Ollama
              </Button>
            )}
            <Button size="sm" onClick={() => void runAnalyze("Analyze the cluster now.")} disabled={loading}>
              {loading ? <Loader2 className="h-4 w-4 animate-spin" /> : <Sparkles className="h-4 w-4" />}
              Analyze cluster
            </Button>
          </div>
        }
      >
        <div className="flex flex-wrap items-center gap-4 text-xs text-muted-foreground">
          <span className="flex items-center gap-1.5">
            <Bot className="h-3.5 w-3.5" />
            {health?.provider ?? "ollama"} @ {health?.base_url ?? "—"}
          </span>
          <label className="flex items-center gap-2">
            <span>Model:</span>
            <select
              className="h-8 min-w-[10rem] rounded-md border border-border bg-background px-2 text-xs text-foreground"
              value={selectedModel || health?.model || ""}
              disabled={savingModel || modelOptions.length === 0}
              onChange={(event) => void changeModel(event.target.value)}
            >
              {modelOptions.length === 0 && <option value="">No models loaded</option>}
              {modelOptions.map((model) => (
                <option key={model} value={model}>
                  {model}
                </option>
              ))}
            </select>
            {savingModel && <Loader2 className="h-3.5 w-3.5 animate-spin" />}
          </label>
          <span className={health?.reachable ? "text-healthy" : "text-warning"}>
            {health?.reachable ? "LLM reachable" : "LLM offline — start Ollama or use fallback rules"}
          </span>
          <span>
            SLA: <span className={slaColor(sla)}>{sla}</span> · P95 {p95.toFixed(0)} ms
          </span>
        </div>
        {error && <p className="mt-2 text-sm text-critical">{error}</p>}
      </Panel>

      <div className="grid min-h-0 flex-1 grid-cols-1 gap-2 lg:grid-cols-[minmax(0,1.1fr)_minmax(0,0.9fr)]">
        <Panel
          title="Chat"
          subtitle="Ask about cluster health — history is saved across restarts"
          className="flex min-h-0 flex-col"
          fill
          action={
            messages.length > 0 ? (
              <Button variant="secondary" size="sm" onClick={() => void clearChat()}>
                <Trash2 className="h-4 w-4" />
                Clear
              </Button>
            ) : undefined
          }
        >
          <div ref={scrollRef} className="flex min-h-0 flex-1 flex-col gap-3 overflow-y-auto p-1">
            {messages.length === 0 && (
              <div className="flex flex-1 flex-col items-center justify-center gap-2 text-center text-sm text-muted-foreground">
                <Stethoscope className="h-8 w-8 text-info opacity-60" />
                <p>Click &quot;Analyze cluster&quot; or ask a question about latency, scaling, or experiments.</p>
                <p className="text-xs">
                  Start Ollama from here if it is offline, then pick a model from the dropdown.
                </p>
              </div>
            )}
            {messages.map((msg, index) => (
              <div
                key={`${msg.timestamp}-${index}`}
                className={cn(
                  "max-w-[95%] rounded-lg px-3 py-2 text-sm",
                  msg.role === "user"
                    ? "ml-auto bg-accent/15 text-foreground"
                    : "mr-auto bg-muted/50 text-foreground",
                )}
              >
                <p className="whitespace-pre-wrap">{msg.content}</p>
                {msg.analysis && (
                  <p className="mt-2 flex items-center gap-1 text-xs text-muted-foreground">
                    {severityIcon(msg.analysis.severity)}
                    {msg.analysis.severity}
                    {msg.analysis.fallback && " · rule-based"}
                  </p>
                )}
              </div>
            ))}
            {loading && (
              <div className="flex items-center gap-2 text-sm text-muted-foreground">
                <Loader2 className="h-4 w-4 animate-spin" />
                Analyzing cluster…
              </div>
            )}
          </div>
          <form
            className="mt-3 flex gap-2 border-t border-border pt-3"
            onSubmit={(event) => {
              event.preventDefault();
              void runAnalyze();
            }}
          >
            <Input
              value={input}
              onChange={(e) => setInput(e.target.value)}
              placeholder="e.g. Why is latency high on edge nodes?"
              disabled={loading}
            />
            <Button type="submit" disabled={loading || !input.trim()}>
              <Send className="h-4 w-4" />
            </Button>
          </form>
        </Panel>

        <Panel
          title="Remediations"
          subtitle={
            lastAnalysis
              ? `${lastAnalysis.remediations.length} suggestions · ${lastAnalysis.severity}`
              : "Run analysis to see suggestions"
          }
          className="flex min-h-0 flex-col"
          fill
        >
          <div className="flex min-h-0 flex-1 flex-col gap-2 overflow-y-auto">
            {(lastAnalysis?.remediations ?? []).map((item) => (
              <RemediationCard key={item.id} item={item} onNavigate={onNavigate} />
            ))}
            {!lastAnalysis && (
              <p className="py-8 text-center text-sm text-muted-foreground">
                No remediations yet. Analyze the cluster to get ranked suggestions.
              </p>
            )}
          </div>
        </Panel>
      </div>
    </div>
  );
}
