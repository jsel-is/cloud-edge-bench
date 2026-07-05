import { useMemo } from "react";
import {
  CartesianGrid,
  Legend,
  Line,
  LineChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { Panel } from "@/components/shared/Panel";
import { exportCsv, formatTime } from "@/lib/utils";
import type { LatencyPoint } from "@/lib/types";

interface LatencyTimelineProps {
  history: LatencyPoint[];
  current: number;
  p95: number;
  p99?: number;
}

export function LatencyTimeline({ history, current, p95, p99 }: LatencyTimelineProps) {
  const data = useMemo(
    () =>
      history.map((point) => ({
        t: point.t,
        label: formatTime(point.t),
        current: point.current,
        p95: point.p95,
        p99: point.p99 ?? point.p95 * 1.08,
      })),
    [history],
  );

  const exportData = () => {
    exportCsv(
      "latency_timeline.csv",
      data.map((d) => ({
        timestamp: d.t,
        current_ms: d.current,
        p95_ms: d.p95,
        p99_ms: d.p99,
      })),
    );
  };

  return (
    <Panel
      title="Latency Timeline"
      subtitle="Real-time end-to-end latency"
      units="milliseconds"
      onExport={exportData}
      className="h-full min-h-[280px]"
    >
      <div className="mb-3 flex gap-4 text-xs text-muted-foreground">
        <span>
          Current <strong className="text-foreground">{current.toFixed(1)} ms</strong>
        </span>
        <span>
          P95 <strong className="text-foreground">{p95.toFixed(1)} ms</strong>
        </span>
        <span>
          P99 <strong className="text-foreground">{(p99 ?? p95 * 1.08).toFixed(1)} ms</strong>
        </span>
      </div>
      <div className="h-[220px] w-full">
        <ResponsiveContainer width="100%" height="100%">
          <LineChart data={data} margin={{ top: 4, right: 8, left: 0, bottom: 0 }}>
            <CartesianGrid stroke="hsl(220 9% 18%)" strokeDasharray="3 3" vertical={false} />
            <XAxis
              dataKey="label"
              tick={{ fill: "hsl(215 10% 55%)", fontSize: 10 }}
              axisLine={false}
              tickLine={false}
              minTickGap={40}
            />
            <YAxis
              tick={{ fill: "hsl(215 10% 55%)", fontSize: 10 }}
              axisLine={false}
              tickLine={false}
              width={36}
              unit="ms"
            />
            <Tooltip
              contentStyle={{
                background: "hsl(220 12% 11%)",
                border: "1px solid hsl(220 9% 18%)",
                borderRadius: 6,
                fontSize: 12,
              }}
              labelStyle={{ color: "hsl(210 15% 93%)" }}
            />
            <Legend wrapperStyle={{ fontSize: 11, paddingTop: 8 }} />
            <Line
              type="monotone"
              dataKey="current"
              name="Current"
              stroke="hsl(var(--info))"
              strokeWidth={1.5}
              dot={false}
              isAnimationActive={false}
            />
            <Line
              type="monotone"
              dataKey="p95"
              name="P95"
              stroke="hsl(var(--warning))"
              strokeWidth={1.5}
              dot={false}
              isAnimationActive={false}
            />
            <Line
              type="monotone"
              dataKey="p99"
              name="P99"
              stroke="hsl(var(--critical))"
              strokeWidth={1.5}
              dot={false}
              isAnimationActive={false}
            />
          </LineChart>
        </ResponsiveContainer>
      </div>
    </Panel>
  );
}
