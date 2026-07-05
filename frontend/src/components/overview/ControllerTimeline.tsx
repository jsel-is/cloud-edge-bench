import { Panel } from "@/components/shared/Panel";
import { Badge } from "@/components/ui/badge";
import {
  Table,
  TableBody,
  TableCell,
  TableHead,
  TableHeader,
  TableRow,
} from "@/components/ui/table";
import { exportCsv, formatTime } from "@/lib/utils";
import type { ControllerTimelineRow } from "@/lib/types";

interface ControllerTimelineProps {
  timeline: ControllerTimelineRow[];
}

export function ControllerTimeline({ timeline }: ControllerTimelineProps) {
  const exportData = () => {
    exportCsv(
      "controller_timeline.csv",
      timeline.map((row) => ({ ...row })),
    );
  };

  return (
    <Panel
      title="Controller Timeline"
      subtitle="Scaling decisions"
      units="Most recent first"
      onExport={exportData}
      className="h-full min-h-[280px]"
    >
      <div className="max-h-[240px] overflow-auto">
        <Table>
          <TableHeader>
            <TableRow className="hover:bg-transparent">
              <TableHead className="h-8 text-[11px]">Time</TableHead>
              <TableHead className="h-8 text-[11px]">Service</TableHead>
              <TableHead className="h-8 text-[11px]">Old</TableHead>
              <TableHead className="h-8 text-[11px]">New</TableHead>
              <TableHead className="h-8 text-[11px]">Inference</TableHead>
              <TableHead className="h-8 text-[11px]">Status</TableHead>
              <TableHead className="h-8 text-[11px]">Reason</TableHead>
            </TableRow>
          </TableHeader>
          <TableBody>
            {timeline.length === 0 ? (
              <TableRow>
                <TableCell colSpan={7} className="py-6 text-center text-sm text-muted-foreground">
                  No controller actions recorded
                </TableCell>
              </TableRow>
            ) : (
              timeline.map((row, idx) => {
                const accepted = row.accepted === "True" || row.accepted === "true";
                return (
                  <TableRow key={`${row.timestamp}-${idx}`} className="text-xs">
                    <TableCell className="whitespace-nowrap py-2">{formatTime(Number(row.timestamp))}</TableCell>
                    <TableCell className="py-2">{row.service}</TableCell>
                    <TableCell className="py-2 tabular-nums">{row.old_replicas}</TableCell>
                    <TableCell className="py-2 tabular-nums">{row.new_replicas}</TableCell>
                    <TableCell className="py-2 tabular-nums">{row.latency_ms} ms</TableCell>
                    <TableCell className="py-2">
                      <Badge variant={accepted ? "healthy" : "critical"}>
                        {accepted ? "Accepted" : "Rejected"}
                      </Badge>
                    </TableCell>
                    <TableCell className="max-w-[120px] truncate py-2 text-muted-foreground">
                      {row.rejection_reason || row.action}
                    </TableCell>
                  </TableRow>
                );
              })
            )}
          </TableBody>
        </Table>
      </div>
    </Panel>
  );
}
