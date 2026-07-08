import { useMemo, useState } from "react";
import { cn } from "@/lib/utils";

interface DatasetSpreadsheetProps {
  columns: string[];
  rows: Record<string, string>[];
}

function compareValues(a: string, b: string): number {
  const numA = Number(a);
  const numB = Number(b);
  if (a !== "" && b !== "" && Number.isFinite(numA) && Number.isFinite(numB)) {
    return numA - numB;
  }
  return a.localeCompare(b, undefined, { numeric: true, sensitivity: "base" });
}

export function DatasetSpreadsheet({ columns, rows }: DatasetSpreadsheetProps) {
  const [sortColumn, setSortColumn] = useState<string | null>(null);
  const [sortAsc, setSortAsc] = useState(true);

  const sortedRows = useMemo(() => {
    if (!sortColumn) return rows;
    return [...rows].sort((left, right) => {
      const result = compareValues(left[sortColumn] ?? "", right[sortColumn] ?? "");
      return sortAsc ? result : -result;
    });
  }, [rows, sortColumn, sortAsc]);

  const toggleSort = (column: string) => {
    if (sortColumn === column) {
      setSortAsc((value) => !value);
      return;
    }
    setSortColumn(column);
    setSortAsc(true);
  };

  if (!columns.length) {
    return (
      <div className="flex h-full items-center justify-center text-sm text-muted-foreground">
        No columns found.
      </div>
    );
  }

  return (
    <div className="h-full min-h-0 overflow-auto rounded-md border border-border bg-card">
      <table className="min-w-full border-collapse text-xs">
        <thead className="sticky top-0 z-20">
          <tr>
            <th className="sticky left-0 z-30 min-w-[52px] border border-border bg-muted px-2 py-1.5 text-center font-medium text-muted-foreground">
              #
            </th>
            {columns.map((column) => (
              <th
                key={column}
                className="cursor-pointer whitespace-nowrap border border-border bg-muted px-3 py-1.5 text-left font-medium text-foreground hover:bg-muted/80"
                onClick={() => toggleSort(column)}
              >
                {column}
                {sortColumn === column ? (sortAsc ? " ▲" : " ▼") : ""}
              </th>
            ))}
          </tr>
        </thead>
        <tbody>
          {sortedRows.map((row, rowIndex) => (
            <tr
              key={`${rowIndex}-${row.timestamp ?? rowIndex}`}
              className={cn(rowIndex % 2 === 0 ? "bg-card" : "bg-muted/20")}
            >
              <td className="sticky left-0 z-10 border border-border bg-inherit px-2 py-1 text-center text-muted-foreground">
                {rowIndex + 1}
              </td>
              {columns.map((column) => (
                <td
                  key={column}
                  className="max-w-[320px] border border-border px-3 py-1 align-top font-mono text-[11px] text-foreground"
                  title={row[column] ?? ""}
                >
                  <div className="whitespace-pre-wrap break-all">{row[column] ?? ""}</div>
                </td>
              ))}
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}
