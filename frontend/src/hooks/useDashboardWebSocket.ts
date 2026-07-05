import { useCallback, useEffect, useRef, useState } from "react";
import type { DashboardSnapshot } from "@/lib/types";

const WS_URL =
  import.meta.env.VITE_WS_URL ??
  `${window.location.protocol === "https:" ? "wss" : "ws"}://${window.location.host}/api/ws/dashboard`;

export function useDashboardWebSocket() {
  const [data, setData] = useState<DashboardSnapshot | null>(null);
  const [connected, setConnected] = useState(false);
  const wsRef = useRef<WebSocket | null>(null);
  const retryRef = useRef<number | null>(null);

  const connect = useCallback(() => {
    if (wsRef.current?.readyState === WebSocket.OPEN) return;

    const ws = new WebSocket(WS_URL);
    wsRef.current = ws;

    ws.onopen = () => setConnected(true);
    ws.onclose = () => {
      setConnected(false);
      retryRef.current = window.setTimeout(connect, 2000);
    };
    ws.onerror = () => ws.close();
    ws.onmessage = (event) => {
      try {
        const payload = JSON.parse(event.data) as DashboardSnapshot;
        setData(payload);
      } catch {
        /* ignore malformed frames */
      }
    };
  }, []);

  useEffect(() => {
    connect();
    return () => {
      if (retryRef.current) window.clearTimeout(retryRef.current);
      wsRef.current?.close();
    };
  }, [connect]);

  return { data, connected };
}
