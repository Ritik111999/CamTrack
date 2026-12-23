import { useEffect, useRef, useState } from "react";

let sharedWs: WebSocket | null = null;
let heartbeatTimer: ReturnType<typeof setInterval> | null = null;
let reconnectTimer: ReturnType<typeof setTimeout> | null = null;
let retryDelay = 1000;
let isConnected = false;

const listeners = new Set<(evt: any) => void>();
const statusListeners = new Set<(connected: boolean) => void>();

function notifyStatus(v: boolean) {
  isConnected = v;
  statusListeners.forEach((fn) => fn(v));
}

function buildWsUrl(): string {
  const token = localStorage.getItem("vt_token") || "";
  const proto = window.location.protocol === "https:" ? "wss:" : "ws:";
  const base = import.meta.env.VITE_WS_URL || `${proto}//${window.location.host}`;
  return `${base}/api/v1/ws/live${token ? `?token=${encodeURIComponent(token)}` : ""}`;
}

function ensureConnected() {
  if (sharedWs && (sharedWs.readyState === WebSocket.OPEN || sharedWs.readyState === WebSocket.CONNECTING)) {
    return;
  }
  const token = localStorage.getItem("vt_token");
  if (!token) return;

  try {
    sharedWs = new WebSocket(buildWsUrl());
  } catch {
    scheduleReconnect();
    return;
  }

  sharedWs.onopen = () => {
    retryDelay = 1000;
    notifyStatus(true);
    if (heartbeatTimer) clearInterval(heartbeatTimer);
    heartbeatTimer = setInterval(() => {
      if (sharedWs && sharedWs.readyState === WebSocket.OPEN) {
        sharedWs.send(JSON.stringify({ type: "ping" }));
      }
    }, 20000);
  };

  sharedWs.onmessage = (ev) => {
    try {
      const msg = JSON.parse(ev.data);
      if (msg.type === "pong") return;
      listeners.forEach((fn) => fn(msg));
    } catch {
      // ignore malformed messages
    }
  };

  sharedWs.onclose = () => {
    notifyStatus(false);
    if (heartbeatTimer) {
      clearInterval(heartbeatTimer);
      heartbeatTimer = null;
    }
    sharedWs = null;
    if (listeners.size > 0) {
      scheduleReconnect();
    }
  };

  sharedWs.onerror = () => {
    sharedWs?.close();
  };
}

function scheduleReconnect() {
  if (reconnectTimer) return;
  reconnectTimer = setTimeout(() => {
    reconnectTimer = null;
    retryDelay = Math.min(retryDelay * 2, 15000);
    if (listeners.size > 0) {
      ensureConnected();
    }
  }, retryDelay);
}

export function useCameraEvents(cb: (evt: any) => void) {
  const cbRef = useRef(cb);
  cbRef.current = cb;
  const [connected, setConnected] = useState(isConnected);

  useEffect(() => {
    const wrapped = (evt: any) => cbRef.current(evt);
    listeners.add(wrapped);
    statusListeners.add(setConnected);
    ensureConnected();

    return () => {
      listeners.delete(wrapped);
      statusListeners.delete(setConnected);
      if (listeners.size === 0) {
        if (reconnectTimer) {
          clearTimeout(reconnectTimer);
          reconnectTimer = null;
        }
        if (heartbeatTimer) {
          clearInterval(heartbeatTimer);
          heartbeatTimer = null;
        }
        sharedWs?.close();
        sharedWs = null;
      }
    };
  }, []);

  return { connected };
}
