import { useEffect, useRef, useState } from "react";
import { Link } from "react-router-dom";
import {
  Activity,
  AlertCircle,
  ArrowDownLeft,
  ArrowRight,
  ArrowUpRight,
  Clock,
  Maximize2,
  Play,
  Radio,
  Square,
  TrendingUp,
  Users,
  Video,
  Wifi,
} from "lucide-react";
import {
  Area,
  AreaChart,
  CartesianGrid,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { toast } from "sonner";
import {
  alertService,
  analyticsService,
  cameraService,
} from "@/services/api";
import { useCameraEvents } from "@/hooks/useCameraEvents";
import type {
  Alert,
  AnalyticsSummary,
  Camera,
  CameraStatus,
  OverlayConfig,
  TrafficPoint,
} from "@/types";

type ActivityItem = {
  id: string;
  type: string;
  message: string;
  time: string;
};

export default function Dashboard() {
  const [cameras, setCameras] = useState<Camera[]>([]);
  const [selectedId, setSelectedId] = useState<string>("");
  const [camStatus, setCamStatus] = useState<CameraStatus | null>(null);
  const [summary, setSummary] = useState<AnalyticsSummary | null>(null);
  const [traffic, setTraffic] = useState<TrafficPoint[]>([]);
  const [alerts, setAlerts] = useState<Alert[]>([]);
  const [activities, setActivities] = useState<ActivityItem[]>([]);
  const [overlays, setOverlays] = useState<OverlayConfig>({
    show_boxes: true,
    show_ids: true,
    show_confidence: true,
    show_trails: true,
    show_dwell: true,
    show_zones: true,
    show_lines: true,
    show_heatmap: false,
    privacy_blur: false,
  });
  const [loading, setLoading] = useState(true);
  const [busy, setBusy] = useState(false);
  const feedRef = useRef<HTMLDivElement>(null);

  useCameraEvents((evt) => {
    const t = new Date().toLocaleTimeString([], { hour12: false });
    if (evt.type === "detection_update" && evt.camera_id === selectedId) {
      setCamStatus((prev) =>
        prev
          ? {
              ...prev,
              status: "online",
              visible_people: evt.data.visible_people ?? prev.visible_people,
              entries: evt.data.entries ?? prev.entries,
              exits: evt.data.exits ?? prev.exits,
              fps: evt.data.fps ?? prev.fps,
              inference_latency_ms: evt.data.inference_latency_ms ?? prev.inference_latency_ms,
              resolution: evt.data.resolution || prev.resolution,
              stale: false,
            }
          : prev
      );
    } else if (evt.type === "entry_event" || evt.type === "exit_event") {
      const label = evt.type === "entry_event" ? "ENTRY" : "EXIT";
      setActivities((prev) => [
        {
          id: `${Date.now()}-${Math.random()}`,
          type: evt.type,
          message: `${label} #${evt.data.track_id} · ${evt.data.line_name || "Line"}`,
          time: t,
        },
        ...prev.slice(0, 19),
      ]);
      loadMetrics();
    } else if (evt.type === "zone_enter" || evt.type === "zone_exit") {
      setActivities((prev) => [
        {
          id: `${Date.now()}-${Math.random()}`,
          type: evt.type,
          message: `#${evt.data.track_id} ${evt.type === "zone_enter" ? "entered" : "exited"} ${evt.data.zone_name}`,
          time: t,
        },
        ...prev.slice(0, 19),
      ]);
    } else if (evt.type === "alert_created") {
      setActivities((prev) => [
        {
          id: `${Date.now()}-${Math.random()}`,
          type: "alert",
          message: evt.data.message || "Alert triggered",
          time: t,
        },
        ...prev.slice(0, 19),
      ]);
      alertService.list({ status: "active" }).then((r) => setAlerts(r.data.slice(0, 6))).catch(() => {});
    }
  });

  useEffect(() => {
    loadAll();
    const iv = setInterval(loadMetrics, 5000);
    return () => clearInterval(iv);
  }, []);

  useEffect(() => {
    if (!selectedId) return;
    cameraService.status(selectedId).then((r) => setCamStatus(r.data)).catch(() => {});
    cameraService.getOverlays(selectedId).then((r) => setOverlays(r.data)).catch(() => {});
  }, [selectedId]);

  async function loadAll() {
    try {
      const [cRes, sRes, tRes, aRes] = await Promise.all([
        cameraService.list(),
        analyticsService.summary(),
        analyticsService.traffic({ days: 1 }),
        alertService.list({ status: "active" }),
      ]);
      setCameras(cRes.data);
      setSummary(sRes.data);
      setTraffic(tRes.data);
      setAlerts(aRes.data.slice(0, 6));
      if (!selectedId && cRes.data.length > 0) {
        const online = cRes.data.find((c) => c.status === "online");
        setSelectedId((online || cRes.data[0]).id);
      }
    } catch {
      // handled gracefully
    } finally {
      setLoading(false);
    }
  }

  async function loadMetrics() {
    try {
      const [sRes, tRes, aRes] = await Promise.all([
        analyticsService.summary(),
        analyticsService.traffic({ days: 1 }),
        alertService.list({ status: "active" }),
      ]);
      setSummary(sRes.data);
      setTraffic(tRes.data);
      setAlerts(aRes.data.slice(0, 6));
      if (selectedId) {
        const st = await cameraService.status(selectedId);
        setCamStatus(st.data);
      }
    } catch {}
  }

  async function startAll() {
    setBusy(true);
    try {
      for (const c of cameras.filter((x) => x.enabled)) {
        await cameraService.start(c.id);
      }
      toast.success("Started enabled cameras");
      await loadAll();
    } catch (e: any) {
      toast.error(e.response?.data?.detail || "Failed to start cameras");
    } finally {
      setBusy(false);
    }
  }

  async function stopAll() {
    setBusy(true);
    try {
      for (const c of cameras) {
        await cameraService.stop(c.id);
      }
      toast.success("Stopped all cameras");
      await loadAll();
    } catch {
      toast.error("Failed to stop cameras");
    } finally {
      setBusy(false);
    }
  }

  async function toggleCamera(id: string, running: boolean) {
    try {
      if (running) {
        await cameraService.stop(id);
        toast.success("Camera stopped");
      } else {
        await cameraService.start(id);
        toast.success("Camera started");
      }
      await loadAll();
      const st = await cameraService.status(id);
      setCamStatus(st.data);
    } catch (e: any) {
      toast.error(e.response?.data?.detail || "Action failed");
    }
  }

  async function toggleOverlay(key: keyof OverlayConfig) {
    if (!selectedId) return;
    const next = { ...overlays, [key]: !overlays[key] };
    setOverlays(next);
    try {
      await cameraService.setOverlays(selectedId, { [key]: next[key] });
    } catch {
      toast.error("Start the camera to toggle live overlays");
    }
  }

  const isRunning = camStatus?.status === "online" || camStatus?.status === "connecting";

  if (loading) {
    return (
      <div className="space-y-4">
        <div className="vt-card h-20 animate-pulse" />
        <div className="grid grid-cols-1 xl:grid-cols-12 gap-4">
          <div className="xl:col-span-8 vt-card h-[420px] animate-pulse" />
          <div className="xl:col-span-4 vt-card h-[420px] animate-pulse" />
        </div>
      </div>
    );
  }

  return (
    <div className="space-y-4">
      {/* Unified Command Header + Global Controls */}
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div>
          <div className="text-[10px] font-mono uppercase tracking-widest text-primary">
            Operations Summary
          </div>
          <h2 className="text-xl font-semibold tracking-tight">Command Overview</h2>
        </div>
        <div className="flex items-center gap-2">
          <button
            disabled={busy || cameras.length === 0}
            onClick={startAll}
            className="flex items-center gap-1.5 px-3 py-1.5 rounded-lg text-xs font-medium bg-primary text-zinc-950 hover:bg-teal-400 disabled:opacity-40 transition"
          >
            <Play className="w-3.5 h-3.5" /> Start All
          </button>
          <button
            disabled={busy || cameras.length === 0}
            onClick={stopAll}
            className="flex items-center gap-1.5 px-3 py-1.5 rounded-lg text-xs font-medium bg-card border border-border text-secondary hover:text-rose-400 hover:border-danger/40 disabled:opacity-40 transition"
          >
            <Square className="w-3.5 h-3.5" /> Stop All
          </button>
        </div>
      </div>

      {summary?.occupancy_anomaly && (
        <div className="px-3.5 py-2.5 rounded-xl bg-warning/10 border border-warning/30 text-amber-300 text-xs">
          Occupancy anomaly detected: exits exceeded initial occupancy + entries. Showing non-negative estimate.
        </div>
      )}

      {/* Sleek Single-Strip Metric Ticker */}
      <div className="vt-card grid grid-cols-2 sm:grid-cols-4 xl:grid-cols-8 divide-y sm:divide-y-0 divide-x divide-border overflow-hidden">
        <MetricCell label="Visible" value={summary?.visible_people ?? 0} icon={<Users className="w-3.5 h-3.5 text-primary" />} />
        <MetricCell label="Entries" value={summary?.today_entries ?? 0} icon={<ArrowDownLeft className="w-3.5 h-3.5 text-success" />} />
        <MetricCell label="Exits" value={summary?.today_exits ?? 0} icon={<ArrowUpRight className="w-3.5 h-3.5 text-warning" />} />
        <MetricCell label="Occupancy" value={summary?.estimated_occupancy ?? 0} icon={<Activity className="w-3.5 h-3.5 text-teal-300" />} />
        <MetricCell label="Peak" value={summary?.peak_occupancy ?? 0} icon={<TrendingUp className="w-3.5 h-3.5 text-amber-300" />} />
        <MetricCell label="Avg Dwell" value={`${Math.round(summary?.average_dwell_time_seconds ?? 0)}s`} icon={<Clock className="w-3.5 h-3.5 text-secondary" />} />
        <MetricCell
          label="Cameras"
          value={`${summary?.online_cameras ?? 0}/${summary?.total_cameras ?? cameras.length}`}
          icon={<Wifi className="w-3.5 h-3.5 text-primary" />}
        />
        <MetricCell
          label="Alerts"
          value={summary?.active_alerts ?? 0}
          icon={<AlertCircle className={`w-3.5 h-3.5 ${(summary?.active_alerts ?? 0) > 0 ? "text-danger" : "text-muted"}`} />}
          alert={(summary?.active_alerts ?? 0) > 0}
        />
      </div>

      {/* Asymmetric Bento Workspace */}
      {cameras.length === 0 ? (
        <div className="vt-card p-12 text-center border-dashed vt-grid-bg">
          <div className="w-12 h-12 rounded-2xl bg-primary/10 border border-primary/30 flex items-center justify-center mx-auto mb-4">
            <Radio className="w-6 h-6 text-primary" />
          </div>
          <h3 className="text-base font-semibold mb-1">No cameras connected</h3>
          <p className="text-xs text-secondary mb-6 max-w-md mx-auto">
            Connect your laptop webcam (index 0) or an RTSP stream to activate local tracking, counting, and zone monitoring.
          </p>
          <div className="flex justify-center gap-2.5">
            <Link to="/cameras" className="bg-primary text-zinc-950 font-semibold px-4 py-2 rounded-lg hover:bg-teal-400 text-xs transition">
              Add Camera
            </Link>
            <Link to="/video-upload" className="bg-elevated border border-border text-text px-4 py-2 rounded-lg hover:border-primary/40 text-xs transition">
              Open Video Lab
            </Link>
          </div>
        </div>
      ) : (
        <div className="grid grid-cols-1 xl:grid-cols-12 gap-4">
          {/* Hero Live Stage (8 cols) */}
          <div ref={feedRef} className="xl:col-span-8 vt-card overflow-hidden flex flex-col">
            <div className="px-3.5 py-2.5 border-b border-border bg-sidebar flex flex-wrap items-center justify-between gap-2">
              <div className="flex items-center gap-2.5">
                <select
                  value={selectedId}
                  onChange={(e) => setSelectedId(e.target.value)}
                  className="px-2.5 py-1 rounded-lg bg-bg border border-border text-xs font-medium text-text focus:outline-none focus:border-primary"
                >
                  {cameras.map((c) => (
                    <option key={c.id} value={c.id}>
                      {c.name} · {c.camera_type}
                    </option>
                  ))}
                </select>
                <span
                  className={`text-[10px] font-mono uppercase font-semibold px-2 py-0.5 rounded-full border ${
                    camStatus?.status === "online"
                      ? "bg-primary/10 text-teal-400 border-primary/30"
                      : camStatus?.status === "connecting" || camStatus?.status === "reconnecting"
                      ? "bg-warning/10 text-amber-400 border-warning/30"
                      : "bg-danger/10 text-rose-400 border-danger/30"
                  }`}
                >
                  {camStatus?.status || "stopped"}
                </span>
              </div>

              <div className="flex items-center gap-1.5">
                <button
                  onClick={() => toggleCamera(selectedId, isRunning)}
                  className={`flex items-center gap-1 px-2.5 py-1 rounded-lg text-[11px] font-medium border transition ${
                    isRunning
                      ? "bg-danger/10 text-rose-400 border-danger/30 hover:bg-danger/20"
                      : "bg-primary/15 text-primary border-primary/30 hover:bg-primary/25"
                  }`}
                >
                  {isRunning ? <Square className="w-3 h-3" /> : <Play className="w-3 h-3" />}
                  {isRunning ? "Stop" : "Start"}
                </button>
                <button
                  onClick={() => feedRef.current?.requestFullscreen?.()}
                  className="p-1.5 rounded-lg bg-bg border border-border text-secondary hover:text-text transition"
                  title="Fullscreen"
                >
                  <Maximize2 className="w-3.5 h-3.5" />
                </button>
                <Link
                  to="/live"
                  className="flex items-center gap-1 px-2.5 py-1 rounded-lg text-[11px] font-medium bg-elevated border border-border text-text hover:border-primary/50 transition"
                >
                  Console <ArrowRight className="w-3 h-3 text-primary" />
                </Link>
              </div>
            </div>

            <div className="relative bg-[#050507] aspect-video flex items-center justify-center overflow-hidden">
              {isRunning && selectedId ? (
                <>
                  <img
                    key={selectedId}
                    src={cameraService.streamUrl(selectedId)}
                    alt="Live camera feed"
                    className="w-full h-full object-contain"
                  />
                  {camStatus?.stale && (
                    <span className="absolute top-3 right-3 bg-warning text-zinc-950 text-[10px] font-mono font-bold px-2 py-0.5 rounded">
                      STALE
                    </span>
                  )}
                </>
              ) : (
                <div className="text-center text-secondary text-xs space-y-2 p-6">
                  <Video className="w-8 h-8 mx-auto text-muted" />
                  <p>Stream {camStatus?.status || "stopped"}. Click Start to resume live tracking.</p>
                </div>
              )}
            </div>

            <div className="px-3.5 py-2 border-t border-border bg-sidebar flex flex-wrap items-center justify-between gap-2 text-[11px]">
              <div className="flex flex-wrap gap-4 font-mono tabular-nums text-secondary">
                <span>VIS <strong className="text-text">{camStatus?.visible_people ?? 0}</strong></span>
                <span>RES <strong className="text-text">{camStatus?.resolution || "—"}</strong></span>
                <span>FPS <strong className="text-text">{(camStatus?.fps ?? 0).toFixed(1)}</strong></span>
                <span>LAT <strong className="text-text">{Math.round(camStatus?.inference_latency_ms ?? 0)}ms</strong></span>
              </div>
              <div className="flex flex-wrap gap-1">
                {([
                  ["show_boxes", "Boxes"],
                  ["show_ids", "IDs"],
                  ["show_trails", "Trails"],
                  ["show_zones", "Zones"],
                  ["show_lines", "Lines"],
                  ["show_heatmap", "Heat"],
                  ["privacy_blur", "Blur"],
                ] as Array<[keyof OverlayConfig, string]>).map(([k, label]) => (
                  <button
                    key={k}
                    onClick={() => toggleOverlay(k)}
                    className={`px-2 py-0.5 rounded-md text-[10px] font-medium border transition ${
                      overlays[k]
                        ? "bg-primary/15 text-primary border-primary/40"
                        : "bg-bg text-muted border-border hover:text-text"
                    }`}
                  >
                    {label}
                  </button>
                ))}
              </div>
            </div>
          </div>

          {/* Right Intelligence Rail (4 cols) */}
          <div className="xl:col-span-4 flex flex-col gap-4">
            <div className="vt-card p-4 flex-1 flex flex-col min-h-[200px]">
              <div className="flex items-center justify-between mb-3">
                <h3 className="text-xs font-mono uppercase tracking-wider text-secondary">Live Activity</h3>
                <span className="text-[10px] font-mono text-muted">{activities.length}</span>
              </div>
              {activities.length === 0 ? (
                <div className="flex-1 flex items-center justify-center text-xs text-muted border border-dashed border-border rounded-lg p-4 text-center">
                  No line or zone events yet in this session.
                </div>
              ) : (
                <div className="space-y-1.5 max-h-52 overflow-y-auto pr-1">
                  {activities.map((a) => (
                    <div
                      key={a.id}
                      className="flex items-center justify-between text-[11px] px-2.5 py-2 rounded-lg bg-bg border border-border"
                    >
                      <span className="truncate pr-2 text-text">{a.message}</span>
                      <span className="text-muted font-mono shrink-0">{a.time}</span>
                    </div>
                  ))}
                </div>
              )}
            </div>

            <div className="vt-card p-4 flex-1 flex flex-col min-h-[190px]">
              <div className="flex items-center justify-between mb-3">
                <h3 className="text-xs font-mono uppercase tracking-wider text-secondary">Recent Alerts</h3>
                <Link to="/alerts" className="text-[11px] text-primary hover:underline">
                  Manage →
                </Link>
              </div>
              {alerts.length === 0 ? (
                <div className="flex-1 flex items-center justify-center text-xs text-muted border border-dashed border-border rounded-lg p-4 text-center">
                  All systems nominal.
                </div>
              ) : (
                <div className="space-y-1.5 max-h-48 overflow-y-auto pr-1">
                  {alerts.map((al) => (
                    <div
                      key={al.id}
                      className="text-[11px] px-2.5 py-2 rounded-lg bg-danger/10 border border-danger/25"
                    >
                      <div className="font-medium text-rose-200 truncate">{al.message}</div>
                      <div className="text-[10px] font-mono text-muted mt-0.5">
                        {new Date(al.triggered_at).toLocaleString()}
                      </div>
                    </div>
                  ))}
                </div>
              )}
            </div>
          </div>
        </div>
      )}

      {/* Full-Width Traffic Trend Card */}
      <div className="vt-card p-4">
        <div className="flex items-center justify-between mb-3">
          <h3 className="text-xs font-mono uppercase tracking-wider text-secondary">
            Hourly Flow · Entries vs Exits
          </h3>
          <div className="flex items-center gap-4 text-[10px] font-mono text-secondary">
            <span className="flex items-center gap-1.5"><span className="w-2 h-2 rounded-full bg-primary" />Entries</span>
            <span className="flex items-center gap-1.5"><span className="w-2 h-2 rounded-full bg-warning" />Exits</span>
          </div>
        </div>
        <div className="h-56">
          <ResponsiveContainer width="100%" height="100%">
            <AreaChart data={traffic}>
              <CartesianGrid strokeDasharray="3 3" stroke="#232329" vertical={false} />
              <XAxis dataKey="hour" stroke="#71717A" fontSize={11} tickLine={false} axisLine={false} />
              <YAxis stroke="#71717A" fontSize={11} tickLine={false} axisLine={false} allowDecimals={false} />
              <Tooltip
                contentStyle={{
                  backgroundColor: "#141418",
                  border: "1px solid #232329",
                  borderRadius: 10,
                  fontSize: 12,
                  color: "#F4F4F5",
                }}
              />
              <Area type="monotone" dataKey="entries" name="Entries" stroke="#14B8A6" strokeWidth={2} fill="#14B8A6" fillOpacity={0.14} />
              <Area type="monotone" dataKey="exits" name="Exits" stroke="#F59E0B" strokeWidth={2} fill="#F59E0B" fillOpacity={0.12} />
            </AreaChart>
          </ResponsiveContainer>
        </div>
      </div>
    </div>
  );
}

function MetricCell({
  label,
  value,
  icon,
  alert,
}: {
  label: string;
  value: string | number;
  icon: React.ReactNode;
  alert?: boolean;
}) {
  return (
    <div className={`px-3.5 py-3 flex flex-col gap-1 ${alert ? "bg-danger/5" : ""}`}>
      <div className="flex items-center justify-between">
        <span className="text-[10px] font-mono uppercase tracking-wider text-muted">{label}</span>
        {icon}
      </div>
      <div className={`text-xl font-semibold font-mono tabular-nums tracking-tight ${alert ? "text-rose-400" : "text-text"}`}>
        {value}
      </div>
    </div>
  );
}
