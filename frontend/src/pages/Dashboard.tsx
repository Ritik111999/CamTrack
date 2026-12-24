import { useEffect, useRef, useState } from "react";
import { Link } from "react-router-dom";
import {
  AlertCircle,
  ArrowDownLeft,
  ArrowRight,
  ArrowUpRight,
  Maximize2,
  Play,
  Radio,
  Square,
  Video,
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
import { alertService, analyticsService, cameraService } from "@/services/api";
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
  const onlineCount = summary?.online_cameras ?? 0;
  const totalCount = summary?.total_cameras ?? cameras.length;
  const activeAlertCount = summary?.active_alerts ?? 0;
  const avgDwell = Math.round(summary?.average_dwell_time_seconds ?? 0);
  const dwellText = avgDwell >= 60 ? `${Math.floor(avgDwell / 60)}m ${avgDwell % 60}s` : `${avgDwell}s`;

  if (loading) {
    return (
      <div className="space-y-5">
        <div className="grid grid-cols-2 sm:grid-cols-4 xl:grid-cols-8 gap-3">
          {Array.from({ length: 8 }).map((_, i) => (
            <div key={i} className="vt-card h-20 animate-pulse" />
          ))}
        </div>
        <div className="grid grid-cols-1 xl:grid-cols-12 gap-5">
          <div className="xl:col-span-8 vt-card h-[440px] animate-pulse" />
          <div className="xl:col-span-4 vt-card h-[440px] animate-pulse" />
        </div>
      </div>
    );
  }

  return (
    <div className="space-y-5">
      {/* Editorial Header */}
      <div className="flex flex-wrap items-end justify-between gap-3 pt-1">
        <div>
          <h1 className="text-2xl sm:text-[28px] font-bold tracking-tight leading-tight text-text">
            Command Overview
          </h1>
          <p className="text-xs sm:text-[13px] text-secondary mt-0.5">
            {onlineCount} active local camera{onlineCount === 1 ? "" : "s"} &middot; Asia/Kolkata
          </p>
        </div>
        <div className="flex items-center gap-2">
          <button
            disabled={busy || cameras.length === 0}
            onClick={startAll}
            className="flex items-center gap-1.5 px-4 py-2 text-xs vt-btn-primary"
          >
            <Play className="w-3.5 h-3.5" /> Start All
          </button>
          <button
            disabled={busy || cameras.length === 0}
            onClick={stopAll}
            className="flex items-center gap-1.5 px-4 py-2 text-xs vt-btn-secondary"
          >
            <Square className="w-3.5 h-3.5" /> Stop All
          </button>
        </div>
      </div>

      {summary?.occupancy_anomaly && (
        <div className="px-4 py-2.5 rounded-2xl bg-warning/10 border border-warning/30 text-warning text-xs font-medium">
          Occupancy anomaly detected: exits exceeded initial occupancy + entries. Showing safe non-negative estimate.
        </div>
      )}

      {/* 8 Crisp Architectural KPI Cards */}
      <div className="grid grid-cols-2 sm:grid-cols-4 xl:grid-cols-8 gap-3">
        <KpiCard label="Currently Visible" value={summary?.visible_people ?? 0} icon={<ArrowUpRight className="w-3.5 h-3.5 text-muted" />} />
        <KpiCard label="Today's Entries" value={summary?.today_entries ?? 0} icon={<ArrowDownLeft className="w-3.5 h-3.5 text-success" />} />
        <KpiCard label="Today's Exits" value={summary?.today_exits ?? 0} icon={<ArrowUpRight className="w-3.5 h-3.5 text-warning" />} />
        <KpiCard label="Est. Occupancy" value={summary?.estimated_occupancy ?? 0} icon={<ArrowUpRight className="w-3.5 h-3.5 text-muted" />} />
        <KpiCard label="Peak Occupancy" value={summary?.peak_occupancy ?? 0} icon={<ArrowUpRight className="w-3.5 h-3.5 text-muted" />} />
        <KpiCard label="Avg Dwell" value={dwellText} icon={<ArrowUpRight className="w-3.5 h-3.5 text-muted" />} />
        <KpiCard label="Online Cameras" value={`${onlineCount} / ${totalCount}`} icon={<ArrowUpRight className="w-3.5 h-3.5 text-success" />} />
        <KpiCard
          label="Active Alerts"
          value={activeAlertCount}
          icon={<AlertCircle className={`w-3.5 h-3.5 ${activeAlertCount > 0 ? "text-primary" : "text-muted"}`} />}
          alert={activeAlertCount > 0}
        />
      </div>

      {/* Asymmetrical 8/4 Bento Grid */}
      {cameras.length === 0 ? (
        <div className="vt-card p-14 text-center border-dashed vt-grid-bg">
          <div className="w-12 h-12 rounded-2xl bg-primary/10 border border-primary/25 flex items-center justify-center mx-auto mb-4">
            <Radio className="w-6 h-6 text-primary" />
          </div>
          <h3 className="text-base font-bold text-text mb-1">No cameras connected</h3>
          <p className="text-xs text-secondary mb-6 max-w-md mx-auto">
            Connect your laptop webcam (index 0) or an RTSP stream to activate local tracking, counting, and zone monitoring.
          </p>
          <div className="flex justify-center gap-2.5">
            <Link to="/cameras" className="vt-btn-primary px-5 py-2 text-xs">
              Add Camera
            </Link>
            <Link to="/video-upload" className="vt-btn-secondary px-5 py-2 text-xs">
              Open Video Lab
            </Link>
          </div>
        </div>
      ) : (
        <div className="grid grid-cols-1 xl:grid-cols-12 gap-5 items-start">
          {/* Left 8 Columns: Cinema Camera Stage + Hourly Flow */}
          <div className="xl:col-span-8 flex flex-col gap-5 min-w-0">
            <div ref={feedRef} className="rounded-[22px] bg-stage border border-border overflow-hidden shadow-card">
              <div className="relative bg-stage aspect-video flex items-center justify-center overflow-hidden">
                {isRunning && selectedId ? (
                  <img
                    key={selectedId}
                    src={cameraService.streamUrl(selectedId)}
                    alt="Live camera feed"
                    className="w-full h-full object-contain"
                  />
                ) : (
                  <div className="text-center text-white/60 text-xs space-y-2 p-6">
                    <Video className="w-8 h-8 mx-auto text-white/35" />
                    <p>Stream {camStatus?.status || "stopped"}. Click Start to resume live tracking.</p>
                  </div>
                )}

                {/* Top-Left Telemetry Pill */}
                <div className="absolute top-3.5 left-3.5 inline-flex items-center gap-2 px-3 py-1.5 rounded-full bg-black/70 backdrop-blur-md border border-white/10 text-[11px] font-mono text-white/95">
                  <span className={`w-2 h-2 rounded-full ${camStatus?.status === "online" ? "bg-primary animate-pulse" : "bg-warning"}`} />
                  <span>{camStatus?.status === "online" ? "LIVE" : (camStatus?.status || "STOPPED").toUpperCase()}</span>
                  <span className="text-white/40">&middot;</span>
                  <span>{cameras.find((c) => c.id === selectedId)?.name || "Camera"}</span>
                  {camStatus?.resolution && (
                    <>
                      <span className="text-white/40 hidden sm:inline">&middot;</span>
                      <span className="hidden sm:inline text-white/75">{camStatus.resolution}</span>
                    </>
                  )}
                  <span className="text-white/40 hidden sm:inline">&middot;</span>
                  <span className="hidden sm:inline">{(camStatus?.fps ?? 0).toFixed(1)} FPS</span>
                  <span className="text-white/40 hidden md:inline">&middot;</span>
                  <span className="hidden md:inline text-white/75">{Math.round(camStatus?.inference_latency_ms ?? 0)}ms</span>
                </div>

                {camStatus?.stale && isRunning && (
                  <span className="absolute top-3.5 right-3.5 bg-warning text-white text-[10px] font-mono font-bold px-2.5 py-1 rounded-full">
                    STALE
                  </span>
                )}

                {/* Floating Bottom Control Pill */}
                <div className="absolute bottom-3.5 left-1/2 -translate-x-1/2 inline-flex items-center gap-1.5 p-1.5 rounded-2xl bg-card/95 backdrop-blur-md border border-border shadow-float max-w-[95%]">
                  <select
                    value={selectedId}
                    onChange={(e) => setSelectedId(e.target.value)}
                    className="px-2.5 py-1.5 rounded-xl bg-bg border border-border text-xs font-medium text-text focus:outline-none max-w-[140px]"
                  >
                    {cameras.map((c) => (
                      <option key={c.id} value={c.id}>
                        {c.name}
                      </option>
                    ))}
                  </select>
                  <Link
                    to="/live"
                    className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-xl bg-ink text-bg text-xs font-semibold hover:opacity-90 transition whitespace-nowrap"
                  >
                    Open Live Console
                    <ArrowRight className="w-3.5 h-3.5" />
                  </Link>
                  <button
                    onClick={() => toggleCamera(selectedId, isRunning)}
                    className="inline-flex items-center gap-1 px-3 py-1.5 rounded-xl bg-bg border border-border text-xs font-medium text-text hover:bg-elevated transition whitespace-nowrap"
                  >
                    {isRunning ? <Square className="w-3 h-3 text-danger" /> : <Play className="w-3 h-3 text-success" />}
                    {isRunning ? "Pause" : "Start"}
                  </button>
                  <button
                    onClick={() => feedRef.current?.requestFullscreen?.()}
                    className="p-1.5 rounded-xl bg-bg border border-border text-secondary hover:text-text hover:bg-elevated transition"
                    title="Fullscreen"
                  >
                    <Maximize2 className="w-3.5 h-3.5" />
                  </button>
                </div>
              </div>

              {/* Quick Overlay Strip */}
              <div className="px-4 py-2.5 bg-card border-t border-border flex flex-wrap items-center justify-between gap-2 text-[11px]">
                <div className="flex items-center gap-4 font-mono tabular-nums text-secondary">
                  <span>VIS <strong className="text-text">{camStatus?.visible_people ?? 0}</strong></span>
                  <span>IN <strong className="text-success">{camStatus?.entries ?? 0}</strong></span>
                  <span>OUT <strong className="text-warning">{camStatus?.exits ?? 0}</strong></span>
                </div>
                <div className="flex flex-wrap gap-1.5">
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
                      className={`px-2.5 py-1 rounded-full text-[11px] font-medium border transition ${
                        overlays[k]
                          ? "bg-primary/10 text-primary border-primary/35 font-semibold"
                          : "bg-bg text-secondary border-border hover:text-text"
                      }`}
                    >
                      {label}
                    </button>
                  ))}
                </div>
              </div>
            </div>

            {/* Hourly Flow Chart */}
            <div className="vt-card p-5">
              <div className="flex items-center justify-between mb-4">
                <h3 className="text-sm font-bold tracking-tight text-text">
                  Hourly Flow &middot; Entries vs Exits
                </h3>
                <div className="flex items-center gap-4 text-[11px] font-medium text-secondary">
                  <span className="flex items-center gap-1.5">
                    <span className="w-2.5 h-2.5 rounded-full bg-primary" /> Entries
                  </span>
                  <span className="flex items-center gap-1.5">
                    <span className="w-2.5 h-0.5 border-t-2 border-dashed border-ink" /> Exits
                  </span>
                </div>
              </div>
              <div className="h-56">
                <ResponsiveContainer width="100%" height="100%">
                  <AreaChart data={traffic}>
                    <defs>
                      <linearGradient id="vtEntryGrad" x1="0" y1="0" x2="0" y2="1">
                        <stop offset="5%" stopColor="#E84C1E" stopOpacity={0.22} />
                        <stop offset="95%" stopColor="#E84C1E" stopOpacity={0.01} />
                      </linearGradient>
                    </defs>
                    <CartesianGrid strokeDasharray="3 3" stroke="#E5E0D6" vertical={false} />
                    <XAxis dataKey="hour" stroke="#8A857C" fontSize={11} tickLine={false} axisLine={false} />
                    <YAxis stroke="#8A857C" fontSize={11} tickLine={false} axisLine={false} allowDecimals={false} />
                    <Tooltip
                      contentStyle={{
                        backgroundColor: "var(--vt-card)",
                        border: "1px solid var(--vt-border)",
                        borderRadius: 12,
                        fontSize: 12,
                        color: "var(--vt-text)",
                        boxShadow: "0 6px 20px rgba(23,22,20,0.08)",
                      }}
                    />
                    <Area
                      type="monotone"
                      dataKey="entries"
                      name="Entries"
                      stroke="#E84C1E"
                      strokeWidth={2.2}
                      fill="url(#vtEntryGrad)"
                    />
                    <Area
                      type="monotone"
                      dataKey="exits"
                      name="Exits"
                      stroke="#171614"
                      strokeWidth={1.8}
                      strokeDasharray="5 4"
                      fill="transparent"
                    />
                  </AreaChart>
                </ResponsiveContainer>
              </div>
            </div>
          </div>

          {/* Right 4 Columns: Stacked White Intelligence Cards */}
          <div className="xl:col-span-4 flex flex-col gap-5 min-w-0">
            <div className="vt-card p-5 space-y-3">
              <div className="flex items-center justify-between">
                <h3 className="text-sm font-bold tracking-tight text-text">Zone &amp; Camera Status</h3>
                <Link to="/zones-lines" className="text-[11px] font-semibold text-primary hover:underline">
                  Configure →
                </Link>
              </div>
              <div className="space-y-3">
                {cameras.slice(0, 4).map((c) => {
                  const isOn = c.id === selectedId ? camStatus?.status === "online" : c.status === "online";
                  return (
                    <div key={c.id} className="space-y-1.5">
                      <div className="flex items-center justify-between text-xs">
                        <span className="font-medium text-text truncate">{c.name}</span>
                        <span className={`font-mono text-[11px] font-semibold ${isOn ? "text-success" : "text-muted"}`}>
                          {isOn ? "ONLINE" : c.status.toUpperCase()}
                        </span>
                      </div>
                      <div className="h-2 rounded-full bg-elevated overflow-hidden">
                        <div
                          className={`h-full rounded-full transition-all ${isOn ? "bg-success" : "bg-warning/60"}`}
                          style={{ width: isOn ? "100%" : "22%" }}
                        />
                      </div>
                    </div>
                  );
                })}
              </div>
            </div>

            <div className="vt-card p-5 flex flex-col min-h-[220px]">
              <div className="flex items-center justify-between mb-3">
                <h3 className="text-sm font-bold tracking-tight text-text">Live Activity</h3>
                <span className="text-[11px] font-mono text-muted">{activities.length}</span>
              </div>
              {activities.length === 0 ? (
                <div className="flex-1 flex items-center justify-center text-xs text-secondary border border-dashed border-border rounded-xl p-5 text-center bg-bg/50">
                  No line or zone events yet in this session.
                </div>
              ) : (
                <div className="space-y-2 max-h-60 overflow-y-auto pr-1">
                  {activities.map((a) => (
                    <div
                      key={a.id}
                      className="flex items-center justify-between text-xs py-1.5 border-b border-border/60 last:border-none"
                    >
                      <span className="flex items-center gap-2 truncate pr-2 text-text">
                        <span
                          className={`w-2 h-2 rounded-full shrink-0 ${
                            a.type === "entry_event"
                              ? "bg-success"
                              : a.type === "exit_event"
                              ? "bg-warning"
                              : a.type === "alert"
                              ? "bg-primary"
                              : "bg-ink"
                          }`}
                        />
                        <span className="truncate">{a.message}</span>
                      </span>
                      <span className="text-[11px] text-muted font-mono shrink-0">{a.time}</span>
                    </div>
                  ))}
                </div>
              )}
            </div>

            <div className="vt-card p-5 flex flex-col min-h-[180px]">
              <div className="flex items-center justify-between mb-3">
                <h3 className="text-sm font-bold tracking-tight text-text">Recent Alerts</h3>
                <Link to="/alerts" className="text-[11px] font-semibold text-primary hover:underline">
                  Manage →
                </Link>
              </div>
              {alerts.length === 0 ? (
                <div className="flex-1 flex items-center justify-center text-xs text-secondary border border-dashed border-border rounded-xl p-4 text-center bg-bg/50">
                  All systems nominal.
                </div>
              ) : (
                <div className="space-y-2 max-h-52 overflow-y-auto pr-1">
                  {alerts.map((al) => (
                    <div
                      key={al.id}
                      className="text-xs px-3 py-2.5 rounded-xl bg-bg border border-border flex items-start gap-2.5"
                    >
                      <span className={`w-2 h-2 rounded-full mt-1 shrink-0 ${al.severity === "critical" ? "bg-danger" : "bg-warning"}`} />
                      <div className="min-w-0">
                        <div className="font-medium text-text truncate">{al.message}</div>
                        <div className="text-[10px] font-mono text-muted mt-0.5">
                          {new Date(al.triggered_at).toLocaleString()}
                        </div>
                      </div>
                    </div>
                  ))}
                </div>
              )}
            </div>
          </div>
        </div>
      )}
    </div>
  );
}

function KpiCard({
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
    <div
      className={`vt-card px-4 py-3.5 flex flex-col justify-between gap-2 ${
        alert ? "border-primary/40 bg-primary/[0.03]" : ""
      }`}
    >
      <div className="text-[11px] font-medium text-secondary truncate">{label}</div>
      <div className="flex items-center justify-between gap-1">
        <span className={`text-xl font-bold font-mono tabular-nums tracking-tight ${alert ? "text-primary" : "text-text"}`}>
          {value}
        </span>
        <span className="w-6 h-6 rounded-full bg-bg border border-border flex items-center justify-center shrink-0">
          {icon}
        </span>
      </div>
    </div>
  );
}
