import { useEffect, useState } from "react";
import {
  Area,
  AreaChart,
  Bar,
  BarChart,
  CartesianGrid,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { analyticsService, cameraService } from "@/services/api";
import type {
  AnalyticsSummary,
  Camera,
  DwellZoneStat,
  OccupancyPoint,
  TrafficPoint,
} from "@/types";

export default function Analytics() {
  const [cameras, setCameras] = useState<Camera[]>([]);
  const [cameraId, setCameraId] = useState<string>("");
  const [days, setDays] = useState<number>(7);
  const [summary, setSummary] = useState<AnalyticsSummary | null>(null);
  const [traffic, setTraffic] = useState<TrafficPoint[]>([]);
  const [occupancy, setOccupancy] = useState<OccupancyPoint[]>([]);
  const [dwell, setDwell] = useState<DwellZoneStat[]>([]);
  const [health, setHealth] = useState<any[]>([]);

  useEffect(() => {
    cameraService.list().then((r) => setCameras(r.data)).catch(() => {});
  }, []);

  useEffect(() => {
    load();
  }, [days, cameraId]);

  async function load() {
    const cid = cameraId || undefined;
    try {
      const [sRes, tRes, oRes, dRes, hRes] = await Promise.all([
        analyticsService.summary(cid),
        analyticsService.traffic({ days, camera_id: cid }),
        analyticsService.occupancy({ days, camera_id: cid }),
        analyticsService.dwellTime({ days: Math.max(days, 7), camera_id: cid }),
        analyticsService.cameraHealth(),
      ]);
      setSummary(sRes.data);
      setTraffic(tRes.data);
      setOccupancy(oRes.data);
      setDwell(dRes.data);
      setHealth(hRes.data);
    } catch {}
  }

  return (
    <div className="space-y-5">
      <div className="flex flex-wrap items-end justify-between gap-3 pt-1">
        <div className="flex flex-wrap items-center gap-3">
          <h1 className="text-2xl sm:text-[28px] font-bold tracking-tight text-text">Analytics &amp; Trends</h1>
          <span className="px-2.5 py-1 rounded-full bg-elevated border border-border text-[11px] font-mono text-secondary">
            Asia/Kolkata (UTC+5:30)
          </span>
        </div>

        <div className="flex flex-wrap items-center gap-2">
          <div className="inline-flex p-1 rounded-full bg-card border border-border">
            {[
              { label: "Today", val: 1 },
              { label: "7 Days", val: 7 },
              { label: "30 Days", val: 30 },
            ].map((opt) => (
              <button
                key={opt.val}
                onClick={() => setDays(opt.val)}
                className={`px-3 py-1 rounded-full text-xs font-medium transition ${
                  days === opt.val ? "bg-ink text-bg font-semibold" : "text-secondary hover:text-text"
                }`}
              >
                {opt.label}
              </button>
            ))}
          </div>
          <select
            value={cameraId}
            onChange={(e) => setCameraId(e.target.value)}
            className="px-3 py-1.5 rounded-full bg-card border border-border text-xs font-medium text-text focus:outline-none focus:border-primary"
          >
            <option value="">All cameras</option>
            {cameras.map((c) => (
              <option key={c.id} value={c.id}>{c.name}</option>
            ))}
          </select>
        </div>
      </div>

      {/* 4 Summary Metrics */}
      <div className="grid grid-cols-2 lg:grid-cols-4 gap-4">
        <Stat label="Today's Entries" value={summary?.today_entries ?? 0} accent="text-primary" />
        <Stat label="Today's Exits" value={summary?.today_exits ?? 0} />
        <Stat label="Est. Occupancy" value={summary?.estimated_occupancy ?? 0} />
        <Stat label="Avg Dwell Time" value={`${Math.round(summary?.average_dwell_time_seconds ?? 0)}s`} accent="text-success" />
      </div>

      {/* 2x2 Architectural Bento Chart Grid */}
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-5">
        <div className="vt-card p-5">
          <div className="flex items-center justify-between mb-4">
            <h3 className="text-sm font-bold text-text">Entries vs Exits</h3>
            <div className="flex items-center gap-3 text-[11px] text-secondary">
              <span className="flex items-center gap-1.5"><span className="w-2 h-2 rounded-full bg-primary" /> Entries</span>
              <span className="flex items-center gap-1.5"><span className="w-2 h-2 rounded-full bg-ink" /> Exits</span>
            </div>
          </div>
          <div className="h-64">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={traffic}>
                <CartesianGrid strokeDasharray="3 3" stroke="#E5E0D6" vertical={false} />
                <XAxis dataKey="hour" stroke="#8A857C" fontSize={11} tickLine={false} axisLine={false} />
                <YAxis stroke="#8A857C" fontSize={11} tickLine={false} axisLine={false} allowDecimals={false} />
                <Tooltip
                  contentStyle={{
                    backgroundColor: "var(--vt-card)",
                    border: "1px solid var(--vt-border)",
                    borderRadius: 12,
                    fontSize: 12,
                  }}
                />
                <Bar dataKey="entries" name="Entries" fill="#E84C1E" radius={[6, 6, 0, 0]} />
                <Bar dataKey="exits" name="Exits" fill="#171614" radius={[6, 6, 0, 0]} />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </div>

        <div className="vt-card p-5">
          <h3 className="text-sm font-bold text-text mb-4">Occupancy Over Time</h3>
          <div className="h-64 flex items-center justify-center">
            {occupancy.length === 0 ? (
              <span className="text-xs text-muted">No crossing history in selected range yet.</span>
            ) : (
              <ResponsiveContainer width="100%" height="100%">
                <AreaChart data={occupancy}>
                  <defs>
                    <linearGradient id="vtOccGrad" x1="0" y1="0" x2="0" y2="1">
                      <stop offset="5%" stopColor="#E84C1E" stopOpacity={0.22} />
                      <stop offset="95%" stopColor="#E84C1E" stopOpacity={0.01} />
                    </linearGradient>
                  </defs>
                  <CartesianGrid strokeDasharray="3 3" stroke="#E5E0D6" vertical={false} />
                  <XAxis dataKey="timestamp" stroke="#8A857C" fontSize={11} tickLine={false} axisLine={false} />
                  <YAxis stroke="#8A857C" fontSize={11} tickLine={false} axisLine={false} allowDecimals={false} />
                  <Tooltip
                    contentStyle={{
                      backgroundColor: "var(--vt-card)",
                      border: "1px solid var(--vt-border)",
                      borderRadius: 12,
                      fontSize: 12,
                    }}
                  />
                  <Area type="monotone" dataKey="estimated_occupancy" stroke="#E84C1E" strokeWidth={2.2} fill="url(#vtOccGrad)" />
                </AreaChart>
              </ResponsiveContainer>
            )}
          </div>
        </div>

        <div className="vt-card p-5">
          <h3 className="text-sm font-bold text-text mb-4">Zone Dwell Time (seconds)</h3>
          <div className="h-60 flex items-center justify-center">
            {dwell.length === 0 ? (
              <span className="text-xs text-muted">No zone visits recorded yet.</span>
            ) : (
              <ResponsiveContainer width="100%" height="100%">
                <BarChart data={dwell} layout="vertical">
                  <CartesianGrid strokeDasharray="3 3" stroke="#E5E0D6" horizontal={false} />
                  <XAxis type="number" stroke="#8A857C" fontSize={11} tickLine={false} axisLine={false} />
                  <YAxis type="category" dataKey="zone_name" stroke="#6E6A63" fontSize={11} width={96} tickLine={false} axisLine={false} />
                  <Tooltip
                    contentStyle={{
                      backgroundColor: "var(--vt-card)",
                      border: "1px solid var(--vt-border)",
                      borderRadius: 12,
                      fontSize: 12,
                    }}
                  />
                  <Bar dataKey="average_dwell_seconds" name="Avg (s)" fill="#E84C1E" radius={[0, 6, 6, 0]} />
                  <Bar dataKey="max_dwell_seconds" name="Max (s)" fill="#15803D" radius={[0, 6, 6, 0]} />
                </BarChart>
              </ResponsiveContainer>
            )}
          </div>
        </div>

        <div className="vt-card p-5 overflow-x-auto">
          <h3 className="text-sm font-bold text-text mb-4">Camera Health Summary</h3>
          {health.length === 0 ? (
            <p className="text-xs text-muted">No cameras configured.</p>
          ) : (
            <table className="w-full text-xs">
              <thead className="text-muted text-[10.5px] font-bold uppercase tracking-wider border-b border-border">
                <tr>
                  <th className="text-left pb-2.5">Camera</th>
                  <th className="text-left pb-2.5">Status</th>
                  <th className="text-right pb-2.5">FPS</th>
                  <th className="text-right pb-2.5">Dropped</th>
                  <th className="text-right pb-2.5">Reconnects</th>
                </tr>
              </thead>
              <tbody>
                {health.map((h) => (
                  <tr key={h.camera_id} className="border-b border-border/60 last:border-none">
                    <td className="py-3 font-semibold text-text">{h.name}</td>
                    <td className="py-3">
                      <span
                        className={`px-2 py-0.5 rounded-full text-[10.5px] font-medium ${
                          h.status === "online" ? "bg-success/10 text-success" : "bg-warning/10 text-warning"
                        }`}
                      >
                        {h.status}
                      </span>
                    </td>
                    <td className="py-3 text-right font-mono tabular-nums">{(h.fps || 0).toFixed(1)}</td>
                    <td className="py-3 text-right font-mono tabular-nums text-secondary">{h.dropped_frames}</td>
                    <td className="py-3 text-right font-mono tabular-nums text-secondary">{h.reconnect_count}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          )}
        </div>
      </div>
    </div>
  );
}

function Stat({ label, value, accent }: { label: string; value: string | number; accent?: string }) {
  return (
    <div className="vt-card px-5 py-4">
      <div className="text-xs font-medium text-secondary">{label}</div>
      <div className={`text-2xl font-bold font-mono tabular-nums tracking-tight mt-1 ${accent || "text-text"}`}>
        {value}
      </div>
    </div>
  );
}
