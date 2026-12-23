import { useEffect, useState } from "react";
import {
  Bar,
  BarChart,
  CartesianGrid,
  Line,
  LineChart,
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
  const [days, setDays] = useState<number>(1);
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
    <div className="space-y-6">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div>
          <h2 className="text-lg font-semibold tracking-tight">Analytics & Trends</h2>
          <p className="text-xs text-secondary">Real historical traffic, occupancy, dwell times, and camera uptime</p>
        </div>
        <div className="flex gap-2">
          <select
            value={days}
            onChange={(e) => setDays(Number(e.target.value))}
            className="px-3 py-1.5 rounded-lg bg-sidebar border border-border text-sm text-text"
          >
            <option value={1}>Today</option>
            <option value={7}>Last 7 days</option>
            <option value={30}>Last 30 days</option>
          </select>
          <select
            value={cameraId}
            onChange={(e) => setCameraId(e.target.value)}
            className="px-3 py-1.5 rounded-lg bg-sidebar border border-border text-sm text-text"
          >
            <option value="">All cameras</option>
            {cameras.map((c) => (
              <option key={c.id} value={c.id}>{c.name}</option>
            ))}
          </select>
        </div>
      </div>

      <div className="grid grid-cols-2 lg:grid-cols-4 gap-4">
        <Stat label="Today's Entries" value={summary?.today_entries ?? 0} />
        <Stat label="Today's Exits" value={summary?.today_exits ?? 0} />
        <Stat label="Estimated Occupancy" value={summary?.estimated_occupancy ?? 0} />
        <Stat label="Avg Dwell Time" value={`${Math.round(summary?.average_dwell_time_seconds ?? 0)}s`} />
      </div>

      <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
        <div className="vt-card p-4">
          <h3 className="text-sm font-semibold mb-3">Entries vs Exits</h3>
          <div className="h-64">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={traffic}>
                <CartesianGrid strokeDasharray="3 3" stroke="#232329" />
                <XAxis dataKey="hour" stroke="#A1A1AA" fontSize={11} />
                <YAxis stroke="#A1A1AA" fontSize={11} allowDecimals={false} />
                <Tooltip contentStyle={{ backgroundColor: "#141418", border: "1px solid #232329", borderRadius: 8, fontSize: 12 }} />
                <Bar dataKey="entries" name="Entries" fill="#22C55E" radius={[4, 4, 0, 0]} />
                <Bar dataKey="exits" name="Exits" fill="#F59E0B" radius={[4, 4, 0, 0]} />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </div>

        <div className="vt-card p-4">
          <h3 className="text-sm font-semibold mb-3">Occupancy Over Time</h3>
          <div className="h-64 flex items-center justify-center">
            {occupancy.length === 0 ? (
              <span className="text-xs text-secondary">No crossing history in selected range yet.</span>
            ) : (
              <ResponsiveContainer width="100%" height="100%">
                <LineChart data={occupancy}>
                  <CartesianGrid strokeDasharray="3 3" stroke="#232329" />
                  <XAxis dataKey="timestamp" stroke="#A1A1AA" fontSize={11} />
                  <YAxis stroke="#A1A1AA" fontSize={11} allowDecimals={false} />
                  <Tooltip contentStyle={{ backgroundColor: "#141418", border: "1px solid #232329", borderRadius: 8, fontSize: 12 }} />
                  <Line type="monotone" dataKey="estimated_occupancy" stroke="#14B8A6" strokeWidth={2} dot={false} />
                </LineChart>
              </ResponsiveContainer>
            )}
          </div>
        </div>
      </div>

      <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
        <div className="vt-card p-4">
          <h3 className="text-sm font-semibold mb-3">Zone Dwell Time (seconds)</h3>
          <div className="h-60 flex items-center justify-center">
            {dwell.length === 0 ? (
              <span className="text-xs text-secondary">No zone visits recorded yet.</span>
            ) : (
              <ResponsiveContainer width="100%" height="100%">
                <BarChart data={dwell}>
                  <CartesianGrid strokeDasharray="3 3" stroke="#232329" />
                  <XAxis dataKey="zone_name" stroke="#A1A1AA" fontSize={11} />
                  <YAxis stroke="#A1A1AA" fontSize={11} />
                  <Tooltip contentStyle={{ backgroundColor: "#141418", border: "1px solid #232329", borderRadius: 8, fontSize: 12 }} />
                  <Bar dataKey="average_dwell_seconds" name="Avg (s)" fill="#14B8A6" radius={[4, 4, 0, 0]} />
                  <Bar dataKey="max_dwell_seconds" name="Max (s)" fill="#8B5CF6" radius={[4, 4, 0, 0]} />
                </BarChart>
              </ResponsiveContainer>
            )}
          </div>
        </div>

        <div className="vt-card p-4 overflow-x-auto">
          <h3 className="text-sm font-semibold mb-3">Camera Health Summary</h3>
          {health.length === 0 ? (
            <p className="text-xs text-secondary">No cameras configured.</p>
          ) : (
            <table className="w-full text-xs">
              <thead className="text-secondary uppercase border-b border-border">
                <tr>
                  <th className="text-left pb-2">Camera</th>
                  <th className="text-left pb-2">Status</th>
                  <th className="text-right pb-2">FPS</th>
                  <th className="text-right pb-2">Dropped</th>
                  <th className="text-right pb-2">Reconnects</th>
                </tr>
              </thead>
              <tbody>
                {health.map((h) => (
                  <tr key={h.camera_id} className="border-b border-border">
                    <td className="py-2">{h.name}</td>
                    <td className="py-2">{h.status}</td>
                    <td className="py-2 text-right font-mono">{(h.fps || 0).toFixed(1)}</td>
                    <td className="py-2 text-right font-mono">{h.dropped_frames}</td>
                    <td className="py-2 text-right font-mono">{h.reconnect_count}</td>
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

function Stat({ label, value }: { label: string; value: string | number }) {
  return (
    <div className="vt-card p-4">
      <div className="text-[11px] uppercase text-secondary">{label}</div>
      <div className="text-2xl font-bold font-mono mt-1">{value}</div>
    </div>
  );
}
