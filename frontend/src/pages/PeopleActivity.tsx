import { useEffect, useState } from "react";
import { X } from "lucide-react";
import { cameraService, trackService } from "@/services/api";
import type { Camera, Track } from "@/types";

export default function PeopleActivity() {
  const [cameras, setCameras] = useState<Camera[]>([]);
  const [tracks, setTracks] = useState<Track[]>([]);
  const [filter, setFilter] = useState({ camera: "", status: "", search: "" });
  const [selected, setSelected] = useState<Track | null>(null);
  const [events, setEvents] = useState<{ crossings: any[]; zone_visits: any[] }>({ crossings: [], zone_visits: [] });

  useEffect(() => {
    cameraService.list().then((r) => setCameras(r.data)).catch(() => {});
    load();
    const iv = setInterval(load, 5000);
    return () => clearInterval(iv);
  }, []);

  async function load() {
    try {
      const r = await trackService.list({ limit: 200 });
      setTracks(r.data);
    } catch {}
  }

  async function openDetail(t: Track) {
    setSelected(t);
    try {
      const res = await trackService.events(t.track_id, t.camera_id, t.session_id);
      setEvents(res.data);
    } catch {
      setEvents({ crossings: [], zone_visits: [] });
    }
  }

  const camMap = Object.fromEntries(cameras.map((c) => [c.id, c.name]));
  const filtered = tracks.filter(
    (t) =>
      (!filter.camera || t.camera_id === filter.camera) &&
      (!filter.status || t.status === filter.status) &&
      (!filter.search || String(t.track_id).includes(filter.search))
  );

  return (
    <div className="space-y-4">
      <div>
        <h2 className="text-lg font-semibold tracking-tight">People Activity</h2>
        <p className="text-xs text-secondary">
          Anonymous tracking sessions scoped per camera session. Returning people may receive a new ID.
        </p>
      </div>

      <div className="vt-card p-3 border border-border flex flex-wrap gap-3">
        <input
          placeholder="Search tracking ID"
          value={filter.search}
          onChange={(e) => setFilter({ ...filter, search: e.target.value })}
          className="px-3 py-1.5 rounded-lg bg-sidebar border border-border text-sm text-text w-44"
        />
        <select
          value={filter.camera}
          onChange={(e) => setFilter({ ...filter, camera: e.target.value })}
          className="px-3 py-1.5 rounded-lg bg-sidebar border border-border text-sm text-text"
        >
          <option value="">All cameras</option>
          {cameras.map((c) => (
            <option key={c.id} value={c.id}>{c.name}</option>
          ))}
        </select>
        <select
          value={filter.status}
          onChange={(e) => setFilter({ ...filter, status: e.target.value })}
          className="px-3 py-1.5 rounded-lg bg-sidebar border border-border text-sm text-text"
        >
          <option value="">All statuses</option>
          <option value="active">Active</option>
          <option value="temporarily_lost">Temporarily lost</option>
          <option value="expired">Expired</option>
        </select>
      </div>

      <div className="vt-card p-4 overflow-x-auto">
        {filtered.length === 0 ? (
          <p className="text-sm text-secondary py-6 text-center">No tracking sessions recorded yet.</p>
        ) : (
          <table className="w-full text-sm">
            <thead className="text-secondary text-xs uppercase border-b border-border">
              <tr>
                <th className="text-left pb-2">Camera</th>
                <th className="text-left pb-2">Session</th>
                <th className="text-left pb-2">Track ID</th>
                <th className="text-left pb-2">First Seen</th>
                <th className="text-left pb-2">Last Seen</th>
                <th className="text-left pb-2">Duration</th>
                <th className="text-left pb-2">Zone</th>
                <th className="text-left pb-2">Status</th>
                <th className="text-right pb-2">Entries</th>
                <th className="text-right pb-2">Exits</th>
              </tr>
            </thead>
            <tbody>
              {filtered.map((t) => (
                <tr
                  key={`${t.camera_id}-${t.session_id}-${t.track_id}`}
                  className="border-b border-border hover:bg-white/[0.03] cursor-pointer"
                  onClick={() => openDetail(t)}
                >
                  <td className="py-2 text-xs">{camMap[t.camera_id] || t.camera_id.slice(0, 8)}</td>
                  <td className="py-2 text-[11px] font-mono text-secondary">{t.session_id?.slice(0, 8)}</td>
                  <td className="py-2 font-mono font-semibold">#{t.track_id}</td>
                  <td className="py-2 text-xs text-secondary">{t.first_seen ? new Date(t.first_seen).toLocaleTimeString() : "-"}</td>
                  <td className="py-2 text-xs text-secondary">{t.last_seen ? new Date(t.last_seen).toLocaleTimeString() : "-"}</td>
                  <td className="py-2 text-xs font-mono">{Math.round(t.visible_duration_seconds || 0)}s</td>
                  <td className="py-2 text-xs text-secondary">{t.current_zone || "-"}</td>
                  <td className="py-2">
                    <span
                      className={`px-2 py-0.5 rounded-full text-[11px] ${
                        t.status === "active"
                          ? "bg-success/15 text-emerald-400"
                          : t.status === "temporarily_lost"
                          ? "bg-warning/15 text-amber-400"
                          : "bg-white/10 text-secondary"
                      }`}
                    >
                      {t.status}
                    </span>
                  </td>
                  <td className="py-2 text-right font-mono text-xs text-emerald-400">{t.entries ?? 0}</td>
                  <td className="py-2 text-right font-mono text-xs text-amber-400">{t.exits ?? 0}</td>
                </tr>
              ))}
            </tbody>
          </table>
        )}
      </div>

      {selected && (
        <div className="fixed inset-0 bg-black/60 z-40 flex justify-end" onClick={() => setSelected(null)}>
          <div className="w-full max-w-md bg-sidebar border-l border-border p-5 overflow-y-auto space-y-4" onClick={(e) => e.stopPropagation()}>
            <div className="flex items-center justify-between">
              <h3 className="font-bold text-base">Anonymous Track #{selected.track_id}</h3>
              <button onClick={() => setSelected(null)} className="p-1 rounded hover:bg-elevated">
                <X className="w-4 h-4" />
              </button>
            </div>
            <div className="text-xs text-secondary space-y-1">
              <div>Camera: <span className="text-text">{camMap[selected.camera_id] || selected.camera_id}</span></div>
              <div>Session: <span className="font-mono text-text">{selected.session_id}</span></div>
              <div>Confidence: <span className="font-mono text-text">{Math.round((selected.confidence || 0) * 100)}%</span></div>
              <div>Duration: <span className="font-mono text-text">{Math.round(selected.visible_duration_seconds || 0)}s</span></div>
            </div>

            <div>
              <h4 className="text-xs font-semibold uppercase text-secondary mb-2">Line Crossings</h4>
              {events.crossings.length === 0 ? (
                <p className="text-xs text-secondary">No crossing events recorded.</p>
              ) : (
                <ul className="space-y-1.5 text-xs">
                  {events.crossings.map((c) => (
                    <li key={c.id} className="p-2 rounded bg-elevated/70 border border-border flex justify-between">
                      <span className={c.direction === "entry" ? "text-emerald-400 font-medium" : "text-amber-400 font-medium"}>
                        {c.direction.toUpperCase()}
                      </span>
                      <span className="font-mono text-secondary">{c.timestamp ? new Date(c.timestamp).toLocaleString() : ""}</span>
                    </li>
                  ))}
                </ul>
              )}
            </div>

            <div>
              <h4 className="text-xs font-semibold uppercase text-secondary mb-2">Zone Visits</h4>
              {events.zone_visits.length === 0 ? (
                <p className="text-xs text-secondary">No zone visits recorded.</p>
              ) : (
                <ul className="space-y-1.5 text-xs">
                  {events.zone_visits.map((v) => (
                    <li key={v.id} className="p-2 rounded bg-elevated/70 border border-border space-y-0.5">
                      <div className="font-medium">{v.zone_name}</div>
                      <div className="text-secondary">
                        {v.entered_at ? new Date(v.entered_at).toLocaleTimeString() : ""} →{" "}
                        {v.exited_at ? new Date(v.exited_at).toLocaleTimeString() : "still inside"}
                        {v.duration_seconds != null ? ` (${Math.round(v.duration_seconds)}s)` : ""}
                      </div>
                    </li>
                  ))}
                </ul>
              )}
            </div>
          </div>
        </div>
      )}
    </div>
  );
}
