import { useEffect, useState } from "react";
import { ShieldCheck, X } from "lucide-react";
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
    <div className="space-y-5">
      <div className="flex flex-wrap items-center gap-3 pt-1">
        <h1 className="text-2xl sm:text-[28px] font-bold tracking-tight text-text">Activity Log</h1>
        <span className="inline-flex items-center gap-1.5 px-3 py-1 rounded-full bg-elevated border border-border text-[11px] font-medium text-secondary">
          <ShieldCheck className="w-3.5 h-3.5 text-muted" />
          Anonymous session-scoped tracking IDs &middot; No identity or biometric data
        </span>
      </div>

      {/* Filter Bar */}
      <div className="vt-card p-3 flex flex-wrap items-center gap-2.5">
        <input
          placeholder="Search tracking ID..."
          value={filter.search}
          onChange={(e) => setFilter({ ...filter, search: e.target.value })}
          className="px-3.5 py-1.5 rounded-full bg-bg border border-border text-xs text-text placeholder:text-muted w-48 focus:outline-none focus:border-primary"
        />
        <select
          value={filter.camera}
          onChange={(e) => setFilter({ ...filter, camera: e.target.value })}
          className="px-3 py-1.5 rounded-full bg-bg border border-border text-xs text-text focus:outline-none focus:border-primary"
        >
          <option value="">All cameras</option>
          {cameras.map((c) => (
            <option key={c.id} value={c.id}>{c.name}</option>
          ))}
        </select>
        <select
          value={filter.status}
          onChange={(e) => setFilter({ ...filter, status: e.target.value })}
          className="px-3 py-1.5 rounded-full bg-bg border border-border text-xs text-text focus:outline-none focus:border-primary"
        >
          <option value="">All statuses</option>
          <option value="active">Active</option>
          <option value="temporarily_lost">Temp. Lost</option>
          <option value="expired">Expired</option>
        </select>
        <span className="ml-auto text-[11px] font-mono text-muted px-2">
          {filtered.length} session{filtered.length === 1 ? "" : "s"}
        </span>
      </div>

      {/* Main Split Table + Inline Drawer */}
      <div className={`grid grid-cols-1 ${selected ? "xl:grid-cols-12" : ""} gap-5 items-start`}>
        <div className={`${selected ? "xl:col-span-8" : ""} vt-card p-5 overflow-x-auto`}>
          {filtered.length === 0 ? (
            <p className="text-sm text-secondary py-10 text-center">No tracking sessions recorded yet.</p>
          ) : (
            <table className="w-full text-sm">
              <thead className="text-muted text-[10.5px] font-bold uppercase tracking-wider border-b border-border">
                <tr>
                  <th className="text-left pb-3">Camera</th>
                  <th className="text-left pb-3">Session</th>
                  <th className="text-left pb-3">Track ID</th>
                  <th className="text-left pb-3">First Seen</th>
                  <th className="text-left pb-3">Last Seen</th>
                  <th className="text-left pb-3">Duration</th>
                  <th className="text-left pb-3">Zone</th>
                  <th className="text-left pb-3">Status</th>
                  <th className="text-right pb-3">Entries</th>
                  <th className="text-right pb-3">Exits</th>
                </tr>
              </thead>
              <tbody>
                {filtered.map((t) => {
                  const isSel =
                    selected &&
                    selected.camera_id === t.camera_id &&
                    selected.session_id === t.session_id &&
                    selected.track_id === t.track_id;
                  return (
                    <tr
                      key={`${t.camera_id}-${t.session_id}-${t.track_id}`}
                      onClick={() => openDetail(t)}
                      className={`border-b border-border/60 last:border-none cursor-pointer transition ${
                        isSel ? "bg-bg shadow-[inset_3px_0_0_#E84C1E]" : "hover:bg-bg/70"
                      }`}
                    >
                      <td className="py-3 text-xs font-medium text-text">{camMap[t.camera_id] || t.camera_id.slice(0, 8)}</td>
                      <td className="py-3 text-[11px] font-mono text-muted">{t.session_id?.slice(0, 8)}</td>
                      <td className="py-3 font-mono font-bold text-xs text-text">#{t.track_id}</td>
                      <td className="py-3 text-xs font-mono text-secondary">{t.first_seen ? new Date(t.first_seen).toLocaleTimeString() : "-"}</td>
                      <td className="py-3 text-xs font-mono text-secondary">{t.last_seen ? new Date(t.last_seen).toLocaleTimeString() : "-"}</td>
                      <td className="py-3 text-xs font-mono tabular-nums">{Math.round(t.visible_duration_seconds || 0)}s</td>
                      <td className="py-3 text-xs">
                        {t.current_zone ? (
                          <span className="px-2 py-0.5 rounded-full bg-elevated border border-border text-[11px] text-text">
                            {t.current_zone}
                          </span>
                        ) : (
                          <span className="text-muted">—</span>
                        )}
                      </td>
                      <td className="py-3">
                        <span
                          className={`inline-flex items-center gap-1.5 px-2.5 py-0.5 rounded-full text-[11px] font-medium ${
                            t.status === "active"
                              ? "bg-success/10 text-success"
                              : t.status === "temporarily_lost"
                              ? "bg-warning/10 text-warning"
                              : "bg-elevated text-secondary"
                          }`}
                        >
                          <span
                            className={`w-1.5 h-1.5 rounded-full ${
                              t.status === "active"
                                ? "bg-success"
                                : t.status === "temporarily_lost"
                                ? "bg-warning"
                                : "bg-muted"
                            }`}
                          />
                          {t.status === "temporarily_lost" ? "Temp. Lost" : t.status}
                        </span>
                      </td>
                      <td className="py-3 text-right font-mono text-xs text-success font-semibold">{t.entries ?? 0}</td>
                      <td className="py-3 text-right font-mono text-xs text-warning font-semibold">{t.exits ?? 0}</td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          )}
        </div>

        {selected && (
          <div className="xl:col-span-4 vt-card p-5 space-y-4">
            <div className="flex items-start justify-between gap-2">
              <div>
                <h3 className="font-bold text-base tracking-tight text-text">Person #{selected.track_id}</h3>
                <div className="text-[11px] font-mono text-muted mt-0.5">
                  SESSION: {selected.session_id?.slice(0, 12)}
                </div>
              </div>
              <button
                onClick={() => setSelected(null)}
                className="p-1.5 rounded-full hover:bg-elevated text-secondary hover:text-text"
              >
                <X className="w-4 h-4" />
              </button>
            </div>

            <div className="grid grid-cols-2 gap-2.5">
              <div className="p-3 rounded-xl bg-bg border border-border">
                <div className="text-[10px] font-mono uppercase text-muted">Duration</div>
                <div className="text-sm font-mono font-bold text-text mt-0.5">
                  {Math.round(selected.visible_duration_seconds || 0)}s
                </div>
              </div>
              <div className="p-3 rounded-xl bg-bg border border-border">
                <div className="text-[10px] font-mono uppercase text-muted">Confidence</div>
                <div className="text-sm font-mono font-bold text-text mt-0.5">
                  {Math.round((selected.confidence || 0) * 100)}%
                </div>
              </div>
            </div>

            <p className="text-[11px] text-muted">Not a verified unique identity — session-scoped anonymous track.</p>

            <div>
              <h4 className="text-xs font-bold uppercase tracking-wider text-secondary mb-2">Line Crossings</h4>
              {events.crossings.length === 0 ? (
                <p className="text-xs text-muted">No crossing events recorded.</p>
              ) : (
                <ul className="space-y-1.5 text-xs">
                  {events.crossings.map((c) => (
                    <li key={c.id} className="p-2.5 rounded-xl bg-bg border border-border flex justify-between">
                      <span className={c.direction === "entry" ? "text-success font-semibold" : "text-warning font-semibold"}>
                        {c.direction.toUpperCase()}
                      </span>
                      <span className="font-mono text-secondary">
                        {c.timestamp ? new Date(c.timestamp).toLocaleString() : ""}
                      </span>
                    </li>
                  ))}
                </ul>
              )}
            </div>

            <div>
              <h4 className="text-xs font-bold uppercase tracking-wider text-secondary mb-2">Zone Visits</h4>
              {events.zone_visits.length === 0 ? (
                <p className="text-xs text-muted">No zone visits recorded.</p>
              ) : (
                <ul className="space-y-1.5 text-xs">
                  {events.zone_visits.map((v) => (
                    <li key={v.id} className="p-2.5 rounded-xl bg-bg border border-border space-y-0.5">
                      <div className="font-semibold text-text">{v.zone_name}</div>
                      <div className="text-secondary font-mono text-[11px]">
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
        )}
      </div>
    </div>
  );
}
