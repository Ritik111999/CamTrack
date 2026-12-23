import { useEffect, useState } from "react";
import { Play, RefreshCw, Square, TestTube2, Trash2, Pencil } from "lucide-react";
import { toast } from "sonner";
import { cameraService } from "@/services/api";
import type { Camera, CameraStatus } from "@/types";

const emptyForm = {
  name: "",
  location: "",
  description: "",
  camera_type: "webcam",
  device_index: 0 as number | null,
  stream_url: "",
  username: "",
  password: "",
  resolution: "1280x720",
  target_fps: 15,
  detection_confidence: 0.35,
  model_name: "yolov8m.pt",
  timezone: "Asia/Kolkata",
  enabled: true,
};

export default function Cameras() {
  const [list, setList] = useState<Camera[]>([]);
  const [statuses, setStatuses] = useState<Record<string, CameraStatus>>({});
  const [editing, setEditing] = useState<string | null>(null);
  const [showForm, setShowForm] = useState(false);
  const [form, setForm] = useState({ ...emptyForm });
  const [testingId, setTestingId] = useState<string | null>(null);

  useEffect(() => {
    load();
    const iv = setInterval(load, 5000);
    return () => clearInterval(iv);
  }, []);

  async function load() {
    try {
      const res = await cameraService.list();
      setList(res.data);
      if (res.data.length === 0) setShowForm(true);
      const next: Record<string, CameraStatus> = {};
      await Promise.all(
        res.data.map(async (c) => {
          try {
            const s = await cameraService.status(c.id);
            next[c.id] = s.data;
          } catch {}
        })
      );
      setStatuses(next);
    } catch {
      toast.error("Failed to load cameras");
    }
  }

  async function save(e: React.FormEvent) {
    e.preventDefault();
    if (!form.name.trim()) {
      toast.error("Camera name is required");
      return;
    }
    const payload: Record<string, unknown> = {
      ...form,
      device_index: ["webcam", "usb"].includes(form.camera_type) ? (form.device_index ?? 0) : null,
      stream_url: ["webcam", "usb"].includes(form.camera_type) ? null : form.stream_url || null,
    };
    if (!form.password) delete payload.password;
    try {
      if (editing) {
        await cameraService.update(editing, payload);
        toast.success("Camera updated");
      } else {
        await cameraService.create(payload);
        toast.success("Camera added");
      }
      setEditing(null);
      setForm({ ...emptyForm });
      setShowForm(false);
      await load();
    } catch (err: any) {
      toast.error(err.response?.data?.detail || "Save failed");
    }
  }

  async function testCam(id: string) {
    setTestingId(id);
    try {
      const res = await cameraService.test(id);
      if (res.data.ok) {
        toast.success(`Connected (${res.data.resolution || "OK"})`);
      } else {
        toast.error(res.data.detail || "Cannot open camera");
      }
    } catch (err: any) {
      toast.error(err.response?.data?.detail || "Connectivity test failed");
    } finally {
      setTestingId(null);
    }
  }

  async function start(id: string) {
    try {
      await cameraService.start(id);
      toast.success("Camera started");
      load();
    } catch (e: any) {
      toast.error(e.response?.data?.detail || "Start failed");
    }
  }

  async function stop(id: string) {
    try {
      await cameraService.stop(id);
      toast.success("Camera stopped");
      load();
    } catch (e: any) {
      toast.error(e.response?.data?.detail || "Stop failed");
    }
  }

  async function restart(id: string) {
    try {
      await cameraService.restart(id);
      toast.success("Camera restarted");
      load();
    } catch (e: any) {
      toast.error(e.response?.data?.detail || "Restart failed");
    }
  }

  async function del(id: string, name: string) {
    if (!confirm(`Delete camera "${name}"? Historical events linked to it will be removed.`)) return;
    try {
      await cameraService.remove(id);
      toast.success("Camera deleted");
      load();
    } catch (e: any) {
      toast.error(e.response?.data?.detail || "Delete failed");
    }
  }

  const isLocalCam = form.camera_type === "webcam" || form.camera_type === "usb";

  return (
    <div className="space-y-6">
      <div className="flex items-center justify-between">
        <div>
          <h2 className="text-lg font-semibold tracking-tight">Camera Management</h2>
          <p className="text-xs text-secondary">
            Passwords are encrypted at rest and never exposed in API responses or logs.
          </p>
        </div>
        <button
          className="bg-primary text-zinc-950 font-semibold px-4 py-2 rounded-lg hover:bg-teal-400 text-sm font-medium"
          onClick={() => {
            setEditing(null);
            setForm({ ...emptyForm });
            setShowForm((s) => !s);
          }}
        >
          {showForm && !editing ? "Hide Form" : "Add Camera"}
        </button>
      </div>

      {showForm && (
        <div className="vt-card p-5">
          <h3 className="text-sm font-semibold mb-4">{editing ? "Edit Camera" : "Add New Camera"}</h3>
          <form className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-3 gap-3" onSubmit={save}>
            <div>
              <label className="text-xs text-secondary block mb-1">Camera Name *</label>
              <input
                required
                placeholder="e.g. Main Entrance Webcam"
                className="w-full px-2.5 py-1.5 rounded-lg bg-sidebar border border-border text-text text-sm"
                value={form.name}
                onChange={(e) => setForm({ ...form, name: e.target.value })}
              />
            </div>
            <div>
              <label className="text-xs text-secondary block mb-1">Location</label>
              <input
                placeholder="e.g. Lobby"
                className="w-full px-2.5 py-1.5 rounded-lg bg-sidebar border border-border text-text text-sm"
                value={form.location}
                onChange={(e) => setForm({ ...form, location: e.target.value })}
              />
            </div>
            <div>
              <label className="text-xs text-secondary block mb-1">Camera Type</label>
              <select
                className="w-full px-2.5 py-1.5 rounded-lg bg-sidebar border border-border text-text text-sm"
                value={form.camera_type}
                onChange={(e) => setForm({ ...form, camera_type: e.target.value })}
              >
                <option value="webcam">Laptop Webcam</option>
                <option value="usb">USB Webcam</option>
                <option value="rtsp">RTSP Camera</option>
                <option value="ip">IP Camera</option>
                <option value="dvr_nvr">CCTV DVR/NVR</option>
                <option value="http_mjpeg">HTTP/MJPEG Stream</option>
                <option value="file">Local Video File</option>
              </select>
            </div>

            {isLocalCam ? (
              <div>
                <label className="text-xs text-secondary block mb-1">Device Index</label>
                <input
                  type="number"
                  min={0}
                  className="w-full px-2.5 py-1.5 rounded-lg bg-sidebar border border-border text-text text-sm"
                  value={form.device_index ?? 0}
                  onChange={(e) => setForm({ ...form, device_index: Number(e.target.value) })}
                />
              </div>
            ) : (
              <>
                <div className="sm:col-span-2">
                  <label className="text-xs text-secondary block mb-1">Stream URL / File Path</label>
                  <input
                    placeholder="rtsp://192.168.1.10:554/stream1"
                    className="w-full px-2.5 py-1.5 rounded-lg bg-sidebar border border-border text-text text-sm"
                    value={form.stream_url}
                    onChange={(e) => setForm({ ...form, stream_url: e.target.value })}
                  />
                </div>
                <div>
                  <label className="text-xs text-secondary block mb-1">Username (optional)</label>
                  <input
                    className="w-full px-2.5 py-1.5 rounded-lg bg-sidebar border border-border text-text text-sm"
                    value={form.username}
                    onChange={(e) => setForm({ ...form, username: e.target.value })}
                  />
                </div>
                <div>
                  <label className="text-xs text-secondary block mb-1">Password (encrypted)</label>
                  <input
                    type="password"
                    autoComplete="new-password"
                    placeholder={editing ? "Leave blank to keep existing" : ""}
                    className="w-full px-2.5 py-1.5 rounded-lg bg-sidebar border border-border text-text text-sm"
                    value={form.password}
                    onChange={(e) => setForm({ ...form, password: e.target.value })}
                  />
                </div>
              </>
            )}

            <div>
              <label className="text-xs text-secondary block mb-1">Resolution</label>
              <input
                className="w-full px-2.5 py-1.5 rounded-lg bg-sidebar border border-border text-text text-sm"
                value={form.resolution}
                onChange={(e) => setForm({ ...form, resolution: e.target.value })}
              />
            </div>
            <div>
              <label className="text-xs text-secondary block mb-1">Target FPS</label>
              <input
                type="number"
                min={1}
                max={60}
                className="w-full px-2.5 py-1.5 rounded-lg bg-sidebar border border-border text-text text-sm"
                value={form.target_fps}
                onChange={(e) => setForm({ ...form, target_fps: Number(e.target.value) || 15 })}
              />
            </div>
            <div>
              <label className="text-xs text-secondary block mb-1">Confidence Threshold</label>
              <input
                type="number"
                step="0.05"
                min={0.1}
                max={0.95}
                className="w-full px-2.5 py-1.5 rounded-lg bg-sidebar border border-border text-text text-sm"
                value={form.detection_confidence}
                onChange={(e) => setForm({ ...form, detection_confidence: Number(e.target.value) || 0.35 })}
              />
            </div>
            <div>
              <label className="text-xs text-secondary block mb-1">Model</label>
              <select
                className="w-full px-2.5 py-1.5 rounded-lg bg-sidebar border border-border text-text text-sm"
                value={form.model_name}
                onChange={(e) => setForm({ ...form, model_name: e.target.value })}
              >
                <option value="yolov8m.pt">yolov8m.pt (High Accuracy — Recommended)</option>
                <option value="yolov8s.pt">yolov8s.pt (Balanced)</option>
                <option value="yolov8n.pt">yolov8n.pt (Fastest / Low CPU)</option>
                <option value="yolo11s.pt">yolo11s.pt (If installed locally)</option>
                <option value="yolo11m.pt">yolo11m.pt (If installed locally)</option>
              </select>
            </div>
            <div>
              <label className="text-xs text-secondary block mb-1">Timezone</label>
              <input
                className="w-full px-2.5 py-1.5 rounded-lg bg-sidebar border border-border text-text text-sm"
                value={form.timezone}
                onChange={(e) => setForm({ ...form, timezone: e.target.value })}
              />
            </div>
            <div className="sm:col-span-2 lg:col-span-3">
              <label className="text-xs text-secondary block mb-1">Description</label>
              <input
                className="w-full px-2.5 py-1.5 rounded-lg bg-sidebar border border-border text-text text-sm"
                value={form.description}
                onChange={(e) => setForm({ ...form, description: e.target.value })}
              />
            </div>
            <div className="sm:col-span-2 lg:col-span-3 flex items-center justify-between pt-2">
              <label className="text-xs text-secondary flex items-center gap-2">
                <input
                  type="checkbox"
                  checked={form.enabled}
                  onChange={(e) => setForm({ ...form, enabled: e.target.checked })}
                />
                Enabled
              </label>
              <div className="flex gap-2">
                <button
                  type="button"
                  className="px-4 py-1.5 rounded-lg bg-elevated/70 hover:bg-elevated text-secondary text-sm"
                  onClick={() => {
                    setEditing(null);
                    setShowForm(false);
                  }}
                >
                  Cancel
                </button>
                <button className="bg-primary text-zinc-950 font-semibold px-5 py-1.5 rounded-lg hover:bg-teal-400 text-sm font-medium" type="submit">
                  {editing ? "Update Camera" : "Save Camera"}
                </button>
              </div>
            </div>
          </form>
        </div>
      )}

      <div className="vt-card p-4 overflow-x-auto">
        {list.length === 0 ? (
          <p className="text-sm text-secondary py-6 text-center">No cameras added yet. Use the form above to add Webcam device index 0.</p>
        ) : (
          <table className="w-full text-sm">
            <thead>
              <tr className="text-left border-b border-border text-xs text-secondary uppercase">
                <th className="pb-2.5">Name</th>
                <th className="pb-2.5">Type</th>
                <th className="pb-2.5">Source</th>
                <th className="pb-2.5">Status</th>
                <th className="pb-2.5">FPS / Visible</th>
                <th className="pb-2.5 text-right">Actions</th>
              </tr>
            </thead>
            <tbody>
              {list.map((c) => {
                const st = statuses[c.id];
                const curStatus = st?.status || c.status;
                const running = curStatus === "online" || curStatus === "connecting";
                return (
                  <tr key={c.id} className="border-b border-border hover:bg-white/[0.02]">
                    <td className="py-3">
                      <div className="font-medium">{c.name}</div>
                      <div className="text-[11px] text-secondary">{c.location || c.model_name || "default"}</div>
                    </td>
                    <td className="py-3 text-xs text-secondary">{c.camera_type}</td>
                    <td className="py-3 text-xs text-secondary font-mono">
                      {c.device_index !== null && c.device_index !== undefined
                        ? `device:${c.device_index}`
                        : c.stream_url || "-"}
                    </td>
                    <td className="py-3">
                      <span
                        className={`px-2 py-0.5 rounded-full text-[11px] border ${
                          curStatus === "online"
                            ? "bg-success/15 text-emerald-400 border-success/30"
                            : curStatus === "connecting" || curStatus === "reconnecting"
                            ? "bg-warning/15 text-amber-400 border-warning/30"
                            : "bg-danger/15 text-rose-400 border-danger/30"
                        }`}
                      >
                        {curStatus}
                      </span>
                    </td>
                    <td className="py-3 text-xs font-mono text-secondary">
                      {running ? `${(st?.fps ?? 0).toFixed(1)} fps / ${st?.visible_people ?? 0} ppl` : "-"}
                    </td>
                    <td className="py-3">
                      <div className="flex justify-end gap-1.5">
                        <button
                          onClick={() => testCam(c.id)}
                          disabled={testingId === c.id}
                          className="p-1.5 rounded bg-elevated/70 hover:bg-elevated text-secondary"
                          title="Test connectivity"
                        >
                          <TestTube2 className="w-3.5 h-3.5" />
                        </button>
                        <button
                          onClick={() => (running ? stop(c.id) : start(c.id))}
                          className={`p-1.5 rounded ${
                            running
                              ? "bg-danger/15 text-rose-400 hover:bg-danger/25"
                              : "bg-success/15 text-emerald-400 hover:bg-success/25"
                          }`}
                          title={running ? "Stop" : "Start"}
                        >
                          {running ? <Square className="w-3.5 h-3.5" /> : <Play className="w-3.5 h-3.5" />}
                        </button>
                        <button
                          onClick={() => restart(c.id)}
                          className="p-1.5 rounded bg-elevated/70 hover:bg-elevated text-secondary"
                          title="Restart"
                        >
                          <RefreshCw className="w-3.5 h-3.5" />
                        </button>
                        <button
                          onClick={() => {
                            setEditing(c.id);
                            setForm({
                              name: c.name,
                              location: c.location || "",
                              description: c.description || "",
                              camera_type: c.camera_type,
                              device_index: c.device_index ?? 0,
                              stream_url: c.stream_url || "",
                              username: c.username || "",
                              password: "",
                              resolution: c.resolution || "1280x720",
                              target_fps: c.target_fps,
                              detection_confidence: c.detection_confidence,
                              model_name: c.model_name || "yolov8m.pt",
                              timezone: c.timezone,
                              enabled: c.enabled,
                            });
                            setShowForm(true);
                          }}
                          className="p-1.5 rounded bg-elevated/70 hover:bg-elevated text-secondary"
                          title="Edit"
                        >
                          <Pencil className="w-3.5 h-3.5" />
                        </button>
                        <button
                          onClick={() => del(c.id, c.name)}
                          className="p-1.5 rounded bg-danger/10 text-rose-400 hover:bg-danger/20"
                          title="Delete"
                        >
                          <Trash2 className="w-3.5 h-3.5" />
                        </button>
                      </div>
                    </td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        )}
      </div>
    </div>
  );
}
