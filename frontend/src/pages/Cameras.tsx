import { useEffect, useState } from "react";
import { Lock, Pencil, Play, Plus, RefreshCw, Square, TestTube2, Trash2, Video } from "lucide-react";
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
    <div className="space-y-5">
      <div className="flex flex-wrap items-end justify-between gap-3 pt-1">
        <div>
          <h1 className="text-2xl sm:text-[28px] font-bold tracking-tight text-text">Cameras</h1>
          <p className="text-xs sm:text-[13px] text-secondary mt-0.5">
            Configure local webcams, RTSP streams, models &amp; health monitoring. Passwords are encrypted at rest.
          </p>
        </div>
        <button
          className="vt-btn-primary px-4 py-2 text-xs inline-flex items-center gap-1.5"
          onClick={() => {
            setEditing(null);
            setForm({ ...emptyForm });
            setShowForm((s) => !s);
          }}
        >
          <Plus className="w-3.5 h-3.5" />
          {showForm && !editing ? "Hide Form" : "Add Camera"}
        </button>
      </div>

      {/* Camera Preview Grid */}
      {list.length === 0 ? (
        <div className="vt-card p-10 text-center text-sm text-secondary border-dashed">
          No cameras added yet. Use the form below to add Webcam device index 0.
        </div>
      ) : (
        <div className="grid grid-cols-1 md:grid-cols-2 xl:grid-cols-3 gap-5">
          {list.map((c) => {
            const st = statuses[c.id];
            const curStatus = st?.status || c.status;
            const running = curStatus === "online" || curStatus === "connecting";
            return (
              <div key={c.id} className="vt-card overflow-hidden flex flex-col">
                <div className="relative aspect-video bg-stage overflow-hidden">
                  {running ? (
                    <img
                      src={cameraService.streamUrl(c.id)}
                      alt={c.name}
                      className="w-full h-full object-cover"
                    />
                  ) : (
                    <div className="w-full h-full flex flex-col items-center justify-center text-white/40 gap-1.5">
                      <Video className="w-7 h-7" />
                      <span className="text-[11px] font-mono uppercase">{curStatus}</span>
                    </div>
                  )}
                  <span
                    className={`absolute top-3 left-3 px-2.5 py-0.5 rounded-full text-[10px] font-mono font-bold uppercase text-white ${
                      curStatus === "online"
                        ? "bg-success"
                        : curStatus === "connecting" || curStatus === "reconnecting"
                        ? "bg-warning"
                        : "bg-danger"
                    }`}
                  >
                    {curStatus}
                  </span>
                </div>

                <div className="p-4 flex-1 flex flex-col gap-3">
                  <div>
                    <h3 className="text-[15px] font-bold tracking-tight text-text">{c.name}</h3>
                    <div className="text-xs text-secondary mt-0.5">
                      {c.camera_type.toUpperCase()} &middot;{" "}
                      {c.device_index !== null && c.device_index !== undefined
                        ? `Index ${c.device_index}`
                        : c.stream_url || "—"}
                    </div>
                    <div className="text-[11px] font-mono text-muted mt-1">
                      {c.model_name || "yolov8m.pt"} &middot; {c.resolution || "1280x720"}
                    </div>
                  </div>

                  <div className="text-xs font-mono tabular-nums text-text pt-2 border-t border-border flex items-center gap-3">
                    {running ? (
                      <>
                        <span><strong>{(st?.fps ?? 0).toFixed(1)}</strong> FPS</span>
                        <span className="text-muted">|</span>
                        <span><strong>{st?.visible_people ?? 0}</strong> visible</span>
                        {st?.stale && <span className="text-warning font-semibold ml-auto">STALE</span>}
                      </>
                    ) : (
                      <span className="text-muted">Last known count: {st?.visible_people ?? 0} (stale)</span>
                    )}
                  </div>

                  <div className="flex flex-wrap items-center gap-1.5 mt-auto">
                    <button
                      onClick={() => (running ? stop(c.id) : start(c.id))}
                      className={`inline-flex items-center gap-1 px-2.5 py-1.5 rounded-lg text-xs font-medium border transition ${
                        running
                          ? "bg-bg border-border text-text hover:border-danger/40 hover:text-danger"
                          : "bg-success/10 border-success/30 text-success hover:bg-success/15"
                      }`}
                    >
                      {running ? <Square className="w-3 h-3" /> : <Play className="w-3 h-3" />}
                      {running ? "Stop" : "Start"}
                    </button>
                    <button
                      onClick={() => restart(c.id)}
                      className="inline-flex items-center gap-1 px-2.5 py-1.5 rounded-lg bg-bg border border-border text-xs font-medium text-secondary hover:text-text hover:bg-elevated transition"
                      title="Restart"
                    >
                      <RefreshCw className="w-3 h-3" /> Restart
                    </button>
                    <button
                      onClick={() => testCam(c.id)}
                      disabled={testingId === c.id}
                      className="inline-flex items-center gap-1 px-2.5 py-1.5 rounded-lg bg-bg border border-border text-xs font-medium text-secondary hover:text-text hover:bg-elevated transition"
                      title="Test connectivity"
                    >
                      <TestTube2 className="w-3 h-3" /> Test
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
                      className="p-1.5 rounded-lg bg-bg border border-border text-secondary hover:text-text hover:bg-elevated transition ml-auto"
                      title="Edit"
                    >
                      <Pencil className="w-3.5 h-3.5" />
                    </button>
                    <button
                      onClick={() => del(c.id, c.name)}
                      className="p-1.5 rounded-lg bg-bg border border-border text-danger/80 hover:bg-danger/10 hover:text-danger transition"
                      title="Delete"
                    >
                      <Trash2 className="w-3.5 h-3.5" />
                    </button>
                  </div>
                </div>
              </div>
            );
          })}
        </div>
      )}

      {/* Add / Configure Camera Form */}
      {showForm && (
        <div className="vt-card p-6">
          <div className="mb-5">
            <h3 className="text-base font-bold tracking-tight text-text">
              {editing ? "Edit Camera" : "Add / Configure Camera"}
            </h3>
            <p className="text-xs text-secondary mt-0.5">Edit camera properties and model parameters.</p>
          </div>
          <form className="grid grid-cols-1 md:grid-cols-2 gap-x-6 gap-y-4" onSubmit={save}>
            <div>
              <label className="text-xs font-medium text-secondary block mb-1.5">Camera Name *</label>
              <input
                required
                placeholder="e.g. Main Entrance Webcam"
                className="w-full px-3.5 py-2 rounded-xl bg-bg border border-border text-sm text-text focus:outline-none focus:border-primary focus:bg-card"
                value={form.name}
                onChange={(e) => setForm({ ...form, name: e.target.value })}
              />
            </div>
            <div>
              <label className="text-xs font-medium text-secondary block mb-1.5">Location</label>
              <input
                placeholder="e.g. Lobby"
                className="w-full px-3.5 py-2 rounded-xl bg-bg border border-border text-sm text-text focus:outline-none focus:border-primary focus:bg-card"
                value={form.location}
                onChange={(e) => setForm({ ...form, location: e.target.value })}
              />
            </div>
            <div>
              <label className="text-xs font-medium text-secondary block mb-1.5">Camera Type</label>
              <select
                className="w-full px-3.5 py-2 rounded-xl bg-bg border border-border text-sm text-text focus:outline-none focus:border-primary"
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
                <label className="text-xs font-medium text-secondary block mb-1.5">Device Index</label>
                <input
                  type="number"
                  min={0}
                  className="w-full px-3.5 py-2 rounded-xl bg-bg border border-border text-sm font-mono text-text focus:outline-none focus:border-primary focus:bg-card"
                  value={form.device_index ?? 0}
                  onChange={(e) => setForm({ ...form, device_index: Number(e.target.value) })}
                />
              </div>
            ) : (
              <>
                <div>
                  <label className="text-xs font-medium text-secondary block mb-1.5">Stream URL / File Path</label>
                  <input
                    placeholder="rtsp://192.168.1.10:554/stream1"
                    className="w-full px-3.5 py-2 rounded-xl bg-bg border border-border text-sm font-mono text-text focus:outline-none focus:border-primary focus:bg-card"
                    value={form.stream_url}
                    onChange={(e) => setForm({ ...form, stream_url: e.target.value })}
                  />
                </div>
                <div>
                  <label className="text-xs font-medium text-secondary block mb-1.5">Username (optional)</label>
                  <input
                    className="w-full px-3.5 py-2 rounded-xl bg-bg border border-border text-sm text-text focus:outline-none focus:border-primary focus:bg-card"
                    value={form.username}
                    onChange={(e) => setForm({ ...form, username: e.target.value })}
                  />
                </div>
                <div>
                  <label className="text-xs font-medium text-secondary block mb-1.5 flex items-center gap-1">
                    <Lock className="w-3 h-3" /> Password (encrypted)
                  </label>
                  <input
                    type="password"
                    autoComplete="new-password"
                    placeholder={editing ? "Leave blank to keep existing" : "Encrypted locally"}
                    className="w-full px-3.5 py-2 rounded-xl bg-bg border border-border text-sm text-text focus:outline-none focus:border-primary focus:bg-card"
                    value={form.password}
                    onChange={(e) => setForm({ ...form, password: e.target.value })}
                  />
                </div>
              </>
            )}

            <div>
              <label className="text-xs font-medium text-secondary block mb-1.5">Resolution</label>
              <input
                className="w-full px-3.5 py-2 rounded-xl bg-bg border border-border text-sm font-mono text-text focus:outline-none focus:border-primary focus:bg-card"
                value={form.resolution}
                onChange={(e) => setForm({ ...form, resolution: e.target.value })}
              />
            </div>
            <div>
              <label className="text-xs font-medium text-secondary block mb-1.5">Target FPS</label>
              <input
                type="number"
                min={1}
                max={60}
                className="w-full px-3.5 py-2 rounded-xl bg-bg border border-border text-sm font-mono text-text focus:outline-none focus:border-primary focus:bg-card"
                value={form.target_fps}
                onChange={(e) => setForm({ ...form, target_fps: Number(e.target.value) || 15 })}
              />
            </div>
            <div>
              <label className="text-xs font-medium text-secondary block mb-1.5 flex justify-between">
                <span>Detection Confidence</span>
                <span className="font-mono text-text">{form.detection_confidence.toFixed(2)}</span>
              </label>
              <input
                type="range"
                step="0.05"
                min={0.15}
                max={0.95}
                className="w-full accent-primary mt-2"
                value={form.detection_confidence}
                onChange={(e) => setForm({ ...form, detection_confidence: Number(e.target.value) || 0.35 })}
              />
            </div>
            <div>
              <label className="text-xs font-medium text-secondary block mb-1.5">Model Selection</label>
              <select
                className="w-full px-3.5 py-2 rounded-xl bg-bg border border-border text-sm text-text focus:outline-none focus:border-primary"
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
              <label className="text-xs font-medium text-secondary block mb-1.5">Timezone</label>
              <input
                className="w-full px-3.5 py-2 rounded-xl bg-bg border border-border text-sm text-text focus:outline-none focus:border-primary focus:bg-card"
                value={form.timezone}
                onChange={(e) => setForm({ ...form, timezone: e.target.value })}
              />
            </div>
            <div>
              <label className="text-xs font-medium text-secondary block mb-1.5">Description</label>
              <input
                className="w-full px-3.5 py-2 rounded-xl bg-bg border border-border text-sm text-text focus:outline-none focus:border-primary focus:bg-card"
                value={form.description}
                onChange={(e) => setForm({ ...form, description: e.target.value })}
              />
            </div>

            <div className="md:col-span-2 flex flex-wrap items-center justify-between gap-3 pt-3 border-t border-border">
              <label className="text-xs font-medium text-text flex items-center gap-2 cursor-pointer">
                <input
                  type="checkbox"
                  checked={form.enabled}
                  onChange={(e) => setForm({ ...form, enabled: e.target.checked })}
                  className="accent-primary w-4 h-4 rounded"
                />
                Enabled
              </label>
              <div className="flex gap-2">
                <button
                  type="button"
                  className="vt-btn-secondary px-4 py-2 text-xs"
                  onClick={() => {
                    setEditing(null);
                    setShowForm(false);
                  }}
                >
                  Cancel
                </button>
                <button className="vt-btn-primary px-5 py-2 text-xs" type="submit">
                  {editing ? "Update Camera" : "Save Camera"}
                </button>
              </div>
            </div>
          </form>
        </div>
      )}
    </div>
  );
}
