import { useEffect, useState } from "react";
import { Save } from "lucide-react";
import { toast } from "sonner";
import { systemService } from "@/services/api";

export default function Settings() {
  const [sys, setSys] = useState<any>(null);
  const [cfg, setCfg] = useState<any>(null);
  const [saving, setSaving] = useState(false);

  useEffect(() => {
    systemService.status().then((r) => setSys(r.data)).catch(() => {});
    systemService.getSettings().then((r) => setCfg(r.data)).catch(() => {});
  }, []);

  async function save(e: React.FormEvent) {
    e.preventDefault();
    setSaving(true);
    try {
      const res = await systemService.updateSettings({
        model_name: cfg.model_name,
        image_size: Number(cfg.image_size),
        target_fps: Number(cfg.target_fps),
        confidence_threshold: Number(cfg.confidence_threshold),
        device: cfg.device,
        default_timezone: cfg.default_timezone,
        retention_days: Number(cfg.retention_days),
        alert_webhook_enabled: Boolean(cfg.alert_webhook_enabled),
        alert_webhook_url: cfg.alert_webhook_url || "",
      });
      setCfg(res.data);
      toast.success("Settings saved");
    } catch (err: any) {
      toast.error(err.response?.data?.detail || "Save failed");
    } finally {
      setSaving(false);
    }
  }

  return (
    <div className="space-y-6">
      <div>
        <h2 className="text-lg font-semibold tracking-tight">System Settings & Telemetry</h2>
        <p className="text-xs text-secondary">Configure local AI engine parameters, retention, and optional webhooks</p>
      </div>

      <div className="grid grid-cols-2 lg:grid-cols-4 gap-4">
        <Metric label="Resolved Device" value={sys?.resolved_device || "-"} />
        <Metric label="CPU Load" value={`${sys?.cpu_load_percent ?? 0}%`} />
        <Metric label="Process RAM" value={`${sys?.memory_mb ?? 0} MB`} />
        <Metric label="Disk Free" value={`${sys?.disk_free_gb ?? 0} GB`} />
      </div>

      {cfg && (
        <form onSubmit={save} className="vt-card p-5 grid grid-cols-1 md:grid-cols-2 gap-4">
          <div>
            <label className="text-xs text-secondary block mb-1">Default Model</label>
            <select
              value={cfg.model_name}
              onChange={(e) => setCfg({ ...cfg, model_name: e.target.value })}
              className="w-full px-2.5 py-1.5 rounded-lg bg-sidebar border border-border text-sm text-text"
            >
              <option value="yolov8m.pt">yolov8m.pt (High Accuracy — Recommended)</option>
              <option value="yolov8s.pt">yolov8s.pt (Balanced)</option>
              <option value="yolov8n.pt">yolov8n.pt (Fastest / Low CPU)</option>
              <option value="yolo11n.pt">yolo11n.pt (If installed locally)</option>
              <option value="yolo11s.pt">yolo11s.pt (If installed locally)</option>
              <option value="yolo11m.pt">yolo11m.pt (If installed locally)</option>
            </select>
          </div>
          <div>
            <label className="text-xs text-secondary block mb-1">Hardware Device</label>
            <select
              value={cfg.device}
              onChange={(e) => setCfg({ ...cfg, device: e.target.value })}
              className="w-full px-2.5 py-1.5 rounded-lg bg-sidebar border border-border text-sm text-text"
            >
              <option value="auto">Auto (CUDA / MPS / CPU)</option>
              <option value="cpu">CPU</option>
              <option value="mps">Apple Silicon MPS</option>
              <option value="cuda">NVIDIA CUDA</option>
            </select>
          </div>
          <div>
            <label className="text-xs text-secondary block mb-1">Image Size</label>
            <select
              value={cfg.image_size}
              onChange={(e) => setCfg({ ...cfg, image_size: Number(e.target.value) })}
              className="w-full px-2.5 py-1.5 rounded-lg bg-sidebar border border-border text-sm text-text"
            >
              <option value={320}>320 (Low Power)</option>
              <option value={640}>640 (Balanced)</option>
              <option value={960}>960 (High Quality)</option>
            </select>
          </div>
          <div>
            <label className="text-xs text-secondary block mb-1">Target FPS</label>
            <input
              type="number"
              min={1}
              max={60}
              value={cfg.target_fps}
              onChange={(e) => setCfg({ ...cfg, target_fps: Number(e.target.value) })}
              className="w-full px-2.5 py-1.5 rounded-lg bg-sidebar border border-border text-sm text-text"
            />
          </div>
          <div>
            <label className="text-xs text-secondary block mb-1">Confidence Threshold</label>
            <input
              type="number"
              step="0.05"
              min={0.1}
              max={0.95}
              value={cfg.confidence_threshold}
              onChange={(e) => setCfg({ ...cfg, confidence_threshold: Number(e.target.value) })}
              className="w-full px-2.5 py-1.5 rounded-lg bg-sidebar border border-border text-sm text-text"
            />
          </div>
          <div>
            <label className="text-xs text-secondary block mb-1">Display Timezone</label>
            <input
              value={cfg.default_timezone}
              onChange={(e) => setCfg({ ...cfg, default_timezone: e.target.value })}
              className="w-full px-2.5 py-1.5 rounded-lg bg-sidebar border border-border text-sm text-text"
            />
          </div>
          <div>
            <label className="text-xs text-secondary block mb-1">Retention Days</label>
            <input
              type="number"
              min={1}
              max={365}
              value={cfg.retention_days}
              onChange={(e) => setCfg({ ...cfg, retention_days: Number(e.target.value) })}
              className="w-full px-2.5 py-1.5 rounded-lg bg-sidebar border border-border text-sm text-text"
            />
          </div>
          <div className="space-y-2">
            <label className="text-xs text-secondary flex items-center gap-2 mt-5">
              <input
                type="checkbox"
                checked={Boolean(cfg.alert_webhook_enabled)}
                onChange={(e) => setCfg({ ...cfg, alert_webhook_enabled: e.target.checked })}
              />
              Enable Alert Webhook (disabled by default)
            </label>
            {cfg.alert_webhook_enabled && (
              <input
                placeholder="https://hooks.example.com/alerts"
                value={cfg.alert_webhook_url || ""}
                onChange={(e) => setCfg({ ...cfg, alert_webhook_url: e.target.value })}
                className="w-full px-2.5 py-1.5 rounded-lg bg-sidebar border border-border text-xs text-text"
              />
            )}
          </div>

          <div className="md:col-span-2 flex justify-end pt-2">
            <button
              type="submit"
              disabled={saving}
              className="flex items-center gap-1.5 bg-primary text-zinc-950 font-semibold px-5 py-2 rounded-lg text-sm hover:bg-teal-400 disabled:opacity-50"
            >
              <Save className="w-4 h-4" /> {saving ? "Saving..." : "Save Settings"}
            </button>
          </div>
        </form>
      )}
    </div>
  );
}

function Metric({ label, value }: { label: string; value: string }) {
  return (
    <div className="vt-card p-4">
      <div className="text-[11px] uppercase text-secondary">{label}</div>
      <div className="text-xl font-mono font-bold mt-1">{value}</div>
    </div>
  );
}
