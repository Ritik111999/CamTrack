import { useEffect, useState } from "react";
import { Lock, Save } from "lucide-react";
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
    <div className="space-y-5">
      <div className="flex flex-wrap items-end justify-between gap-3 pt-1">
        <div className="flex flex-wrap items-center gap-3">
          <h1 className="text-2xl sm:text-[28px] font-bold tracking-tight text-text">
            Settings &amp; System Telemetry
          </h1>
          <span className="inline-flex items-center gap-1.5 px-2.5 py-1 rounded-full bg-success/10 text-success text-[11px] font-semibold">
            <span className="w-1.5 h-1.5 rounded-full bg-success" />
            Engine Healthy &middot; {(sys?.resolved_device || "auto").toUpperCase()}
          </span>
        </div>
        {cfg && (
          <button
            onClick={save}
            disabled={saving}
            className="vt-btn-primary px-5 py-2 text-xs inline-flex items-center gap-1.5"
          >
            <Save className="w-3.5 h-3.5" /> {saving ? "Saving..." : "Save Changes"}
          </button>
        )}
      </div>

      {/* Top 4 Telemetry Cards */}
      <div className="grid grid-cols-2 lg:grid-cols-4 gap-4">
        <Meter label="CPU Usage" value={`${sys?.cpu_load_percent ?? 0}%`} pct={Math.min(100, sys?.cpu_load_percent ?? 0)} color="bg-success" />
        <Meter label="Process RAM" value={`${sys?.memory_mb ?? 0} MB`} pct={Math.min(100, ((sys?.memory_mb ?? 0) / 4096) * 100)} color="bg-ink" />
        <div className="vt-card p-5 flex flex-col justify-between gap-2">
          <div className="flex items-center justify-between">
            <span className="text-xs font-medium text-secondary">Inference Device</span>
            <span className="px-2 py-0.5 rounded-full bg-primary text-white text-[9.5px] font-bold uppercase">Active</span>
          </div>
          <div className="text-2xl font-bold font-mono uppercase text-text">{sys?.resolved_device || "—"}</div>
          <div className="text-[11px] text-muted">CPU Fallback Ready</div>
        </div>
        <Meter label="Disk Free" value={`${sys?.disk_free_gb ?? 0} GB`} pct={62} color="bg-ink" />
      </div>

      {cfg && (
        <form onSubmit={save} className="grid grid-cols-1 lg:grid-cols-2 gap-5">
          {/* Performance & Model Presets */}
          <div className="vt-card p-6 space-y-4">
            <h3 className="text-sm font-bold text-text">Performance &amp; Model Presets</h3>
            <div className="grid grid-cols-3 gap-2.5">
              {[
                { size: 320, fps: 5, label: "Low Power", sub: "320px · 5 FPS" },
                { size: 640, fps: 15, label: "Balanced", sub: "640px · 15 FPS" },
                { size: 960, fps: 25, label: "High Quality", sub: "960px · 25 FPS" },
              ].map((p) => {
                const active = Number(cfg.image_size) === p.size;
                return (
                  <button
                    key={p.size}
                    type="button"
                    onClick={() => setCfg({ ...cfg, image_size: p.size, target_fps: p.fps })}
                    className={`p-3 rounded-xl border text-left transition ${
                      active ? "border-primary bg-primary/[0.04]" : "border-border bg-bg hover:border-muted/60"
                    }`}
                  >
                    <div className="flex items-center justify-between">
                      <span className="text-xs font-bold text-text">{p.label}</span>
                      {active && <span className="w-2 h-2 rounded-full bg-primary" />}
                    </div>
                    <div className="text-[10.5px] font-mono text-secondary mt-1">{p.sub}</div>
                  </button>
                );
              })}
            </div>
            <div className="grid grid-cols-1 sm:grid-cols-2 gap-3">
              <div>
                <label className="text-xs font-medium text-secondary block mb-1.5">Default Model</label>
                <select
                  value={cfg.model_name}
                  onChange={(e) => setCfg({ ...cfg, model_name: e.target.value })}
                  className="w-full px-3 py-2 rounded-xl bg-bg border border-border text-xs text-text"
                >
                  <option value="yolov8m.pt">yolov8m.pt (High Accuracy)</option>
                  <option value="yolov8s.pt">yolov8s.pt (Balanced)</option>
                  <option value="yolov8n.pt">yolov8n.pt (Fastest)</option>
                  <option value="yolo11n.pt">yolo11n.pt (Local)</option>
                  <option value="yolo11s.pt">yolo11s.pt (Local)</option>
                  <option value="yolo11m.pt">yolo11m.pt (Local)</option>
                </select>
              </div>
              <div>
                <label className="text-xs font-medium text-secondary block mb-1.5">Hardware Device</label>
                <select
                  value={cfg.device}
                  onChange={(e) => setCfg({ ...cfg, device: e.target.value })}
                  className="w-full px-3 py-2 rounded-xl bg-bg border border-border text-xs text-text"
                >
                  <option value="auto">Auto (CUDA / MPS / CPU)</option>
                  <option value="cpu">CPU</option>
                  <option value="mps">Apple Silicon MPS</option>
                  <option value="cuda">NVIDIA CUDA</option>
                </select>
              </div>
            </div>
          </div>

          {/* Occupancy & Timezone */}
          <div className="vt-card p-6 space-y-4">
            <h3 className="text-sm font-bold text-text">Occupancy &amp; Timezone</h3>
            <div>
              <label className="text-xs font-medium text-secondary block mb-1.5">Display Timezone</label>
              <input
                value={cfg.default_timezone}
                onChange={(e) => setCfg({ ...cfg, default_timezone: e.target.value })}
                className="w-full px-3.5 py-2 rounded-xl bg-bg border border-border text-xs text-text"
              />
            </div>
            <div className="grid grid-cols-2 gap-3">
              <div>
                <label className="text-xs font-medium text-secondary block mb-1.5">Target FPS</label>
                <input
                  type="number"
                  min={1}
                  max={60}
                  value={cfg.target_fps}
                  onChange={(e) => setCfg({ ...cfg, target_fps: Number(e.target.value) })}
                  className="w-full px-3.5 py-2 rounded-xl bg-bg border border-border text-xs font-mono text-text"
                />
              </div>
              <div>
                <label className="text-xs font-medium text-secondary block mb-1.5">Confidence Threshold</label>
                <input
                  type="number"
                  step="0.05"
                  min={0.1}
                  max={0.95}
                  value={cfg.confidence_threshold}
                  onChange={(e) => setCfg({ ...cfg, confidence_threshold: Number(e.target.value) })}
                  className="w-full px-3.5 py-2 rounded-xl bg-bg border border-border text-xs font-mono text-text"
                />
              </div>
            </div>
          </div>

          {/* Privacy & Retention */}
          <div className="vt-card p-6 space-y-3.5">
            <h3 className="text-sm font-bold text-text">Privacy &amp; Retention</h3>
            <div className="flex items-center justify-between text-xs py-1">
              <span className="text-text font-medium flex items-center gap-1.5">
                <Lock className="w-3.5 h-3.5 text-success" /> Zero Facial Recognition / Biometrics
              </span>
              <span className="px-2 py-0.5 rounded-full bg-success/10 text-success text-[10.5px] font-bold">LOCKED ON</span>
            </div>
            <div className="flex items-center justify-between text-xs py-1">
              <span className="text-text font-medium flex items-center gap-1.5">
                <Lock className="w-3.5 h-3.5 text-success" /> Audio Capture Disabled
              </span>
              <span className="px-2 py-0.5 rounded-full bg-success/10 text-success text-[10.5px] font-bold">LOCKED ON</span>
            </div>
            <div className="flex items-center justify-between text-xs pt-2 border-t border-border">
              <span className="text-secondary font-medium">Retention Period (days)</span>
              <input
                type="number"
                min={1}
                max={365}
                value={cfg.retention_days}
                onChange={(e) => setCfg({ ...cfg, retention_days: Number(e.target.value) })}
                className="w-24 px-3 py-1.5 rounded-xl bg-bg border border-border text-xs font-mono text-text text-right"
              />
            </div>
          </div>

          {/* Notifications & Webhooks */}
          <div className="vt-card p-6 space-y-3.5">
            <h3 className="text-sm font-bold text-text">Notifications &amp; Webhooks</h3>
            <label className="flex items-center justify-between text-xs cursor-pointer py-1">
              <span className="text-text font-medium">External Webhook Integration</span>
              <input
                type="checkbox"
                checked={Boolean(cfg.alert_webhook_enabled)}
                onChange={(e) => setCfg({ ...cfg, alert_webhook_enabled: e.target.checked })}
                className="accent-primary w-4 h-4 rounded"
              />
            </label>
            <input
              disabled={!cfg.alert_webhook_enabled}
              placeholder="https://hooks.example.com/alerts"
              value={cfg.alert_webhook_url || ""}
              onChange={(e) => setCfg({ ...cfg, alert_webhook_url: e.target.value })}
              className="w-full px-3.5 py-2 rounded-xl bg-bg border border-border text-xs text-text disabled:opacity-45"
            />
            <p className="text-[11px] text-muted">Disabled by default. No external requests are sent unless explicitly enabled.</p>
          </div>
        </form>
      )}
    </div>
  );
}

function Meter({ label, value, pct, color }: { label: string; value: string; pct: number; color: string }) {
  return (
    <div className="vt-card p-5 space-y-3">
      <div className="text-xs font-medium text-secondary">{label}</div>
      <div className="text-2xl font-bold font-mono tabular-nums text-text">{value}</div>
      <div className="h-2 rounded-full bg-elevated overflow-hidden">
        <div className={`h-full rounded-full ${color}`} style={{ width: `${Math.max(4, Math.min(100, pct))}%` }} />
      </div>
    </div>
  );
}
