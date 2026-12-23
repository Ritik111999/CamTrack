import { useEffect, useState } from "react";
import { Plus, Trash2 } from "lucide-react";
import { toast } from "sonner";
import { alertService } from "@/services/api";
import type { Alert, AlertRule } from "@/types";

export default function Alerts() {
  const [alerts, setAlerts] = useState<Alert[]>([]);
  const [rules, setRules] = useState<AlertRule[]>([]);
  const [statusFilter, setStatusFilter] = useState("");
  const [severityFilter, setSeverityFilter] = useState("");
  const [ruleForm, setRuleForm] = useState({
    name: "",
    alert_type: "crowd_threshold_exceeded",
    severity: "warning",
    threshold: 10,
    duration_seconds: 15,
    cooldown_seconds: 60,
  });

  useEffect(() => {
    load();
  }, [statusFilter, severityFilter]);

  async function load() {
    try {
      const [aRes, rRes] = await Promise.all([
        alertService.list({
          status: statusFilter || undefined,
          severity: severityFilter || undefined,
        }),
        alertService.rules(),
      ]);
      setAlerts(aRes.data);
      setRules(rRes.data);
    } catch {}
  }

  async function ack(id: string) {
    try {
      await alertService.ack(id);
      toast.success("Alert acknowledged");
      load();
    } catch (e: any) {
      toast.error(e.response?.data?.detail || "Failed");
    }
  }

  async function resolve(id: string) {
    try {
      await alertService.resolve(id);
      toast.success("Alert resolved");
      load();
    } catch (e: any) {
      toast.error(e.response?.data?.detail || "Failed");
    }
  }

  async function createRule(e: React.FormEvent) {
    e.preventDefault();
    if (!ruleForm.name.trim()) return;
    try {
      await alertService.createRule(ruleForm);
      setRuleForm({ ...ruleForm, name: "" });
      toast.success("Alert rule created");
      load();
    } catch (err: any) {
      toast.error(err.response?.data?.detail || "Failed to create rule");
    }
  }

  async function delRule(id: string) {
    await alertService.deleteRule(id);
    toast.success("Rule deleted");
    load();
  }

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div>
          <h2 className="text-lg font-semibold tracking-tight">Alerts & Rules</h2>
          <p className="text-xs text-secondary">Configurable rules with cooldown suppression and acknowledgement history</p>
        </div>
        <div className="flex gap-2">
          <select
            value={statusFilter}
            onChange={(e) => setStatusFilter(e.target.value)}
            className="px-3 py-1.5 rounded-lg bg-sidebar border border-border text-sm text-text"
          >
            <option value="">All statuses</option>
            <option value="active">Active</option>
            <option value="acknowledged">Acknowledged</option>
            <option value="resolved">Resolved</option>
          </select>
          <select
            value={severityFilter}
            onChange={(e) => setSeverityFilter(e.target.value)}
            className="px-3 py-1.5 rounded-lg bg-sidebar border border-border text-sm text-text"
          >
            <option value="">All severities</option>
            <option value="information">Information</option>
            <option value="warning">Warning</option>
            <option value="critical">Critical</option>
          </select>
        </div>
      </div>

      <div className="vt-card p-4 overflow-x-auto">
        <h3 className="text-sm font-semibold mb-3">Alert History ({alerts.length})</h3>
        {alerts.length === 0 ? (
          <p className="text-xs text-secondary py-4">No alerts match the current filter.</p>
        ) : (
          <table className="w-full text-sm">
            <thead className="text-secondary text-xs uppercase border-b border-border">
              <tr>
                <th className="text-left pb-2">Type</th>
                <th className="text-left pb-2">Severity</th>
                <th className="text-left pb-2">Message</th>
                <th className="text-left pb-2">Triggered</th>
                <th className="text-left pb-2">Status</th>
                <th className="text-right pb-2">Actions</th>
              </tr>
            </thead>
            <tbody>
              {alerts.map((a) => (
                <tr key={a.id} className="border-b border-border">
                  <td className="py-2 text-xs font-mono">{a.alert_type}</td>
                  <td className="py-2 text-xs">
                    <span
                      className={`px-2 py-0.5 rounded-full ${
                        a.severity === "critical"
                          ? "bg-danger/20 text-rose-400"
                          : a.severity === "warning"
                          ? "bg-warning/20 text-amber-400"
                          : "bg-primary/20 text-teal-400"
                      }`}
                    >
                      {a.severity}
                    </span>
                  </td>
                  <td className="py-2 text-xs">{a.message}</td>
                  <td className="py-2 text-xs text-secondary">{new Date(a.triggered_at).toLocaleString()}</td>
                  <td className="py-2 text-xs">{a.status}</td>
                  <td className="py-2 text-right space-x-1">
                    {a.status === "active" && (
                      <button className="px-2 py-1 rounded text-xs bg-primary/15 text-teal-400 hover:bg-primary/25" onClick={() => ack(a.id)}>
                        Ack
                      </button>
                    )}
                    {a.status !== "resolved" && (
                      <button className="px-2 py-1 rounded text-xs bg-success/15 text-emerald-400 hover:bg-success/25" onClick={() => resolve(a.id)}>
                        Resolve
                      </button>
                    )}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        )}
      </div>

      <div className="vt-card p-4 space-y-4">
        <h3 className="text-sm font-semibold">Alert Rules</h3>
        <form onSubmit={createRule} className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-6 gap-2">
          <input
            required
            placeholder="Rule name"
            value={ruleForm.name}
            onChange={(e) => setRuleForm({ ...ruleForm, name: e.target.value })}
            className="lg:col-span-2 px-2.5 py-1.5 rounded-lg bg-sidebar border border-border text-xs text-text"
          />
          <select
            value={ruleForm.alert_type}
            onChange={(e) => setRuleForm({ ...ruleForm, alert_type: e.target.value })}
            className="px-2 py-1.5 rounded-lg bg-sidebar border border-border text-xs text-text"
          >
            <option value="crowd_threshold_exceeded">Crowd threshold</option>
            <option value="restricted_zone_entered">Restricted zone</option>
            <option value="excessive_dwell_time">Excessive dwell</option>
            <option value="max_occupancy_exceeded">Max occupancy</option>
            <option value="camera_disconnected">Camera disconnected</option>
          </select>
          <select
            value={ruleForm.severity}
            onChange={(e) => setRuleForm({ ...ruleForm, severity: e.target.value })}
            className="px-2 py-1.5 rounded-lg bg-sidebar border border-border text-xs text-text"
          >
            <option value="information">Info</option>
            <option value="warning">Warning</option>
            <option value="critical">Critical</option>
          </select>
          <input
            type="number"
            placeholder="Threshold"
            value={ruleForm.threshold}
            onChange={(e) => setRuleForm({ ...ruleForm, threshold: Number(e.target.value) })}
            className="px-2.5 py-1.5 rounded-lg bg-sidebar border border-border text-xs text-text"
          />
          <button type="submit" className="flex items-center justify-center gap-1 bg-primary text-zinc-950 font-semibold px-3 py-1.5 rounded-lg text-xs hover:bg-teal-400">
            <Plus className="w-3.5 h-3.5" /> Add Rule
          </button>
        </form>

        {rules.length > 0 && (
          <ul className="space-y-1.5">
            {rules.map((r) => (
              <li key={r.id} className="flex items-center justify-between text-xs p-2.5 rounded bg-elevated/70 border border-border">
                <div>
                  <span className="font-medium">{r.name}</span>
                  <span className="ml-2 text-secondary">{r.alert_type} · {r.severity} · threshold {r.threshold ?? "-"} · cooldown {r.cooldown_seconds}s</span>
                </div>
                <button onClick={() => delRule(r.id)} className="p-1 text-rose-400 hover:bg-danger/20 rounded">
                  <Trash2 className="w-3.5 h-3.5" />
                </button>
              </li>
            ))}
          </ul>
        )}
      </div>
    </div>
  );
}
