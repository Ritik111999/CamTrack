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

  const activeCount = alerts.filter((a) => a.status === "active").length;
  const ackCount = alerts.filter((a) => a.status === "acknowledged").length;
  const resCount = alerts.filter((a) => a.status === "resolved").length;

  return (
    <div className="space-y-5">
      <div className="flex flex-wrap items-center justify-between gap-3 pt-1">
        <div className="flex flex-wrap items-center gap-2.5">
          <h1 className="text-2xl sm:text-[28px] font-bold tracking-tight text-text">Alerts &amp; Rules</h1>
          <span className="px-2.5 py-1 rounded-full bg-primary/10 text-primary text-[11px] font-semibold">
            {activeCount} Active
          </span>
          <span className="px-2.5 py-1 rounded-full bg-warning/10 text-warning text-[11px] font-semibold">
            {ackCount} Acknowledged
          </span>
          <span className="px-2.5 py-1 rounded-full bg-success/10 text-success text-[11px] font-semibold">
            {resCount} Resolved
          </span>
        </div>
        <div className="flex gap-2">
          <select
            value={statusFilter}
            onChange={(e) => setStatusFilter(e.target.value)}
            className="px-3 py-1.5 rounded-full bg-card border border-border text-xs font-medium text-text focus:outline-none focus:border-primary"
          >
            <option value="">All statuses</option>
            <option value="active">Active</option>
            <option value="acknowledged">Acknowledged</option>
            <option value="resolved">Resolved</option>
          </select>
          <select
            value={severityFilter}
            onChange={(e) => setSeverityFilter(e.target.value)}
            className="px-3 py-1.5 rounded-full bg-card border border-border text-xs font-medium text-text focus:outline-none focus:border-primary"
          >
            <option value="">All severities</option>
            <option value="information">Information</option>
            <option value="warning">Warning</option>
            <option value="critical">Critical</option>
          </select>
        </div>
      </div>

      {/* 65/35 Bento Split */}
      <div className="grid grid-cols-1 xl:grid-cols-12 gap-5 items-start">
        <div className="xl:col-span-8 vt-card p-5 overflow-x-auto">
          <h3 className="text-sm font-bold text-text mb-4">Alert Feed ({alerts.length})</h3>
          {alerts.length === 0 ? (
            <p className="text-xs text-muted py-8 text-center">No alerts match the current filter.</p>
          ) : (
            <table className="w-full text-sm">
              <thead className="text-muted text-[10.5px] font-bold uppercase tracking-wider border-b border-border">
                <tr>
                  <th className="text-left pb-3">Type</th>
                  <th className="text-left pb-3">Severity</th>
                  <th className="text-left pb-3">Message</th>
                  <th className="text-left pb-3">Triggered</th>
                  <th className="text-left pb-3">Status</th>
                  <th className="text-right pb-3">Actions</th>
                </tr>
              </thead>
              <tbody>
                {alerts.map((a) => (
                  <tr key={a.id} className="border-b border-border/60 last:border-none">
                    <td className="py-3 text-xs font-mono text-text">{a.alert_type}</td>
                    <td className="py-3 text-xs">
                      <span
                        className={`px-2 py-0.5 rounded-full text-[10.5px] font-bold uppercase ${
                          a.severity === "critical"
                            ? "bg-danger/10 text-danger"
                            : a.severity === "warning"
                            ? "bg-warning/10 text-warning"
                            : "bg-success/10 text-success"
                        }`}
                      >
                        {a.severity}
                      </span>
                    </td>
                    <td className="py-3 text-xs text-text">{a.message}</td>
                    <td className="py-3 text-[11px] font-mono text-secondary whitespace-nowrap">
                      {new Date(a.triggered_at).toLocaleString()}
                    </td>
                    <td className="py-3 text-xs capitalize text-secondary">{a.status}</td>
                    <td className="py-3 text-right whitespace-nowrap space-x-1.5">
                      {a.status === "active" && (
                        <button
                          className="px-2.5 py-1 rounded-full text-[11px] font-medium bg-bg border border-border text-text hover:bg-elevated"
                          onClick={() => ack(a.id)}
                        >
                          Ack
                        </button>
                      )}
                      {a.status !== "resolved" && (
                        <button
                          className="px-2.5 py-1 rounded-full text-[11px] font-medium bg-success/10 text-success border border-success/25 hover:bg-success/15"
                          onClick={() => resolve(a.id)}
                        >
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

        <div className="xl:col-span-4 vt-card p-5 space-y-4">
          <h3 className="text-sm font-bold text-text">Alert Rules Engine</h3>
          {rules.length > 0 && (
            <ul className="space-y-2">
              {rules.map((r) => (
                <li key={r.id} className="flex items-center justify-between text-xs p-3 rounded-xl bg-bg border border-border gap-2">
                  <div className="min-w-0">
                    <div className="font-semibold text-text truncate">{r.name}</div>
                    <div className="text-[11px] text-secondary mt-0.5 truncate">
                      {r.alert_type} &middot; {r.severity} &middot; {r.cooldown_seconds}s cooldown
                    </div>
                  </div>
                  <button onClick={() => delRule(r.id)} className="p-1.5 text-danger/80 hover:bg-danger/10 rounded-lg shrink-0">
                    <Trash2 className="w-3.5 h-3.5" />
                  </button>
                </li>
              ))}
            </ul>
          )}

          <form onSubmit={createRule} className="pt-3 border-t border-border space-y-2.5">
            <div className="text-xs font-bold text-text">Quick Add Rule</div>
            <input
              required
              placeholder="Rule name"
              value={ruleForm.name}
              onChange={(e) => setRuleForm({ ...ruleForm, name: e.target.value })}
              className="w-full px-3 py-2 rounded-xl bg-bg border border-border text-xs text-text focus:outline-none focus:border-primary"
            />
            <div className="grid grid-cols-2 gap-2">
              <select
                value={ruleForm.alert_type}
                onChange={(e) => setRuleForm({ ...ruleForm, alert_type: e.target.value })}
                className="px-2.5 py-2 rounded-xl bg-bg border border-border text-xs text-text"
              >
                <option value="crowd_threshold_exceeded">Crowd threshold</option>
                <option value="restricted_zone_entered">Restricted zone</option>
                <option value="excessive_dwell_time">Excessive dwell</option>
                <option value="max_occupancy_exceeded">Max occupancy</option>
                <option value="camera_disconnected">Camera offline</option>
              </select>
              <select
                value={ruleForm.severity}
                onChange={(e) => setRuleForm({ ...ruleForm, severity: e.target.value })}
                className="px-2.5 py-2 rounded-xl bg-bg border border-border text-xs text-text"
              >
                <option value="information">Info</option>
                <option value="warning">Warning</option>
                <option value="critical">Critical</option>
              </select>
            </div>
            <div className="flex gap-2">
              <input
                type="number"
                placeholder="Threshold"
                value={ruleForm.threshold}
                onChange={(e) => setRuleForm({ ...ruleForm, threshold: Number(e.target.value) })}
                className="w-28 px-3 py-2 rounded-xl bg-bg border border-border text-xs font-mono text-text"
              />
              <button type="submit" className="flex-1 flex items-center justify-center gap-1 vt-btn-primary px-3 py-2 text-xs">
                <Plus className="w-3.5 h-3.5" /> Add Rule
              </button>
            </div>
          </form>
        </div>
      </div>
    </div>
  );
}
