import { useEffect, useState } from "react";
import { Activity, AlertTriangle, ArrowLeftRight, Download, FileText, Layers, Users } from "lucide-react";
import { toast } from "sonner";
import { reportService } from "@/services/api";

const TEMPLATES = [
  { id: "summary", label: "Daily Summary", desc: "Totals, peaks & uptime", icon: FileText },
  { id: "crossings", label: "Entry & Exit Report", desc: "Virtual line crossings", icon: ArrowLeftRight },
  { id: "zones", label: "Zone Visit Report", desc: "Dwell times & exits", icon: Layers },
  { id: "alerts", label: "Alert Report", desc: "Rule triggers & SLA", icon: AlertTriangle },
  { id: "camera-health", label: "Camera Health", desc: "Latency & reconnects", icon: Activity },
  { id: "occupancy", label: "Occupancy Snapshot", desc: "Area load & history", icon: Users },
];

export default function Reports() {
  const [reportType, setReportType] = useState("summary");
  const [days, setDays] = useState(7);
  const [preview, setPreview] = useState<any>(null);

  useEffect(() => {
    loadPreview();
  }, [reportType, days]);

  async function loadPreview() {
    try {
      if (reportType === "summary") setPreview((await reportService.summary(days)).data);
      else if (reportType === "crossings") setPreview((await reportService.crossings(days)).data);
      else if (reportType === "zones") setPreview((await reportService.zones(days)).data);
      else if (reportType === "alerts") setPreview((await reportService.alerts(days)).data);
      else setPreview(null);
    } catch {}
  }

  async function exportCsv() {
    try {
      const apiType = reportType === "occupancy" ? "summary" : reportType;
      const res = await reportService.export(apiType, days);
      const blob = new Blob([res.data], { type: "text/csv" });
      const url = URL.createObjectURL(blob);
      const a = document.createElement("a");
      a.href = url;
      a.download = `visiontrack_${reportType}_${days}d.csv`;
      a.click();
      URL.revokeObjectURL(url);
      toast.success("CSV report downloaded");
    } catch {
      toast.error("Export failed");
    }
  }

  return (
    <div className="space-y-5">
      <div className="flex flex-wrap items-end justify-between gap-3 pt-1">
        <div>
          <h1 className="text-2xl sm:text-[28px] font-bold tracking-tight text-text">Reports &amp; Exports</h1>
          <p className="text-xs sm:text-[13px] text-secondary mt-0.5">
            Formula-injection protected CSV exports &middot; Timezone-aware UTC storage &middot; Asia/Kolkata display
          </p>
        </div>
        <button onClick={exportCsv} className="vt-btn-primary px-5 py-2.5 text-xs inline-flex items-center gap-2">
          <Download className="w-4 h-4" /> Export CSV
        </button>
      </div>

      {/* 6 Report Template Cards */}
      <div className="grid grid-cols-2 sm:grid-cols-3 xl:grid-cols-6 gap-3">
        {TEMPLATES.map((t) => {
          const active = reportType === t.id;
          const Icon = t.icon;
          return (
            <button
              key={t.id}
              onClick={() => setReportType(t.id)}
              className={`text-left p-4 rounded-2xl bg-card border transition flex flex-col gap-2.5 ${
                active
                  ? "border-primary shadow-sm bg-primary/[0.03]"
                  : "border-border hover:border-muted/60"
              }`}
            >
              <div className="flex items-center justify-between w-full">
                <span
                  className={`w-8 h-8 rounded-xl flex items-center justify-center ${
                    active ? "bg-primary/15 text-primary" : "bg-bg text-text"
                  }`}
                >
                  <Icon className="w-4 h-4" />
                </span>
                {active && <span className="w-2 h-2 rounded-full bg-primary" />}
              </div>
              <div>
                <div className="text-[13px] font-bold text-text">{t.label}</div>
                <div className="text-[11px] text-muted mt-0.5">{t.desc}</div>
              </div>
            </button>
          );
        })}
      </div>

      {/* Filter Bar */}
      <div className="vt-card p-3 flex flex-wrap items-center justify-between gap-3">
        <div className="inline-flex p-1 rounded-full bg-bg border border-border">
          {[
            { label: "Last 24 hours", val: 1 },
            { label: "Last 7 days", val: 7 },
            { label: "Last 30 days", val: 30 },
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
        <span className="px-3 py-1 rounded-full bg-bg border border-border text-[11px] font-mono text-secondary">
          TZ &middot; Asia/Kolkata (UTC+5:30)
        </span>
      </div>

      {/* Print-Grade Ledger Preview */}
      <div className="vt-card p-6 overflow-x-auto space-y-5">
        <div className="flex items-center justify-between border-b border-border pb-4">
          <div>
            <h3 className="text-sm font-bold text-text">Report Preview</h3>
            <p className="text-[11px] text-muted mt-0.5">Reconstructed from persisted UTC events</p>
          </div>
          <span className="px-2.5 py-1 rounded-lg bg-bg border border-border text-[11px] font-mono text-secondary">
            Format: CSV (UTF-8)
          </span>
        </div>

        {!preview ? (
          <p className="text-xs text-secondary py-6 text-center">Click Export CSV to download this report.</p>
        ) : Array.isArray(preview) ? (
          preview.length === 0 ? (
            <p className="text-xs text-muted py-6 text-center">No rows for this period yet.</p>
          ) : (
            <table className="w-full text-xs">
              <thead className="text-muted text-[10.5px] font-bold uppercase tracking-wider border-b border-border">
                <tr>
                  {Object.keys(preview[0]).map((k) => (
                    <th key={k} className="text-left pb-2.5 pr-4">{k.replace(/_/g, " ")}</th>
                  ))}
                </tr>
              </thead>
              <tbody>
                {preview.slice(0, 50).map((row, i) => (
                  <tr key={i} className="border-b border-border/60 last:border-none">
                    {Object.values(row).map((v, j) => (
                      <td key={j} className="py-2.5 pr-4 font-mono tabular-nums text-text">
                        {v === null ? "—" : String(v)}
                      </td>
                    ))}
                  </tr>
                ))}
              </tbody>
            </table>
          )
        ) : (
          <div className="grid grid-cols-2 sm:grid-cols-3 lg:grid-cols-4 gap-3.5">
            {Object.entries(preview).map(([k, v]) => (
              <div key={k} className="p-4 rounded-xl bg-bg border border-border">
                <div className="text-[11px] text-secondary capitalize">{k.replace(/_/g, " ")}</div>
                <div className="text-2xl font-mono font-bold text-text mt-1 tabular-nums">{String(v)}</div>
              </div>
            ))}
          </div>
        )}

        <div className="pt-3 border-t border-border flex flex-wrap items-center justify-between gap-2 text-[11px] text-muted">
          <span className="px-2.5 py-1 rounded-full bg-bg border border-border font-mono">
            CSV sanitized against spreadsheet formula injection (= + - @)
          </span>
          <span>Anonymous session-scoped counts &middot; Zero biometric data</span>
        </div>
      </div>
    </div>
  );
}
