import { useEffect, useState } from "react";
import { Download } from "lucide-react";
import { toast } from "sonner";
import { reportService } from "@/services/api";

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
      const res = await reportService.export(reportType, days);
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
    <div className="space-y-4">
      <div>
        <h2 className="text-lg font-semibold tracking-tight">Reports & CSV Export</h2>
        <p className="text-xs text-secondary">
          All CSV exports are protected against spreadsheet formula injection. Timestamps stored in UTC.
        </p>
      </div>

      <div className="vt-card p-4 flex flex-wrap gap-3 items-center">
        <select
          value={reportType}
          onChange={(e) => setReportType(e.target.value)}
          className="px-3 py-1.5 rounded-lg bg-sidebar border border-border text-sm text-text"
        >
          <option value="summary">Daily Summary</option>
          <option value="crossings">Entry & Exit Crossings</option>
          <option value="zones">Zone Visits & Dwell</option>
          <option value="alerts">Alert History</option>
          <option value="camera-health">Camera Health</option>
        </select>

        <select
          value={days}
          onChange={(e) => setDays(Number(e.target.value))}
          className="px-3 py-1.5 rounded-lg bg-sidebar border border-border text-sm text-text"
        >
          <option value={1}>Last 24 hours</option>
          <option value={7}>Last 7 days</option>
          <option value={30}>Last 30 days</option>
        </select>

        <button
          onClick={exportCsv}
          className="flex items-center gap-1.5 bg-primary text-zinc-950 font-semibold px-4 py-1.5 rounded-lg text-sm hover:bg-teal-400"
        >
          <Download className="w-4 h-4" /> Export CSV
        </button>
      </div>

      <div className="vt-card p-4 overflow-x-auto">
        <h3 className="text-sm font-semibold mb-3">Report Preview</h3>
        {!preview ? (
          <p className="text-xs text-secondary">Click Export CSV to download this report.</p>
        ) : Array.isArray(preview) ? (
          preview.length === 0 ? (
            <p className="text-xs text-secondary">No rows for this period yet.</p>
          ) : (
            <table className="w-full text-xs">
              <thead className="text-secondary uppercase border-b border-border">
                <tr>
                  {Object.keys(preview[0]).map((k) => (
                    <th key={k} className="text-left pb-2 pr-3">{k}</th>
                  ))}
                </tr>
              </thead>
              <tbody>
                {preview.slice(0, 50).map((row, i) => (
                  <tr key={i} className="border-b border-border">
                    {Object.values(row).map((v, j) => (
                      <td key={j} className="py-1.5 pr-3 font-mono">{v === null ? "-" : String(v)}</td>
                    ))}
                  </tr>
                ))}
              </tbody>
            </table>
          )
        ) : (
          <div className="grid grid-cols-2 sm:grid-cols-3 lg:grid-cols-4 gap-3">
            {Object.entries(preview).map(([k, v]) => (
              <div key={k} className="p-3 rounded-lg bg-elevated/70 border border-border">
                <div className="text-[11px] uppercase text-secondary">{k.replace(/_/g, " ")}</div>
                <div className="text-lg font-mono font-semibold mt-0.5">{String(v)}</div>
              </div>
            ))}
          </div>
        )}
      </div>
    </div>
  );
}
