import { useEffect, useState } from "react";
import { Download, Play, Square, Trash2, Upload } from "lucide-react";
import { toast } from "sonner";
import DrawingCanvas from "@/components/DrawingCanvas";
import { videoService } from "@/services/api";
import type { CountingLine, VideoJob, Zone } from "@/types";

export default function VideoUpload() {
  const [jobs, setJobs] = useState<VideoJob[]>([]);
  const [selectedJob, setSelectedJob] = useState<VideoJob | null>(null);
  const [localLines, setLocalLines] = useState<CountingLine[]>([]);
  const [localZones, setLocalZones] = useState<Zone[]>([]);
  const [uploading, setUploading] = useState(false);

  useEffect(() => {
    loadJobs();
    const iv = setInterval(loadJobs, 2500);
    return () => clearInterval(iv);
  }, []);

  async function loadJobs() {
    try {
      const res = await videoService.jobs();
      setJobs(res.data);
      if (selectedJob) {
        const updated = res.data.find((j) => j.id === selectedJob.id);
        if (updated) setSelectedJob(updated);
      }
    } catch {}
  }

  async function handleUpload(e: React.ChangeEvent<HTMLInputElement>) {
    const file = e.target.files?.[0];
    if (!file) return;
    setUploading(true);
    try {
      const res = await videoService.upload(file);
      toast.success("Video uploaded! Draw optional lines/zones, then click Start Analysis.");
      setSelectedJob(res.data);
      setLocalLines([]);
      setLocalZones([]);
      await loadJobs();
    } catch (err: any) {
      toast.error(err.response?.data?.detail || "Upload failed");
    } finally {
      setUploading(false);
    }
  }

  async function startAnalysis(jobId: string) {
    try {
      const res = await videoService.start(jobId, {
        lines: localLines.map((l) => ({
          id: l.id,
          name: l.name,
          point_a: l.point_a,
          point_b: l.point_b,
          reversed: l.reversed,
          dead_zone: l.dead_zone,
          stability_frames: l.stability_frames,
        })),
        zones: localZones.map((z) => ({
          id: z.id,
          name: z.name,
          zone_type: z.zone_type,
          polygon: z.polygon,
          boundary_tolerance: z.boundary_tolerance,
        })),
      });
      setSelectedJob(res.data);
      toast.success("Offline analysis started");
      await loadJobs();
    } catch (err: any) {
      toast.error(err.response?.data?.detail || "Failed to start analysis");
    }
  }

  async function downloadCsv(jobId: string) {
    try {
      const res = await videoService.csv(jobId);
      const url = URL.createObjectURL(new Blob([res.data], { type: "text/csv" }));
      const a = document.createElement("a");
      a.href = url;
      a.download = `video_analysis_${jobId.slice(0, 8)}.csv`;
      a.click();
      URL.revokeObjectURL(url);
    } catch {
      toast.error("CSV not available yet");
    }
  }

  async function cancelJob(id: string) {
    await videoService.cancel(id);
    toast.success("Analysis cancelled");
    loadJobs();
  }

  async function deleteJob(id: string) {
    if (!confirm("Delete uploaded video and generated outputs?")) return;
    await videoService.remove(id);
    if (selectedJob?.id === id) setSelectedJob(null);
    toast.success("Deleted");
    loadJobs();
  }

  return (
    <div className="space-y-5">
      <div className="flex flex-wrap items-center gap-3 pt-1">
        <h1 className="text-2xl sm:text-[28px] font-bold tracking-tight text-text">Video Lab</h1>
        <span className="px-3 py-1 rounded-full bg-elevated border border-border text-[11px] font-medium text-secondary">
          Offline sandbox &middot; Never mixed into live occupancy
        </span>
      </div>

      {/* Dropzone Card */}
      <div className="vt-card p-6 border-2 border-dashed border-border flex flex-wrap items-center justify-between gap-4 bg-card/70">
        <div className="flex items-center gap-4">
          <div className="w-12 h-12 rounded-2xl bg-primary/10 text-primary flex items-center justify-center shrink-0">
            <Upload className="w-5 h-5" />
          </div>
          <div>
            <div className="text-sm font-bold text-text">
              {uploading ? "Uploading..." : "Drop recorded MP4 / AVI / MOV / MKV / WebM video"}
            </div>
            <div className="text-xs text-secondary mt-0.5">
              Max 2 GB &middot; Max 2 hours &middot; Local decoder &middot; Safe generated filenames
            </div>
          </div>
        </div>
        <label className="vt-btn-secondary px-4 py-2 text-xs cursor-pointer">
          {uploading ? "Uploading..." : "Browse Video"}
          <input
            type="file"
            accept=".mp4,.avi,.mov,.mkv,.webm"
            disabled={uploading}
            onChange={handleUpload}
            className="hidden"
          />
        </label>
      </div>

      {selectedJob && (
        <div className="space-y-4">
          <div className="vt-card p-4 flex flex-wrap items-center justify-between gap-3">
            <div>
              <h3 className="text-sm font-bold text-text">{selectedJob.original_filename || selectedJob.filename}</h3>
              <p className="text-xs text-secondary font-mono mt-0.5">
                Status: <strong className="text-text uppercase">{selectedJob.status}</strong> &middot; {Math.round(selectedJob.progress || 0)}% &middot; Entries: {selectedJob.entries} &middot; Exits: {selectedJob.exits}
              </p>
            </div>
            <div className="flex gap-2">
              {selectedJob.status !== "running" && (
                <button onClick={() => startAnalysis(selectedJob.id)} className="vt-btn-primary px-4 py-2 text-xs inline-flex items-center gap-1.5">
                  <Play className="w-3.5 h-3.5" /> Start Analysis
                </button>
              )}
              {selectedJob.status === "running" && (
                <button
                  onClick={() => cancelJob(selectedJob.id)}
                  className="px-4 py-2 rounded-full bg-danger/10 text-danger border border-danger/25 text-xs font-semibold inline-flex items-center gap-1.5"
                >
                  <Square className="w-3.5 h-3.5" /> Cancel
                </button>
              )}
              {selectedJob.has_csv && (
                <button
                  onClick={() => downloadCsv(selectedJob.id)}
                  className="px-4 py-2 rounded-full bg-success/10 text-success border border-success/25 text-xs font-semibold inline-flex items-center gap-1.5"
                >
                  <Download className="w-3.5 h-3.5" /> CSV Report
                </button>
              )}
            </div>
          </div>

          <DrawingCanvas
            previewImageUrl={videoService.previewUrl(selectedJob.id)}
            localLines={localLines}
            localZones={localZones}
            onLocalChange={(nl, nz) => {
              setLocalLines(nl);
              setLocalZones(nz);
            }}
          />

          {selectedJob.has_output_video && selectedJob.status === "completed" && (
            <div className="rounded-[22px] bg-stage border border-border overflow-hidden shadow-card p-4 space-y-2">
              <div className="text-xs font-semibold text-white/85">Annotated Playback</div>
              <video
                controls
                src={videoService.outputUrl(selectedJob.id)}
                className="w-full max-h-[480px] rounded-xl bg-black"
              />
            </div>
          )}
        </div>
      )}

      {/* Analysis Jobs Queue */}
      <div className="vt-card p-5 overflow-x-auto">
        <h3 className="text-sm font-bold text-text mb-4">Analysis Jobs ({jobs.length})</h3>
        {jobs.length === 0 ? (
          <p className="text-xs text-muted py-4 text-center">No videos uploaded yet.</p>
        ) : (
          <table className="w-full text-sm">
            <thead className="text-muted text-[10.5px] font-bold uppercase tracking-wider border-b border-border">
              <tr>
                <th className="text-left pb-3">File</th>
                <th className="text-left pb-3">Status</th>
                <th className="text-left pb-3">Progress</th>
                <th className="text-right pb-3">Entries</th>
                <th className="text-right pb-3">Exits</th>
                <th className="text-right pb-3">Actions</th>
              </tr>
            </thead>
            <tbody>
              {jobs.map((j) => (
                <tr key={j.id} className="border-b border-border/60 last:border-none hover:bg-bg/60">
                  <td
                    className="py-3 text-xs font-semibold text-primary cursor-pointer hover:underline"
                    onClick={() => setSelectedJob(j)}
                  >
                    {j.original_filename || j.filename}
                  </td>
                  <td className="py-3">
                    <span
                      className={`px-2 py-0.5 rounded-full text-[10.5px] font-bold uppercase ${
                        j.status === "completed"
                          ? "bg-success/10 text-success"
                          : j.status === "running"
                          ? "bg-primary/10 text-primary"
                          : "bg-elevated text-secondary"
                      }`}
                    >
                      {j.status}
                    </span>
                  </td>
                  <td className="py-3 w-48">
                    <div className="flex items-center gap-2">
                      <div className="flex-1 h-2 bg-elevated rounded-full overflow-hidden">
                        <div
                          className={`h-full rounded-full transition-all ${j.status === "completed" ? "bg-success" : "bg-primary"}`}
                          style={{ width: `${j.progress || 0}%` }}
                        />
                      </div>
                      <span className="text-[11px] font-mono text-secondary w-9 text-right">{Math.round(j.progress || 0)}%</span>
                    </div>
                  </td>
                  <td className="py-3 text-right font-mono text-xs text-success font-semibold">{j.entries ?? 0}</td>
                  <td className="py-3 text-right font-mono text-xs text-warning font-semibold">{j.exits ?? 0}</td>
                  <td className="py-3 text-right whitespace-nowrap space-x-1">
                    {j.has_csv && (
                      <button
                        onClick={() => downloadCsv(j.id)}
                        className="px-2.5 py-1 rounded-full bg-bg border border-border text-[11px] font-medium text-text hover:bg-elevated"
                      >
                        CSV
                      </button>
                    )}
                    <button
                      onClick={() => deleteJob(j.id)}
                      className="p-1.5 text-danger/80 hover:bg-danger/10 rounded-lg align-middle"
                      title="Delete"
                    >
                      <Trash2 className="w-3.5 h-3.5" />
                    </button>
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        )}
      </div>
    </div>
  );
}
