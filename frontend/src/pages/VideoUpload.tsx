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
    <div className="space-y-6">
      <div>
        <h2 className="text-lg font-semibold tracking-tight">Video Upload & Offline Analysis</h2>
        <p className="text-xs text-secondary">
          Processes uploaded videos chronologically using media timestamps. Offline counts never affect live occupancy.
        </p>
      </div>

      <div className="vt-card p-5 border border-dashed border-border flex flex-wrap items-center justify-between gap-4">
        <div className="flex items-center gap-3">
          <Upload className="w-6 h-6 text-primary" />
          <div>
            <div className="text-sm font-medium">{uploading ? "Uploading..." : "Upload MP4 / AVI / MOV / MKV / WebM"}</div>
            <div className="text-xs text-secondary">Safe generated filenames · max 2 GB · max 2 hours</div>
          </div>
        </div>
        <input
          type="file"
          accept=".mp4,.avi,.mov,.mkv,.webm"
          disabled={uploading}
          onChange={handleUpload}
          className="text-xs text-secondary"
        />
      </div>

      {selectedJob && (
        <div className="space-y-4">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div>
              <h3 className="text-sm font-semibold">{selectedJob.original_filename || selectedJob.filename}</h3>
              <p className="text-xs text-secondary">
                Status: <strong className="text-text">{selectedJob.status}</strong> · Progress: {Math.round(selectedJob.progress || 0)}% · Entries: {selectedJob.entries} · Exits: {selectedJob.exits}
              </p>
            </div>
            <div className="flex gap-2">
              {selectedJob.status !== "running" && (
                <button
                  onClick={() => startAnalysis(selectedJob.id)}
                  className="flex items-center gap-1.5 bg-primary text-zinc-950 font-semibold px-4 py-1.5 rounded-lg text-xs hover:bg-teal-400"
                >
                  <Play className="w-3.5 h-3.5" /> Start Analysis
                </button>
              )}
              {selectedJob.status === "running" && (
                <button
                  onClick={() => cancelJob(selectedJob.id)}
                  className="flex items-center gap-1.5 bg-danger/15 text-rose-400 border border-danger/30 px-3 py-1.5 rounded-lg text-xs"
                >
                  <Square className="w-3.5 h-3.5" /> Cancel
                </button>
              )}
              {selectedJob.has_csv && (
                <button
                  onClick={() => downloadCsv(selectedJob.id)}
                  className="flex items-center gap-1.5 bg-success/15 text-emerald-400 border border-success/30 px-3 py-1.5 rounded-lg text-xs"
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
            <div className="vt-card p-4">
              <h4 className="text-sm font-semibold mb-2">Annotated Playback</h4>
              <video
                controls
                src={videoService.outputUrl(selectedJob.id)}
                className="w-full max-h-[480px] rounded bg-black"
              />
            </div>
          )}
        </div>
      )}

      <div className="vt-card p-4 overflow-x-auto">
        <h3 className="text-sm font-semibold mb-3">Analysis Jobs ({jobs.length})</h3>
        {jobs.length === 0 ? (
          <p className="text-xs text-secondary">No videos uploaded yet.</p>
        ) : (
          <table className="w-full text-sm">
            <thead className="text-secondary text-xs uppercase border-b border-border">
              <tr>
                <th className="text-left pb-2">File</th>
                <th className="text-left pb-2">Status</th>
                <th className="text-left pb-2">Progress</th>
                <th className="text-right pb-2">Entries</th>
                <th className="text-right pb-2">Exits</th>
                <th className="text-right pb-2">Actions</th>
              </tr>
            </thead>
            <tbody>
              {jobs.map((j) => (
                <tr key={j.id} className="border-b border-border hover:bg-white/[0.02]">
                  <td className="py-2 text-xs cursor-pointer text-primary hover:underline" onClick={() => setSelectedJob(j)}>
                    {j.original_filename || j.filename}
                  </td>
                  <td className="py-2 text-xs">{j.status}</td>
                  <td className="py-2 w-40">
                    <div className="h-2 bg-white/10 rounded-full overflow-hidden">
                      <div className="h-full bg-primary transition-all" style={{ width: `${j.progress || 0}%` }} />
                    </div>
                  </td>
                  <td className="py-2 text-right font-mono text-xs text-emerald-400">{j.entries ?? 0}</td>
                  <td className="py-2 text-right font-mono text-xs text-amber-400">{j.exits ?? 0}</td>
                  <td className="py-2 text-right space-x-1">
                    {j.has_csv && (
                      <button onClick={() => downloadCsv(j.id)} className="p-1 text-emerald-400 hover:bg-success/20 rounded" title="CSV">
                        <Download className="w-3.5 h-3.5" />
                      </button>
                    )}
                    <button onClick={() => deleteJob(j.id)} className="p-1 text-rose-400 hover:bg-danger/20 rounded" title="Delete">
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
