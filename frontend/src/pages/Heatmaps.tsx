import { useEffect, useRef, useState } from "react";
import { Download, RotateCcw } from "lucide-react";
import { toast } from "sonner";
import { analyticsService, cameraService } from "@/services/api";
import type { Camera } from "@/types";

function jetColor(v: number): [number, number, number] {
  const x = Math.max(0, Math.min(1, v));
  const r = Math.min(1, Math.max(0, 1.5 - Math.abs(4 * x - 3)));
  const g = Math.min(1, Math.max(0, 1.5 - Math.abs(4 * x - 2)));
  const b = Math.min(1, Math.max(0, 1.5 - Math.abs(4 * x - 1)));
  return [Math.round(r * 255), Math.round(g * 255), Math.round(b * 255)];
}

export default function Heatmaps() {
  const [cameras, setCameras] = useState<Camera[]>([]);
  const [cameraId, setCameraId] = useState<string>("");
  const [opacity, setOpacity] = useState<number>(0.82);
  const [gridData, setGridData] = useState<{ grid: number[][]; width: number; height: number }>({
    grid: [],
    width: 0,
    height: 0,
  });
  const canvasRef = useRef<HTMLCanvasElement>(null);

  useEffect(() => {
    cameraService.list().then((r) => {
      setCameras(r.data);
      if (r.data.length > 0) setCameraId(r.data[0].id);
    });
  }, []);

  useEffect(() => {
    if (!cameraId) return;
    load();
    const iv = setInterval(load, 4000);
    return () => clearInterval(iv);
  }, [cameraId]);

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas || !gridData.width || !gridData.height) return;
    const ctx = canvas.getContext("2d");
    if (!ctx) return;
    const cw = canvas.width;
    const ch = canvas.height;
    ctx.clearRect(0, 0, cw, ch);
    const cellW = cw / gridData.width;
    const cellH = ch / gridData.height;
    for (let x = 0; x < gridData.width; x++) {
      for (let y = 0; y < gridData.height; y++) {
        const val = gridData.grid[x]?.[y] || 0;
        if (val <= 0.01) continue;
        const [r, g, b] = jetColor(val);
        ctx.fillStyle = `rgba(${r}, ${g}, ${b}, ${val * opacity})`;
        ctx.fillRect(x * cellW, y * cellH, Math.ceil(cellW), Math.ceil(cellH));
      }
    }
  }, [gridData, opacity]);

  async function load() {
    try {
      const res = await analyticsService.heatmap(cameraId);
      setGridData(res.data);
    } catch {}
  }

  async function exportPng() {
    if (!cameraId) return;
    try {
      const res = await analyticsService.heatmapPng(cameraId);
      const url = URL.createObjectURL(res.data);
      const a = document.createElement("a");
      a.href = url;
      a.download = `heatmap_${cameraId.slice(0, 8)}.png`;
      a.click();
      URL.revokeObjectURL(url);
      toast.success("Heatmap PNG exported");
    } catch {
      toast.error("Start the camera to export live heatmap PNG");
    }
  }

  async function reset() {
    if (!cameraId) return;
    try {
      await analyticsService.resetHeatmap(cameraId);
      toast.success("Heatmap reset");
      load();
    } catch {
      toast.error("Reset failed");
    }
  }

  const maxVal = gridData.grid.length
    ? Math.max(...gridData.grid.flatMap((col) => col))
    : 0;

  return (
    <div className="space-y-5">
      <div className="flex flex-wrap items-end justify-between gap-3 pt-1">
        <div>
          <h1 className="text-2xl sm:text-[28px] font-bold tracking-tight text-text">Movement Heatmaps</h1>
          <p className="text-xs sm:text-[13px] text-secondary mt-0.5">
            Camera image-plane activity &middot; Time-weighted accumulation &middot; Affected by perspective
          </p>
        </div>
        <div className="flex items-center gap-2">
          <button onClick={exportPng} className="vt-btn-secondary px-4 py-2 text-xs inline-flex items-center gap-1.5">
            <Download className="w-3.5 h-3.5" /> Export PNG
          </button>
          <button
            onClick={reset}
            className="px-4 py-2 rounded-full bg-primary/10 border border-primary/30 text-primary text-xs font-semibold hover:bg-primary/15 transition inline-flex items-center gap-1.5"
          >
            <RotateCcw className="w-3.5 h-3.5" /> Reset
          </button>
        </div>
      </div>

      {/* Control Strip */}
      <div className="vt-card p-3.5 flex flex-wrap gap-4 items-center justify-between">
        <select
          className="px-3.5 py-1.5 rounded-full bg-bg border border-border text-xs font-medium text-text focus:outline-none focus:border-primary"
          value={cameraId}
          onChange={(e) => setCameraId(e.target.value)}
        >
          {cameras.length === 0 && <option value="">No cameras</option>}
          {cameras.map((c) => (
            <option key={c.id} value={c.id}>{c.name}</option>
          ))}
        </select>

        <label className="flex items-center gap-3 text-xs font-medium text-secondary">
          <span>Opacity <strong className="font-mono text-text">{Math.round(opacity * 100)}%</strong></span>
          <input
            type="range"
            min="0.2"
            max="1"
            step="0.05"
            value={opacity}
            onChange={(e) => setOpacity(Number(e.target.value))}
            className="w-36 accent-primary"
          />
        </label>
      </div>

      {/* 75/25 Split */}
      <div className="grid grid-cols-1 xl:grid-cols-12 gap-5 items-start">
        <div className="xl:col-span-9 relative rounded-[22px] bg-stage border border-border shadow-card overflow-hidden aspect-video max-h-[560px] flex items-center justify-center">
          {gridData.width > 0 && gridData.height > 0 ? (
            <canvas ref={canvasRef} width={960} height={540} className="w-full h-full object-contain" />
          ) : (
            <span className="text-sm text-white/55 px-6 text-center">
              No heatmap data yet. Start a camera to accumulate movement observations.
            </span>
          )}

          <div className="absolute bottom-4 left-4 px-3.5 py-2 rounded-xl bg-black/75 backdrop-blur-md border border-white/10 text-[10px] font-mono text-white/85 flex flex-col gap-1 min-w-[240px]">
            <div className="h-2 rounded-full w-full" style={{ background: "linear-gradient(90deg, #2563EB, #10B981, #F59E0B, #EF4444)" }} />
            <div className="flex justify-between">
              <span>LOW (Blue)</span>
              <span>MOD (Green/Yellow)</span>
              <span>HIGH (Red)</span>
            </div>
          </div>
        </div>

        <div className="xl:col-span-3 space-y-4">
          <div className="vt-card p-5 space-y-3">
            <h3 className="text-sm font-bold text-text">Accumulation Grid</h3>
            <div className="space-y-2 text-xs">
              <div className="flex justify-between">
                <span className="text-secondary">Resolution</span>
                <span className="font-mono font-semibold text-text">
                  {gridData.width > 0 ? `${gridData.width} × ${gridData.height}` : "—"}
                </span>
              </div>
              <div className="flex justify-between">
                <span className="text-secondary">Peak Bucket</span>
                <span className="font-mono font-semibold text-primary">
                  {maxVal > 0 ? `${Math.round(maxVal * 100)}%` : "0%"}
                </span>
              </div>
            </div>
          </div>

          <div className="vt-card p-5 space-y-2.5">
            <div className="flex items-center justify-between">
              <h3 className="text-sm font-bold text-text">Data Efficiency</h3>
              <span className="px-2 py-0.5 rounded-full bg-success/10 text-success text-[10px] font-semibold">Active</span>
            </div>
            <p className="text-xs text-secondary leading-relaxed">
              Aggregated 2D buckets rendered server-side via Python/OpenCV. Zero raw video frames stored in the database.
            </p>
          </div>
        </div>
      </div>
    </div>
  );
}
