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
  const [opacity, setOpacity] = useState<number>(0.85);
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

  return (
    <div className="space-y-4">
      <div>
        <h2 className="text-lg font-semibold tracking-tight">Movement Heatmaps</h2>
        <p className="text-xs text-secondary">
          Time-weighted activity in the camera image plane (affected by camera perspective). Blue = low, Green = moderate, Yellow = high, Red = very high.
        </p>
      </div>

      <div className="vt-card p-4 flex flex-wrap gap-3 items-center">
        <select
          className="px-3 py-1.5 rounded-lg bg-sidebar border border-border text-sm text-text"
          value={cameraId}
          onChange={(e) => setCameraId(e.target.value)}
        >
          {cameras.length === 0 && <option value="">No cameras</option>}
          {cameras.map((c) => (
            <option key={c.id} value={c.id}>{c.name}</option>
          ))}
        </select>

        <label className="flex items-center gap-2 text-xs text-secondary">
          Opacity
          <input
            type="range"
            min="0.2"
            max="1"
            step="0.05"
            value={opacity}
            onChange={(e) => setOpacity(Number(e.target.value))}
          />
        </label>

        <button onClick={exportPng} className="flex items-center gap-1.5 bg-primary text-zinc-950 font-semibold px-3 py-1.5 rounded-lg text-xs hover:bg-teal-400">
          <Download className="w-3.5 h-3.5" /> Export PNG
        </button>
        <button onClick={reset} className="flex items-center gap-1.5 px-3 py-1.5 rounded-lg bg-danger/15 text-rose-400 border border-danger/30 text-xs hover:bg-danger/25">
          <RotateCcw className="w-3.5 h-3.5" /> Reset
        </button>
      </div>

      <div className="vt-card p-4 flex items-center justify-center bg-black/80 aspect-video max-h-[540px]">
        {gridData.width > 0 && gridData.height > 0 ? (
          <canvas ref={canvasRef} width={800} height={450} className="w-full h-full object-contain rounded" />
        ) : (
          <span className="text-sm text-secondary">No heatmap data yet. Start a camera to accumulate movement observations.</span>
        )}
      </div>
    </div>
  );
}
