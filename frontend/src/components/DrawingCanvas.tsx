import { useEffect, useRef, useState } from "react";
import { ArrowLeftRight, Check, Plus, Trash2 } from "lucide-react";
import { toast } from "sonner";
import { cameraService, lineService, zoneService } from "@/services/api";
import type { CountingLine, Point, Zone } from "@/types";

type Mode = "none" | "line" | "polygon";

const ZONE_COLORS: Record<string, string> = {
  general: "#14B8A6",
  entry: "#22C55E",
  exit: "#F59E0B",
  restricted: "#EF4444",
  waiting: "#8B5CF6",
  queue: "#06B6D4",
  staff_only: "#EC4899",
  ignore: "#64748B",
};

/**
 * Computes rendered image rect inside an `object-contain` container so
 * normalized (0..1) coordinates remain accurate across resizes & letterboxing.
 */
function getContainedRect(container: DOMRect, img: HTMLImageElement | null) {
  const natW = img?.naturalWidth || container.width;
  const natH = img?.naturalHeight || container.height;
  const scale = Math.min(container.width / natW, container.height / natH);
  const w = natW * scale;
  const h = natH * scale;
  return { x: (container.width - w) / 2, y: (container.height - h) / 2, w, h };
}

export default function DrawingCanvas({
  cameraId,
  previewImageUrl,
  localLines,
  localZones,
  onLocalChange,
}: {
  cameraId?: string;
  previewImageUrl?: string;
  localLines?: CountingLine[];
  localZones?: Zone[];
  onLocalChange?: (lines: CountingLine[], zones: Zone[]) => void;
}) {
  const [lines, setLines] = useState<CountingLine[]>(localLines || []);
  const [zones, setZones] = useState<Zone[]>(localZones || []);
  const [mode, setMode] = useState<Mode>("none");
  const [points, setPoints] = useState<Point[]>([]);
  const [lineName, setLineName] = useState("Main Line");
  const [zoneName, setZoneName] = useState("Reception");
  const [zoneType, setZoneType] = useState("general");
  const [maxOcc, setMaxOcc] = useState("");
  const [maxDwell, setMaxDwell] = useState("");
  const [imgBox, setImgBox] = useState({ x: 0, y: 0, w: 640, h: 360 });
  const containerRef = useRef<HTMLDivElement>(null);
  const imgRef = useRef<HTMLImageElement>(null);

  const isLocal = Boolean(previewImageUrl && !cameraId);

  useEffect(() => {
    if (cameraId) load();
  }, [cameraId]);

  useEffect(() => {
    const updateBox = () => {
      if (!containerRef.current) return;
      const rect = containerRef.current.getBoundingClientRect();
      setImgBox(getContainedRect(rect, imgRef.current));
    };
    updateBox();
    window.addEventListener("resize", updateBox);
    return () => window.removeEventListener("resize", updateBox);
  }, []);

  async function load() {
    if (!cameraId) return;
    try {
      const [lRes, zRes] = await Promise.all([lineService.list(cameraId), zoneService.list(cameraId)]);
      setLines(lRes.data);
      setZones(zRes.data);
    } catch {}
  }

  function handleCanvasClick(e: React.MouseEvent) {
    if (mode === "none" || !containerRef.current) return;
    const rect = containerRef.current.getBoundingClientRect();
    const box = getContainedRect(rect, imgRef.current);
    setImgBox(box);
    const nx = Math.min(1, Math.max(0, (e.clientX - rect.left - box.x) / Math.max(box.w, 1)));
    const ny = Math.min(1, Math.max(0, (e.clientY - rect.top - box.y) / Math.max(box.h, 1)));
    const next = [...points, { x: Number(nx.toFixed(4)), y: Number(ny.toFixed(4)) }];
    setPoints(next);
    if (mode === "line" && next.length === 2) {
      saveLine(next[0], next[1]);
    }
  }

  async function saveLine(a: Point, b: Point) {
    const name = lineName.trim() || `Line ${lines.length + 1}`;
    if (isLocal) {
      const created: CountingLine = {
        id: `local-line-${Date.now()}`,
        camera_id: "offline",
        name,
        point_a: a,
        point_b: b,
        entry_side_label: "Entry",
        exit_side_label: "Exit",
        reversed: false,
        enabled: true,
        dead_zone: 0.02,
        stability_frames: 2,
        crossing_sensitivity: 1,
        created_at: new Date().toISOString(),
      };
      const nl = [...lines, created];
      setLines(nl);
      onLocalChange?.(nl, zones);
      setPoints([]);
      setMode("none");
      return;
    }
    try {
      await lineService.create(cameraId!, {
        name,
        point_a: a,
        point_b: b,
        entry_side_label: "Entry",
        exit_side_label: "Exit",
        enabled: true,
      });
      toast.success("Counting line saved");
      setPoints([]);
      setMode("none");
      await load();
    } catch (err: any) {
      toast.error(err.response?.data?.detail || "Failed to save line");
    }
  }

  async function finishZone() {
    if (points.length < 3) {
      toast.error("Polygon zone needs at least 3 points");
      return;
    }
    const name = zoneName.trim() || `Zone ${zones.length + 1}`;
    const color = ZONE_COLORS[zoneType] || "#14B8A6";
    if (isLocal) {
      const created: Zone = {
        id: `local-zone-${Date.now()}`,
        camera_id: "offline",
        name,
        zone_type: zoneType,
        color,
        polygon: points,
        max_occupancy: maxOcc ? Number(maxOcc) : null,
        max_dwell_time_seconds: maxDwell ? Number(maxDwell) : null,
        alert_threshold: 1,
        alert_cooldown_seconds: 60,
        boundary_tolerance: 0.01,
        enabled: true,
        created_at: new Date().toISOString(),
      };
      const nz = [...zones, created];
      setZones(nz);
      onLocalChange?.(lines, nz);
      setPoints([]);
      setMode("none");
      return;
    }
    try {
      await zoneService.create(cameraId!, {
        name,
        zone_type: zoneType,
        color,
        polygon: points,
        max_occupancy: maxOcc ? Number(maxOcc) : null,
        max_dwell_time_seconds: maxDwell ? Number(maxDwell) : null,
        enabled: true,
      });
      toast.success("Zone saved");
      setPoints([]);
      setMode("none");
      await load();
    } catch (err: any) {
      toast.error(err.response?.data?.detail || "Invalid zone polygon");
    }
  }

  async function reverseLine(line: CountingLine) {
    if (isLocal) {
      const nl = lines.map((l) => (l.id === line.id ? { ...l, reversed: !l.reversed } : l));
      setLines(nl);
      onLocalChange?.(nl, zones);
      return;
    }
    await lineService.update(line.id, { reversed: !line.reversed });
    load();
  }

  async function removeLine(id: string) {
    if (isLocal) {
      const nl = lines.filter((l) => l.id !== id);
      setLines(nl);
      onLocalChange?.(nl, zones);
      return;
    }
    await lineService.remove(id);
    toast.success("Line deleted");
    load();
  }

  async function removeZone(id: string) {
    if (isLocal) {
      const nz = zones.filter((z) => z.id !== id);
      setZones(nz);
      onLocalChange?.(lines, nz);
      return;
    }
    await zoneService.remove(id);
    toast.success("Zone deleted");
    load();
  }

  const toPx = (p: Point) => ({ x: imgBox.x + p.x * imgBox.w, y: imgBox.y + p.y * imgBox.h });
  const imgSrc = previewImageUrl || (cameraId ? cameraService.streamUrl(cameraId) : "");

  return (
    <div className="vt-card p-4 space-y-4">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div className="flex flex-wrap items-center gap-2">
          <button
            className={`flex items-center gap-1 px-3 py-1.5 rounded-lg text-xs border ${
              mode === "line" ? "bg-success/20 text-emerald-400 border-success/40" : "bg-elevated/70 border-border text-secondary"
            }`}
            onClick={() => {
              setMode("line");
              setPoints([]);
            }}
          >
            <Plus className="w-3.5 h-3.5" /> Draw Line (2 pts)
          </button>
          <button
            className={`flex items-center gap-1 px-3 py-1.5 rounded-lg text-xs border ${
              mode === "polygon" ? "bg-primary/20 text-primary border-primary/40" : "bg-elevated/70 border-border text-secondary"
            }`}
            onClick={() => {
              setMode("polygon");
              setPoints([]);
            }}
          >
            <Plus className="w-3.5 h-3.5" /> Draw Zone (3+ pts)
          </button>
          {mode !== "none" && (
            <button
              className="px-2.5 py-1.5 rounded-lg text-xs bg-elevated/70 border border-border text-secondary"
              onClick={() => {
                setMode("none");
                setPoints([]);
              }}
            >
              Cancel
            </button>
          )}
        </div>

        {mode === "line" && (
          <input
            placeholder="Line name"
            value={lineName}
            onChange={(e) => setLineName(e.target.value)}
            className="px-2.5 py-1 rounded bg-sidebar border border-border text-xs text-text"
          />
        )}
        {mode === "polygon" && (
          <div className="flex flex-wrap gap-2">
            <input
              placeholder="Zone name"
              value={zoneName}
              onChange={(e) => setZoneName(e.target.value)}
              className="px-2.5 py-1 rounded bg-sidebar border border-border text-xs text-text w-28"
            />
            <select
              value={zoneType}
              onChange={(e) => setZoneType(e.target.value)}
              className="px-2 py-1 rounded bg-sidebar border border-border text-xs text-text"
            >
              {Object.keys(ZONE_COLORS).map((zt) => (
                <option key={zt} value={zt}>{zt}</option>
              ))}
            </select>
            <input
              type="number"
              placeholder="Max ppl"
              value={maxOcc}
              onChange={(e) => setMaxOcc(e.target.value)}
              className="px-2 py-1 rounded bg-sidebar border border-border text-xs text-text w-20"
            />
            <input
              type="number"
              placeholder="Max dwell s"
              value={maxDwell}
              onChange={(e) => setMaxDwell(e.target.value)}
              className="px-2 py-1 rounded bg-sidebar border border-border text-xs text-text w-24"
            />
            {points.length >= 3 && (
              <button
                onClick={finishZone}
                className="flex items-center gap-1 px-2.5 py-1 rounded bg-primary text-zinc-950 font-semibold text-xs"
              >
                <Check className="w-3.5 h-3.5" /> Save Zone
              </button>
            )}
          </div>
        )}
      </div>

      <div
        ref={containerRef}
        onClick={handleCanvasClick}
        className={`relative bg-black rounded-lg overflow-hidden aspect-video select-none border border-border/60 ${
          mode !== "none" ? "cursor-crosshair" : "cursor-default"
        }`}
      >
        {imgSrc && (
          <img
            ref={imgRef}
            src={imgSrc}
            alt="Camera feed for drawing"
            className="w-full h-full object-contain pointer-events-none"
            onLoad={() => {
              if (!containerRef.current) return;
              setImgBox(getContainedRect(containerRef.current.getBoundingClientRect(), imgRef.current));
            }}
          />
        )}

        <svg className="absolute inset-0 w-full h-full pointer-events-none">
          {zones.map((z) => {
            const ptsStr = z.polygon.map((p) => {
              const px = toPx(p);
              return `${px.x},${px.y}`;
            }).join(" ");
            const first = z.polygon[0] ? toPx(z.polygon[0]) : { x: 0, y: 0 };
            return (
              <g key={z.id}>
                <polygon
                  points={ptsStr}
                  fill={z.color}
                  fillOpacity={0.2}
                  stroke={z.color}
                  strokeWidth={2}
                />
                <text x={first.x + 6} y={Math.max(first.y + 16, 16)} fill={z.color} fontSize="12" fontWeight="600">
                  {z.name}
                </text>
              </g>
            );
          })}

          {lines.map((l) => {
            const a = toPx(l.point_a);
            const b = toPx(l.point_b);
            const mx = (a.x + b.x) / 2;
            const my = (a.y + b.y) / 2;
            const dx = b.x - a.x;
            const dy = b.y - a.y;
            const len = Math.max(Math.hypot(dx, dy), 1);
            const dir = l.reversed ? -1 : 1;
            const nx = (-dy / len) * 26 * dir;
            const ny = (dx / len) * 26 * dir;
            const color = l.reversed ? "#EF4444" : "#22C55E";
            return (
              <g key={l.id}>
                <line x1={a.x} y1={a.y} x2={b.x} y2={b.y} stroke={color} strokeWidth={3} />
                <circle cx={a.x} cy={a.y} r={5} fill={color} />
                <circle cx={b.x} cy={b.y} r={5} fill={color} />
                <line x1={mx} y1={my} x2={mx + nx} y2={my + ny} stroke={color} strokeWidth={2} />
                <text x={mx + nx + 4} y={my + ny + 4} fill={color} fontSize="11" fontWeight="600">
                  {l.name} ({l.entry_side_label})
                </text>
              </g>
            );
          })}

          {points.length > 0 && (
            <g>
              {points.map((p, idx) => {
                const px = toPx(p);
                return <circle key={idx} cx={px.x} cy={px.y} r={5} fill="#F4F4F5" stroke="#14B8A6" strokeWidth={2} />;
              })}
              {points.length >= 2 && (
                <polyline
                  points={points.map((p) => { const px = toPx(p); return `${px.x},${px.y}`; }).join(" ")}
                  fill="none"
                  stroke="#14B8A6"
                  strokeWidth={2}
                  strokeDasharray="6 4"
                />
              )}
            </g>
          )}
        </svg>

        {mode !== "none" && (
          <div className="absolute top-2 left-2 bg-black/80 text-white text-xs px-2.5 py-1 rounded">
            {mode === "line"
              ? `Click ${2 - points.length} more point${2 - points.length === 1 ? "" : "s"} to draw counting line`
              : `${points.length} point${points.length === 1 ? "" : "s"} placed — click Save Zone when ≥ 3 points`}
          </div>
        )}
      </div>

      <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
        <div>
          <h4 className="text-xs font-semibold text-secondary uppercase mb-2">Counting Lines ({lines.length})</h4>
          {lines.length === 0 ? (
            <p className="text-xs text-secondary">No lines defined.</p>
          ) : (
            <ul className="space-y-1.5">
              {lines.map((l) => (
                <li key={l.id} className="flex items-center justify-between text-xs p-2 rounded bg-elevated/70 border border-border">
                  <div>
                    <span className="font-medium">{l.name}</span>
                    <span className="ml-2 text-secondary">{l.reversed ? "Reversed" : "Normal"}</span>
                  </div>
                  <div className="flex gap-1">
                    <button onClick={() => reverseLine(l)} className="p-1 rounded hover:bg-elevated text-secondary" title="Reverse entry/exit direction">
                      <ArrowLeftRight className="w-3.5 h-3.5" />
                    </button>
                    <button onClick={() => removeLine(l.id)} className="p-1 rounded hover:bg-danger/20 text-rose-400" title="Delete">
                      <Trash2 className="w-3.5 h-3.5" />
                    </button>
                  </div>
                </li>
              ))}
            </ul>
          )}
        </div>

        <div>
          <h4 className="text-xs font-semibold text-secondary uppercase mb-2">Polygon Zones ({zones.length})</h4>
          {zones.length === 0 ? (
            <p className="text-xs text-secondary">No zones defined.</p>
          ) : (
            <ul className="space-y-1.5">
              {zones.map((z) => (
                <li key={z.id} className="flex items-center justify-between text-xs p-2 rounded bg-elevated/70 border border-border">
                  <div className="flex items-center gap-2">
                    <span className="w-2.5 h-2.5 rounded-full" style={{ backgroundColor: z.color }} />
                    <span className="font-medium">{z.name}</span>
                    <span className="text-secondary">({z.zone_type})</span>
                    {z.max_occupancy ? <span className="text-amber-400">max {z.max_occupancy}</span> : null}
                  </div>
                  <button onClick={() => removeZone(z.id)} className="p-1 rounded hover:bg-danger/20 text-rose-400" title="Delete">
                    <Trash2 className="w-3.5 h-3.5" />
                  </button>
                </li>
              ))}
            </ul>
          )}
        </div>
      </div>
    </div>
  );
}
