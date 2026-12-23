import { useEffect, useState } from "react";
import { Link } from "react-router-dom";
import DrawingCanvas from "@/components/DrawingCanvas";
import { cameraService } from "@/services/api";
import type { Camera } from "@/types";

export default function ZonesLines() {
  const [cameras, setCameras] = useState<Camera[]>([]);
  const [cameraId, setCameraId] = useState<string>("");

  useEffect(() => {
    cameraService.list().then((res) => {
      setCameras(res.data);
      if (res.data.length > 0) setCameraId(res.data[0].id);
    });
  }, []);

  return (
    <div className="space-y-5">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div>
          <h2 className="text-lg font-semibold tracking-tight">Zones & Virtual Counting Lines</h2>
          <p className="text-xs text-secondary">
            Coordinates are stored normalized (0–1) and remain accurate across resolutions & window resizing.
          </p>
        </div>
        {cameras.length > 0 && (
          <select
            className="px-3 py-1.5 rounded-lg bg-sidebar border border-border text-sm text-text"
            value={cameraId}
            onChange={(e) => setCameraId(e.target.value)}
          >
            {cameras.map((c) => (
              <option key={c.id} value={c.id}>
                {c.name} ({c.status})
              </option>
            ))}
          </select>
        )}
      </div>

      {!cameraId ? (
        <div className="vt-card p-10 text-center border border-dashed border-border">
          <p className="text-secondary text-sm mb-3">Add a camera first to draw counting lines and polygon zones.</p>
          <Link to="/cameras" className="bg-primary text-zinc-950 font-semibold px-4 py-2 rounded-lg text-sm">
            Go to Cameras
          </Link>
        </div>
      ) : (
        <DrawingCanvas cameraId={cameraId} />
      )}
    </div>
  );
}
