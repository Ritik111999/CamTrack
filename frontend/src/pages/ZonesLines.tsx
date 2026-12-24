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
      <div className="flex flex-wrap items-end justify-between gap-3 pt-1">
        <div>
          <h1 className="text-2xl sm:text-[28px] font-bold tracking-tight text-text">Zones &amp; Counting Lines</h1>
          <p className="text-xs sm:text-[13px] text-secondary mt-0.5">
            Coordinates stored normalized (0–1) and remain accurate across resolutions &amp; window resizing.
          </p>
        </div>
        {cameras.length > 0 && (
          <select
            className="px-3.5 py-2 rounded-full bg-card border border-border text-xs font-medium text-text shadow-sm focus:outline-none focus:border-primary"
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
        <div className="vt-card p-12 text-center border-dashed">
          <p className="text-secondary text-sm mb-4">Add a camera first to draw counting lines and polygon zones.</p>
          <Link to="/cameras" className="vt-btn-primary px-5 py-2 text-xs inline-block">
            Go to Cameras
          </Link>
        </div>
      ) : (
        <DrawingCanvas cameraId={cameraId} />
      )}
    </div>
  );
}
