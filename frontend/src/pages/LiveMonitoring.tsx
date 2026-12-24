import { useEffect, useRef, useState } from "react";
import { Link } from "react-router-dom";
import {
  Activity,
  Ban,
  Camera as CameraIcon,
  ChevronDown,
  Crosshair,
  Eye,
  Film,
  Flame,
  Grid2X2,
  Grid3X3,
  Layers,
  LayoutGrid,
  Maximize2,
  PanelRightClose,
  PanelRightOpen,
  Play,
  Radio,
  Settings,
  Shield,
  SlidersHorizontal,
  Sparkles,
  Square,
  Square as SingleIcon,
  Trash2,
  Users,
  Volume2,
  VolumeX,
  X,
} from "lucide-react";
import { Area, AreaChart, ResponsiveContainer, Tooltip, YAxis } from "recharts";
import { toast } from "sonner";
import { useCameraEvents } from "@/hooks/useCameraEvents";
import { AILabPanel } from "@/components/live/AILabPanel";
import { cameraService, intelligenceService, trackService, zoneService } from "@/services/api";
import type { Camera, CameraStatus, OverlayConfig, Track } from "@/types";

type Layout = "single" | "grid2x2" | "grid3x3" | "auto";
type InspectorTab = "targets" | "events" | "motion" | "tune" | "ailab";

type ZoneOcc = {
  id: string;
  name: string;
  zone_type: string;
  color: string;
  occupancy: number;
  max_occupancy?: number | null;
  estimated_wait_seconds?: number | null;
};

type LiveEvent = {
  id: string;
  label: string;
  time: string;
  kind: "entry" | "exit" | "zone" | "alert";
};

type Tuning = {
  confidence: number;
  min_confirm_frames: number;
  pose_verify_enabled: boolean;
  show_tentative: boolean;
  highlight_track_id: number | null;
  tracked_ids: number[];
  focus_only: boolean;
  focus_style?: "spotlight" | "blur_others" | "cutout" | "overlays";
  tracker?: string;
  auto_clip_on_alert?: boolean;
  color_filter?: string;
  motion_alert_threshold?: number;
  model_name?: string | null;
  device?: string | null;
};

type TargetInfo = {
  track_id: number;
  status: string;
  speed_px_s: number;
  moving: boolean;
  locked_seconds: number;
  posture: string;
  color: string;
  zone?: string | null;
};

type Candidate = {
  track_id: number;
  confidence: number;
  reason: string;
  bbox_norm: [number, number, number, number];
};

type EventClip = {
  filename: string;
  size_bytes: number;
  created_at: string;
};

type SceneStat = {
  standing: number;
  seated: number;
  unattended: number;
  tampered: boolean;
  tamperReason?: string;
  motionPercent: number;
  motionLevel: string;
  motionRegions: number;
  handsCount?: number;
  totalFingers?: number;
  hands?: Array<{ handedness: string; fingers_up: number; gesture: string }>;
  focusOnly?: boolean;
  trackedIds?: number[];
  targets?: TargetInfo[];
  target?: TargetInfo | null;
};

const CLOTHING_COLORS = ["all", "white", "black", "gray", "blue", "red", "green", "yellow", "orange", "purple", "pink", "brown"];

const DEFAULT_OVERLAYS: OverlayConfig = {
  show_boxes: true,
  show_ids: true,
  show_confidence: true,
  show_trails: true,
  show_dwell: true,
  show_zones: true,
  show_lines: true,
  show_heatmap: false,
  privacy_blur: false,
  head_blur: false,
  skeleton_only: false,
  show_proximity: false,
  show_objects: true,
  show_motion: false,
  show_status: true,
  show_hands: false,
};

function playAlertChime() {
  try {
    const ctx = new (window.AudioContext || (window as any).webkitAudioContext)();
    const osc = ctx.createOscillator();
    const gain = ctx.createGain();
    osc.type = "sine";
    osc.frequency.value = 660;
    gain.gain.value = 0.08;
    osc.connect(gain);
    gain.connect(ctx.destination);
    osc.start();
    osc.stop(ctx.currentTime + 0.16);
  } catch {}
}

function TargetCropImg({
  src,
  alt,
  lost,
  sizeClass,
}: {
  src: string;
  alt: string;
  lost: boolean;
  sizeClass: string;
}) {
  const [goodSrc, setGoodSrc] = useState<string | null>(null);
  useEffect(() => {
    if (lost && goodSrc) return;
    let active = true;
    const img = new Image();
    img.onload = () => {
      if (active) setGoodSrc(src);
    };
    img.onerror = () => {
      // Keep showing last valid snapshot instead of a broken image icon
    };
    img.src = src;
    return () => {
      active = false;
    };
  }, [src, lost, goodSrc]);

  if (!goodSrc) {
    return (
      <div
        className={`${sizeClass} rounded bg-elevated border border-border shrink-0 flex flex-col items-center justify-center text-muted gap-0.5`}
        title={alt}
      >
        <Crosshair className="w-4 h-4 opacity-60" />
        <span className="text-[8px] font-mono uppercase">{lost ? "lost" : "wait"}</span>
      </div>
    );
  }
  return (
    <img
      src={goodSrc}
      alt={alt}
      className={`${sizeClass} object-contain rounded bg-black border border-border shrink-0 ${lost ? "opacity-55 grayscale" : ""}`}
    />
  );
}

function Switch({ checked, onChange }: { checked: boolean; onChange: (v: boolean) => void }) {
  return (
    <button
      type="button"
      role="switch"
      aria-checked={checked}
      onClick={(e) => { e.stopPropagation(); onChange(!checked); }}
      className={`relative inline-flex h-4 w-7 shrink-0 cursor-pointer items-center rounded-full transition-colors ${
        checked ? "bg-primary" : "bg-border"
      }`}
    >
      <span
        className={`inline-block h-3 w-3 transform rounded-full bg-white shadow transition-transform ${
          checked ? "translate-x-3.5" : "translate-x-0.5"
        }`}
      />
    </button>
  );
}

export default function LiveMonitoring() {
  const [cameras, setCameras] = useState<Camera[]>([]);
  const [statuses, setStatuses] = useState<Record<string, CameraStatus>>({});
  const [zonesByCam, setZonesByCam] = useState<Record<string, ZoneOcc[]>>({});
  const [pendingByCam, setPendingByCam] = useState<Record<string, number>>({});
  const [sceneStats, setSceneStats] = useState<Record<string, SceneStat>>({});
  const [cropTick, setCropTick] = useState(Date.now());
  const [dragMaskMode, setDragMaskMode] = useState(false);
  const [clickTrackMode, setClickTrackMode] = useState(false);
  const [calibMode, setCalibMode] = useState(false);
  const [calibPoints, setCalibPoints] = useState<number[][]>([]);
  const [replayUrl, setReplayUrl] = useState<string | null>(null);
  const [loadingReplay, setLoadingReplay] = useState(false);
  const [intelState, setIntelState] = useState<any>(null);
  const [viewPreset, setViewPreset] = useState<"clean" | "monitor" | "focus" | "fun" | "privacy">("monitor");
  const [layout, setLayout] = useState<Layout>("single");
  const [showInspector, setShowInspector] = useState(true);
  const [tab, setTab] = useState<InspectorTab>("targets");
  const [focusedId, setFocusedId] = useState<string>("");
  const [activeTracks, setActiveTracks] = useState<Track[]>([]);
  const [candidates, setCandidates] = useState<Candidate[]>([]);
  const [clips, setClips] = useState<EventClip[]>([]);
  const [soundEnabled, setSoundEnabled] = useState(false);
  const [savingClip, setSavingClip] = useState(false);
  const [sparkline, setSparkline] = useState<Array<{ t: string; v: number }>>([]);
  const [motionHistory, setMotionHistory] = useState<Array<{ t: string; m: number }>>([]);
  const [events, setEvents] = useState<LiveEvent[]>([]);
  const [tuning, setTuning] = useState<Tuning>({
    confidence: 0.42,
    min_confirm_frames: 5,
    pose_verify_enabled: true,
    show_tentative: false,
    highlight_track_id: null,
    tracked_ids: [],
    focus_only: false,
    focus_style: "spotlight",
    tracker: "visiontrack_bytetrack.yaml",
    auto_clip_on_alert: false,
    motion_alert_threshold: 25,
    color_filter: "all",
  });

  useCameraEvents((evt) => {
    const time = new Date().toLocaleTimeString([], { hour12: false });
    if (evt.type === "detection_update" && evt.camera_id) {
      setStatuses((prev) => {
        const cur = prev[evt.camera_id];
        if (!cur) return prev;
        return {
          ...prev,
          [evt.camera_id]: {
            ...cur,
            status: "online",
            visible_people: evt.data.visible_people ?? cur.visible_people,
            entries: evt.data.entries ?? cur.entries,
            exits: evt.data.exits ?? cur.exits,
            fps: evt.data.fps ?? cur.fps,
            inference_latency_ms: evt.data.inference_latency_ms ?? cur.inference_latency_ms,
            resolution: evt.data.resolution || cur.resolution,
            stale: false,
          },
        };
      });
      if (Array.isArray(evt.data.zones)) {
        setZonesByCam((prev) => ({ ...prev, [evt.camera_id]: evt.data.zones }));
      }
      if (typeof evt.data.pending_count === "number") {
        setPendingByCam((prev) => ({ ...prev, [evt.camera_id]: evt.data.pending_count }));
      }
      const mp = Number(evt.data.motion_percent ?? 0);
      setSceneStats((prev) => ({
        ...prev,
        [evt.camera_id]: {
          standing: Number(evt.data.standing ?? 0),
          seated: Number(evt.data.seated ?? 0),
          unattended: Number(evt.data.unattended_bags ?? 0),
          tampered: Boolean(evt.data.tampered),
          tamperReason: evt.data.tamper_reason || undefined,
          motionPercent: mp,
          motionLevel: String(evt.data.motion_level || "calm"),
          motionRegions: Number(evt.data.motion_regions_count ?? 0),
          handsCount: Number(evt.data.hands_count ?? 0),
          totalFingers: Number(evt.data.total_fingers ?? 0),
          hands: Array.isArray(evt.data.hands) ? evt.data.hands : [],
          focusOnly: Boolean(evt.data.focus_only),
          trackedIds: Array.isArray(evt.data.tracked_ids) ? evt.data.tracked_ids : [],
          targets: Array.isArray(evt.data.targets) ? evt.data.targets : [],
          target: evt.data.target || null,
        },
      }));
      if (evt.camera_id === focusedId) {
        setSparkline((prev) => [...prev.slice(-49), { t: time, v: Number(evt.data.visible_people ?? 0) }]);
        setMotionHistory((prev) => [...prev.slice(-49), { t: time, m: mp }]);
      }
    } else if (evt.type === "entry_event" || evt.type === "exit_event") {
      setEvents((prev) => [
        {
          id: `${Date.now()}-${Math.random()}`,
          kind: evt.type === "entry_event" ? "entry" : "exit",
          label: `${evt.type === "entry_event" ? "Entry" : "Exit"} #${evt.data.track_id} · ${evt.data.line_name || "Line"}`,
          time,
        },
        ...prev.slice(0, 39),
      ]);
    } else if (evt.type === "zone_enter" || evt.type === "zone_exit") {
      setEvents((prev) => [
        {
          id: `${Date.now()}-${Math.random()}`,
          kind: "zone",
          label: `#${evt.data.track_id} ${evt.type === "zone_enter" ? "entered" : "exited"} ${evt.data.zone_name}`,
          time,
        },
        ...prev.slice(0, 39),
      ]);
    } else if (evt.type === "alert_created") {
      if (soundEnabled) playAlertChime();
      setEvents((prev) => [
        {
          id: `${Date.now()}-${Math.random()}`,
          kind: "alert",
          label: evt.data.message || "Alert triggered",
          time,
        },
        ...prev.slice(0, 39),
      ]);
      if (focusedId) {
        cameraService.listClips(focusedId).then((r) => setClips(r.data)).catch(() => {});
      }
    } else if (evt.type === "camera_status" && evt.camera_id) {
      setStatuses((prev) => {
        const cur = prev[evt.camera_id];
        if (!cur) return prev;
        return {
          ...prev,
          [evt.camera_id]: {
            ...cur,
            status: evt.data.status ?? cur.status,
            stale: evt.data.status !== "online",
          },
        };
      });
    }
  });

  useEffect(() => {
    load();
    const iv = setInterval(load, 4000);
    return () => clearInterval(iv);
  }, []);

  const focusedCamStatus = statuses[focusedId]?.status;
  useEffect(() => {
    if (!focusedId) return;
    cameraService.getTuning(focusedId).then((r) => setTuning((prev) => ({
      ...prev,
      ...r.data,
      tracked_ids: Array.isArray(r.data?.tracked_ids) ? r.data.tracked_ids : [],
      focus_only: Boolean(r.data?.focus_only),
    }))).catch(() => {});
  }, [focusedId, focusedCamStatus]);

  useEffect(() => {
    if (!focusedId) return;
    cameraService.listClips(focusedId).then((r) => setClips(r.data)).catch(() => {});
    zoneService.list(focusedId).then((r) => {
      setZonesByCam((prev) => ({
        ...prev,
        [focusedId]: r.data.map((z) => ({
          id: z.id,
          name: z.name,
          zone_type: z.zone_type,
          color: z.color,
          occupancy: 0,
          max_occupancy: z.max_occupancy,
        })),
      }));
    }).catch(() => {});
    const fetchLiveDetails = () => {
      trackService.active(focusedId).then((r) => setActiveTracks(r.data)).catch(() => {});
      cameraService.candidates(focusedId).then((r) => setCandidates(r.data)).catch(() => {});
      setCropTick(Date.now());
    };
    fetchLiveDetails();
    const iv = setInterval(fetchLiveDetails, 1800);
    return () => clearInterval(iv);
  }, [focusedId]);

  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      const tag = (e.target as HTMLElement)?.tagName;
      if (tag === "INPUT" || tag === "SELECT" || tag === "TEXTAREA") return;
      const k = e.key.toLowerCase();
      if (k === "i") setShowInspector((s) => !s);
      else if (k === "c" && focusedId) saveEventClip();
      else if (k === "m") setDragMaskMode((m) => !m);
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [focusedId]);

  async function load() {
    try {
      const res = await cameraService.list();
      setCameras(res.data);
      if (!focusedId && res.data.length > 0) {
        const online = res.data.find((c) => c.status === "online");
        setFocusedId((online || res.data[0]).id);
      }
      const next: Record<string, CameraStatus> = {};
      await Promise.all(
        res.data.map(async (c) => {
          try {
            const s = await cameraService.status(c.id);
            next[c.id] = s.data;
          } catch {}
        })
      );
      setStatuses(next);
    } catch {}
  }

  async function applyTuning(patch: Partial<Tuning>) {
    if (!focusedId) return;
    setTuning((prev) => ({ ...prev, ...patch }));
    try {
      const res = await cameraService.setTuning(focusedId, patch);
      setTuning(res.data);
    } catch {
      toast.error("Start the camera to adjust live tuning");
    }
  }

  async function ignoreCandidate(c: Candidate) {
    if (!focusedId) return;
    const [x1, y1, x2, y2] = c.bbox_norm;
    const pad = 0.02;
    try {
      await zoneService.create(focusedId, {
        name: `Ignore #${c.track_id}`,
        zone_type: "ignore",
        color: "#64748B",
        polygon: [
          { x: Math.max(0, x1 - pad), y: Math.max(0, y1 - pad) },
          { x: Math.min(1, x2 + pad), y: Math.max(0, y1 - pad) },
          { x: Math.min(1, x2 + pad), y: Math.min(1, y2 + pad) },
          { x: Math.max(0, x1 - pad), y: Math.min(1, y2 + pad) },
        ],
        enabled: true,
      });
      toast.success(`Ignore mask saved for #${c.track_id}`);
      cameraService.candidates(focusedId).then((r) => setCandidates(r.data)).catch(() => {});
      zoneService.list(focusedId).then((r) => {
        setZonesByCam((prev) => ({
          ...prev,
          [focusedId]: r.data.map((z) => ({ id: z.id, name: z.name, zone_type: z.zone_type, color: z.color, occupancy: 0, max_occupancy: z.max_occupancy })),
        }));
      }).catch(() => {});
    } catch (e: any) {
      toast.error(e.response?.data?.detail || "Failed to create ignore zone");
    }
  }

  async function removeZone(zoneId: string, name: string) {
    if (!focusedId) return;
    try {
      await zoneService.remove(zoneId);
      setZonesByCam((prev) => ({
        ...prev,
        [focusedId]: (prev[focusedId] || []).filter((z) => z.id !== zoneId),
      }));
      toast.success(`Removed "${name}"`);
    } catch (e: any) {
      toast.error(e.response?.data?.detail || "Failed to remove zone");
    }
  }

  async function applyPreset(preset: "clean" | "monitor" | "focus" | "fun" | "privacy") {
    if (!focusedId) return;
    setViewPreset(preset);
    try {
      if (preset === "clean") {
        await cameraService.setOverlays(focusedId, {
          show_boxes: false, show_ids: false, show_confidence: false, show_trails: false,
          show_dwell: false, show_zones: false, show_lines: false, show_heatmap: false,
          skeleton_only: false, show_motion: false, show_proximity: false, show_objects: false,
          show_status: false, show_hands: false, privacy_blur: false, head_blur: false,
        });
        await intelligenceService.updateConfig(focusedId, {
          privacy_mode: "off", show_hands: false, show_flow: false, show_gaze: false,
          show_ergonomics: false, show_reps: false, show_commentary: false,
        });
      } else if (preset === "monitor") {
        await cameraService.setOverlays(focusedId, {
          show_boxes: true, show_ids: true, show_confidence: true, show_trails: false,
          show_dwell: true, show_zones: true, show_lines: true, show_heatmap: false,
          skeleton_only: false, show_motion: false, show_proximity: false, show_objects: true,
          show_status: true, show_hands: false, privacy_blur: false, head_blur: false,
        });
        await intelligenceService.updateConfig(focusedId, {
          privacy_mode: "off", show_hands: false, show_flow: false, show_gaze: false,
          show_ergonomics: false, show_reps: false, show_commentary: false,
        });
      } else if (preset === "focus") {
        await applyTuning({ focus_only: true, focus_style: "spotlight" });
        await intelligenceService.updateConfig(focusedId, {
          privacy_mode: "off", show_ghost: true, show_commentary: false, show_flow: false, show_gaze: false,
        });
      } else if (preset === "fun") {
        await cameraService.setOverlays(focusedId, {
          show_boxes: true, show_ids: true, show_confidence: false, show_trails: false,
          show_dwell: false, show_zones: false, show_lines: false, show_hands: true,
          skeleton_only: false, show_motion: false, show_proximity: false, show_status: true,
        });
        await intelligenceService.updateConfig(focusedId, {
          privacy_mode: "off", show_hands: true, show_commentary: false, llm_improv: true,
        });
        setTab("ailab");
      } else if (preset === "privacy") {
        await intelligenceService.updateConfig(focusedId, {
          privacy_mode: "silhouette", show_hands: false, show_flow: false, show_gaze: false, show_commentary: false,
        });
      }
      toast.success(`Switched to ${preset.toUpperCase()} view`);
    } catch {
      toast.error("Start the camera to switch presets");
    }
  }

  async function triggerInstantReplay() {
    if (!focusedId) return;
    setLoadingReplay(true);
    try {
      const r = await intelligenceService.instantReplay(focusedId);
      setReplayUrl(cameraService.clipUrl(focusedId, r.data.filename));
      toast.success(`Loaded ${r.data.duration_seconds}s instant replay`);
    } catch (e: any) {
      toast.error(e.response?.data?.detail || "Wait a moment for the 10s replay buffer to fill");
    } finally {
      setLoadingReplay(false);
    }
  }

  useEffect(() => {
    if (!focusedId) return;
    const poll = () => {
      intelligenceService.state(focusedId).then((r) => setIntelState(r.data)).catch(() => {});
    };
    poll();
    const iv = setInterval(poll, 1600);
    return () => clearInterval(iv);
  }, [focusedId]);

  async function saveEventClip() {
    if (!focusedId) return;
    setSavingClip(true);
    try {
      await cameraService.saveClip(focusedId, "manual");
      toast.success("Saved 10s event clip");
      const r = await cameraService.listClips(focusedId);
      setClips(r.data);
      setTab("events");
    } catch (e: any) {
      toast.error(e.response?.data?.detail || "Wait a few seconds for frame buffer");
    } finally {
      setSavingClip(false);
    }
  }

  async function deleteEventClip(filename: string) {
    if (!focusedId) return;
    await cameraService.deleteClip(focusedId, filename);
    setClips((prev) => prev.filter((c) => c.filename !== filename));
    toast.success("Clip deleted");
  }

  async function toggleTrackedTarget(trackId: number) {
    const cur = tuning.tracked_ids || [];
    const next = cur.includes(trackId)
      ? cur.filter((id) => id !== trackId)
      : [...cur, trackId];
    await applyTuning({
      tracked_ids: next,
      highlight_track_id: next[0] ?? null,
    });
  }

  const focusedCam = cameras.find((c) => c.id === focusedId) || cameras[0];
  const focusedStatus = focusedCam ? statuses[focusedCam.id] : undefined;
  const focusedScene = focusedCam ? sceneStats[focusedCam.id] : undefined;
  const focusedZones = focusedCam ? zonesByCam[focusedCam.id] || [] : [];

  const gridClass: Record<Layout, string> = {
    single: "grid-cols-1",
    grid2x2: "grid-cols-1 md:grid-cols-2",
    grid3x3: "grid-cols-1 md:grid-cols-2 lg:grid-cols-3",
    auto: cameras.length <= 1 ? "grid-cols-1" : "grid-cols-1 md:grid-cols-2",
  };

  return (
    <div className="flex flex-col gap-3 h-[calc(100vh-6.25rem)] min-h-[560px]">
      {/* Top Command Bar */}
      <div className="flex flex-wrap items-center justify-between gap-2 px-3 py-2 rounded-xl bg-card border border-border shrink-0">
        <div className="flex items-center gap-3 min-w-0">
          <div className="flex items-center gap-2">
            <span className={`w-2 h-2 rounded-full ${focusedStatus?.status === "online" ? "bg-success shadow-[0_0_8px_#34d399]" : "bg-zinc-600"}`} />
            <span className="text-sm font-semibold text-text truncate">
              {focusedCam ? focusedCam.name : "No Camera"}
            </span>
          </div>
          {cameras.length > 1 && (
            <select
              value={focusedId}
              onChange={(e) => setFocusedId(e.target.value)}
              className="text-xs px-2 py-1 rounded-md bg-elevated border border-border text-text focus:outline-none focus:border-primary"
            >
              {cameras.map((c) => (
                <option key={c.id} value={c.id}>{c.name}</option>
              ))}
            </select>
          )}
          <div className="hidden lg:flex items-center gap-2 text-[11px] font-mono text-secondary pl-2 border-l border-border">
            <span>{tuning.model_name || focusedCam?.model_name || "yolov8m.pt"}</span>
            <span className="text-muted">•</span>
            <span className="uppercase">{tuning.device || "auto"}</span>
            <span className="text-muted">•</span>
            <span>{focusedStatus?.resolution || "—"}</span>
          </div>
        </div>

        <div className="flex items-center gap-1.5 flex-wrap">
          {/* 1-Click Clean Mode Presets */}
          <div className="hidden md:flex items-center p-0.5 rounded-lg bg-elevated border border-border">
            {([
              ["clean", "Clean"],
              ["monitor", "Monitor"],
              ["focus", "Focus"],
              ["fun", "Fun"],
              ["privacy", "Privacy"],
            ] as const).map(([key, label]) => (
              <button
                key={key}
                type="button"
                onClick={() => applyPreset(key)}
                className={`px-2 py-1 rounded-md text-[10px] font-semibold transition ${
                  viewPreset === key
                    ? "bg-primary text-white shadow-sm"
                    : "text-secondary hover:text-text"
                }`}
              >
                {label}
              </button>
            ))}
          </div>

          {/* Layout Segmented Control */}
          <div className="flex items-center p-0.5 rounded-lg bg-elevated border border-border">
            {([
              ["single", SingleIcon, "Single"],
              ["grid2x2", Grid2X2, "2×2"],
              ["grid3x3", Grid3X3, "3×3"],
              ["auto", LayoutGrid, "Auto"],
            ] as Array<[Layout, any, string]>).map(([l, Icon, title]) => (
              <button
                key={l}
                title={title}
                onClick={() => setLayout(l)}
                className={`p-1.5 rounded-md transition ${
                  layout === l ? "bg-ink text-bg shadow-sm" : "text-secondary hover:text-text"
                }`}
              >
                <Icon className="w-3.5 h-3.5" />
              </button>
            ))}
          </div>

          <div className="w-px h-5 bg-elevated mx-0.5" />

          <button
            onClick={() => setSoundEnabled((s) => !s)}
            title={soundEnabled ? "Mute Alert Chime" : "Enable Alert Chime"}
            className={`p-1.5 rounded-lg border transition ${
              soundEnabled
                ? "bg-primary/15 text-primary border-primary/40"
                : "bg-elevated text-secondary border-border hover:text-text"
            }`}
          >
            {soundEnabled ? <Volume2 className="w-4 h-4" /> : <VolumeX className="w-4 h-4" />}
          </button>

          <button
            onClick={() => setDragMaskMode((m) => !m)}
            title="Draw Ignore Mask directly on video (M)"
            className={`flex items-center gap-1.5 px-2.5 py-1.5 rounded-lg text-xs font-medium border transition ${
              dragMaskMode
                ? "bg-danger/10 text-danger border-danger/40"
                : "bg-elevated text-text border-border hover:bg-elevated"
            }`}
          >
            <Ban className="w-3.5 h-3.5" />
            <span className="hidden sm:inline">{dragMaskMode ? "Cancel Mask" : "Mask"}</span>
          </button>

          <button
            onClick={triggerInstantReplay}
            disabled={!focusedId || loadingReplay}
            title="Instant -10s Rolling Replay"
            className="flex items-center gap-1.5 px-2.5 py-1.5 rounded-lg text-xs font-medium bg-ink text-bg hover:opacity-90 disabled:opacity-40 transition"
          >
            <Play className="w-3.5 h-3.5" />
            <span className="hidden sm:inline">{loadingReplay ? "Loading…" : "-10s Replay"}</span>
          </button>

          <button
            disabled={savingClip || !focusedCam}
            onClick={saveEventClip}
            title="Save last 10 seconds as MP4 clip (C)"
            className="flex items-center gap-1.5 px-2.5 py-1.5 rounded-lg text-xs font-medium bg-elevated text-text border border-border hover:bg-elevated disabled:opacity-40 transition"
          >
            <Film className="w-3.5 h-3.5 text-primary" />
            <span className="hidden sm:inline">{savingClip ? "Saving…" : "Clip"}</span>
          </button>

          <button
            onClick={() => setShowInspector((s) => !s)}
            title="Toggle Inspector Panel (I)"
            className={`p-1.5 rounded-lg border transition ${
              showInspector
                ? "bg-primary/15 text-primary border-primary/40"
                : "bg-elevated text-secondary border-border hover:text-text"
            }`}
          >
            {showInspector ? <PanelRightClose className="w-4 h-4" /> : <PanelRightOpen className="w-4 h-4" />}
          </button>
        </div>
      </div>

      {/* Main Split Workspace */}
      <div className={`flex-1 min-h-0 grid gap-3 ${showInspector && cameras.length > 0 ? "xl:grid-cols-[1fr_360px]" : "grid-cols-1"}`}>
        {/* Video Viewport Grid */}
        <div className={`grid gap-3 min-h-0 overflow-y-auto ${gridClass[layout]}`}>
          {cameras.length === 0 ? (
            <div className="col-span-full rounded-xl bg-card border border-dashed border-border flex flex-col items-center justify-center p-12 text-center">
              <Radio className="w-10 h-10 text-muted mb-3" />
              <p className="text-sm font-medium text-text mb-1">No cameras connected</p>
              <p className="text-xs text-secondary mb-5">Add your laptop webcam or an RTSP stream to begin monitoring.</p>
              <Link to="/cameras" className="bg-primary text-text font-semibold px-4 py-2 rounded-lg text-xs font-medium hover:bg-primary-hover">
                Add Camera
              </Link>
            </div>
          ) : (
            cameras.map((cam) => (
              <ProCameraTile
                key={cam.id}
                camera={cam}
                status={statuses[cam.id]}
                pendingCount={pendingByCam[cam.id] || 0}
                scene={sceneStats[cam.id]}
                dragMaskMode={dragMaskMode && cam.id === focusedId}
                onMaskDone={() => setDragMaskMode(false)}
                clickTrackMode={clickTrackMode && cam.id === focusedId}
                onClickTrackDone={() => setClickTrackMode(false)}
                calibMode={calibMode && cam.id === focusedId}
                calibPoints={cam.id === focusedId ? calibPoints : []}
                onAddCalibPoint={(pt) => setCalibPoints((prev) => (prev.length >= 4 ? prev : [...prev, pt]))}
                ticker={
                  cam.id === focusedId
                    ? intelState?.hand_sign?.active
                      ? { kind: "sign", text: `${intelState.hand_sign.active.gesture} — “${intelState.hand_sign.active.english}”` }
                      : intelState?.narration?.live_comment
                      ? {
                          kind: intelState.narration.live_comment.source === "ai-improv" ? "ai" : "live",
                          text: intelState.narration.live_comment.text,
                        }
                      : null
                    : null
                }
                selected={cam.id === focusedId}
                onSelect={() => setFocusedId(cam.id)}
                onChange={load}
              />
            ))
          )}
        </div>

        {/* Fixed-Height Tabbed Right SOC Console */}
        {showInspector && focusedCam && (
          <aside className="rounded-xl bg-card border border-border flex flex-col min-h-0 overflow-hidden">
            {/* Segmented Inspector Tabs */}
            <div className="grid grid-cols-5 border-b border-border p-1 gap-1 bg-bg/70 shrink-0">
              {([
                ["targets", Crosshair, "Targets"],
                ["events", Activity, "Events"],
                ["motion", Radio, "Motion"],
                ["tune", SlidersHorizontal, "Tune"],
                ["ailab", Sparkles, "AI Lab"],
              ] as Array<[InspectorTab, any, string]>).map(([id, Icon, label]) => (
                <button
                  key={id}
                  onClick={() => setTab(id)}
                  className={`flex flex-col items-center justify-center gap-0.5 py-1.5 rounded-lg text-[10px] font-medium transition ${
                    tab === id
                      ? "bg-ink text-bg shadow-sm"
                      : "text-secondary hover:text-text hover:bg-elevated/60"
                  }`}
                >
                  <Icon className={`w-3.5 h-3.5 ${tab === id ? "text-primary" : ""}`} />
                  {label}
                </button>
              ))}
            </div>

            {/* Tab Body */}
            <div className="flex-1 overflow-y-auto p-3 space-y-3">
              {tab === "targets" && (
                <>
                  {/* Compact KPI Row */}
                  <div className="grid grid-cols-4 gap-1.5">
                    <MiniMetric label="Total" value={focusedStatus?.visible_people ?? 0} tone="text-text" />
                    <MiniMetric label="Stand" value={focusedScene?.standing ?? 0} tone="text-primary" />
                    <MiniMetric label="Seat" value={focusedScene?.seated ?? 0} tone="text-success" />
                    <MiniMetric label="Bags" value={focusedScene?.unattended ?? 0} tone={(focusedScene?.unattended ?? 0) > 0 ? "text-danger" : "text-secondary"} />
                  </div>

                  {/* Focus Only (Isolate Selected Person(s)) Control Bar */}
                  <div className={`px-2.5 py-2 rounded-lg border space-y-2 transition ${
                    tuning.focus_only && (tuning.tracked_ids?.length || 0) > 0
                      ? "bg-primary/[0.06] border-primary/40"
                      : "bg-elevated/60 border-border"
                  }`}>
                    <div className="flex items-center justify-between gap-2">
                      <div className="min-w-0">
                        <div className="text-[11px] font-semibold text-text flex items-center gap-1.5">
                          <Crosshair className={`w-3.5 h-3.5 ${tuning.focus_only ? "text-primary" : "text-secondary"}`} />
                          Focus Only Mode
                        </div>
                        <div className="text-[10px] text-secondary truncate">
                          {(tuning.tracked_ids?.length || 0) > 0
                            ? tuning.focus_only
                              ? `Showing only ${tuning.tracked_ids.length} target${tuning.tracked_ids.length > 1 ? "s" : ""} on camera`
                              : `Highlighting ${tuning.tracked_ids.length} target${tuning.tracked_ids.length > 1 ? "s" : ""}`
                            : "Select 1 or more people below"}
                        </div>
                      </div>
                      <Switch
                        checked={Boolean(tuning.focus_only)}
                        onChange={(v) => applyTuning({ focus_only: v })}
                      />
                    </div>
                    {tuning.focus_only && (
                      <div className="grid grid-cols-4 gap-1 pt-0.5">
                        {([
                          ["spotlight", "Dim"],
                          ["blur_others", "Blur"],
                          ["cutout", "Isolate"],
                          ["overlays", "Clean"],
                        ] as const).map(([val, label]) => (
                          <button
                            key={val}
                            type="button"
                            onClick={() => applyTuning({ focus_style: val })}
                            className={`py-1 rounded-md text-[10px] font-medium border transition ${
                              (tuning.focus_style || "spotlight") === val
                                ? "bg-primary text-white border-primary font-semibold"
                                : "bg-bg text-secondary border-border hover:text-text"
                            }`}
                          >
                            {label}
                          </button>
                        ))}
                      </div>
                    )}
                  </div>

                  {/* Active Monitored Targets Stack (Single or Multiple!) */}
                  {(tuning.tracked_ids?.length || 0) > 0 && (
                    <div className="space-y-2">
                      <div className="flex items-center justify-between text-[10px] font-semibold uppercase tracking-wider text-primary">
                        <span>Monitored ({tuning.tracked_ids.length})</span>
                        <button
                          onClick={() => applyTuning({ tracked_ids: [], highlight_track_id: null, focus_only: false })}
                          className="text-secondary hover:text-danger normal-case font-medium"
                        >
                          Clear all
                        </button>
                      </div>
                      {tuning.tracked_ids.map((tid) => {
                        const info = (focusedScene?.targets || []).find((x) => x.track_id === tid);
                        return (
                          <div key={tid} className="rounded-lg bg-bg border border-primary/40 overflow-hidden">
                            <div className="px-2.5 py-1.5 bg-primary/[0.06] border-b border-primary/25 flex items-center justify-between">
                              <span className="text-[11px] font-semibold text-primary flex items-center gap-1.5">
                                <Crosshair className="w-3.5 h-3.5" />
                                Target #{tid}
                              </span>
                              <div className="flex items-center gap-1.5">
                                {info && (
                                  <span
                                    className={`text-[9px] font-mono uppercase px-1.5 py-0.5 rounded font-semibold ${
                                      info.status === "lost"
                                        ? "bg-danger/10 text-danger"
                                        : "bg-primary/15 text-warning"
                                    }`}
                                  >
                                    {info.status}
                                  </span>
                                )}
                                <button
                                  onClick={() => toggleTrackedTarget(tid)}
                                  className="p-0.5 rounded hover:bg-elevated text-secondary hover:text-text"
                                  title={`Remove Target #${tid}`}
                                >
                                  <X className="w-3.5 h-3.5" />
                                </button>
                              </div>
                            </div>
                            <div className="p-2 flex gap-2 items-center">
                              <TargetCropImg
                                src={cameraService.cropUrl(focusedCam.id, tid, cropTick)}
                                alt={`Target #${tid}`}
                                lost={info?.status === "lost"}
                                sizeClass={tuning.tracked_ids.length === 1 ? "w-24 h-24" : "w-16 h-16"}
                              />
                              <div className="flex-1 min-w-0 grid grid-cols-2 gap-1 text-[10px] font-mono">
                                <div className="bg-elevated/90 px-1.5 py-1 rounded border border-border">
                                  <span className="text-muted text-[9px]">STATE</span>
                                  <div className="text-text capitalize truncate">{info ? (info.moving ? "moving" : "still") : "—"}</div>
                                </div>
                                <div className="bg-elevated/90 px-1.5 py-1 rounded border border-border">
                                  <span className="text-muted text-[9px]">SPEED</span>
                                  <div className="text-text truncate">{info ? `${info.speed_px_s.toFixed(0)} px/s` : "—"}</div>
                                </div>
                                <div className="bg-elevated/90 px-1.5 py-1 rounded border border-border">
                                  <span className="text-muted text-[9px]">POSTURE</span>
                                  <div className="text-text capitalize truncate">{info?.posture || "—"}</div>
                                </div>
                                <div className="bg-elevated/90 px-1.5 py-1 rounded border border-border">
                                  <span className="text-muted text-[9px]">TIME</span>
                                  <div className="text-text truncate">{info ? `${Math.round(info.locked_seconds)}s` : "—"}</div>
                                </div>
                              </div>
                            </div>
                          </div>
                        );
                      })}
                    </div>
                  )}

                  {/* Live Hand / Palm Detection Readout */}
                  {(focusedScene?.handsCount ?? 0) > 0 && (
                    <div className="px-2.5 py-2 rounded-lg bg-primary/10 border border-primary/30 flex items-center justify-between text-xs">
                      <span className="font-medium text-primary">
                        {(focusedScene?.hands || []).map((h) => `${h.gesture} (${h.fingers_up}/5)`).join(" · ")}
                      </span>
                      <span className="font-mono font-semibold text-primary">
                        {focusedScene?.totalFingers ?? 0} fingers
                      </span>
                    </div>
                  )}

                  {/* Clothing Color Filter */}
                  <div className="flex items-center justify-between gap-2">
                    <span className="text-[10px] font-semibold uppercase tracking-wider text-secondary">Clothing Filter</span>
                    <select
                      value={tuning.color_filter || "all"}
                      onChange={(e) => applyTuning({ color_filter: e.target.value })}
                      className="text-[11px] px-2.5 py-1 rounded-md bg-card border border-border text-text capitalize focus:outline-none focus:border-primary/60 cursor-pointer"
                      style={{ backgroundColor: "var(--vt-elevated)", color: "var(--vt-text)" }}
                    >
                      {CLOTHING_COLORS.map((col) => (
                        <option key={col} value={col} style={{ backgroundColor: "var(--vt-card)", color: "var(--vt-text)" }}>
                          {col === "all" ? "All colors" : col}
                        </option>
                      ))}
                    </select>
                  </div>

                  {/* Active Tracks */}
                  <div className="space-y-1.5">
                    <div className="flex items-center justify-between text-[10px] font-semibold uppercase tracking-wider text-secondary">
                      <span className="flex items-center gap-1"><Users className="w-3 h-3" /> Confirmed Tracks</span>
                      <span className="font-mono text-text">{activeTracks.length}</span>
                    </div>
                    {activeTracks.length === 0 ? (
                      <div className="p-4 text-center rounded-lg bg-elevated/40 border border-dashed border-border text-[11px] text-muted">
                        No confirmed targets in frame
                      </div>
                    ) : (
                      <div className="space-y-1">
                        {activeTracks.map((t) => {
                          const locked = (tuning.tracked_ids || []).includes(t.track_id);
                          return (
                            <button
                              key={t.track_id}
                              onClick={() => toggleTrackedTarget(t.track_id)}
                              className={`w-full flex items-center justify-between px-2.5 py-2 rounded-lg border text-xs transition ${
                                locked
                                  ? "bg-primary/10 border-primary/50 text-text font-medium"
                                  : "bg-bg border-border hover:border-muted/60 text-text"
                              }`}
                            >
                              <div className="flex items-center gap-2 min-w-0">
                                <Crosshair className={`w-3.5 h-3.5 shrink-0 ${locked ? "text-primary" : "text-muted"}`} />
                                <span className="font-mono font-semibold">#{t.track_id}</span>
                                <span className="text-[10px] text-secondary truncate capitalize">
                                  {t.posture && t.posture !== "unknown" ? t.posture : ""}
                                  {t.clothing_color && t.clothing_color !== "unknown" ? ` · ${t.clothing_color}` : ""}
                                </span>
                              </div>
                              <div className="flex items-center gap-2 font-mono text-[10px] shrink-0">
                                <span className="text-secondary">{Math.round((t.confidence || 0) * 100)}%</span>
                                <span className="text-text w-8 text-right">{Math.round(t.visible_duration_seconds || 0)}s</span>
                              </div>
                            </button>
                          );
                        })}
                      </div>
                    )}
                  </div>

                  {/* Filtered Candidates (One-Click Ignore) */}
                  {candidates.length > 0 && (
                    <div className="space-y-1.5 pt-2 border-t border-border">
                      <div className="text-[10px] font-semibold uppercase tracking-wider text-secondary">
                        Suppressed Candidates ({candidates.length})
                      </div>
                      <div className="space-y-1">
                        {candidates.map((c) => (
                          <div
                            key={c.track_id}
                            className="flex items-center justify-between px-2 py-1.5 rounded-lg bg-elevated/40 border border-border/80 text-[11px]"
                          >
                            <div className="truncate font-mono text-secondary">
                              #{c.track_id} <span className="text-muted">{Math.round(c.confidence * 100)}% · {c.reason}</span>
                            </div>
                            <button
                              onClick={() => ignoreCandidate(c)}
                              className="ml-2 px-1.5 py-0.5 rounded bg-danger/10 text-danger hover:bg-danger/15 text-[10px] font-medium shrink-0"
                            >
                              Ignore
                            </button>
                          </div>
                        ))}
                      </div>
                    </div>
                  )}
                </>
              )}

              {tab === "events" && (
                <>
                  {/* 60s Visible Trend */}
                  <div className="space-y-1.5">
                    <div className="flex justify-between text-[10px] font-semibold uppercase tracking-wider text-secondary">
                      <span>Occupancy Trend</span>
                      <span className="font-mono text-text">{focusedStatus?.visible_people ?? 0} live</span>
                    </div>
                    <div className="h-24 rounded-lg bg-bg border border-border p-1.5">
                      {sparkline.length < 2 ? (
                        <div className="h-full flex items-center justify-center text-[10px] text-muted">Collecting samples…</div>
                      ) : (
                        <ResponsiveContainer width="100%" height="100%">
                          <AreaChart data={sparkline}>
                            <YAxis hide allowDecimals={false} domain={[0, "auto"]} />
                            <Tooltip contentStyle={{ backgroundColor: "var(--vt-card)", border: "1px solid var(--vt-border)", borderRadius: 10, fontSize: 11, color: "var(--vt-text)" }} />
                            <Area type="monotone" dataKey="v" stroke="#E84C1E" strokeWidth={2} fill="#E84C1E" fillOpacity={0.16} isAnimationActive={false} />
                          </AreaChart>
                        </ResponsiveContainer>
                      )}
                    </div>
                  </div>

                  {/* Zone Occupancy */}
                  {focusedZones.length > 0 && (
                    <div className="space-y-1.5">
                      <div className="text-[10px] font-semibold uppercase tracking-wider text-secondary">Zones & Masks</div>
                      <div className="flex flex-wrap gap-1.5">
                        {focusedZones.map((z) => (
                          <span key={z.id} className="text-[11px] pl-2 pr-1 py-1 rounded-md bg-elevated border border-border flex items-center gap-1.5">
                            <span className="w-2 h-2 rounded-full" style={{ backgroundColor: z.color }} />
                            <span className="text-text">{z.name}</span>
                            {z.zone_type !== "ignore" && (
                              <span className="font-mono font-semibold text-text">{z.occupancy}{z.max_occupancy ? `/${z.max_occupancy}` : ""}</span>
                            )}
                            {z.estimated_wait_seconds ? <span className="text-[10px] text-primary font-mono">~{Math.max(1, Math.round(z.estimated_wait_seconds / 60))}m</span> : null}
                            <button
                              type="button"
                              onClick={() => removeZone(z.id, z.name)}
                              title={`Remove ${z.name}`}
                              className="p-0.5 rounded hover:bg-danger/10 text-muted hover:text-danger transition"
                            >
                              <X className="w-3 h-3" />
                            </button>
                          </span>
                        ))}
                      </div>
                    </div>
                  )}

                  {/* Live Events */}
                  <div className="space-y-1.5">
                    <div className="flex items-center justify-between text-[10px] font-semibold uppercase tracking-wider text-secondary">
                      <span>Live Events</span>
                      <Link to="/zones-lines" className="text-[10px] text-primary hover:underline normal-case font-medium">
                        Lines & Zones →
                      </Link>
                    </div>
                    {events.length === 0 ? (
                      <div className="p-4 text-center rounded-lg bg-elevated/40 border border-dashed border-border text-[11px] text-muted space-y-1">
                        <div>No events recorded in this session</div>
                        <div className="text-[10px] text-muted">
                          Draw a counting line in <Link to="/zones-lines" className="text-primary hover:underline">Zones & Lines</Link> to count In / Out.
                        </div>
                      </div>
                    ) : (
                      <div className="space-y-1">
                        {events.map((ev) => (
                          <div
                            key={ev.id}
                            className={`text-[11px] px-2.5 py-1.5 rounded-lg border flex justify-between gap-2 ${
                              ev.kind === "alert"
                                ? "bg-danger/10 border-danger/30 text-danger"
                                : ev.kind === "entry"
                                ? "bg-emerald-500/10 border-emerald-500/30 text-success"
                                : ev.kind === "exit"
                                ? "bg-primary/[0.06] border-amber-500/30 text-primary"
                                : "bg-elevated/60 border-border text-text"
                            }`}
                          >
                            <span className="truncate">{ev.label}</span>
                            <span className="font-mono text-[10px] opacity-75 shrink-0">{ev.time}</span>
                          </div>
                        ))}
                      </div>
                    )}
                  </div>

                  {/* Saved Clips */}
                  {clips.length > 0 && (
                    <div className="space-y-1.5 pt-2 border-t border-border">
                      <div className="text-[10px] font-semibold uppercase tracking-wider text-secondary">Saved Clips ({clips.length})</div>
                      <div className="space-y-1">
                        {clips.slice(0, 8).map((cl) => (
                          <div key={cl.filename} className="flex items-center justify-between px-2.5 py-1.5 rounded-lg bg-elevated/60 border border-border text-[11px] gap-2">
                            <a href={cameraService.clipUrl(focusedCam.id, cl.filename)} target="_blank" rel="noreferrer" className="truncate text-primary hover:underline font-mono">
                              {cl.filename.replace("clip_", "").replace(".mp4", "")}
                            </a>
                            <button onClick={() => deleteEventClip(cl.filename)} className="p-0.5 text-muted hover:text-danger rounded shrink-0">
                              <Trash2 className="w-3 h-3" />
                            </button>
                          </div>
                        ))}
                      </div>
                    </div>
                  )}
                </>
              )}

              {tab === "motion" && (
                <div className="space-y-3">
                  <div className="p-3 rounded-xl bg-bg border border-border space-y-2">
                    <div className="flex items-center justify-between">
                      <span className="text-[10px] font-semibold uppercase tracking-wider text-secondary">Scene Motion</span>
                      <span className={`text-[10px] font-mono uppercase font-semibold px-2 py-0.5 rounded-full ${
                        focusedScene?.motionLevel === "high"
                          ? "bg-danger/10 text-danger"
                          : focusedScene?.motionLevel === "moderate"
                          ? "bg-primary/15 text-primary"
                          : focusedScene?.motionLevel === "low"
                          ? "bg-primary/15 text-primary"
                          : "bg-success/10 text-success"
                      }`}>
                        {focusedScene?.motionLevel || "calm"}
                      </span>
                    </div>
                    <div className="text-3xl font-mono font-bold text-text tabular-nums">
                      {(focusedScene?.motionPercent ?? 0).toFixed(1)}<span className="text-base text-muted ml-0.5">%</span>
                    </div>
                    <div className="h-2 bg-elevated rounded-full overflow-hidden">
                      <div
                        className={`h-full transition-all duration-300 ${
                          focusedScene?.motionLevel === "high"
                            ? "bg-red-500"
                            : focusedScene?.motionLevel === "moderate"
                            ? "bg-warning"
                            : focusedScene?.motionLevel === "low"
                            ? "bg-primary"
                            : "bg-success"
                        }`}
                        style={{ width: `${Math.min(100, (focusedScene?.motionPercent ?? 0) * 3)}%` }}
                      />
                    </div>
                    <div className="text-[10px] text-muted font-mono">
                      Active motion regions: {focusedScene?.motionRegions ?? 0}
                    </div>
                  </div>

                  <div className="h-28 rounded-lg bg-bg border border-border p-1.5">
                    {motionHistory.length < 2 ? (
                      <div className="h-full flex items-center justify-center text-[10px] text-muted">Collecting motion history…</div>
                    ) : (
                      <ResponsiveContainer width="100%" height="100%">
                        <AreaChart data={motionHistory}>
                          <YAxis hide domain={[0, "auto"]} />
                          <Tooltip contentStyle={{ backgroundColor: "var(--vt-card)", border: "1px solid var(--vt-border)", borderRadius: 10, fontSize: 11, color: "var(--vt-text)" }} />
                          <Area type="monotone" dataKey="m" stroke="#15803D" strokeWidth={2} fill="#15803D" fillOpacity={0.18} isAnimationActive={false} />
                        </AreaChart>
                      </ResponsiveContainer>
                    )}
                  </div>

                  <label className="block p-3 rounded-lg bg-elevated/50 border border-border space-y-2 text-xs">
                    <div className="flex justify-between">
                      <span className="text-text">Alert Threshold</span>
                      <span className="font-mono text-text">≥ {Math.round(tuning.motion_alert_threshold ?? 25)}%</span>
                    </div>
                    <input
                      type="range"
                      min={5}
                      max={80}
                      step={5}
                      value={tuning.motion_alert_threshold ?? 25}
                      onChange={(e) => applyTuning({ motion_alert_threshold: Number(e.target.value) })}
                      className="w-full accent-primary"
                    />
                  </label>
                </div>
              )}

              {tab === "tune" && (
                <div className="space-y-3">
                  <div className="p-3 rounded-lg bg-elevated/50 border border-border space-y-3">
                    <div className="text-[10px] font-semibold uppercase tracking-wider text-secondary">Detection</div>
                    <label className="block text-xs">
                      <div className="flex justify-between mb-1">
                        <span className="text-text">Confidence</span>
                        <span className="font-mono text-text">{Math.round(tuning.confidence * 100)}%</span>
                      </div>
                      <input
                        type="range"
                        min={0.25}
                        max={0.85}
                        step={0.01}
                        value={tuning.confidence}
                        onChange={(e) => applyTuning({ confidence: Number(e.target.value) })}
                        className="w-full accent-primary"
                      />
                    </label>
                    <label className="block text-xs">
                      <div className="flex justify-between mb-1">
                        <span className="text-text">Confirm Frames</span>
                        <span className="font-mono text-text">{tuning.min_confirm_frames}</span>
                      </div>
                      <input
                        type="range"
                        min={1}
                        max={15}
                        step={1}
                        value={tuning.min_confirm_frames}
                        onChange={(e) => applyTuning({ min_confirm_frames: Number(e.target.value) })}
                        className="w-full accent-primary"
                      />
                    </label>
                    <label className="block text-xs">
                      <span className="text-text block mb-1">Tracker Engine</span>
                      <select
                        value={tuning.tracker || "visiontrack_bytetrack.yaml"}
                        onChange={(e) => applyTuning({ tracker: e.target.value })}
                        className="w-full px-2.5 py-1.5 rounded-md bg-bg border border-border text-xs text-text focus:outline-none"
                      >
                        <option value="visiontrack_bytetrack.yaml">ByteTrack (Fastest)</option>
                        <option value="visiontrack_botsort.yaml">BoT-SORT (Motion Comp.)</option>
                      </select>
                    </label>
                  </div>

                  <div className="p-3 rounded-lg bg-elevated/50 border border-border space-y-2.5">
                    <div className="text-[10px] font-semibold uppercase tracking-wider text-secondary">Filters & Privacy</div>
                    <div className="flex items-center justify-between text-xs">
                      <span className="text-text">Pose Human Verification</span>
                      <Switch checked={tuning.pose_verify_enabled} onChange={(v) => applyTuning({ pose_verify_enabled: v })} />
                    </div>
                    <div className="flex items-center justify-between text-xs">
                      <span className="text-text">Show Filtered Candidates</span>
                      <Switch checked={tuning.show_tentative} onChange={(v) => applyTuning({ show_tentative: v })} />
                    </div>
                    <div className="flex items-center justify-between text-xs">
                      <span className="text-text">Auto-save Clip on Alerts</span>
                      <Switch checked={Boolean(tuning.auto_clip_on_alert)} onChange={(v) => applyTuning({ auto_clip_on_alert: v })} />
                    </div>
                  </div>

                  {/* Active Ignore Masks (1-click remove) */}
                  {focusedZones.some((z) => z.zone_type === "ignore") && (
                    <div className="p-3 rounded-lg bg-elevated/50 border border-border space-y-2">
                      <div className="flex items-center justify-between">
                        <span className="text-[10px] font-semibold uppercase tracking-wider text-secondary">
                          Ignore Masks ({focusedZones.filter((z) => z.zone_type === "ignore").length})
                        </span>
                        <button
                          type="button"
                          onClick={async () => {
                            const masks = focusedZones.filter((z) => z.zone_type === "ignore");
                            for (const m of masks) await removeZone(m.id, m.name);
                          }}
                          className="text-[10px] text-danger hover:underline font-medium"
                        >
                          Clear all
                        </button>
                      </div>
                      <div className="space-y-1">
                        {focusedZones.filter((z) => z.zone_type === "ignore").map((z) => (
                          <div key={z.id} className="flex items-center justify-between px-2 py-1.5 rounded-md bg-bg border border-border text-xs">
                            <span className="text-text truncate">{z.name}</span>
                            <button
                              type="button"
                              onClick={() => removeZone(z.id, z.name)}
                              title={`Remove ${z.name}`}
                              className="p-1 rounded hover:bg-danger/10 text-muted hover:text-danger transition shrink-0"
                            >
                              <Trash2 className="w-3.5 h-3.5" />
                            </button>
                          </div>
                        ))}
                      </div>
                    </div>
                  )}

                  <Link
                    to="/zones-lines"
                    className="block text-center py-2 rounded-lg bg-elevated border border-border text-xs font-medium text-primary hover:bg-elevated transition"
                  >
                    Open Zones & Counting Lines →
                  </Link>
                </div>
              )}

              {tab === "ailab" && focusedId && (
                <AILabPanel
                  cameraId={focusedId}
                  clickTrackMode={clickTrackMode}
                  setClickTrackMode={(v) => {
                    setClickTrackMode(v);
                    if (v) { setDragMaskMode(false); setCalibMode(false); }
                  }}
                  calibMode={calibMode}
                  setCalibMode={(v) => {
                    setCalibMode(v);
                    if (v) { setDragMaskMode(false); setClickTrackMode(false); }
                  }}
                  calibPoints={calibPoints}
                  onClearCalibPoints={() => setCalibPoints([])}
                  onReplay={triggerInstantReplay}
                  onStateChange={(st) => setIntelState(st)}
                />
              )}
            </div>

            {/* Subtle Footer Hint */}
            <div className="px-3 py-1.5 border-t border-border bg-sidebar/80 text-[10px] text-muted font-mono flex justify-between shrink-0">
              <span>C Clip · M Mask · I Panel</span>
              <span>{focusedStatus?.dropped_frames ?? 0} drop</span>
            </div>
          </aside>
        )}
      </div>

      {/* Inline Instant -10s Replay Modal */}
      {replayUrl && (
        <div
          className="fixed inset-0 z-50 bg-black/70 backdrop-blur-sm flex items-center justify-center p-4"
          onClick={() => setReplayUrl(null)}
        >
          <div
            className="w-full max-w-3xl rounded-2xl bg-card border border-border overflow-hidden shadow-2xl"
            onClick={(e) => e.stopPropagation()}
          >
            <div className="px-4 py-2.5 border-b border-border flex items-center justify-between">
              <div className="text-sm font-semibold text-text flex items-center gap-2">
                <Film className="w-4 h-4 text-primary" /> Instant -10s Replay Buffer
              </div>
              <button
                type="button"
                onClick={() => setReplayUrl(null)}
                className="p-1 rounded-md hover:bg-elevated text-secondary hover:text-text"
              >
                <X className="w-4 h-4" />
              </button>
            </div>
            <video src={replayUrl} controls autoPlay loop className="w-full max-h-[70vh] bg-stage" />
          </div>
        </div>
      )}
    </div>
  );
}

function MiniMetric({ label, value, tone }: { label: string; value: number; tone: string }) {
  return (
    <div className="rounded-lg bg-bg border border-border py-1.5 text-center">
      <div className="text-[9px] font-semibold uppercase tracking-wider text-muted">{label}</div>
      <div className={`text-base font-mono font-bold tabular-nums leading-tight ${tone}`}>{value}</div>
    </div>
  );
}

function ProCameraTile({
  camera,
  status,
  pendingCount,
  scene,
  dragMaskMode,
  onMaskDone,
  clickTrackMode,
  onClickTrackDone,
  calibMode,
  calibPoints,
  onAddCalibPoint,
  ticker,
  selected,
  onSelect,
  onChange,
}: {
  camera: Camera;
  status?: CameraStatus;
  pendingCount: number;
  scene?: SceneStat;
  dragMaskMode?: boolean;
  onMaskDone?: () => void;
  clickTrackMode?: boolean;
  onClickTrackDone?: () => void;
  calibMode?: boolean;
  calibPoints?: number[][];
  onAddCalibPoint?: (pt: number[]) => void;
  ticker?: { kind: "sign" | "ai" | "live"; text: string } | null;
  selected: boolean;
  onSelect: () => void;
  onChange: () => void;
}) {
  const tileRef = useRef<HTMLDivElement>(null);
  const imgWrapRef = useRef<HTMLDivElement>(null);
  const imgRef = useRef<HTMLImageElement>(null);
  const [overlays, setOverlays] = useState<OverlayConfig>(DEFAULT_OVERLAYS);
  const [menuOpen, setMenuOpen] = useState(false);
  const [dragStart, setDragStart] = useState<{ x: number; y: number } | null>(null);
  const [dragCur, setDragCur] = useState<{ x: number; y: number } | null>(null);

  useEffect(() => {
    cameraService.getOverlays(camera.id).then((r) => setOverlays(r.data)).catch(() => {});
  }, [camera.id, status?.status]);

  function toNorm(clientX: number, clientY: number) {
    const wrap = imgWrapRef.current;
    const img = imgRef.current;
    if (!wrap) return { x: 0, y: 0 };
    const cr = wrap.getBoundingClientRect();
    const natW = img?.naturalWidth || cr.width;
    const natH = img?.naturalHeight || cr.height;
    const scale = Math.min(cr.width / natW, cr.height / natH);
    const rw = natW * scale;
    const rh = natH * scale;
    return {
      x: Math.min(1, Math.max(0, (clientX - cr.left - (cr.width - rw) / 2) / Math.max(rw, 1))),
      y: Math.min(1, Math.max(0, (clientY - cr.top - (cr.height - rh) / 2) / Math.max(rh, 1))),
    };
  }

  async function finishDragMask(endX: number, endY: number) {
    if (!dragStart) return;
    const a = dragStart;
    const b = toNorm(endX, endY);
    setDragStart(null);
    setDragCur(null);
    const x1 = Math.min(a.x, b.x);
    const y1 = Math.min(a.y, b.y);
    const x2 = Math.max(a.x, b.x);
    const y2 = Math.max(a.y, b.y);
    if (x2 - x1 < 0.03 || y2 - y1 < 0.03) {
      onMaskDone?.();
      return;
    }
    try {
      await zoneService.create(camera.id, {
        name: "Quick Ignore",
        zone_type: "ignore",
        color: "#64748B",
        polygon: [
          { x: Number(x1.toFixed(4)), y: Number(y1.toFixed(4)) },
          { x: Number(x2.toFixed(4)), y: Number(y1.toFixed(4)) },
          { x: Number(x2.toFixed(4)), y: Number(y2.toFixed(4)) },
          { x: Number(x1.toFixed(4)), y: Number(y2.toFixed(4)) },
        ],
        enabled: true,
      });
      toast.success("Ignore mask saved");
    } catch (e: any) {
      toast.error(e.response?.data?.detail || "Failed to save ignore mask");
    } finally {
      onMaskDone?.();
    }
  }

  const isOnline = status?.status === "online";
  const isStale = isOnline && Boolean(status?.stale);

  async function toggleRunning() {
    try {
      if (isOnline || status?.status === "connecting") await cameraService.stop(camera.id);
      else await cameraService.start(camera.id);
      onChange();
    } catch (e: any) {
      toast.error(e.response?.data?.detail || "Action failed");
    }
  }

  async function downloadSnapshot() {
    try {
      const res = await cameraService.snapshot(camera.id);
      const url = URL.createObjectURL(res.data);
      const a = document.createElement("a");
      a.href = url;
      a.download = `${camera.name.replace(/\s+/g, "_")}_snapshot.jpg`;
      a.click();
      URL.revokeObjectURL(url);
      toast.success("Snapshot downloaded");
    } catch {
      toast.error("No live frame available yet");
    }
  }

  async function toggleOverlay(key: keyof OverlayConfig) {
    const next = !overlays[key];
    setOverlays((prev) => ({ ...prev, [key]: next }));
    try {
      const res = await cameraService.setOverlays(camera.id, { [key]: next });
      setOverlays(res.data);
    } catch {
      setOverlays((prev) => ({ ...prev, [key]: !next }));
      toast.error("Start camera before toggling overlays");
    }
  }

  return (
    <div
      ref={tileRef}
      onClick={() => { onSelect(); setMenuOpen(false); }}
      className={`rounded-xl bg-card border flex flex-col overflow-hidden min-h-0 transition ${
        selected ? "border-primary/40 shadow-float" : "border-border"
      }`}
    >
      {/* Sleek Video Header */}
      <div className="px-3 py-2 flex items-center justify-between border-b border-border bg-sidebar/80 shrink-0">
        <div className="flex items-center gap-2 min-w-0">
          <span className={`w-1.5 h-1.5 rounded-full shrink-0 ${isOnline ? "bg-success" : "bg-red-500"}`} />
          <span className="text-xs font-semibold text-text truncate">{camera.name}</span>
          <span className="text-[10px] font-mono text-muted uppercase hidden sm:inline">
            {status?.status || camera.status}
          </span>
          {scene?.focusOnly && (scene?.trackedIds?.length || 0) > 0 && (
            <span className="text-[9px] font-mono font-semibold uppercase px-1.5 py-0.5 rounded bg-primary/15 text-primary border border-primary/40">
              Focus · {scene.trackedIds!.length}
            </span>
          )}
        </div>

        <div className="flex items-center gap-1 shrink-0">
          <button
            onClick={(e) => { e.stopPropagation(); downloadSnapshot(); }}
            className="p-1.5 rounded-md hover:bg-elevated text-secondary hover:text-text transition"
            title="Capture Snapshot"
          >
            <CameraIcon className="w-3.5 h-3.5" />
          </button>
          <button
            onClick={(e) => { e.stopPropagation(); toggleRunning(); }}
            className={`p-1.5 rounded-md transition ${
              isOnline ? "hover:bg-danger/10 text-danger" : "hover:bg-success/15 text-success"
            }`}
            title={isOnline ? "Stop camera" : "Start camera"}
          >
            {isOnline ? <Square className="w-3.5 h-3.5" /> : <Play className="w-3.5 h-3.5" />}
          </button>
          <button
            onClick={(e) => {
              e.stopPropagation();
              if (document.fullscreenElement) document.exitFullscreen().catch(() => {});
              else tileRef.current?.requestFullscreen?.().catch(() => {});
            }}
            className="p-1.5 rounded-md hover:bg-elevated text-secondary hover:text-text transition"
            title="Fullscreen"
          >
            <Maximize2 className="w-3.5 h-3.5" />
          </button>
          <Link
            to="/cameras"
            onClick={(e) => e.stopPropagation()}
            className="p-1.5 rounded-md hover:bg-elevated text-secondary hover:text-text transition"
            title="Camera settings"
          >
            <Settings className="w-3.5 h-3.5" />
          </Link>
        </div>
      </div>

      {/* Edge-to-Edge Video Stage */}
      <div
        ref={imgWrapRef}
        onClick={async (e) => {
          if (calibMode) {
            e.stopPropagation();
            const pt = toNorm(e.clientX, e.clientY);
            onAddCalibPoint?.([pt.x, pt.y]);
            return;
          }
          if (clickTrackMode) {
            e.stopPropagation();
            const pt = toNorm(e.clientX, e.clientY);
            try {
              const r = await intelligenceService.clickTrack(camera.id, { x: pt.x, y: pt.y, label: "Object" });
              if (r.data.active) toast.success(`Locked object (${r.data.backend})`);
              else toast.error(r.data.error || "Could not lock target");
            } catch (err: any) {
              toast.error(err.response?.data?.detail || "Click-to-track failed");
            }
            onClickTrackDone?.();
          }
        }}
        onMouseDown={(e) => {
          if (!dragMaskMode) return;
          e.stopPropagation();
          const pt = toNorm(e.clientX, e.clientY);
          setDragStart(pt);
          setDragCur(pt);
        }}
        onMouseMove={(e) => {
          if (!dragMaskMode || !dragStart) return;
          setDragCur(toNorm(e.clientX, e.clientY));
        }}
        onMouseUp={(e) => {
          if (!dragMaskMode || !dragStart) return;
          finishDragMask(e.clientX, e.clientY);
        }}
        className={`relative bg-stage flex-1 min-h-[260px] flex items-center justify-center overflow-hidden select-none ${
          dragMaskMode || clickTrackMode || calibMode ? "cursor-crosshair" : ""
        }`}
      >
        {isOnline || status?.status === "connecting" ? (
          <img
            ref={imgRef}
            src={cameraService.streamUrl(camera.id)}
            alt={camera.name}
            className="w-full h-full object-contain pointer-events-none"
          />
        ) : (
          <div className="text-center space-y-2 p-6">
            <Radio className="w-8 h-8 text-white/30 mx-auto" />
            <p className="text-xs text-secondary">Stream {status?.status || camera.status}</p>
            <button onClick={(e) => { e.stopPropagation(); toggleRunning(); }} className="px-3 py-1.5 rounded-lg bg-primary text-text font-semibold text-xs font-medium hover:bg-primary-hover">
              Start Camera
            </button>
          </div>
        )}

        {dragMaskMode && (
          <div className="absolute top-3 left-1/2 -translate-x-1/2 bg-rose-600/95 text-white text-[11px] font-medium px-3 py-1 rounded-full shadow-lg">
            Drag a box over any object to mask it
          </div>
        )}
        {clickTrackMode && (
          <div className="absolute top-3 left-1/2 -translate-x-1/2 bg-primary text-white text-[11px] font-semibold px-3 py-1 rounded-full shadow-lg">
            Click any object on screen to lock & track it
          </div>
        )}
        {calibMode && (
          <div className="absolute top-3 left-1/2 -translate-x-1/2 bg-ink text-bg text-[11px] font-semibold px-3 py-1 rounded-full shadow-lg">
            Click 4 floor corners (TL → TR → BR → BL): {(calibPoints?.length || 0)}/4
          </div>
        )}
        {calibMode && (calibPoints || []).map((pt, idx) => (
          <div
            key={idx}
            className="absolute w-4 h-4 -translate-x-1/2 -translate-y-1/2 rounded-full bg-primary border-2 border-white text-[9px] font-bold text-white flex items-center justify-center pointer-events-none"
            style={{ left: `${pt[0] * 100}%`, top: `${pt[1] * 100}%` }}
          >
            {idx + 1}
          </div>
        ))}
        {dragStart && dragCur && (
          <div
            className="absolute border-2 border-dashed border-red-400 bg-danger/10 pointer-events-none"
            style={{
              left: `${Math.min(dragStart.x, dragCur.x) * 100}%`,
              top: `${Math.min(dragStart.y, dragCur.y) * 100}%`,
              width: `${Math.abs(dragCur.x - dragStart.x) * 100}%`,
              height: `${Math.abs(dragCur.y - dragStart.y) * 100}%`,
            }}
          />
        )}
        {scene?.tampered && (
          <span className="absolute bottom-3 left-1/2 -translate-x-1/2 bg-rose-600 text-white text-xs font-semibold px-3 py-1 rounded-full shadow-lg">
            {scene.tamperReason || "Camera tamper detected"}
          </span>
        )}
        {isStale && (
          <span className="absolute top-3 right-3 bg-primary text-white text-[10px] font-bold px-2 py-0.5 rounded">
            STALE
          </span>
        )}
      </div>

      {/* Crisp Docked Live Commentary / Hand Sign Ticker (keeps video pixels 100% unobstructed!) */}
      {ticker && (
        <div className="px-3 py-1.5 border-t border-border bg-ink text-bg flex items-center gap-2 shrink-0">
          <span
            className={`px-1.5 py-0.5 rounded text-[9px] font-mono font-bold uppercase tracking-wider shrink-0 ${
              ticker.kind === "ai"
                ? "bg-primary text-white"
                : ticker.kind === "sign"
                ? "bg-emerald-500 text-white"
                : "bg-amber-500 text-black"
            }`}
          >
            {ticker.kind === "ai" ? "AI IMPROV" : ticker.kind === "sign" ? "SIGN" : "LIVE"}
          </span>
          <span className="text-xs font-medium truncate">{ticker.text}</span>
        </div>
      )}

      {/* Minimalist Pro Telemetry + Primary Controls Footer */}
      <div className="relative px-3 py-2 border-t border-border bg-sidebar/90 flex flex-wrap items-center justify-between gap-2 shrink-0">
        {/* Clean Numeric Telemetry */}
        <div className="flex items-center gap-4 text-[11px] font-mono tabular-nums">
          <div className="flex items-center gap-1.5">
            <span className="text-muted font-sans text-[10px] uppercase tracking-wider">Visible</span>
            <span className="text-text font-semibold">{status?.visible_people ?? 0}</span>
          </div>
          <div className="flex items-center gap-1.5">
            <span className="text-muted font-sans text-[10px] uppercase tracking-wider">In</span>
            <span className="text-success font-semibold">{status?.entries ?? 0}</span>
          </div>
          <div className="flex items-center gap-1.5">
            <span className="text-muted font-sans text-[10px] uppercase tracking-wider">Out</span>
            <span className="text-primary font-semibold">{status?.exits ?? 0}</span>
          </div>
          <div className="hidden sm:flex items-center gap-1.5 pl-3 border-l border-border">
            <span className="text-text">{(status?.fps ?? 0).toFixed(1)} fps</span>
            <span className="text-muted">·</span>
            <span className="text-secondary">{Math.round(status?.inference_latency_ms ?? 0)}ms</span>
            {pendingCount > 0 && (
              <>
                <span className="text-muted">·</span>
                <span className="text-muted">{pendingCount} filtered</span>
              </>
            )}
          </div>
        </div>

        {/* Focused Primary Overlays + Grouped Layers Popover */}
        <div className="flex items-center gap-1">
          {([
            ["show_boxes", Eye, "Boxes"],
            ["skeleton_only", Activity, "Skeleton"],
            ["show_motion", Radio, "Motion"],
            ["show_heatmap", Flame, "Heatmap"],
          ] as Array<[keyof OverlayConfig, any, string]>).map(([k, Icon, label]) => (
            <button
              key={k}
              onClick={(e) => { e.stopPropagation(); toggleOverlay(k); }}
              className={`flex items-center gap-1 px-2 py-1 rounded-md text-[11px] font-medium transition border ${
                overlays[k]
                  ? "bg-primary/20 text-primary border-primary/40"
                  : "bg-transparent text-secondary border-transparent hover:bg-elevated hover:text-text"
              }`}
            >
              <Icon className="w-3 h-3" />
              <span className="hidden md:inline">{label}</span>
            </button>
          ))}

          {/* Grouped Overlays Popover */}
          <div className="relative">
            <button
              onClick={(e) => { e.stopPropagation(); setMenuOpen((o) => !o); }}
              className={`flex items-center gap-1 px-2 py-1 rounded-md text-[11px] font-medium border transition ${
                menuOpen
                  ? "bg-ink text-bg border-border"
                  : "bg-elevated text-text border-border hover:bg-elevated"
              }`}
            >
              <Layers className="w-3 h-3" />
              <span>Layers</span>
              <ChevronDown className="w-3 h-3 opacity-60" />
            </button>

            {menuOpen && (
              <div
                onClick={(e) => e.stopPropagation()}
                className="absolute right-0 bottom-9 w-56 rounded-2xl bg-card border border-border shadow-float p-2.5 z-30 space-y-2.5"
              >
                <div className="space-y-1.5">
                  <div className="text-[9px] font-semibold uppercase tracking-wider text-muted px-1">Detection</div>
                  {([
                    ["show_ids", "Tracking IDs"],
                    ["show_confidence", "Confidence %"],
                    ["show_status", "Status (Sit/Stand/Move)"],
                    ["show_hands", "Hands & Finger Count"],
                    ["show_dwell", "Dwell Time"],
                    ["show_trails", "Motion Trails"],
                  ] as Array<[keyof OverlayConfig, string]>).map(([k, label]) => (
                    <div key={k} className="flex items-center justify-between text-xs px-1 py-0.5">
                      <span className="text-text">{label}</span>
                      <Switch checked={Boolean(overlays[k])} onChange={() => toggleOverlay(k)} />
                    </div>
                  ))}
                </div>
                <div className="border-t border-border pt-2 space-y-1.5">
                  <div className="text-[9px] font-semibold uppercase tracking-wider text-muted px-1">Analytics</div>
                  {([
                    ["show_zones", "Zones"],
                    ["show_lines", "Counting Lines"],
                    ["show_proximity", "Proximity Lines"],
                    ["show_objects", "Carried / Bags"],
                  ] as Array<[keyof OverlayConfig, string]>).map(([k, label]) => (
                    <div key={k} className="flex items-center justify-between text-xs px-1 py-0.5">
                      <span className="text-text">{label}</span>
                      <Switch checked={Boolean(overlays[k])} onChange={() => toggleOverlay(k)} />
                    </div>
                  ))}
                </div>
                <div className="border-t border-border pt-2 space-y-1.5">
                  <div className="text-[9px] font-semibold uppercase tracking-wider text-muted px-1 flex items-center gap-1">
                    <Shield className="w-2.5 h-2.5" /> Privacy
                  </div>
                  {([
                    ["head_blur", "Head Blur Only"],
                    ["privacy_blur", "Full Body Blur"],
                  ] as Array<[keyof OverlayConfig, string]>).map(([k, label]) => (
                    <div key={k} className="flex items-center justify-between text-xs px-1 py-0.5">
                      <span className="text-text">{label}</span>
                      <Switch checked={Boolean(overlays[k])} onChange={() => toggleOverlay(k)} />
                    </div>
                  ))}
                </div>
              </div>
            )}
          </div>
        </div>
      </div>
    </div>
  );
}
