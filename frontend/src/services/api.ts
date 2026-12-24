import axios, { AxiosInstance } from "axios";
import type {
  Alert,
  AlertRule,
  AnalyticsSummary,
  Area,
  Camera,
  CameraStatus,
  CountingLine,
  CountingLineCreate,
  DwellZoneStat,
  OccupancyPoint,
  OverlayConfig,
  Track,
  TrafficPoint,
  VideoJob,
  Zone,
  ZoneCreate,
} from "@/types";

export const API_BASE = import.meta.env.VITE_API_BASE || "/api/v1";

export const api: AxiosInstance = axios.create({
  baseURL: API_BASE,
  headers: { "Content-Type": "application/json" },
});

api.interceptors.request.use((config) => {
  const token = localStorage.getItem("vt_token");
  if (token) config.headers.Authorization = `Bearer ${token}`;
  return config;
});

api.interceptors.response.use(
  (res) => res,
  (err) => {
    if (err.response?.status === 401 && !window.location.pathname.includes("/login")) {
      localStorage.removeItem("vt_token");
      window.location.href = "/login";
    }
    return Promise.reject(err);
  }
);

function getTokenParam(): string {
  const token = localStorage.getItem("vt_token") || "";
  return token ? `?token=${encodeURIComponent(token)}` : "";
}

export const authService = {
  setupStatus: () => api.get<{ needs_setup: boolean }>("/auth/setup-status"),
  setup: (email: string, password: string) =>
    api.post<{ access_token: string; user: { id: string; email: string; role: string } }>("/auth/setup", { email, password }),
  login: (email: string, password: string) =>
    api.post<{ access_token: string; user: { id: string; email: string; role: string } }>("/auth/login", { email, password }),
  me: () => api.get<{ id: string; email: string; role: string }>("/auth/me"),
  logout: () => api.post("/auth/logout"),
};

export const cameraService = {
  list: () => api.get<Camera[]>("/cameras"),
  get: (id: string) => api.get<Camera>(`/cameras/${id}`),
  create: (data: Record<string, unknown>) => api.post<Camera>("/cameras", data),
  update: (id: string, data: Record<string, unknown>) => api.patch<Camera>(`/cameras/${id}`, data),
  remove: (id: string) => api.delete(`/cameras/${id}`),
  test: (id: string) => api.post<{ ok: boolean; status: string; resolution?: string; detail?: string }>(`/cameras/${id}/test`),
  start: (id: string) => api.post<{ ok: boolean; status: string }>(`/cameras/${id}/start`),
  stop: (id: string) => api.post<{ ok: boolean; status: string }>(`/cameras/${id}/stop`),
  restart: (id: string) => api.post<{ ok: boolean; status: string }>(`/cameras/${id}/restart`),
  status: (id: string) => api.get<CameraStatus>(`/cameras/${id}/status`),
  getOverlays: (id: string) => api.get<OverlayConfig>(`/cameras/${id}/overlays`),
  setOverlays: (id: string, flags: Partial<OverlayConfig>) =>
    api.patch<OverlayConfig>(`/cameras/${id}/overlays`, flags),
  getTuning: (id: string) => api.get<any>(`/cameras/${id}/tuning`),
  setTuning: (id: string, data: Record<string, unknown>) =>
    api.patch<any>(`/cameras/${id}/tuning`, data),
  candidates: (id: string) => api.get<any[]>(`/cameras/${id}/candidates`),
  saveClip: (id: string, reason = "manual") => api.post<any>(`/cameras/${id}/clips`, { reason }),
  listClips: (id: string) => api.get<any[]>(`/cameras/${id}/clips`),
  deleteClip: (id: string, filename: string) => api.delete(`/cameras/${id}/clips/${encodeURIComponent(filename)}`),
  clipUrl: (id: string, filename: string) => `${API_BASE}/cameras/${id}/clips/${encodeURIComponent(filename)}${getTokenParam()}`,
  cropUrl: (id: string, trackId: number, ts: number) => `${API_BASE}/cameras/${id}/crop/${trackId}${getTokenParam()}&t=${ts}`,
  snapshot: (id: string) => api.get(`/cameras/${id}/snapshot`, { responseType: "blob" }),
  streamUrl: (id: string) => `${API_BASE}/cameras/${id}/stream${getTokenParam()}`,
};

export const trackService = {
  list: (params?: { camera_id?: string; status?: string; search?: string; limit?: number }) =>
    api.get<Track[]>("/tracks", { params }),
  active: (camera_id?: string) =>
    api.get<Track[]>("/tracks/active", { params: camera_id ? { camera_id } : {} }),
  events: (track_id: number, camera_id?: string, session_id?: string) =>
    api.get<{ crossings: any[]; zone_visits: any[] }>(`/tracks/${track_id}/events`, {
      params: { camera_id, session_id },
    }),
};

export const lineService = {
  list: (camera_id: string) => api.get<CountingLine[]>(`/cameras/${camera_id}/lines`),
  create: (camera_id: string, data: CountingLineCreate) =>
    api.post<CountingLine>(`/cameras/${camera_id}/lines`, data),
  update: (id: string, data: Partial<CountingLineCreate>) =>
    api.patch<CountingLine>(`/lines/${id}`, data),
  remove: (id: string) => api.delete(`/lines/${id}`),
};

export const zoneService = {
  list: (camera_id: string) => api.get<Zone[]>(`/cameras/${camera_id}/zones`),
  create: (camera_id: string, data: ZoneCreate) =>
    api.post<Zone>(`/cameras/${camera_id}/zones`, data),
  update: (id: string, data: Partial<ZoneCreate>) =>
    api.patch<Zone>(`/zones/${id}`, data),
  remove: (id: string) => api.delete(`/zones/${id}`),
};

export const analyticsService = {
  summary: (camera_id?: string) =>
    api.get<AnalyticsSummary>("/analytics/summary", { params: camera_id ? { camera_id } : {} }),
  traffic: (params?: { days?: number; camera_id?: string }) =>
    api.get<TrafficPoint[]>("/analytics/traffic", { params }),
  occupancy: (params?: { days?: number; camera_id?: string }) =>
    api.get<OccupancyPoint[]>("/analytics/occupancy", { params }),
  dwellTime: (params?: { days?: number; camera_id?: string }) =>
    api.get<DwellZoneStat[]>("/analytics/dwell-time", { params }),
  heatmap: (camera_id: string) =>
    api.get<{ grid: number[][]; width: number; height: number; note?: string }>("/analytics/heatmap", {
      params: { camera_id },
    }),
  heatmapPng: (camera_id: string) =>
    api.get(`/analytics/heatmap/camera/${camera_id}/png`, { responseType: "blob" }),
  resetHeatmap: (camera_id: string) => api.delete(`/analytics/heatmap/${camera_id}`),
  cameraHealth: () => api.get<any[]>("/analytics/camera-health"),
};

export const areaService = {
  list: () => api.get<Area[]>("/areas"),
  create: (data: Partial<Area>) => api.post<Area>("/areas", data),
  occupancy: (id: string) => api.get<any>(`/areas/${id}/occupancy`),
  adjust: (id: string, data: { adjustment: number; reason: string }) =>
    api.post(`/areas/${id}/adjustments`, data),
};

export const alertService = {
  list: (params?: { status?: string; severity?: string; camera_id?: string }) =>
    api.get<Alert[]>("/alerts", { params }),
  ack: (id: string) => api.post<Alert>(`/alerts/${id}/acknowledge`),
  resolve: (id: string) => api.post<Alert>(`/alerts/${id}/resolve`),
  rules: () => api.get<AlertRule[]>("/alerts/rules"),
  createRule: (data: Partial<AlertRule>) => api.post<AlertRule>("/alerts/rules", data),
  deleteRule: (id: string) => api.delete(`/alerts/rules/${id}`),
};

export const reportService = {
  summary: (days = 7) => api.get<any>("/reports/summary", { params: { days } }),
  crossings: (days = 7, camera_id?: string) =>
    api.get<any[]>("/reports/crossings", { params: { days, camera_id } }),
  zones: (days = 7, camera_id?: string) =>
    api.get<any[]>("/reports/zones", { params: { days, camera_id } }),
  alerts: (days = 7) => api.get<any[]>("/reports/alerts", { params: { days } }),
  export: (report_type = "summary", days = 7, camera_id?: string) =>
    api.get("/reports/export", {
      params: { report_type, days, camera_id },
      responseType: "blob",
    }),
};

export const videoService = {
  upload: (file: File) => {
    const fd = new FormData();
    fd.append("file", file);
    return api.post<VideoJob>("/videos/upload", fd, {
      headers: { "Content-Type": "multipart/form-data" },
    });
  },
  jobs: () => api.get<VideoJob[]>("/videos/jobs"),
  get: (id: string) => api.get<VideoJob>(`/videos/jobs/${id}`),
  start: (id: string, body: { lines?: any[]; zones?: any[]; confidence?: number; model_name?: string }) =>
    api.post<VideoJob>(`/videos/jobs/${id}/start`, body),
  cancel: (id: string) => api.post(`/videos/jobs/${id}/cancel`),
  remove: (id: string) => api.delete(`/videos/jobs/${id}`),
  csv: (id: string) => api.get(`/videos/jobs/${id}/csv`, { responseType: "blob" }),
  previewUrl: (id: string) => `${API_BASE}/videos/jobs/${id}/preview${getTokenParam()}`,
  outputUrl: (id: string) => `${API_BASE}/videos/jobs/${id}/output${getTokenParam()}`,
};

export const intelligenceService = {
  state: (camera_id: string) => api.get<any>(`/intelligence/${camera_id}/state`),
  updateConfig: (camera_id: string, patch: Record<string, unknown>) =>
    api.patch<any>(`/intelligence/${camera_id}/config`, patch),
  calibrate: (
    camera_id: string,
    payload: { points_norm?: number[][]; floor_width_m?: number; floor_height_m?: number; meter_per_pixel?: number | null; reset?: boolean }
  ) => api.post<any>(`/intelligence/${camera_id}/calibrate`, payload),
  suggestPrivacy: (camera_id: string) => api.post<{ suggestions: any[] }>(`/intelligence/${camera_id}/suggest-privacy`),
  promptDetect: (camera_id: string, prompts: string[]) =>
    api.post<any>(`/intelligence/${camera_id}/prompt-detect`, { prompts }),
  clickTrack: (camera_id: string, payload: { x?: number; y?: number; label?: string; clear?: boolean }) =>
    api.post<any>(`/intelligence/${camera_id}/click-track`, payload),
  resetReps: (camera_id: string) => api.post<any>(`/intelligence/${camera_id}/reps/reset`),
  vlmStatus: (camera_id: string) => api.get<any>(`/intelligence/${camera_id}/vlm/status`),
  vlmDescribe: (camera_id: string, prompt?: string) =>
    api.post<any>(`/intelligence/${camera_id}/vlm/describe`, { prompt }),
  vlmAsk: (camera_id: string, prompt: string) =>
    api.post<any>(`/intelligence/${camera_id}/vlm/ask`, { prompt }),
  instantReplay: (camera_id: string) => api.post<any>(`/intelligence/${camera_id}/replay`),
  exportModel: (camera_id: string, format: "onnx" | "coreml") =>
    api.post<any>(`/intelligence/${camera_id}/export-model`, { format }),
};

export const systemService = {
  status: () => api.get<any>("/system/status"),
  getSettings: () => api.get<any>("/settings"),
  updateSettings: (data: Record<string, unknown>) => api.patch<any>("/settings", data),
};
