export type Camera = {
  id: string;
  name: string;
  location?: string | null;
  description?: string | null;
  camera_type: string;
  device_index?: number | null;
  stream_url?: string | null;
  username?: string | null;
  resolution?: string | null;
  target_fps: number;
  detection_confidence: number;
  model_name?: string | null;
  timezone: string;
  enabled: boolean;
  status: string;
  last_connected_at?: string | null;
  created_at: string;
  updated_at?: string | null;
};

export type CameraStatus = {
  id: string;
  name: string;
  status: string;
  enabled: boolean;
  visible_people: number;
  entries: number;
  exits: number;
  fps: number;
  inference_fps: number;
  inference_latency_ms: number;
  resolution?: string | null;
  dropped_frames: number;
  reconnect_count: number;
  stale: boolean;
  last_connected_at?: string | null;
};

export type OverlayConfig = {
  show_boxes: boolean;
  show_ids: boolean;
  show_confidence: boolean;
  show_trails: boolean;
  show_dwell: boolean;
  show_zones: boolean;
  show_lines: boolean;
  show_heatmap: boolean;
  privacy_blur: boolean;
  head_blur?: boolean;
  skeleton_only?: boolean;
  show_proximity?: boolean;
  show_objects?: boolean;
  show_motion?: boolean;
  show_status?: boolean;
  show_hands?: boolean;
};

export type Track = {
  id?: string;
  camera_id: string;
  session_id: string;
  track_id: number;
  first_seen: string;
  last_seen: string;
  confidence: number;
  bounding_box?: number[];
  foot_point?: number[];
  visible_duration_seconds: number;
  current_zone?: string | null;
  movement_direction?: string | null;
  status: string;
  entries?: number;
  exits?: number;
  posture?: string;
  motion_state?: string;
  clothing_color?: string;
  carried_items?: string[];
  fall?: boolean;
  hands_up?: boolean;
};

export type Point = { x: number; y: number };

export type CountingLineCreate = {
  camera_id?: string;
  name: string;
  point_a: Point;
  point_b: Point;
  entry_side_label?: string;
  exit_side_label?: string;
  reversed?: boolean;
  enabled?: boolean;
  dead_zone?: number;
  stability_frames?: number;
  crossing_sensitivity?: number;
};

export type CountingLine = {
  id: string;
  camera_id: string;
  name: string;
  point_a: Point;
  point_b: Point;
  entry_side_label: string;
  exit_side_label: string;
  reversed: boolean;
  enabled: boolean;
  dead_zone: number;
  stability_frames: number;
  crossing_sensitivity: number;
  created_at: string;
  updated_at?: string | null;
};

export type ZoneCreate = {
  camera_id?: string;
  name: string;
  zone_type?: string;
  color?: string;
  polygon: Point[];
  max_occupancy?: number | null;
  max_dwell_time_seconds?: number | null;
  alert_threshold?: number;
  alert_cooldown_seconds?: number;
  boundary_tolerance?: number;
  active_schedule?: string | null;
  enabled?: boolean;
};

export type Zone = {
  id: string;
  camera_id: string;
  name: string;
  zone_type: string;
  color: string;
  polygon: Point[];
  max_occupancy?: number | null;
  max_dwell_time_seconds?: number | null;
  alert_threshold: number;
  alert_cooldown_seconds: number;
  boundary_tolerance: number;
  active_schedule?: string | null;
  enabled: boolean;
  created_at: string;
  updated_at?: string | null;
};

export type AnalyticsSummary = {
  visible_people: number;
  today_entries: number;
  today_exits: number;
  estimated_occupancy: number;
  occupancy_anomaly?: boolean;
  peak_occupancy: number;
  average_dwell_time_seconds: number;
  online_cameras: number;
  total_cameras: number;
  active_alerts: number;
  fps: number;
};

export type TrafficPoint = {
  hour: string;
  entries: number;
  exits: number;
};

export type OccupancyPoint = {
  timestamp: string;
  estimated_occupancy: number;
};

export type DwellZoneStat = {
  zone_name: string;
  visits: number;
  average_dwell_seconds: number;
  max_dwell_seconds: number;
};

export type Alert = {
  id: string;
  rule_id?: string | null;
  camera_id?: string | null;
  zone_id?: string | null;
  alert_type: string;
  severity: string;
  status: string;
  message: string;
  triggered_at: string;
  acknowledged_at?: string | null;
  resolved_at?: string | null;
};

export type AlertRule = {
  id: string;
  name: string;
  alert_type: string;
  severity: string;
  camera_id?: string | null;
  zone_id?: string | null;
  area_id?: string | null;
  threshold?: number | null;
  duration_seconds?: number | null;
  cooldown_seconds: number;
  enabled: boolean;
  webhook_enabled: boolean;
  created_at: string;
};

export type Area = {
  id: string;
  name: string;
  description?: string | null;
  initial_occupancy: number;
  max_capacity?: number | null;
  timezone: string;
  operating_hours_start?: string | null;
  operating_hours_end?: string | null;
};

export type VideoJob = {
  id: string;
  filename: string;
  original_filename?: string | null;
  status: string;
  progress: number;
  total_frames: number;
  processed_frames: number;
  entries: number;
  exits: number;
  unique_track_sessions?: number;
  peak_visible?: number;
  avg_dwell_seconds?: number;
  has_output_video?: boolean;
  has_csv?: boolean;
  events?: Array<{
    type: string;
    media_time_seconds: number;
    frame: number;
    track_id: number;
    label: string;
    duration_seconds?: number | null;
  }>;
  error_message?: string | null;
  created_at?: string | null;
  completed_at?: string | null;
  width?: number;
  height?: number;
  fps?: number;
  duration_seconds?: number;
};
