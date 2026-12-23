import { create } from "zustand";
import { persist } from "zustand/middleware";
import type { Camera, Track, CameraStatus } from "@/types";

type OverlayState = {
  boxes: boolean;
  ids: boolean;
  confidence: boolean;
  trails: boolean;
  dwell: boolean;
  zones: boolean;
  lines: boolean;
  heatmap: boolean;
  privacyBlur: boolean;
};

type AppState = {
  cameras: Camera[];
  selectedCamera: string | null;
  statuses: Record<string, CameraStatus>;
  tracks: Track[];
  activeTracks: Track[];
  overlay: OverlayState;
  connected: boolean;
  setCameras: (cams: Camera[]) => void;
  setSelectedCamera: (id: string | null) => void;
  setStatuses: (statuses: Record<string, CameraStatus>) => void;
  setTracks: (tracks: Track[]) => void;
  setActiveTracks: (tracks: Track[]) => void;
  setOverlay: (partial: Partial<OverlayState>) => void;
  toggleOverlay: (key: keyof OverlayState) => void;
  setConnected: (v: boolean) => void;
};

const defaultOverlay: OverlayState = {
  boxes: true,
  ids: true,
  confidence: true,
  trails: true,
  dwell: true,
  zones: true,
  lines: true,
  heatmap: false,
  privacyBlur: false,
};

export const useAppStore = create<AppState>()(
  persist(
    (set) => ({
      cameras: [],
      selectedCamera: null,
      statuses: {},
      tracks: [],
      activeTracks: [],
      overlay: defaultOverlay,
      connected: false,
      setCameras: (cams) => set({ cameras: cams }),
      setSelectedCamera: (id) => set({ selectedCamera: id }),
      setStatuses: (statuses) => set({ statuses }),
      setTracks: (tracks) => set({ tracks }),
      setActiveTracks: (tracks) => set({ activeTracks: tracks }),
      setOverlay: (partial) => set((s) => ({ overlay: { ...s.overlay, ...partial } })),
      toggleOverlay: (key) =>
        set((s) => ({ overlay: { ...s.overlay, [key]: !s.overlay[key] } })),
      setConnected: (v) => set({ connected: v }),
    }),
    { name: "vt-app-store", partialize: (s) => ({ overlay: s.overlay }) }
  )
);
