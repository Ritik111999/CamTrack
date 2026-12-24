import { useEffect, useState } from "react";
import {
  Activity,
  Bot,
  Compass,
  Crosshair,
  Eye,
  Hand,
  Radar,
  RotateCcw,
  ScanSearch,
  ShieldCheck,
  Sparkles,
  Zap,
} from "lucide-react";
import { toast } from "sonner";
import { intelligenceService, zoneService } from "@/services/api";

export interface AILabPanelProps {
  cameraId: string;
  clickTrackMode: boolean;
  setClickTrackMode: (v: boolean) => void;
  calibMode: boolean;
  setCalibMode: (v: boolean) => void;
  calibPoints: number[][];
  onClearCalibPoints: () => void;
  onReplay: () => void;
  onStateChange?: (st: any) => void;
}

export function AILabPanel({
  cameraId,
  clickTrackMode,
  setClickTrackMode,
  calibMode,
  setCalibMode,
  calibPoints,
  onClearCalibPoints,
  onReplay,
  onStateChange,
}: AILabPanelProps) {
  const [state, setState] = useState<any>(null);
  const [promptText, setPromptText] = useState("");
  const [vlmInput, setVlmInput] = useState("");
  const [vlmReply, setVlmReply] = useState<string | null>(null);
  const [vlmStatus, setVlmStatus] = useState<any>(null);
  const [busy, setBusy] = useState<string | null>(null);
  const [floorW, setFloorW] = useState(4.0);
  const [floorH, setFloorH] = useState(6.0);

  const fetchState = () => {
    intelligenceService
      .state(cameraId)
      .then((r) => {
        setState(r.data);
        onStateChange?.(r.data);
      })
      .catch(() => {});
  };

  useEffect(() => {
    fetchState();
    intelligenceService.vlmStatus(cameraId).then((r) => setVlmStatus(r.data)).catch(() => {});
    const iv = setInterval(fetchState, 1100);
    return () => clearInterval(iv);
  }, [cameraId]);

  // Auto-submit calibration once user clicks 4 floor corners
  useEffect(() => {
    if (calibMode && calibPoints.length === 4) {
      intelligenceService
        .calibrate(cameraId, { points_norm: calibPoints, floor_width_m: floorW, floor_height_m: floorH })
        .then((r) => {
          toast.success(r.data.message || "Floor homography calibrated!");
          setCalibMode(false);
          onClearCalibPoints();
          fetchState();
        })
        .catch((e) => toast.error(e.response?.data?.detail || "Calibration failed"));
    }
  }, [calibPoints.length, calibMode]);

  async function patchCfg(patch: Record<string, unknown>) {
    try {
      const r = await intelligenceService.updateConfig(cameraId, patch);
      setState(r.data);
      onStateChange?.(r.data);
    } catch {
      toast.error("Start the camera to toggle AI features");
    }
  }

  async function applyPrompts() {
    const list = promptText.split(",").map((s) => s.trim()).filter(Boolean);
    setBusy("prompt");
    try {
      const r = await intelligenceService.promptDetect(cameraId, list);
      if (r.data.error) toast.error(r.data.error);
      else toast.success(list.length ? `Detecting: ${list.join(", ")}` : "Custom prompt detection cleared");
      fetchState();
    } catch (e: any) {
      toast.error(e.response?.data?.detail || "Failed to update prompts");
    } finally {
      setBusy(null);
    }
  }

  async function describeScene() {
    setBusy("vlm");
    try {
      const r = await intelligenceService.vlmDescribe(cameraId, vlmInput.trim() || undefined);
      if (r.data.ok) {
        setVlmReply(r.data.text);
        toast.success(`Scene described (${r.data.model})`);
      } else {
        setVlmReply(`${r.data.error}${r.data.install_hint ? ` — Run: ${r.data.install_hint}` : ""}`);
      }
      fetchState();
    } catch (e: any) {
      toast.error(e.response?.data?.detail || "VLM error");
    } finally {
      setBusy(null);
    }
  }

  async function askAI() {
    if (!vlmInput.trim()) return;
    setBusy("ask");
    try {
      const r = await intelligenceService.vlmAsk(cameraId, vlmInput.trim());
      setVlmReply(r.data.text || r.data.error || "No answer.");
    } catch (e: any) {
      toast.error(e.response?.data?.detail || "Query failed");
    } finally {
      setBusy(null);
    }
  }

  async function suggestPrivacy() {
    setBusy("privacy");
    try {
      const r = await intelligenceService.suggestPrivacy(cameraId);
      const list = r.data.suggestions || [];
      if (!list.length) {
        toast.info("No bright static screens or mirrors detected");
      } else {
        const s = list[0];
        await zoneService.create(cameraId, {
          name: s.label,
          zone_type: "ignore",
          color: "#64748B",
          polygon: s.polygon.map(([x, y]: number[]) => ({ x, y })),
          enabled: true,
        });
        toast.success(`Added suggested Ignore zone: ${s.label}`);
      }
    } catch (e: any) {
      toast.error(e.response?.data?.detail || "Auto-suggest failed");
    } finally {
      setBusy(null);
    }
  }

  async function runExport(fmt: "onnx" | "coreml") {
    setBusy(fmt);
    try {
      const r = await intelligenceService.exportModel(cameraId, fmt);
      if (r.data.ok) {
        toast.success(`Exported ${r.data.model} to ${fmt.toUpperCase()}`);
      } else {
        toast.error(r.data.install_hint ? `${r.data.error} Run: ${r.data.install_hint}` : r.data.error);
      }
    } finally {
      setBusy(null);
    }
  }

  const cfg = state?.config || {};
  const handSign = state?.hand_sign || {};
  const activeSign = handSign.active;
  const bevPeople = state?.bev_people || [];
  const health = state?.health || {};
  const flow = state?.optical_flow || {};
  const qm = state?.queue_metrics || {};

  return (
    <div className="space-y-2.5 text-xs">
      {/* 1. FUN ENGLISH HAND SIGN TRANSLATOR & LIVE ACTION NARRATOR */}
      <div className="p-2.5 rounded-lg bg-elevated/60 border border-border space-y-2">
        <div className="flex items-center justify-between">
          <span className="text-[10px] font-semibold uppercase tracking-wider text-secondary flex items-center gap-1.5">
            <Hand className="w-3.5 h-3.5 text-primary" /> Signs & Live Action Narrator
          </span>
          <ToggleBtn on={Boolean(cfg.show_hands)} onClick={() => patchCfg({ show_hands: !cfg.show_hands })} />
        </div>
        {cfg.show_hands && (
          <>
            <div className="rounded-md bg-bg border border-border px-2.5 py-2 text-center">
              {activeSign ? (
                <>
                  <div className="text-[10px] font-mono uppercase text-primary">{activeSign.gesture} · {activeSign.fingers} fingers</div>
                  <div className="text-sm font-bold text-text mt-0.5">“{activeSign.english}”</div>
                </>
              ) : (
                <div className="text-[10px] text-muted leading-snug">
                  Try: Middle Finger, Double Middle, Peace, Thumbs Up/Down, Loser L, Chef’s Kiss, Crossed Fingers, Rock On, Call Me, Finger Heart, I Love You, Vulcan, Namaste, Big Heart, Time Out, Clap, Wave!
                </div>
              )}
            </div>
            {(handSign.history || []).length > 0 && (
              <div className="flex flex-wrap gap-1">
                {handSign.history.slice(0, 5).map((h: any, i: number) => (
                  <span key={`${h.gesture}-${i}`} className="px-1.5 py-0.5 rounded bg-bg border border-border text-[10px] text-secondary">
                    {h.gesture}: <b className="text-text">{h.english}</b>
                  </span>
                ))}
              </div>
            )}
          </>
        )}

        {/* Always-on plain-English Body Action & Scene Narration! */}
        <div className="flex items-center justify-between pt-1 border-t border-border/70">
          <span className="text-[10px] font-medium text-text">On-Video Roast Banner</span>
          <ToggleBtn on={cfg.show_commentary !== false} onClick={() => patchCfg({ show_commentary: cfg.show_commentary === false })} />
        </div>
        <div className="flex items-center justify-between">
          <span className="text-[10px] font-medium text-text">
            AI Improv ({state?.narration?.llm_available ? "llama3.2 live" : "local llama3.2"})
          </span>
          <ToggleBtn on={cfg.llm_improv !== false} onClick={() => patchCfg({ llm_improv: cfg.llm_improv === false })} />
        </div>
        {state?.narration?.live_comment?.text && (
          <div className="rounded-md bg-ink text-bg px-2.5 py-1.5 text-[11px] font-semibold leading-snug">
            <span className="text-primary mr-1 font-mono text-[9px] uppercase">
              {state.narration.live_comment.source === "ai-improv" ? "AI IMPROV" : "LIVE"}
            </span>
            {state.narration.live_comment.text}
          </div>
        )}
        {(state?.narration?.actions || []).length > 0 && (
          <div className="space-y-1 pt-1 border-t border-border/70">
            <div className="text-[9px] font-semibold uppercase tracking-wider text-muted">Live Right Now</div>
            {(state.narration.actions || []).map((a: any) => (
              <div key={a.track_id} className="flex items-start justify-between gap-2 px-2 py-1 rounded bg-bg border border-border text-[10px]">
                <span className="font-mono font-bold text-primary shrink-0">#{a.track_id}</span>
                <span className="text-text flex-1">{a.english}</span>
              </div>
            ))}
          </div>
        )}
        {(state?.narration?.feed || []).length > 0 && (
          <div className="space-y-1 pt-1 border-t border-border/70 max-h-32 overflow-y-auto">
            <div className="text-[9px] font-semibold uppercase tracking-wider text-muted">Roast Commentary Feed</div>
            {(state.narration.feed || []).slice(0, 8).map((ev: any, idx: number) => (
              <div key={`${ev.ts}-${idx}`} className="text-[10px] text-secondary leading-snug">
                {ev.source === "ai-improv" ? (
                  <span className="text-primary font-mono text-[9px] mr-1">[AI]</span>
                ) : (
                  <span className="mr-1">•</span>
                )}
                <span className="text-text">{ev.text}</span>
              </div>
            ))}
          </div>
        )}
      </div>

      {/* 2. 2D BIRD'S-EYE VIEW (BEV) RADAR + 4-POINT HOMOGRAPHY */}
      <div className="p-2.5 rounded-lg bg-elevated/60 border border-border space-y-2">
        <div className="flex items-center justify-between">
          <span className="text-[10px] font-semibold uppercase tracking-wider text-secondary flex items-center gap-1.5">
            <Radar className="w-3.5 h-3.5 text-primary" /> 2D Floor Radar (BEV)
          </span>
          <div className="flex items-center gap-1">
            <button
              type="button"
              onClick={() => {
                setCalibMode(!calibMode);
                onClearCalibPoints();
              }}
              className={`px-2 py-0.5 rounded text-[10px] font-medium border transition ${
                calibMode ? "bg-primary text-white border-primary" : "bg-bg text-text border-border hover:border-primary/50"
              }`}
            >
              {calibMode ? `Click ${4 - calibPoints.length} pts` : "Calibrate 4pt"}
            </button>
            {state?.homography?.calibrated && (
              <button
                type="button"
                onClick={() => intelligenceService.calibrate(cameraId, { reset: true }).then(fetchState)}
                className="p-0.5 rounded text-muted hover:text-danger"
                title="Reset calibration"
              >
                <RotateCcw className="w-3 h-3" />
              </button>
            )}
          </div>
        </div>
        <div className="relative h-28 rounded-md bg-stage border border-border overflow-hidden">
          <div className="absolute inset-0 opacity-20" style={{ backgroundImage: "linear-gradient(#fff 1px, transparent 1px), linear-gradient(90deg, #fff 1px, transparent 1px)", backgroundSize: "20% 25%" }} />
          {bevPeople.map((p: any) => (
            <div
              key={p.track_id}
              className="absolute -translate-x-1/2 -translate-y-1/2 flex flex-col items-center"
              style={{ left: `${p.bev_x * 100}%`, top: `${p.bev_y * 100}%` }}
            >
              <span className={`w-2.5 h-2.5 rounded-full border border-white ${p.locked ? "bg-primary" : "bg-emerald-400"}`} />
              <span className="text-[9px] font-mono text-white/90 bg-black/60 px-1 rounded mt-0.5">
                #{p.track_id}{p.speed_mps != null ? ` ${p.speed_mps}m/s` : ""}
              </span>
            </div>
          ))}
          <span className="absolute bottom-1 right-1.5 text-[9px] font-mono text-white/60">
            {state?.homography?.calibrated ? `${state.homography.floor_width_m}×${state.homography.floor_height_m}m` : "uncalibrated"}
          </span>
        </div>
        {calibMode && (
          <div className="grid grid-cols-2 gap-1.5 text-[10px]">
            <label className="flex items-center gap-1 bg-bg px-2 py-1 rounded border border-border">
              W(m) <input type="number" step="0.5" value={floorW} onChange={(e) => setFloorW(Number(e.target.value))} className="w-full bg-transparent text-right font-mono outline-none" />
            </label>
            <label className="flex items-center gap-1 bg-bg px-2 py-1 rounded border border-border">
              H(m) <input type="number" step="0.5" value={floorH} onChange={(e) => setFloorH(Number(e.target.value))} className="w-full bg-transparent text-right font-mono outline-none" />
            </label>
          </div>
        )}
      </div>

      {/* 3. ZERO-SHOT OPEN-VOCAB (YOLO-WORLD) & CLICK-TO-TRACK */}
      <div className="p-2.5 rounded-lg bg-elevated/60 border border-border space-y-2">
        <div className="text-[10px] font-semibold uppercase tracking-wider text-secondary flex items-center gap-1.5">
          <ScanSearch className="w-3.5 h-3.5 text-primary" /> Zero-Shot Detect & Lock
        </div>
        <div className="flex gap-1">
          <input
            value={promptText}
            onChange={(e) => setPromptText(e.target.value)}
            placeholder="cup, helmet, box, umbrella…"
            className="flex-1 min-w-0 px-2 py-1 rounded-md bg-bg border border-border text-[11px] text-text outline-none focus:border-primary"
          />
          <button
            type="button"
            disabled={busy === "prompt"}
            onClick={applyPrompts}
            className="px-2.5 py-1 rounded-md bg-primary text-white text-[11px] font-semibold hover:bg-primary-hover disabled:opacity-50"
          >
            Find
          </button>
        </div>
        {state?.open_vocab?.error && <div className="text-[10px] text-danger">{state.open_vocab.error}</div>}
        <div className="flex items-center gap-1.5">
          <button
            type="button"
            onClick={() => setClickTrackMode(!clickTrackMode)}
            className={`flex-1 flex items-center justify-center gap-1 py-1.5 rounded-md border text-[11px] font-medium transition ${
              clickTrackMode ? "bg-primary text-white border-primary" : "bg-bg text-text border-border hover:border-primary/50"
            }`}
          >
            <Crosshair className="w-3.5 h-3.5" />
            {clickTrackMode ? "Click Any Object…" : "Click-to-Track Anything"}
          </button>
          {state?.click_track?.active && (
            <button
              type="button"
              onClick={() => intelligenceService.clickTrack(cameraId, { clear: true }).then(fetchState)}
              className="px-2 py-1.5 rounded-md bg-bg border border-border text-[10px] text-danger hover:bg-danger/10"
            >
              Clear
            </button>
          )}
        </div>
      </div>

      {/* 4. SMART TOGGLES (Flow, Ergonomics, Gaze, Reps, SAHI, Ghost, Privacy Mode, Fatigue) */}
      <div className="p-2.5 rounded-lg bg-elevated/60 border border-border space-y-1.5">
        <div className="text-[10px] font-semibold uppercase tracking-wider text-secondary flex items-center gap-1.5 mb-1">
          <Sparkles className="w-3.5 h-3.5 text-primary" /> Live Intelligence Modules
        </div>
        <RowToggle icon={Activity} label="Optical Flow Panic" sub={flow.state || "calm"} on={Boolean(cfg.show_flow)} onToggle={() => patchCfg({ show_flow: !cfg.show_flow })} />
        <RowToggle icon={Compass} label="Gaze Direction Cone" sub="No Face ID" on={Boolean(cfg.show_gaze)} onToggle={() => patchCfg({ show_gaze: !cfg.show_gaze })} />
        <RowToggle icon={ShieldCheck} label="Ergonomics Score" sub="Posture 0–100" on={Boolean(cfg.show_ergonomics)} onToggle={() => patchCfg({ show_ergonomics: !cfg.show_ergonomics })} />
        <RowToggle icon={Zap} label="Rep Counter" sub={`${state?.rep_total || 0} reps`} on={Boolean(cfg.show_reps)} onToggle={() => patchCfg({ show_reps: !cfg.show_reps })} />
        {cfg.show_reps && (
          <div className="flex gap-1 pl-5">
            {(["arm_wave", "elbow_curl", "squat"] as const).map((m) => (
              <button
                key={m}
                type="button"
                onClick={() => patchCfg({ rep_mode: m })}
                className={`px-1.5 py-0.5 rounded text-[9px] border ${cfg.rep_mode === m ? "bg-primary text-white border-primary" : "bg-bg text-secondary border-border"}`}
              >
                {m.replace("_", " ")}
              </button>
            ))}
            <button type="button" onClick={() => intelligenceService.resetReps(cameraId).then(fetchState)} className="ml-auto text-[9px] text-primary hover:underline">Reset</button>
          </div>
        )}
        <RowToggle icon={Crosshair} label="Cross-Occlusion Ghost" sub={`${(state?.ghosts || []).length} active`} on={Boolean(cfg.show_ghost)} onToggle={() => patchCfg({ show_ghost: !cfg.show_ghost })} />
        <RowToggle icon={ScanSearch} label="SAHI Far-Corner Boost" sub="Tiled 640×640" on={Boolean(cfg.sahi_boost)} onToggle={() => patchCfg({ sahi_boost: !cfg.sahi_boost })} />
        <RowToggle icon={Eye} label="Fatigue EAR/MAR (Opt-in)" sub={state?.fatigue?.state || "off"} on={Boolean(cfg.fatigue_enabled)} onToggle={() => patchCfg({ fatigue_enabled: !cfg.fatigue_enabled })} />

        <div className="pt-1.5 border-t border-border/70">
          <div className="text-[10px] text-secondary mb-1">Privacy Mode</div>
          <div className="grid grid-cols-5 gap-1">
            {(["off", "head_blur", "full_blur", "pixelate", "silhouette"] as const).map((pm) => (
              <button
                key={pm}
                type="button"
                onClick={() => patchCfg({ privacy_mode: pm })}
                className={`py-1 rounded text-[9px] font-medium border truncate ${
                  (cfg.privacy_mode || "off") === pm ? "bg-ink text-bg border-ink" : "bg-bg text-secondary border-border"
                }`}
              >
                {pm === "head_blur" ? "Head" : pm === "full_blur" ? "Blur" : pm === "silhouette" ? "Outline" : pm === "pixelate" ? "Pixel" : "Off"}
              </button>
            ))}
          </div>
        </div>
      </div>

      {/* 5. LOCAL OLLAMA VLM (DESCRIBE & SMART SEARCH) */}
      <div className="p-2.5 rounded-lg bg-elevated/60 border border-border space-y-2">
        <div className="flex items-center justify-between">
          <span className="text-[10px] font-semibold uppercase tracking-wider text-secondary flex items-center gap-1.5">
            <Bot className="w-3.5 h-3.5 text-primary" /> Local Scene AI (Ollama)
          </span>
          <span className={`text-[9px] font-mono ${vlmStatus?.vision_models?.length ? "text-success" : "text-muted"}`}>
            {vlmStatus?.vision_models?.length ? vlmStatus.recommended_model : vlmStatus?.ollama_running ? "text-only" : "offline"}
          </span>
        </div>
        <div className="flex gap-1">
          <input
            value={vlmInput}
            onChange={(e) => setVlmInput(e.target.value)}
            placeholder="Ask: anyone with a bag?"
            className="flex-1 min-w-0 px-2 py-1 rounded-md bg-bg border border-border text-[11px] text-text outline-none focus:border-primary"
          />
          <button type="button" disabled={busy === "ask"} onClick={askAI} className="px-2 py-1 rounded-md bg-bg border border-border text-[11px] hover:border-primary">Ask</button>
          <button type="button" disabled={busy === "vlm"} onClick={describeScene} className="px-2 py-1 rounded-md bg-primary text-white text-[11px] font-semibold">
            {busy === "vlm" ? "…" : "Describe"}
          </button>
        </div>
        {vlmReply && <div className="p-2 rounded bg-bg border border-border text-[11px] text-text leading-snug">{vlmReply}</div>}
      </div>

      {/* 6. HEALTH, QUEUE, INSTANT REPLAY & ENGINE EXPORT */}
      <div className="p-2.5 rounded-lg bg-elevated/60 border border-border space-y-2">
        <div className="flex items-center justify-between text-[10px] font-semibold uppercase tracking-wider text-secondary">
          <span>Diagnostics & Speed</span>
          <span className={`font-mono ${health.status === "good" ? "text-success" : health.status === "critical" ? "text-danger" : "text-primary"}`}>
            {health.status || "—"} {health.issues?.length ? `(${health.issues.join(", ")})` : ""}
          </span>
        </div>
        <div className="grid grid-cols-3 gap-1 text-[10px] font-mono text-center">
          <div className="bg-bg border border-border rounded py-1">Luma {health.brightness ?? "—"}</div>
          <div className="bg-bg border border-border rounded py-1">Focus {health.focus_score ?? "—"}</div>
          <div className="bg-bg border border-border rounded py-1">Q {qm.in_queue ?? 0}/{qm.abandoned_count ?? 0}</div>
        </div>
        <div className="grid grid-cols-2 gap-1.5">
          <button type="button" onClick={onReplay} className="py-1.5 rounded-md bg-ink text-bg text-[10px] font-semibold hover:opacity-90">
            -10s Instant Replay
          </button>
          <button type="button" disabled={busy === "privacy"} onClick={suggestPrivacy} className="py-1.5 rounded-md bg-bg border border-border text-[10px] text-text hover:border-primary/50">
            Auto-Mask Screen
          </button>
          <button type="button" disabled={busy === "onnx"} onClick={() => runExport("onnx")} className="py-1 rounded-md bg-bg border border-border text-[10px] text-secondary hover:text-text">
            {busy === "onnx" ? "Exporting…" : "Export ONNX"}
          </button>
          <button type="button" disabled={busy === "coreml"} onClick={() => runExport("coreml")} className="py-1 rounded-md bg-bg border border-border text-[10px] text-secondary hover:text-text">
            {busy === "coreml" ? "Exporting…" : "Export CoreML"}
          </button>
        </div>
      </div>
    </div>
  );
}

function ToggleBtn({ on, onClick }: { on: boolean; onClick: () => void }) {
  return (
    <button
      type="button"
      onClick={onClick}
      className={`px-2 py-0.5 rounded-full text-[9px] font-bold uppercase tracking-wider border transition ${
        on ? "bg-primary text-white border-primary" : "bg-bg text-muted border-border"
      }`}
    >
      {on ? "ON" : "OFF"}
    </button>
  );
}

function RowToggle({ icon: Icon, label, sub, on, onToggle }: { icon: any; label: string; sub: string; on: boolean; onToggle: () => void }) {
  return (
    <div className="flex items-center justify-between py-0.5">
      <div className="flex items-center gap-1.5 min-w-0">
        <Icon className={`w-3.5 h-3.5 shrink-0 ${on ? "text-primary" : "text-muted"}`} />
        <span className="text-[11px] text-text truncate">{label}</span>
        <span className="text-[9px] font-mono text-muted truncate">{sub}</span>
      </div>
      <ToggleBtn on={on} onClick={onToggle} />
    </div>
  );
}
