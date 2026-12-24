"""Real-time Witty Live Commentary & Action Narrator (zero training, zero cloud APIs).

Two seamless layers:
  1. Instant dynamic multi-slot composer (0 ms CPU) — detects entering, walking, pacing,
     staring straight at the camera, pointing at someone, sneaking/photobombing behind
     someone, chair/laptop/phone/coffee habits, posture transitions, and funny hand signs.
     Combines outfit color + moment + quip + duration so lines feel natural, never canned.
  2. Optional non-blocking local Ollama Improv (`llama3.2:latest` already installed!) —
     runs on a background thread every few seconds when cool moments happen so commentary
     is genuinely improvised, witty, and unscripted with ZERO FPS impact!
"""

import math
import random
import threading
import time
from collections import deque
from datetime import datetime
from typing import Deque, Dict, List, Optional, Tuple

import httpx

COCO_ACTION_OBJECTS = {
    24: "backpack",
    26: "handbag",
    28: "suitcase",
    39: "bottle",
    41: "cup",
    56: "chair",
    57: "couch",
    63: "laptop",
    67: "phone",
    73: "book",
}

OLLAMA_URL = "http://127.0.0.1:11434/api/generate"

_OPENERS = [
    "Whoa,", "Heads up,", "Breaking news:", "Plot twist:", "Live update:",
    "Not gonna lie,", "Spotted:", "Caught in 4K:", "Okay wait,", "",
]
_TAGS = [
    "zero shame.", "acting totally innocent.", "like nobody's watching.",
    "main character energy.", "classic move.", "10/10 drama.",
    "my sensors are judging.", "respectfully hilarious.", "caught live!",
]


def _pick_subject(tid: int, color: str) -> str:
    c = (color or "").strip().lower()
    if c and c not in {"unknown", "none"}:
        opts = [
            f"the {c}-shirt legend (#{tid})",
            f"#{tid} in {c}",
            f"our friend in {c} (#{tid})",
            f"mystery VIP in {c} (#{tid})",
        ]
        return random.choice(opts)
    return random.choice([f"#{tid}", f"mystery guest #{tid}", f"the legend #{tid}"])


def _compose(subject: str, action_phrase: str, extra: str = "") -> str:
    op = random.choice(_OPENERS)
    tg = extra or random.choice(_TAGS)
    parts = [p for p in (op, subject, action_phrase, tg) if p]
    line = " ".join(parts)
    return line[0].upper() + line[1:]


class ActionNarrator:
    """Produces hilarious, natural, unscripted-feeling live commentary + action feed."""

    def __init__(self, llm_enabled: bool = True, llm_model: str = "llama3.2:latest"):
        self._prev_posture: Dict[int, str] = {}
        self._seated_since: Dict[int, float] = {}
        self._stare_since: Dict[int, float] = {}
        self._stare_stage: Dict[int, int] = {}
        self._known_ids: set = set()
        self._prev_area: Dict[int, float] = {}
        self._pos_hist: Dict[int, Deque[Tuple[float, float, float]]] = {}
        self._last_story_by_track: Dict[int, Tuple[str, float]] = {}
        self._last_event_ts: Dict[str, float] = {}
        self.current_actions: Dict[int, dict] = {}
        self.feed: Deque[dict] = deque(maxlen=32)

        # Live floating commentary banner state (shown cleanly in docked HTML ticker below video!)
        self.live_comment: Optional[dict] = None
        # Default False so video pixels stay 100% clean & unobstructed (opt-in to burn onto MP4s)
        self.show_commentary: bool = False

        # Non-blocking background Ollama LLM Improv (`llama3.2:latest`)
        self.llm_enabled: bool = llm_enabled
        self.llm_model: str = llm_model
        self._llm_busy: bool = False
        self._llm_last_ts: float = -10.0
        self._llm_cooldown: float = 8.0
        self._llm_available: Optional[bool] = None
        self._spotlight_idx: int = 0
        self._spotlight_ts: float = -10.0
        self._lock = threading.Lock()

    def push_event(
        self,
        text: str,
        category: str,
        now: float,
        track_id: Optional[int] = None,
        cooldown: float = 12.0,
        source: str = "live",
        show_banner: bool = True,
        dedup_key: Optional[str] = None,
    ) -> None:
        # Dedup by stable semantic key (category + track_id), NEVER random opener text!
        key = dedup_key or f"{category}:{track_id if track_id is not None else 'scene'}"
        with self._lock:
            if (now - self._last_event_ts.get(key, -99.0)) < cooldown:
                return
            self._last_event_ts[key] = now
            if len(self._last_event_ts) > 160:
                cutoff = now - 90.0
                self._last_event_ts = {k: v for k, v in self._last_event_ts.items() if v >= cutoff}
            entry = {
                "text": text,
                "category": category,
                "track_id": track_id,
                "source": source,
                "ts": now,
            }
            self.feed.appendleft(entry)
            # Always let AI improv update banner immediately; throttle instant banner swaps to >= 4.5s
            if show_banner:
                cur_lc = self.live_comment
                if source == "ai-improv" or cur_lc is None or (now - cur_lc["ts"]) >= 4.5:
                    self.live_comment = {"text": text, "ts": now, "source": source, "category": category}

    def _maybe_trigger_llm_improv(self, scene_summary: str, category: str, now: float) -> None:
        """Fire a non-blocking background call to local Ollama llama3.2 for genuinely fresh jokes!"""
        if not self.llm_enabled or self._llm_busy or not scene_summary:
            return
        if (now - self._llm_last_ts) < self._llm_cooldown:
            return
        if self._llm_available is False:
            return
        self._llm_busy = True
        self._llm_last_ts = now

        tod = datetime.now().strftime("%I:%M %p")
        prompt = (
            f"You are a witty, playful, harmless sports-commentator AI watching a live office/room webcam at {tod}. "
            f"Current moment: {scene_summary}. "
            "Drop ONE short, hilarious, natural trolling/teasing comment reacting to it "
            "(max 12 words, casual English, no quotes, no hashtags, no emojis, no hate/slurs)."
        )

        def _worker():
            try:
                resp = httpx.post(
                    OLLAMA_URL,
                    json={
                        "model": self.llm_model,
                        "prompt": prompt,
                        "stream": False,
                        "options": {"temperature": 0.95, "num_predict": 32},
                    },
                    timeout=20.0,
                )
                if resp.status_code == 200:
                    self._llm_available = True
                    txt = (resp.json().get("response") or "").strip().strip('"').strip("'")
                    txt = " ".join(txt.split())
                    if 6 <= len(txt) <= 105:
                        self.push_event(txt, category, time.time(), source="ai-improv", cooldown=2.0, show_banner=True)
                else:
                    self._llm_available = False
            except Exception:
                # Don't permanently disable on first cold-load timeout; allow retry later
                self._llm_available = None
            finally:
                self._llm_busy = False

        threading.Thread(target=_worker, daemon=True).start()

    @staticmethod
    def _is_looking_at_camera(kps: List[Tuple[float, float, float]]) -> bool:
        """Detect when a person faces/stares directly at the webcam (no face ID)."""
        if not kps or len(kps) < 5:
            return False
        nose, l_eye, r_eye, l_ear, r_ear = kps[0], kps[1], kps[2], kps[3], kps[4]
        if nose[2] < 0.50 or l_eye[2] < 0.45 or r_eye[2] < 0.45:
            return False
        eye_span = abs(l_eye[0] - r_eye[0])
        if eye_span < 10.0:
            return False
        eye_mid_x = (l_eye[0] + r_eye[0]) * 0.5
        yaw = abs(nose[0] - eye_mid_x) / (eye_span * 0.5)
        if yaw > 0.30:
            return False
        if l_ear[2] > 0.35 and r_ear[2] > 0.35:
            ear_ratio = abs((nose[0] - r_ear[0]) / max(l_ear[0] - nose[0], 1.0))
            if ear_ratio < 0.45 or ear_ratio > 2.2:
                return False
        return True

    @staticmethod
    def _pose_fun_action(kps: List[Tuple[float, float, float]], bbox: Tuple[float, float, float, float]) -> Optional[Tuple[str, str]]:
        if not kps or len(kps) < 11:
            return None
        nose, l_sh, r_sh = kps[0], kps[5], kps[6]
        l_el, r_el, l_wr, r_wr = kps[7], kps[8], kps[9], kps[10]
        if l_sh[2] < 0.35 and r_sh[2] < 0.35:
            return None
        sh_y = (l_sh[1] + r_sh[1]) * 0.5 if (l_sh[2] > 0.3 and r_sh[2] > 0.3) else (l_sh[1] if l_sh[2] > 0.3 else r_sh[1])
        sh_w = max(abs(r_sh[0] - l_sh[0]), 28.0) if (l_sh[2] > 0.3 and r_sh[2] > 0.3) else max((bbox[2] - bbox[0]) * 0.45, 28.0)

        l_up = l_wr[2] > 0.40 and l_wr[1] < sh_y - sh_w * 0.38
        r_up = r_wr[2] > 0.40 and r_wr[1] < sh_y - sh_w * 0.38
        if l_up and r_up:
            if nose[2] > 0.35 and abs(l_wr[0] - nose[0]) < sh_w * 0.85 and abs(r_wr[0] - nose[0]) < sh_w * 0.85 and abs(l_wr[1] - nose[1]) < sh_w * 0.55:
                return "mind_blown", "brain officially fried!"
            return "arms_up", "stretching like they carried the whole team!"

        if nose[2] > 0.40:
            for wr in (l_wr, r_wr):
                if wr[2] < 0.42:
                    continue
                d_nose = math.hypot(wr[0] - nose[0], wr[1] - nose[1])
                if d_nose < sh_w * 0.32:
                    return "facepalm", "just had instant regret (facepalm)!"
                if wr[1] > nose[1] + sh_w * 0.08 and wr[1] < sh_y - sh_w * 0.05 and abs(wr[0] - nose[0]) < sh_w * 0.40:
                    return "thinking", "cosplaying Einstein — zero thoughts found!"
            l_ear, r_ear = kps[3], kps[4]
            if l_wr[2] > 0.42 and l_ear[2] > 0.35 and math.hypot(l_wr[0] - l_ear[0], l_wr[1] - (l_ear[1] - sh_w * 0.25)) < sh_w * 0.32:
                return "salute", "saluting the deadline like a true soldier!"
            if r_wr[2] > 0.42 and r_ear[2] > 0.35 and math.hypot(r_wr[0] - r_ear[0], r_wr[1] - (r_ear[1] - sh_w * 0.25)) < sh_w * 0.32:
                return "salute", "saluting the deadline like a true soldier!"

        if l_up or r_up:
            return "wave_arm", "has their hand up — got an excuse ready?"

        if len(kps) >= 13 and l_wr[2] > 0.35 and r_wr[2] > 0.35 and l_el[2] > 0.35 and r_el[2] > 0.35:
            el_spread = abs(r_el[0] - l_el[0])
            wr_spread = abs(r_wr[0] - l_wr[0])
            if el_spread > sh_w * 1.25 and wr_spread < el_spread * 0.85 and l_wr[1] > sh_y + sh_w * 0.45:
                return "boss_pose", "hit the boss pose — delegating everything!"
        return None

    def update(
        self,
        detections: list,
        track_meta: Dict[int, dict],
        pose_attrs_fn,
        context_items: List[Tuple[int, Tuple[float, float, float, float], float]],
        lines: list,
        hands: list,
        width: int,
        height: int,
        now: float,
    ) -> dict:
        actions: Dict[int, dict] = {}
        active_ids = set()
        moment_for_llm: Optional[Tuple[str, str]] = None

        obj_centers = []
        for cid, ob, cf in context_items:
            name = COCO_ACTION_OBJECTS.get(cid)
            if name:
                obj_centers.append((name, ((ob[0] + ob[2]) * 0.5, (ob[1] + ob[3]) * 0.5), ob))

        for det in detections:
            tid = det.track_id
            active_ids.add(tid)
            bx1, by1, bx2, by2 = det.bbox
            cx, cy = det.center
            area = max((bx2 - bx1) * (by2 - by1), 1.0)
            m = track_meta.get(tid, {})
            posture = m.get("posture", "unknown")
            color = m.get("color", "unknown")
            spd = float(m.get("speed_px_s", 0.0))
            subj = _pick_subject(tid, color)

            # 1. Brand-new person entering the live frame!
            if tid not in self._known_ids:
                self._known_ids.add(tid)
                msg = _compose(subj, random.choice([
                    "just walked into the frame",
                    "entered the chat",
                    "finally showed up",
                    "stepped onto the big screen",
                ]))
                self.push_event(msg, "enter", now, tid, cooldown=8.0)
                moment_for_llm = (f"Person #{tid} wearing {color} just walked into the camera view ({posture})", "enter")

            ph = self._pos_hist.setdefault(tid, deque(maxlen=16))
            ph.append((cx, cy, now))

            nearby_objs: List[str] = []
            pad = 24.0
            for oname, (ox, oy), ob in obj_centers:
                if (bx1 - pad) <= ox <= (bx2 + pad) and (by1 - pad) <= oy <= (by2 + pad):
                    if oname not in nearby_objs:
                        nearby_objs.append(oname)

            # 2. Posture transitions (sit down / stand up)
            prev_p = self._prev_posture.get(tid)
            if prev_p == "seated" and posture == "standing":
                msg = _compose(subj, "actually stood up! Alert the press!")
                self.push_event(msg, "transition", now, tid, cooldown=5.0)
                moment_for_llm = (f"Person #{tid} in {color} just stood up from their chair", "transition")
            elif prev_p == "standing" and posture == "seated":
                seat_obj = "on the throne" if "chair" in nearby_objs else ("on the couch" if "couch" in nearby_objs else "back down")
                msg = _compose(subj, f"surrendered to gravity and sat {seat_obj}")
                self.push_event(msg, "transition", now, tid, cooldown=5.0)
            self._prev_posture[tid] = posture

            # 3. Duration-aware chair roasts
            if posture == "seated":
                s_start = self._seated_since.setdefault(tid, now)
                s_dur = now - s_start
                if s_dur >= 300.0:
                    self.push_event(_compose(subj, "been in that chair 5+ min — it owns them now!"), "roast", now, tid, cooldown=120.0)
                elif s_dur >= 60.0:
                    self.push_event(_compose(subj, "still glued to that chair (1m+) — go stretch!"), "roast", now, tid, cooldown=90.0)
            else:
                self._seated_since.pop(tid, None)

            # 4. Staring straight at the camera detector (escalating roasts!)
            kps = (pose_attrs_fn(tid) or {}).get("kps") or []
            if self._is_looking_at_camera(kps):
                st_start = self._stare_since.setdefault(tid, now)
                st_dur = now - st_start
                stage = self._stare_stage.get(tid, 0)
                if st_dur >= 9.0 and stage < 3:
                    self._stare_stage[tid] = 3
                    msg = _compose(subj, "won't stop staring — officially creeping out the AI!")
                    self.push_event(msg, "stare", now, tid, cooldown=12.0)
                    moment_for_llm = (f"Person #{tid} in {color} has been staring straight at the webcam without blinking for {int(st_dur)} seconds", "stare")
                elif st_dur >= 4.5 and stage < 2:
                    self._stare_stage[tid] = 2
                    msg = _compose(subj, "started a staring contest with the lens — blinking is free!")
                    self.push_event(msg, "stare", now, tid, cooldown=10.0)
                    moment_for_llm = (f"Person #{tid} in {color} is staring straight into the camera trying to have a staring contest", "stare")
                elif st_dur >= 1.8 and stage < 1:
                    self._stare_stage[tid] = 1
                    msg = _compose(subj, random.choice([
                        "just spotted the camera and froze!",
                        "caught looking right at us!",
                        "realized they're on live cam!",
                    ]))
                    self.push_event(msg, "stare", now, tid, cooldown=10.0)
                    if not moment_for_llm:
                        moment_for_llm = (f"Person #{tid} in {color} just noticed the webcam and looked right at us", "stare")
            else:
                self._stare_since.pop(tid, None)
                self._stare_stage.pop(tid, None)

            # 5. Movement direction / approaching / door heading
            dx, dy = 0.0, 0.0
            if len(ph) >= 4:
                ox, oy, _ = ph[0]
                dx, dy = cx - ox, cy - oy

            heading_door = None
            if spd > 18.0 and lines:
                for ln in lines:
                    if not ln.enabled:
                        continue
                    mx = (ln.point_a[0] + ln.point_b[0]) * 0.5 * width
                    my = (ln.point_a[1] + ln.point_b[1]) * 0.5 * height
                    to_x, to_y = mx - cx, my - cy
                    dist = math.hypot(to_x, to_y)
                    vlen = math.hypot(dx, dy)
                    if 40.0 < dist < width * 0.45 and vlen > 15.0:
                        if (dx * to_x + dy * to_y) / (vlen * dist) > 0.72:
                            heading_door = ln.name
                            break

            prev_a = self._prev_area.get(tid, area)
            area_ratio = area / max(prev_a, 1.0)
            self._prev_area[tid] = 0.85 * prev_a + 0.15 * area

            pose_hit = self._pose_fun_action(kps, det.bbox)
            side_lbl = "left side" if cx < width * 0.35 else ("right side" if cx > width * 0.65 else "center")
            back_turned = bool(len(kps) >= 7 and kps[0][2] < 0.35 and (kps[5][2] > 0.35 or kps[6][2] > 0.35))

            cat = "idle"
            if pose_hit is not None:
                code, english = pose_hit
                cat = "pose"
            elif self._stare_stage.get(tid, 0) >= 2:
                code, english, cat = "staring", "Staring straight into the webcam!", "stare"
            elif posture == "lying":
                code, english, cat = "lying", "System crash! Gone horizontal for a nap!", "pose"
            elif heading_door:
                code, english, cat = "to_door", f"Escaping toward {heading_door}?! Run!", "door"
            elif spd > 85.0:
                code, english, cat = "running", "Zoomies activated! Who's chasing you?!", "move"
            elif spd > 28.0:
                if area_ratio > 1.10:
                    code, english = "approaching", "Walking right up to inspect the camera!"
                elif area_ratio < 0.90:
                    code, english = "walking_away", "Moonwalking away from responsibility!"
                else:
                    code, english = "walking", "Looking busy, going absolutely nowhere!"
                cat = "move"
            elif posture == "seated":
                if "laptop" in nearby_objs:
                    code, english = "working", "Staring at laptop pretending to be productive!"
                elif "phone" in nearby_objs:
                    code, english = "phone", "Caught doomscrolling on the phone!"
                elif "cup" in nearby_objs or "bottle" in nearby_objs:
                    code, english = "drinking", "Fueling up on coffee instead of fixing bugs!"
                elif "book" in nearby_objs:
                    code, english = "reading", "Pretending to read! Big brain energy!"
                elif back_turned:
                    code, english = "back_turned", f"Locked into monitor ({side_lbl}), ignoring us!"
                elif "chair" in nearby_objs:
                    code, english = "on_chair", "Glued to that chair like a permanent statue!"
                elif "couch" in nearby_objs:
                    code, english = "on_couch", "Maximum couch potato mode unlocked!"
                else:
                    code, english = "seated", f"Parked in low-power mode ({side_lbl})!"
                cat = "object" if nearby_objs else "idle"
            elif posture == "standing":
                if "phone" in nearby_objs:
                    code, english = "phone_stand", "Standing around scrolling reels, classic!"
                elif "cup" in nearby_objs or "bottle" in nearby_objs:
                    code, english = "drink_stand", "Hydrating dramatically like a CEO!"
                elif "backpack" in nearby_objs or "handbag" in nearby_objs:
                    code, english = "carrying", f"Ready to vanish with that {nearby_objs[0]}!"
                else:
                    code, english = "standing", f"Standing on the {side_lbl} like a loading screen..."
                cat = "object" if nearby_objs else "idle"
            elif back_turned:
                code, english, cat = "back_turned", f"Back turned on the {side_lbl} - plotting secretly!", "idle"
            elif "laptop" in nearby_objs:
                code, english, cat = "laptop", "Pretending to type super fast on that laptop!", "object"
            elif "phone" in nearby_objs:
                code, english, cat = "phone", "Phone spotted! Productivity left the chat!", "object"
            else:
                code, english, cat = "desk_focus", f"Deep in desk mode on the {side_lbl} - zero eye contact!", "idle"

            actions[tid] = {
                "track_id": tid,
                "code": code,
                "english": english,
                "category": cat,
                "objects": nearby_objs,
            }

            last_code, last_t = self._last_story_by_track.get(tid, ("", -99.0))
            if code != last_code and cat in {"pose", "door", "move", "object"} and (now - last_t) >= 4.0:
                self._last_story_by_track[tid] = (code, now)
                self.push_event(f"#{tid}: {english}", cat, now, tid, cooldown=5.0)

        # 6. Sneaking / Pranking behind someone (ONLY when back person is genuinely moving or new!)
        if len(detections) >= 2:
            close_pairs = 0
            for i in range(len(detections)):
                for j in range(i + 1, len(detections)):
                    a, b = detections[i], detections[j]
                    aa = (a.bbox[2] - a.bbox[0]) * (a.bbox[3] - a.bbox[1])
                    ba = (b.bbox[2] - b.bbox[0]) * (b.bbox[3] - b.bbox[1])
                    # Ignore tiny sub-screen ghosts (<1.2% of frame) when narrating pranks/huddles
                    if min(aa, ba) < (width * height * 0.012):
                        continue
                    back, front = (a, b) if aa < ba else (b, a)
                    front_w = max(front.bbox[2] - front.bbox[0], 1.0)
                    back_spd = float(track_meta.get(back.track_id, {}).get("speed_px_s", 0.0))
                    dist = math.hypot(a.center[0] - b.center[0], a.center[1] - b.center[1])
                    behind_aligned = (
                        abs(back.center[0] - front.center[0]) < front_w * 0.55
                        and back.bbox[1] < front.bbox[1] + 55
                        and abs(back.center[1] - front.center[1]) < height * 0.28
                    )
                    if behind_aligned and back_spd > 18.0:
                        close_pairs += 1
                        msg = _compose(f"#{back.track_id}", f"sneaking right behind #{front.track_id} like a prankster!")
                        self.push_event(msg, "prank", now, back.track_id, cooldown=28.0, dedup_key=f"prank:{back.track_id}:{front.track_id}")
                        moment_for_llm = (f"Person #{back.track_id} is moving/sneaking right behind Person #{front.track_id}", "prank")
                    elif behind_aligned:
                        close_pairs += 1
                        msg = _compose(f"#{back.track_id}", f"camped quietly behind #{front.track_id} like a bodyguard!")
                        self.push_event(msg, "behind", now, back.track_id, cooldown=32.0, dedup_key=f"behind:{back.track_id}:{front.track_id}")
                    elif dist < width * 0.14:
                        close_pairs += 1
                        if close_pairs == 1:
                            self.push_event(f"#{a.track_id} & #{b.track_id} spotted gossiping instead of working!", "social", now, cooldown=28.0, dedup_key=f"social:{min(a.track_id,b.track_id)}:{max(a.track_id,b.track_id)}")
            if len(detections) >= 3 and close_pairs >= 2:
                self.push_event(f"Emergency meeting! {len(detections)} suspects huddled together!", "social", now, cooldown=35.0, dedup_key="huddle")

        # 6b. Fair Round-Robin Spotlight across ALL visible people every ~7s!
        # Guarantees EVERY person in the room (not just #2!) gets roasted naturally!
        if detections and (now - self._spotlight_ts) >= 7.0:
            self._spotlight_ts = now
            ordered = sorted(detections, key=lambda d: d.track_id)
            spot = ordered[self._spotlight_idx % len(ordered)]
            self._spotlight_idx += 1
            s_act = actions.get(spot.track_id, {})
            s_color = track_meta.get(spot.track_id, {}).get("color", "unknown")
            s_subj = _pick_subject(spot.track_id, s_color)
            s_line = f"{s_subj}: {s_act.get('english', 'looking suspicious!')}"
            self.push_event(s_line, "spotlight", now, spot.track_id, cooldown=14.0, dedup_key=f"spot:{spot.track_id}")
            if not moment_for_llm:
                room_brief = "; ".join(
                    f"#{d.track_id} ({track_meta.get(d.track_id, {}).get('color', 'unknown')}): {actions.get(d.track_id, {}).get('english', 'present')}"
                    for d in ordered[:4]
                )
                moment_for_llm = (f"Focus playfully on Person #{spot.track_id} ({s_color}). Full room: {room_brief}", "spotlight")

        # 7. Pointing jokingly at people or flashing spicy hand signs!
        if hands:
            lead = hands[0]
            if lead.gesture in {"Point Left", "Point Right", "Point Up", "Point Down", "Point"}:
                hx, hy = lead.bbox[0], lead.bbox[1]
                target_id = None
                for det in detections:
                    if lead.gesture == "Point Left" and det.center[0] < hx - 25:
                        target_id = det.track_id; break
                    if lead.gesture == "Point Right" and det.center[0] > hx + 25:
                        target_id = det.track_id; break
                if target_id is not None:
                    msg = f"Snitch alert! Pointing jokingly straight at #{target_id}!"
                    self.push_event(msg, "point", now, target_id, cooldown=6.0)
                    moment_for_llm = (f"Someone is jokingly pointing straight at Person #{target_id} on webcam", "point")
                else:
                    self.push_event(f"{lead.gesture}: \"{lead.english}\"", "sign", now, cooldown=4.0)
            elif lead.gesture not in {"Hand", "Open Palm"}:
                self.push_event(f"{lead.gesture}: \"{lead.english}\"", "sign", now, cooldown=3.5)
                if lead.gesture in {"Middle Finger", "Double Middle", "Loser L", "Chef's Kiss", "Double Peace", "Namaste"}:
                    moment_for_llm = (f"Someone just flashed the '{lead.gesture}' hand sign directly at the webcam", "sign")

        # Trigger local non-blocking Ollama llama3.2 improv commentary on interesting live moments!
        if moment_for_llm is not None:
            self._maybe_trigger_llm_improv(moment_for_llm[0], moment_for_llm[1], now)

        # Prune vanished tracks
        for tid in list(self._pos_hist.keys()):
            if tid not in active_ids:
                self._pos_hist.pop(tid, None)
                self._prev_posture.pop(tid, None)
                self._seated_since.pop(tid, None)
                self._prev_area.pop(tid, None)
                self._stare_since.pop(tid, None)
                self._stare_stage.pop(tid, None)
                self._last_story_by_track.pop(tid, None)

        lc = self.live_comment
        if lc and (now - lc["ts"]) > 6.5:
            self.live_comment = None

        self.current_actions = actions
        with self._lock:
            feed_copy = list(self.feed)[:20]
        return {
            "actions": list(actions.values()),
            "feed": feed_copy,
            "live_comment": dict(self.live_comment) if self.live_comment else None,
            "llm_improv": self.llm_enabled,
            "llm_available": self._llm_available,
        }
