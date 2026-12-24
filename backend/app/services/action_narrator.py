"""Real-time plain-English Body Action & Scene Narrator (zero training, zero cloud APIs).

Combines live:
  - YOLOv8s-pose keypoints (waving, stretching, facepalm, thinking, salute, bending, sitting, standing, lying)
  - Trajectory & speed (walking, running, pacing, approaching camera, walking away, heading to door)
  - Posture transitions (just sat down on chair, just stood up!)
  - Line / zone events (entered door, exited door, entered zone)
  - Expanded COCO objects (chair, couch, laptop, phone, cup, bottle, book, backpack, handbag)
  - Social proximity (chatting nearby, group huddle)
  - Fun English hand signs from HandTracker!
"""

import math
from collections import deque
from typing import Deque, Dict, List, Optional, Tuple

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


class ActionNarrator:
    """Produces crisp, funny, real-time English descriptions of what every person is doing."""

    def __init__(self):
        self._prev_posture: Dict[int, str] = {}
        self._seated_since: Dict[int, float] = {}
        self._prev_area: Dict[int, float] = {}
        self._pos_hist: Dict[int, Deque[Tuple[float, float, float]]] = {}  # tid -> (cx, cy, ts)
        self._last_story_by_track: Dict[int, Tuple[str, float]] = {}
        self._last_event_ts: Dict[str, float] = {}
        self.current_actions: Dict[int, dict] = {}
        self.feed: Deque[dict] = deque(maxlen=30)

    def push_event(self, text: str, category: str, now: float, track_id: Optional[int] = None, cooldown: float = 3.0) -> None:
        key = f"{category}:{track_id}:{text}"
        if (now - self._last_event_ts.get(key, -99.0)) < cooldown:
            return
        self._last_event_ts[key] = now
        # Bound dedup cache so 24/7 operation never leaks memory
        if len(self._last_event_ts) > 160:
            cutoff = now - 60.0
            self._last_event_ts = {k: v for k, v in self._last_event_ts.items() if v >= cutoff}
        self.feed.appendleft({
            "text": text,
            "category": category,
            "track_id": track_id,
            "ts": now,
        })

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
            # Check Mind Blown / Cheering / Stretching
            if nose[2] > 0.35 and abs(l_wr[0] - nose[0]) < sh_w * 0.85 and abs(r_wr[0] - nose[0]) < sh_w * 0.85 and abs(l_wr[1] - nose[1]) < sh_w * 0.55:
                return "mind_blown", "One single brain cell just exploded!"
            return "arms_up", "Stretching like you actually worked hard!"

        # Check Facepalm / Thinking / Phone-to-ear pose
        if nose[2] > 0.40:
            for wr in (l_wr, r_wr):
                if wr[2] < 0.42:
                    continue
                d_nose = math.hypot(wr[0] - nose[0], wr[1] - nose[1])
                if d_nose < sh_w * 0.32:
                    return "facepalm", "Instant regret! Classic facepalm!"
                if wr[1] > nose[1] + sh_w * 0.08 and wr[1] < sh_y - sh_w * 0.05 and abs(wr[0] - nose[0]) < sh_w * 0.40:
                    return "thinking", "Acting like Einstein... zero thoughts found!"
            # Check Salute (wrist near forehead/temple)
            l_ear, r_ear = kps[3], kps[4]
            if l_wr[2] > 0.42 and l_ear[2] > 0.35 and math.hypot(l_wr[0] - l_ear[0], l_wr[1] - (l_ear[1] - sh_w * 0.25)) < sh_w * 0.32:
                return "salute", "Yes boss! Saluting the deadline!"
            if r_wr[2] > 0.42 and r_ear[2] > 0.35 and math.hypot(r_wr[0] - r_ear[0], r_wr[1] - (r_ear[1] - sh_w * 0.25)) < sh_w * 0.32:
                return "salute", "Yes boss! Saluting the deadline!"

        # Single hand raised high (waving / calling attention)
        if l_up or r_up:
            return "wave_arm", "Hand up! Got an excuse ready?"

        # Check Hands on Hips ("Boss Pose")
        if len(kps) >= 13 and l_wr[2] > 0.35 and r_wr[2] > 0.35 and l_el[2] > 0.35 and r_el[2] > 0.35:
            el_spread = abs(r_el[0] - l_el[0])
            wr_spread = abs(r_wr[0] - l_wr[0])
            if el_spread > sh_w * 1.25 and wr_spread < el_spread * 0.85 and l_wr[1] > sh_y + sh_w * 0.45:
                return "boss_pose", "Supervisor mode activated! Zero actual work!"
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

        # Pre-group nearby context objects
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
            spd = float(m.get("speed_px_s", 0.0))

            # Maintain short position history for pacing / approaching / heading-to-door
            ph = self._pos_hist.setdefault(tid, deque(maxlen=16))
            ph.append((cx, cy, now))

            # Nearby objects within / touching this person's box
            nearby_objs: List[str] = []
            pad = 24.0
            for oname, (ox, oy), ob in obj_centers:
                if (bx1 - pad) <= ox <= (bx2 + pad) and (by1 - pad) <= oy <= (by2 + pad):
                    if oname not in nearby_objs:
                        nearby_objs.append(oname)

            # Posture transitions (hilarious instant roasts!)
            prev_p = self._prev_posture.get(tid)
            if prev_p == "seated" and posture == "standing":
                self.push_event(f"Plot twist! #{tid} actually stood up! Miracle!", "transition", now, tid, cooldown=4.0)
            elif prev_p == "standing" and posture == "seated":
                seat_obj = "on the throne (chair)" if "chair" in nearby_objs else ("on the couch like royalty" if "couch" in nearby_objs else "back down... knees gave up")
                self.push_event(f"#{tid} surrendered to gravity and sat {seat_obj}!", "transition", now, tid, cooldown=4.0)
            self._prev_posture[tid] = posture

            # Duration-aware seated roasts (chair officially claims its victim!)
            if posture == "seated":
                s_start = self._seated_since.setdefault(tid, now)
                s_dur = now - s_start
                if s_dur >= 300.0:
                    self.push_event(f"#{tid}: 5+ min in that chair! It officially owns you now!", "roast", now, tid, cooldown=120.0)
                elif s_dur >= 60.0:
                    self.push_event(f"#{tid}: Still glued to that chair (1m+) — go stretch!", "roast", now, tid, cooldown=90.0)
            else:
                self._seated_since.pop(tid, None)

            # Determine velocity vector over last ~0.8s
            dx, dy = 0.0, 0.0
            if len(ph) >= 4:
                ox, oy, _ = ph[0]
                dx, dy = cx - ox, cy - oy

            # Check if walking toward any enabled counting line (door!)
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
                        dot = (dx * to_x + dy * to_y) / (vlen * dist)
                        if dot > 0.72:
                            heading_door = ln.name
                            break

            # Approaching vs walking away from camera
            prev_a = self._prev_area.get(tid, area)
            area_ratio = area / max(prev_a, 1.0)
            self._prev_area[tid] = 0.85 * prev_a + 0.15 * area

            # Check pose fun actions
            kps = (pose_attrs_fn(tid) or {}).get("kps") or []
            pose_hit = self._pose_fun_action(kps, det.bbox)

            # Compose hilarious, trolling English roast narration!
            cat = "idle"
            if pose_hit is not None:
                code, english = pose_hit
                cat = "pose"
            elif posture == "lying":
                code, english, cat = "lying", "System crash! Gone horizontal for a nap!", "pose"
            elif heading_door:
                code, english, cat = "to_door", f"Escaping toward {heading_door}?! Run!", "door"
            elif spd > 85.0:
                code, english, cat = "running", "Zoomies activated! Who's chasing you?!", "move"
            elif spd > 28.0:
                if area_ratio > 1.10:
                    code, english = "approaching", "Uh oh, walking straight at the camera!"
                elif area_ratio < 0.90:
                    code, english = "walking_away", "Moonwalking out of responsibility!"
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
                elif "chair" in nearby_objs:
                    code, english = "on_chair", "Glued to that chair like a permanent statue!"
                elif "couch" in nearby_objs:
                    code, english = "on_couch", "Maximum couch potato mode unlocked!"
                else:
                    code, english = "seated", "Parked safely in low-power mode!"
                cat = "object" if nearby_objs else "idle"
            elif posture == "standing":
                if "phone" in nearby_objs:
                    code, english = "phone_stand", "Standing around scrolling reels, classic!"
                elif "cup" in nearby_objs or "bottle" in nearby_objs:
                    code, english = "drink_stand", "Hydrating dramatically like a CEO!"
                elif "backpack" in nearby_objs or "handbag" in nearby_objs:
                    code, english = "carrying", f"Ready to vanish with that {nearby_objs[0]}!"
                else:
                    code, english = "standing", "Just standing there like a loading screen..."
                cat = "object" if nearby_objs else "idle"
            else:
                if "laptop" in nearby_objs:
                    code, english, cat = "laptop", "Pretending to type super fast on that laptop!", "object"
                elif "phone" in nearby_objs:
                    code, english, cat = "phone", "Phone spotted! Productivity left the chat!", "object"
                else:
                    code, english, cat = "present", "Detected! Acting totally innocent!", "idle"

            actions[tid] = {
                "track_id": tid,
                "code": code,
                "english": english,
                "category": cat,
                "objects": nearby_objs,
            }

            # Push notable action changes to the live English story feed
            last_code, last_t = self._last_story_by_track.get(tid, ("", -99.0))
            if code != last_code and cat in {"pose", "door", "move", "object"} and (now - last_t) >= 3.0:
                self._last_story_by_track[tid] = (code, now)
                self.push_event(f"#{tid}: {english}", cat, now, tid, cooldown=4.0)

        # Social proximity narration (2 chatting / 3+ group huddle!)
        if len(detections) >= 2:
            close_pairs = 0
            for i in range(len(detections)):
                for j in range(i + 1, len(detections)):
                    a, b = detections[i], detections[j]
                    if math.hypot(a.center[0] - b.center[0], a.center[1] - b.center[1]) < width * 0.14:
                        close_pairs += 1
                        if close_pairs == 1:
                            self.push_event(f"#{a.track_id} & #{b.track_id} spotted gossiping instead of working!", "social", now, cooldown=18.0)
            if len(detections) >= 3 and close_pairs >= 2:
                self.push_event(f"Emergency meeting! {len(detections)} suspects huddled together!", "social", now, cooldown=20.0)

        # Merge active expressive hand sign straight into the narration feed!
        if hands:
            lead = hands[0]
            if lead.gesture not in {"Hand", "Open Palm"}:
                self.push_event(f"Hand sign — {lead.gesture}: \"{lead.english}\"", "sign", now, cooldown=3.5)

        # Prune vanished tracks
        for tid in list(self._pos_hist.keys()):
            if tid not in active_ids:
                self._pos_hist.pop(tid, None)
                self._prev_posture.pop(tid, None)
                self._seated_since.pop(tid, None)
                self._prev_area.pop(tid, None)
                self._last_story_by_track.pop(tid, None)

        self.current_actions = actions
        return {"actions": list(actions.values()), "feed": list(self.feed)[:18]}
