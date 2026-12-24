"""Deterministic tests for zero-training scene intelligence helpers."""

from types import SimpleNamespace
import numpy as np

from app.services.scene_intelligence import (
    LoiterTracker,
    MotionGuard,
    ObjectContextTracker,
    TamperDetector,
    compute_proximity_pairs,
    extract_clothing_color,
)


def test_tamper_detector_blackout():
    td = TamperDetector(check_interval=0.0)
    dark = np.zeros((180, 320, 3), dtype=np.uint8)
    assert td.update(dark, now=1.0).tampered is False  # requires 2 consecutive frames
    st = td.update(dark, now=2.0)
    assert st.tampered is True
    assert "blackout" in (st.reason or "").lower()


def test_motion_guard_static_vs_moving():
    mg = MotionGuard()
    bg = np.full((180, 320, 3), 100, dtype=np.uint8)
    for _ in range(20):
        mg.update(bg)
    assert mg.is_ready() is True
    assert mg.motion_ratio((10, 10, 60, 60), 320, 180) < 0.01
    fg = bg.copy()
    fg[80:160, 120:220] = 240
    mg.update(fg)
    assert mg.motion_ratio((120, 80, 220, 160), 320, 180) > 0.5
    assert mg.motion_percent > 5.0
    assert mg.motion_level() in {"moderate", "high"}
    assert len(mg.regions_norm) >= 1


def test_extract_clothing_color():
    frame = np.zeros((200, 100, 3), dtype=np.uint8)
    # Blue torso in BGR
    frame[:, :] = (230, 50, 20)
    assert extract_clothing_color(frame, (0, 0, 100, 200)) == "blue"
    # White torso
    frame[:, :] = (240, 240, 240)
    assert extract_clothing_color(frame, (0, 0, 100, 200)) == "white"


def test_object_context_carried_vs_unattended():
    oct_ = ObjectContextTracker(unattended_seconds=5.0, owner_distance_norm=0.15)
    p1 = SimpleNamespace(track_id=1, bbox=(100, 100, 200, 300), foot_point=(150, 300))
    # Backpack right next to person #1 -> carried
    carried, unatt = oct_.evaluate([(24, (140, 160, 180, 230), 0.8)], [p1], 1000, 600, now=10.0)
    assert carried.get(1) == ["backpack"]
    assert unatt == []
    # Backpack far away -> unattended after 5s
    carried, unatt = oct_.evaluate([(24, (700, 400, 760, 480), 0.8)], [p1], 1000, 600, now=10.0)
    assert unatt == []
    carried, unatt = oct_.evaluate([(24, (700, 400, 760, 480), 0.8)], [p1], 1000, 600, now=16.0)
    assert len(unatt) == 1 and unatt[0]["label"] == "backpack"


def test_classify_posture_real_scenarios():
    from app.services.detection_service import classify_posture

    def blank_kps():
        return [(0.0, 0.0, 0.0) for _ in range(17)]

    # 1. Background seated woman (knees raised above/level with hips -> seated!)
    k_seat = blank_kps()
    k_seat[5] = (458, 228, 0.71)
    k_seat[6] = (446, 226, 0.83)
    k_seat[11] = (456, 246, 0.58)
    k_seat[12] = (449, 245, 0.68)
    k_seat[13] = (447, 237, 0.58)
    k_seat[14] = (440, 236, 0.68)
    k_seat[15] = (453, 257, 0.69)
    k_seat[16] = (449, 257, 0.76)
    p, fall = classify_posture(k_seat, (434, 204, 463, 266), 340, {})
    assert p == "seated" and fall is False

    # 2. Foreground standing man (cropped lower body, touches top, fills frame -> standing!)
    k_stand_crop = blank_kps()
    k_stand_crop[5] = (334, 108, 0.99)
    k_stand_crop[6] = (189, 84, 0.99)
    k_stand_crop[11] = (262, 309, 0.77)
    k_stand_crop[12] = (162, 299, 0.75)
    p, fall = classify_posture(k_stand_crop, (113, 3, 372, 335), 340, {})
    assert p == "standing" and fall is False

    # 3. Cropped desk person transitions seated -> standing -> seated via shoulder Y rise
    hist = {}
    k_low = blank_kps()
    k_low[5] = (300, 480, 0.9)
    k_low[6] = (200, 480, 0.9)
    k_low[11] = (280, 680, 0.7)
    k_low[12] = (220, 680, 0.7)
    assert classify_posture(k_low, (180, 350, 340, 720), 720, hist)[0] == "unknown"
    k_high = blank_kps()
    k_high[5] = (300, 260, 0.9)
    k_high[6] = (200, 260, 0.9)
    k_high[11] = (280, 560, 0.7)
    k_high[12] = (220, 560, 0.7)
    for _ in range(5):
        p_stand = classify_posture(k_high, (180, 140, 340, 700), 720, hist)[0]
    assert p_stand == "standing"
    for _ in range(5):
        p_seat = classify_posture(k_low, (180, 350, 340, 720), 720, hist)[0]
    assert p_seat == "seated"

    # 4. Full-body standing person (hips < knees < ankles vertically, straight knee ~180 deg)
    k_full = blank_kps()
    k_full[5] = (220, 120, 0.9)
    k_full[6] = (180, 120, 0.9)
    k_full[11] = (215, 240, 0.9)
    k_full[12] = (185, 240, 0.9)
    k_full[13] = (215, 340, 0.9)
    k_full[14] = (185, 340, 0.9)
    k_full[15] = (215, 440, 0.9)
    k_full[16] = (185, 440, 0.9)
    assert classify_posture(k_full, (160, 70, 240, 450), 500, {})[0] == "standing"

    # 5. Side-profile seated person holding tablet (bent knee ~95 deg, diagonal thigh -> seated!)
    k_side = blank_kps()
    k_side[5] = (110, 260, 0.9)
    k_side[6] = (90, 260, 0.9)
    k_side[11] = (110, 400, 0.9)
    k_side[12] = (90, 400, 0.9)
    k_side[13] = (220, 470, 0.9)
    k_side[14] = (200, 470, 0.9)
    k_side[15] = (225, 590, 0.9)
    k_side[16] = (205, 590, 0.9)
    assert classify_posture(k_side, (60, 180, 250, 610), 720, {})[0] == "seated"

    # 6. Small tablet lean (~15% shoulder drop) must NOT flip cropped person into 'standing'
    lean_hist = {}
    k_up = blank_kps()
    k_up[5] = (100, 320, 0.9)
    k_up[6] = (60, 320, 0.9)
    assert classify_posture(k_up, (40, 210, 180, 700), 720, lean_hist)[0] == "unknown"
    k_lean = blank_kps()
    k_lean[5] = (100, 430, 0.9)
    k_lean[6] = (60, 430, 0.9)
    assert classify_posture(k_lean, (40, 280, 180, 700), 720, lean_hist)[0] == "unknown"


    # 7. Low-confidence shoulders (0.45 < conf <= 0.60) must never raise KeyError on empty history
    k_soft = blank_kps()
    k_soft[5] = (100, 320, 0.52)
    k_soft[6] = (60, 320, 0.52)
    assert classify_posture(k_soft, (40, 210, 180, 700), 720, {})[0] == "unknown"


def test_hand_finger_count():
    from app.services.hand_tracker import _count_fingers

    # Open palm (all 5 fingertips extended far from wrist & palm center)
    lm_open = [(0.5, 0.8)] * 21
    lm_open[0] = (0.5, 0.80)   # wrist
    lm_open[1] = (0.42, 0.72); lm_open[2] = (0.35, 0.63); lm_open[3] = (0.28, 0.56); lm_open[4] = (0.18, 0.50)
    lm_open[5] = (0.43, 0.56); lm_open[6] = (0.42, 0.42); lm_open[7] = (0.41, 0.30); lm_open[8] = (0.40, 0.18)
    lm_open[9] = (0.50, 0.54); lm_open[10] = (0.50, 0.38); lm_open[11] = (0.50, 0.25); lm_open[12] = (0.50, 0.12)
    lm_open[13] = (0.57, 0.56); lm_open[14] = (0.58, 0.41); lm_open[15] = (0.59, 0.29); lm_open[16] = (0.60, 0.18)
    lm_open[17] = (0.64, 0.60); lm_open[18] = (0.66, 0.48); lm_open[19] = (0.68, 0.38); lm_open[20] = (0.70, 0.28)
    n, tips, gesture = _count_fingers(lm_open, "Right")
    assert n == 5 and gesture == "Open Palm" and len(tips) == 5

    # Closed fist (all fingertips folded back toward palm)
    lm_fist = list(lm_open)
    lm_fist[4] = (0.52, 0.58)
    lm_fist[8] = (0.44, 0.55)
    lm_fist[12] = (0.50, 0.56)
    lm_fist[16] = (0.56, 0.57)
    lm_fist[20] = (0.62, 0.60)
    n_f, _, g_f = _count_fingers(lm_fist, "Right")
    assert n_f == 0 and g_f == "Fist"

    # Upright open palm (exact ratio seen in live webcam f_01 where thumb rises straight up)
    # wrist=(0.50,0.80), mid_mcp=(0.49,0.50) -> ps=0.30, thumb diff_17 ~0.087*ps
    lm_up = list(lm_open)
    lm_up[0] = (0.50, 0.80)
    lm_up[1] = (0.40, 0.73); lm_up[2] = (0.34, 0.66); lm_up[3] = (0.32, 0.60); lm_up[4] = (0.29, 0.55)
    lm_up[5] = (0.43, 0.53); lm_up[9] = (0.49, 0.50); lm_up[13] = (0.55, 0.52); lm_up[17] = (0.60, 0.58)
    n_u, tips_u, g_u = _count_fingers(lm_up, "Left")
    assert n_u == 5 and g_u == "Open Palm" and 4 in tips_u

    # Peace sign with tucked thumb MUST count 2/5, NOT 3/5
    lm_peace = list(lm_open)
    lm_peace[4] = (0.50, 0.60)  # tucked inward across palm
    lm_peace[16] = (0.56, 0.58)
    lm_peace[20] = (0.62, 0.61)
    n_p, tips_p, g_p = _count_fingers(lm_peace, "Right")
    assert n_p == 2 and g_p == "Peace" and 4 not in tips_p


def test_hand_deduplication_and_complexity():
    from app.services.hand_tracker import HandResult, HandTracker, _deduplicate_hands

    h_hi = HandResult(bbox=(100, 100, 220, 280), score=0.95, fingers_up=2, gesture="Peace")
    h_dup = HandResult(bbox=(108, 112, 218, 275), score=0.72, fingers_up=2, gesture="Peace")
    h_other = HandResult(bbox=(420, 105, 540, 285), score=0.91, fingers_up=5, gesture="Open Palm")
    kept = _deduplicate_hands([
        (h_dup, (163, 190), 90.0),
        (h_hi, (160, 185), 95.0),
        (h_other, (480, 190), 92.0),
    ])
    assert len(kept) == 2
    assert kept[0][0].score == 0.95
    assert kept[1][0].score == 0.91

    ht = HandTracker()
    assert ht.model_complexity == 1

    # 16:9 aspect-ratio regression test (1280x720 webcam MUST NOT shrink horizontal thumb!)
    from app.services.hand_tracker import _count_fingers
    base_px = [
        (200, 260), (170, 240), (150, 215), (140, 195), (132, 178),
        (175, 175), (168, 138), (163, 112), (160, 90),
        (198, 168), (198, 128), (198, 100), (198, 76),
        (220, 174), (225, 136), (228, 110), (230, 88),
        (240, 190), (248, 160), (254, 138), (260, 120),
    ]
    lm_16_9 = [(x / 640.0, y / 360.0) for x, y in base_px]
    # Without aspect correction on 16:9, horizontal thumb collapses; with aspect=640/360 it is 5/5!
    n_iso, tips_iso, g_iso = _count_fingers(lm_16_9, "Right", aspect=640.0 / 360.0)
    assert n_iso == 5 and g_iso == "Open Palm" and 4 in tips_iso


def test_proximity_and_loitering():
    d1 = SimpleNamespace(track_id=1, foot_point=(100, 100))
    d2 = SimpleNamespace(track_id=2, foot_point=(120, 110))
    d3 = SimpleNamespace(track_id=3, foot_point=(800, 500))
    pairs = compute_proximity_pairs([d1, d2, d3], 1000, 600, threshold_norm=0.08)
    assert len(pairs) == 1

    lt = LoiterTracker(loiter_seconds=10.0, radius_norm=0.05)
    assert lt.update(1, (100, 100), 1000, 600, now=0.0) == 0.0
    assert lt.update(1, (105, 102), 1000, 600, now=12.0) >= 12.0
    assert lt.update(1, (500, 400), 1000, 600, now=13.0) == 0.0


def test_tracker_thresholds_support_edge_people():
    import os
    import yaml

    backend_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    for name in ("visiontrack_bytetrack.yaml", "visiontrack_botsort.yaml"):
        with open(os.path.join(backend_dir, name), "r", encoding="utf-8") as f:
            cfg = yaml.safe_load(f)
        assert cfg["track_high_thresh"] <= 0.36
        assert cfg["new_track_thresh"] <= 0.40


def test_badge_collision_avoidance_and_anchor_reset():
    import numpy as np
    from app.services.detection_service import Detection, DetectionService

    ds = DetectionService()
    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    d1 = Detection(track_id=1, bbox=(180, 160, 420, 470), confidence=0.93, center=(300, 315), foot_point=(300, 470), camera_id="c", session_id="s")
    d2 = Detection(track_id=77, bbox=(185, 162, 290, 300), confidence=0.68, center=(237, 231), foot_point=(237, 300), camera_id="c", session_id="s")
    out = ds.draw_overlay(frame, [d1, d2], dwell_times={1: 49.0, 77: 10.0})
    # Both badges must render without overlapping crashes; verify non-black pixels appear in at least 2 distinct rows
    gray = out.max(axis=2)
    row_has_badge = (gray > 20).sum(axis=1) > 40
    # Find separate horizontal badge bands (should be >= 2 distinct vertical groups)
    bands = 0
    in_band = False
    for val in row_has_badge:
        if val and not in_band:
            bands += 1
            in_band = True
        elif not val:
            in_band = False
    assert bands >= 2


def test_ignore_zone_hidden_in_focus_isolation():
    import numpy as np
    from app.services.camera_worker import CameraWorker, ZoneConfig
    from app.services.detection_service import Detection

    worker = CameraWorker(camera_id="c", source="0")
    worker.zones = [
        ZoneConfig(
            id="z-ignore", name="Quick Ignore", zone_type="ignore", color="#64748B",
            polygon=[(0.15, 0.45), (0.35, 0.45), (0.35, 0.65), (0.15, 0.65)],
        )
    ]
    worker.tracked_ids = [1]
    worker.focus_only = True
    worker.focus_style = "spotlight"
    frame = np.full((360, 640, 3), 120, dtype=np.uint8)
    # Stub seg model to avoid loading weights in unit test
    worker.detection_service._ensure_seg_model = lambda: None
    det = Detection(track_id=1, bbox=(150, 120, 420, 355), confidence=0.95, center=(285, 237), foot_point=(285, 355), camera_id="c", session_id="s")
    out = worker._draw_overlays(frame, [det], now=10.0)
    # Should NOT contain the gray #64748B (BGR 139,116,100) outline inside the target's face box
    patch = out[160:170, 96:220]
    bgr_match = (np.abs(patch[:, :, 0].astype(int) - 139) < 8) & (np.abs(patch[:, :, 1].astype(int) - 116) < 8) & (np.abs(patch[:, :, 2].astype(int) - 100) < 8)
    assert not bgr_match.any()


def test_split_upper_body_duplicate_suppression():
    from app.services.detection_service import Detection, _containment

    # Exact ratios observed on f_10_15.2s.jpg (#55 upper split inside #36 full body)
    d_upper = Detection(track_id=55, bbox=(58, 335, 264, 458), confidence=0.41, center=(161, 396), foot_point=(161, 458), camera_id="c", session_id="s")
    d_full = Detection(track_id=36, bbox=(58, 335, 267, 615), confidence=0.31, center=(162, 475), foot_point=(162, 615), camera_id="c", session_id="s")
    # Distinct person sitting behind foreground #1 (different center & y1)
    d_fg = Detection(track_id=1, bbox=(382, 309, 828, 616), confidence=0.95, center=(605, 462), foot_point=(605, 616), camera_id="c", session_id="s")
    d_bg = Detection(track_id=76, bbox=(328, 290, 555, 615), confidence=0.84, center=(441, 452), foot_point=(441, 615), camera_id="c", session_id="s")

    bw_full = d_full.bbox[2] - d_full.bbox[0]
    bh_full = d_full.bbox[3] - d_full.bbox[1]
    assert _containment(d_upper.bbox, d_full.bbox) >= 0.80
    assert abs(d_upper.bbox[1] - d_full.bbox[1]) <= bh_full * 0.12
    assert abs(d_upper.center[0] - d_full.center[0]) <= bw_full * 0.25

    bw_fg = d_fg.bbox[2] - d_fg.bbox[0]
    assert _containment(d_bg.bbox, d_fg.bbox) < 0.80 or abs(d_bg.center[0] - d_fg.center[0]) > bw_fg * 0.25


def test_pose_fusion_recovers_dark_corner_person():
    from app.services.detection_service import Detection, DetectionService

    ds = DetectionService()
    # YOLO detected foreground #1 only, missed dark slumped bottom-left corner person
    existing = [
        Detection(track_id=1, bbox=(370, 350, 750, 620), confidence=0.88, center=(560, 485), foot_point=(560, 620), camera_id="c", session_id="s")
    ]
    kps_good = [(0.0, 0.0, 0.0)] * 17
    kps_good[0] = (90, 440, 0.7)
    kps_good[5] = (70, 480, 0.65)
    kps_good[6] = (120, 480, 0.65)
    ds._full_pose_cache = [
        # Duplicate of #1 -> MUST be ignored
        {"bbox": (372, 348, 748, 618), "kps": kps_good, "conf": 0.90},
        # Missed dark corner person -> MUST be recovered with stable fusion ID
        {"bbox": (36, 415, 192, 560), "kps": kps_good, "conf": 0.67},
    ]
    rec, meta = ds.fuse_missed_pose_detections(existing, "c", "s", 624, now=1.0, min_conf=0.48)
    assert len(rec) == 1
    assert rec[0].track_id == 9001
    assert meta[9001]["is_human"] is True
    # Subsequent frame keeps the exact same fusion track ID
    rec2, _ = ds.fuse_missed_pose_detections(existing, "c", "s", 624, now=1.2, min_conf=0.48)
    assert len(rec2) == 1 and rec2[0].track_id == 9001


def test_deduplicate_edge_face_and_overlap_dups():
    from app.services.detection_service import Detection, DetectionService

    # Exact geometry from 1.02.00 PM recording:
    # 1. Edge face-only duplicate #53 sitting inside full-body edge box #25 (same left=0, same top)
    d25 = Detection(track_id=25, bbox=(0, 325, 138, 600), confidence=0.45, center=(69, 462), foot_point=(69, 600), camera_id="c", session_id="s")
    d53 = Detection(track_id=53, bbox=(0, 325, 48, 442), confidence=0.32, center=(24, 383), foot_point=(24, 442), camera_id="c", session_id="s")
    # 2. Overlapping duplicate #84 over established #22 (must keep #22 ID even if #84 has higher conf!)
    d22 = Detection(track_id=22, bbox=(355, 330, 505, 480), confidence=0.56, center=(430, 405), foot_point=(430, 480), camera_id="c", session_id="s")
    d84 = Detection(track_id=84, bbox=(352, 345, 560, 535), confidence=0.71, center=(456, 440), foot_point=(456, 535), camera_id="c", session_id="s")
    # 3. Foreground #1 + distinct background person #76 behind #1 (MUST keep both!)
    d1 = Detection(track_id=1, bbox=(382, 309, 828, 616), confidence=0.95, center=(605, 462), foot_point=(605, 616), camera_id="c", session_id="s")
    d76 = Detection(track_id=76, bbox=(328, 290, 555, 615), confidence=0.84, center=(441, 452), foot_point=(441, 615), camera_id="c", session_id="s")

    out = DetectionService.deduplicate_detections([d25, d53, d22, d84], prefer_ids={25, 22})
    assert sorted(d.track_id for d in out) == [22, 25]

    out_distinct = DetectionService.deduplicate_detections([d1, d76], prefer_ids={1, 76})
    assert sorted(d.track_id for d in out_distinct) == [1, 76]


def test_pose_fusion_respects_recent_yolo_grace():
    from app.services.detection_service import Detection, DetectionService

    ds = DetectionService()
    kps_good = [(0.0, 0.0, 0.0)] * 17
    kps_good[0] = (850, 385, 0.72)
    kps_good[5] = (835, 420, 0.68)
    kps_good[6] = (868, 420, 0.68)
    # YOLO saw track #46 on far-right at t=1.0s
    d46 = Detection(track_id=46, bbox=(825, 365, 888, 530), confidence=0.52, center=(856, 447), foot_point=(856, 530), camera_id="c", session_id="s")
    ds._full_pose_cache = [{"bbox": (828, 370, 884, 528), "kps": kps_good, "conf": 0.61}]
    rec1, _ = ds.fuse_missed_pose_detections([d46], "c", "s", 624, now=1.0, min_conf=0.50)
    assert rec1 == []

    # At t=1.6s (0.6s later), YOLO blinks out for 1 frame -> Pose-fusion MUST NOT spawn #9001!
    rec2, _ = ds.fuse_missed_pose_detections([], "c", "s", 624, now=1.6, min_conf=0.50)
    assert rec2 == []

    # After grace expires (t=3.5s, 2.5s absent), Pose-fusion recovers the person cleanly!
    rec3, _ = ds.fuse_missed_pose_detections([], "c", "s", 624, now=3.5, min_conf=0.50)
    assert len(rec3) == 1 and rec3[0].track_id == 9001
