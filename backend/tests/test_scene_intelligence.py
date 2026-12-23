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
