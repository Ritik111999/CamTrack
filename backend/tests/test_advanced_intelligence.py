"""Unit tests for spatial analytics, ergonomics, English hand signs, and safety engines."""

import numpy as np

from app.services.ergonomics_and_safety import (
    CollapseTimer,
    RepetitionCounter,
    analyze_ergonomics,
    estimate_gaze_direction,
)
from app.services.hand_tracker import (
    HandResult,
    classify_hand_sign_english,
    detect_two_hand_combo,
)
from app.services.open_vocab_service import export_optimized_model
from app.services.spatial_analytics import (
    CameraHealthDiagnostics,
    HomographyCalibrator,
    OpticalFlowPanicDetector,
    QueueMetricsTracker,
    TailgateDetector,
    TrackGhostPredictor,
    WrongWayDetector,
)


def test_homography_calibrator_and_speed():
    cal = HomographyCalibrator()
    ok, _ = cal.set_homography([(0.2, 0.4), (0.8, 0.4), (0.9, 0.9), (0.1, 0.9)], floor_width_m=4.0, floor_height_m=6.0)
    assert ok is True
    assert cal.is_calibrated is True
    w0 = cal.to_world_meters(0.2, 0.4)
    w1 = cal.to_world_meters(0.8, 0.4)
    assert w0 is not None and abs(w0[0]) < 0.2 and abs(w0[1]) < 0.2
    assert w1 is not None and abs(w1[0] - 4.0) < 0.2

    # Speed over ~1s moving ~1m horizontally -> ~1.0 m/s
    cal.update_speed_ms(1, 0.2, 0.4, 50.0, now=1.0)
    mps, kmh, src = cal.update_speed_ms(1, 0.35, 0.4, 50.0, now=2.0)
    assert src == "homography" and mps is not None and 0.6 <= mps <= 1.5
    assert kmh is not None and kmh > 2.0


def test_tailgating_and_wrong_way():
    tg = TailgateDetector(window_seconds=1.5)
    assert tg.check("L1", "Door", 1, "entry", now=10.0) is None
    ev = tg.check("L1", "Door", 2, "entry", now=10.9)
    assert ev is not None and ev["lead_track_id"] == 1 and ev["follower_track_id"] == 2
    assert tg.check("L1", "Door", 3, "entry", now=20.0) is None

    ww = WrongWayDetector()
    ww.set_rule("L1", "entry_only")
    assert ww.check("L1", "Door", 1, "entry", now=1.0) is None
    w_ev = ww.check("L1", "Door", 1, "exit", now=2.0)
    assert w_ev is not None and w_ev["type"] == "wrong_way"


def test_queue_metrics_and_ghost_predictor():
    qm = QueueMetricsTracker()
    res = qm.update({"q1": [10, 11]}, now=1.0)
    assert res["in_queue"] == 2
    qm.mark_served(10, now=6.0)
    res2 = qm.update({"q1": [11]}, now=6.5)
    assert res2["served_count"] == 1 and res2["avg_wait_seconds"] == 5.0

    # Ghost prediction extrapolates forward when locked target briefly vanishes
    gp = TrackGhostPredictor(max_ghost_seconds=3.0)
    gp.observe(1, (100, 100), (80, 60, 120, 160), now=1.0)
    gp.observe(1, (160, 100), (140, 60, 180, 160), now=1.5)
    ghosts = gp.predict_missing(set(), [1], 640, 360, now=2.0)
    assert len(ghosts) == 1 and ghosts[0].predicted_px[0] > 160


def test_optical_flow_and_health_diagnostics():
    flow = OpticalFlowPanicDetector(check_interval=0.0)
    f1 = np.full((180, 320, 3), 80, dtype=np.uint8)
    f2 = f1.copy()
    f2[40:140, 100:220] = 200
    assert flow.update(f1, now=1.0)["state"] == "calm"
    out = flow.update(f2, now=2.0)
    assert out["state"] in {"calm", "active", "surge", "panic"}

    hd = CameraHealthDiagnostics(check_interval=0.0)
    dark = np.zeros((180, 320, 3), dtype=np.uint8)
    res = hd.update(dark, now=1.0)
    assert res["exposure"] == "low_light" and "Low Light" in res["issues"]


def test_ergonomics_gaze_reps_and_collapse():
    kps = [(0.0, 0.0, 0.0)] * 17
    kps[0] = (200, 110, 0.9)   # nose
    kps[1] = (210, 100, 0.9)   # l_eye
    kps[2] = (190, 100, 0.9)   # r_eye
    kps[3] = (225, 105, 0.9)   # l_ear
    kps[4] = (175, 105, 0.9)   # r_ear
    kps[5] = (240, 180, 0.95)  # l_sh
    kps[6] = (160, 180, 0.95)  # r_sh
    er = analyze_ergonomics(kps, (140, 70, 260, 360))
    assert er is not None and er["score"] >= 80 and er["status"] == "Good Posture"

    gz = estimate_gaze_direction(kps)
    assert gz is not None and gz["direction"] == "Straight"

    # Collapse timer only confirms after >5s immobility
    ct = CollapseTimer(confirm_seconds=5.0)
    assert ct.update(1, "lying", (200, 300), 480, now=1.0)["confirmed_fall"] is False
    assert ct.update(1, "lying", (202, 301), 480, now=3.5)["confirmed_fall"] is False
    assert ct.update(1, "lying", (202, 301), 480, now=6.5)["confirmed_fall"] is True

    # Repetition counter counts an elbow curl cycle
    rc = RepetitionCounter(mode="elbow_curl")
    k_open = list(kps)
    k_open[7] = (240, 250, 0.9); k_open[9] = (240, 320, 0.9)
    rc.update(1, k_open)
    k_closed = list(kps)
    k_closed[7] = (240, 250, 0.9); k_closed[9] = (242, 185, 0.9)
    out = rc.update(1, k_closed)
    assert out is not None and out["reps"] == 1


def test_hand_sign_english_translator_and_combos():
    lm = [(0.5, 0.5)] * 21
    lm[2] = (0.5, 0.6)
    lm[4] = (0.5, 0.35)
    g, eng = classify_hand_sign_english(lm, [4], "Thumb")
    assert g == "Thumbs Up" and "bare minimum" in eng.lower()

    lm[4] = (0.5, 0.85)
    g2, eng2 = classify_hand_sign_english(lm, [4], "Thumb")
    assert g2 == "Thumbs Down" and "hater" in eng2.lower()

    g3, eng3 = classify_hand_sign_english(lm, [4, 8, 20], "3 Fingers")
    assert g3 == "I Love You" and "ai" in eng3.lower()

    # Two-hand Double Peace combo
    h1 = HandResult(landmarks=[(100, 150)] * 21, gesture="Peace", fingers_up=2)
    h2 = HandResult(landmarks=[(300, 150)] * 21, gesture="Peace", fingers_up=2)
    combo = detect_two_hand_combo([h1, h2], 640, 360)
    assert combo is not None and combo[0] == "Double Peace"


def test_export_graceful_missing_dep():
    res = export_optimized_model("yolov8n.pt", "coreml")
    assert isinstance(res, dict) and "ok" in res


def test_funny_hand_signs_and_action_narrator():
    from types import SimpleNamespace
    from app.services.action_narrator import ActionNarrator

    # Middle Finger & Double Middle
    lm = [(0.5, 0.5)] * 21
    g, eng = classify_hand_sign_english(lm, [12], "1 Fingers")
    assert g == "Middle Finger" and "wi-fi" in eng.lower()

    h1 = HandResult(landmarks=[(100, 150)] * 21, gesture="Middle Finger", fingers_up=1)
    h2 = HandResult(landmarks=[(320, 150)] * 21, gesture="Middle Finger", fingers_up=1)
    combo = detect_two_hand_combo([h1, h2], 640, 360)
    assert combo is not None and combo[0] == "Double Middle"

    # Loser L (index straight up, thumb out sideways)
    lm_l = [(0.5, 0.6)] * 21
    lm_l[4] = (0.28, 0.58)
    lm_l[5] = (0.48, 0.50); lm_l[8] = (0.48, 0.22)
    gl, engl = classify_hand_sign_english(lm_l, [4, 8], "2 Fingers")
    assert gl == "Loser L" and "take the l" in engl.lower()

    # Chef's Kiss (all 5 fingertips bunched high above wrist)
    lm_ck = [(0.5, 0.85)] * 21
    for tip in (4, 8, 12, 16, 20):
        lm_ck[tip] = (0.50, 0.22)
    lm_ck[9] = (0.50, 0.50)
    gc, engc = classify_hand_sign_english(lm_ck, [4, 8, 12, 16, 20], "Open Palm")
    assert gc == "Chef's Kiss" and "nonsense" in engc.lower()

    # ActionNarrator: sitting on chair with laptop + transition to standing + door heading!
    an = ActionNarrator()
    det = SimpleNamespace(track_id=1, bbox=(100, 100, 260, 420), center=(180, 260))
    items = [(56, (100, 220, 260, 420), 0.9), (63, (120, 250, 230, 340), 0.9)]  # chair + laptop
    out = an.update([det], {1: {"posture": "seated", "speed_px_s": 0.0}}, lambda _: {}, items, [], [], 640, 480, now=1.0)
    assert any("laptop" in a["english"].lower() for a in out["actions"])

    # Seated duration roast (> 60s) triggers automatically
    an.update([det], {1: {"posture": "seated", "speed_px_s": 0.0}}, lambda _: {}, items, [], [], 640, 480, now=70.0)
    assert any("glued to that chair" in e["text"].lower() for e in an.feed)

    # Standing up transition generates instant story event
    an.update([det], {1: {"posture": "standing", "speed_px_s": 5.0}}, lambda _: {}, items, [], [], 640, 480, now=72.0)
    assert any("stood up" in e["text"].lower() for e in an.feed)

    # Walking toward Main Door
    door_line = SimpleNamespace(enabled=True, name="Main Door", point_a=(0.8, 0.2), point_b=(0.8, 0.8))
    for i in range(6):
        d_move = SimpleNamespace(track_id=2, bbox=(100 + i * 25, 100, 200 + i * 25, 400), center=(150 + i * 25, 250))
        out_m = an.update([d_move], {2: {"posture": "standing", "speed_px_s": 45.0}}, lambda _: {}, [], [door_line], [], 640, 480, now=75.0 + i * 0.2)
    assert any("Main Door" in a["english"] for a in out_m["actions"])


def test_real_world_edge_cases_fist_roasts_and_sahi_dedup():
    from app.services.detection_service import Detection, DetectionService
    from app.services.hand_tracker import pick_sign_roast

    # 1. Tight closed upright Fist MUST NOT falsely trigger Chef's Kiss!
    lm_fist = [(0.50, 0.82)] * 21
    lm_fist[5] = (0.45, 0.45); lm_fist[8] = (0.46, 0.50)
    lm_fist[9] = (0.50, 0.44); lm_fist[12] = (0.50, 0.49)
    lm_fist[13] = (0.55, 0.46); lm_fist[16] = (0.55, 0.51)
    lm_fist[17] = (0.59, 0.49); lm_fist[20] = (0.58, 0.54)
    lm_fist[4] = (0.49, 0.52)
    g, _ = classify_hand_sign_english(lm_fist, [], "Fist")
    assert g == "Fist"

    # 2. Rotating roast pool produces distinct lines on repeats
    r1 = pick_sign_roast("Middle Finger")
    r2 = pick_sign_roast("Middle Finger")
    assert r1 != r2

    # 3. Real YOLO track (#12) beats transient SAHI track (8501) in deduplication
    d_yolo = Detection(track_id=12, bbox=(100, 100, 220, 380), confidence=0.62, center=(160, 240), foot_point=(160, 380), camera_id="c", session_id="s")
    d_sahi = Detection(track_id=8501, bbox=(98, 98, 224, 384), confidence=0.78, center=(161, 241), foot_point=(161, 384), camera_id="c", session_id="s")
    kept = DetectionService.deduplicate_detections([d_yolo, d_sahi], prefer_ids={12})
    assert len(kept) == 1 and kept[0].track_id == 12


def test_stare_prank_and_pointing_commentary():
    from types import SimpleNamespace
    from app.services.action_narrator import ActionNarrator
    from app.services.hand_tracker import HandResult

    an = ActionNarrator(llm_enabled=False)
    # 1. Person staring straight at camera (centered nose between symmetric eyes)
    kps_stare = [(0.0, 0.0, 0.0)] * 17
    kps_stare[0] = (200, 150, 0.9)  # nose
    kps_stare[1] = (225, 130, 0.9)  # l_eye
    kps_stare[2] = (175, 130, 0.9)  # r_eye
    kps_stare[3] = (255, 140, 0.8)  # l_ear
    kps_stare[4] = (145, 140, 0.8)  # r_ear
    det1 = SimpleNamespace(track_id=1, bbox=(140, 100, 280, 420), center=(210, 260))
    an.update([det1], {1: {"posture": "seated", "color": "green", "speed_px_s": 0.0}}, lambda _: {"kps": kps_stare}, [], [], [], 640, 480, now=1.0)
    an.update([det1], {1: {"posture": "seated", "color": "green", "speed_px_s": 0.0}}, lambda _: {"kps": kps_stare}, [], [], [], 640, 480, now=3.5)
    assert any(e["category"] == "stare" for e in an.feed)

    # 2. Moving person sneaking directly behind #1 triggers 'prank'; stationary coworker gets 'behind' (no spam!)
    det2 = SimpleNamespace(track_id=2, bbox=(180, 80, 250, 260), center=(215, 170))
    an.update([det1, det2], {1: {"posture": "seated", "speed_px_s": 0.0}, 2: {"posture": "standing", "speed_px_s": 0.0}}, lambda _: {}, [], [], [], 640, 480, now=5.0)
    assert any(e["category"] == "behind" for e in an.feed)
    assert not any(e["category"] == "prank" for e in an.feed)
    # Now #2 actually moves behind #1 -> triggers prank once, NOT repeated on next second!
    an.update([det1, det2], {1: {"posture": "seated", "speed_px_s": 0.0}, 2: {"posture": "standing", "speed_px_s": 35.0}}, lambda _: {}, [], [], [], 640, 480, now=6.0)
    an.update([det1, det2], {1: {"posture": "seated", "speed_px_s": 0.0}, 2: {"posture": "standing", "speed_px_s": 35.0}}, lambda _: {}, [], [], [], 640, 480, now=7.0)
    assert sum(1 for e in an.feed if e["category"] == "prank") == 1

    # 3. Round-robin spotlight rotates fairly across multiple visible people (#1 then #2)
    an.update([det1, det2], {1: {"posture": "seated", "color": "green"}, 2: {"posture": "standing", "color": "black"}}, lambda _: {}, [], [], [], 640, 480, now=15.0)
    an.update([det1, det2], {1: {"posture": "seated", "color": "green"}, 2: {"posture": "standing", "color": "black"}}, lambda _: {}, [], [], [], 640, 480, now=23.0)
    spot_ids = {e["track_id"] for e in an.feed if e["category"] == "spotlight"}
    assert {1, 2}.issubset(spot_ids)

    # 4. Pointing right straight toward #3
    det3 = SimpleNamespace(track_id=3, bbox=(450, 120, 560, 400), center=(505, 260))
    h_point = HandResult(landmarks=[(260, 200)] * 21, bbox=(250, 180, 320, 260), gesture="Point Right", english="Snitching on the right side!", fingers_up=1)
    an.update([det3], {3: {"posture": "standing"}}, lambda _: {}, [], [], [h_point], 640, 480, now=26.0)
    assert any("snitch" in e["text"].lower() or "pointing" in e["text"].lower() for e in an.feed)


