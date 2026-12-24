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
    assert g == "Thumbs Up" and "Awesome" in eng

    lm[4] = (0.5, 0.85)
    g2, eng2 = classify_hand_sign_english(lm, [4], "Thumb")
    assert g2 == "Thumbs Down" and "Nope" in eng2

    g3, eng3 = classify_hand_sign_english(lm, [4, 8, 20], "3 Fingers")
    assert g3 == "I Love You" and eng3 == "I love you!"

    # Two-hand Double Peace combo
    h1 = HandResult(landmarks=[(100, 150)] * 21, gesture="Peace", fingers_up=2)
    h2 = HandResult(landmarks=[(300, 150)] * 21, gesture="Peace", fingers_up=2)
    combo = detect_two_hand_combo([h1, h2], 640, 360)
    assert combo is not None and combo[0] == "Double Peace"


def test_export_graceful_missing_dep():
    res = export_optimized_model("yolov8n.pt", "coreml")
    assert isinstance(res, dict) and "ok" in res
