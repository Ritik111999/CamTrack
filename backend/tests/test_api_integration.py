"""Integration tests for VisionTrack AI APIs, security, persistence, and edge cases."""

import os
import tempfile
import pytest
from httpx import AsyncClient
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine

from app.core.database import Base, get_session
from app.core.security import (
    decrypt_secret,
    encrypt_secret,
    hash_password,
    mask_stream_url,
    validate_stream_url,
)
from app.main import app
from app.models.database import User
from app.services.counting_service import CountingService
from app.services.geometry import segments_intersect


def test_credential_encryption_roundtrip():
    secret = "s3cr3t!RTSP#pass"
    enc = encrypt_secret(secret)
    assert enc.startswith("enc:")
    assert secret not in enc
    assert decrypt_secret(enc) == secret


def test_mask_stream_url():
    assert mask_stream_url("rtsp://admin:hunter2@192.168.1.50:554/stream1") == "rtsp://***:***@192.168.1.50:554/stream1"
    assert mask_stream_url("http://192.168.1.10/mjpeg") == "http://192.168.1.10/mjpeg"


def test_validate_stream_url():
    ok, _ = validate_stream_url("rtsp://192.168.1.50:554/h264", "rtsp")
    assert ok is True
    ok, msg = validate_stream_url("ftp://192.168.1.50/file", "rtsp")
    assert ok is False and "protocol" in msg.lower()
    ok, msg = validate_stream_url("rtsp://8.8.8.8:554/stream", "rtsp")
    assert ok is False and "outside" in msg.lower()


def test_segments_intersect():
    assert segments_intersect((0, 0), (1, 1), (0, 1), (1, 0)) is True
    assert segments_intersect((0, 0), (1, 0), (0, 1), (1, 1)) is False
    assert segments_intersect((0, 0), (0.4, 0), (0.5, -1), (0.5, 1)) is False


def test_clip_recorder_and_botsort_config():
    import numpy as np
    from app.services.clip_recorder import ClipRecorder
    from app.services.detection_service import resolve_tracker_config

    assert resolve_tracker_config("visiontrack_botsort.yaml").endswith("visiontrack_botsort.yaml")
    rec = ClipRecorder(max_seconds=5.0, sample_interval=0.0)
    frame = np.zeros((120, 160, 3), dtype=np.uint8)
    rec.push_frame(frame, ts=100.0)
    rec.push_frame(frame, ts=101.0)
    rec.push_frame(frame, ts=102.0)
    clip = rec.save_clip("pytest-cam", reason="test_alert")
    assert clip is not None and clip["size_bytes"] > 0
    assert any(c["filename"] == clip["filename"] for c in rec.list_clips("pytest-cam"))
    assert rec.delete_clip("pytest-cam", clip["filename"]) is True


def test_counting_long_gap_no_phantom_crossing():
    svc = CountingService(dead_zone=0.02, stability_frames=2, max_gap_seconds=3.0)
    p1, p2 = (0.0, 0.5), (1.0, 0.5)
    svc.update("L1", 10, (50, 10), p1, p2, 100, 100, timestamp=1.0)
    # 20 second gap -> should reset side, NOT emit a crossing
    svc.update("L1", 10, (50, 80), p1, p2, 100, 100, timestamp=21.0)
    r = svc.update("L1", 10, (50, 90), p1, p2, 100, 100, timestamp=21.1)
    assert r.direction is None


def test_counting_jitter_suppressed():
    svc = CountingService(dead_zone=0.05, stability_frames=3)
    p1, p2 = (0.0, 0.5), (1.0, 0.5)
    svc.update("L1", 7, (50, 20), p1, p2, 100, 100, timestamp=1.0)
    # Jitter inside dead zone (y=47..53 on 100px = 0.03 < 0.05)
    for t, y in [(1.1, 47), (1.2, 53), (1.3, 49), (1.4, 52)]:
        assert svc.update("L1", 7, (50, y), p1, p2, 100, 100, timestamp=t).direction is None


@pytest.mark.asyncio
async def test_api_end_to_end():
    tmp = tempfile.NamedTemporaryFile(suffix=".db", delete=False)
    tmp.close()
    db_url = f"sqlite+aiosqlite:///{tmp.name}"
    test_engine = create_async_engine(db_url, echo=False)
    TestSession = async_sessionmaker(bind=test_engine, class_=AsyncSession, expire_on_commit=False)

    async with test_engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)

    async def override_get_session():
        async with TestSession() as session:
            yield session

    app.dependency_overrides[get_session] = override_get_session
    try:
        async with AsyncClient(app=app, base_url="http://test") as ac:
            # Health
            r = await ac.get("/health")
            assert r.status_code == 200 and r.json()["status"] == "ok"

            # First-run setup check
            r = await ac.get("/api/v1/auth/setup-status")
            assert r.status_code == 200 and r.json()["needs_setup"] is True

            # First-run admin setup
            r = await ac.post("/api/v1/auth/setup", json={"email": "admin@test.local", "password": "StrongPassword123!"})
            assert r.status_code == 201
            token = r.json()["access_token"]
            headers = {"Authorization": f"Bearer {token}"}

            # Second setup attempt rejected
            r = await ac.post("/api/v1/auth/setup", json={"email": "other@test.local", "password": "StrongPassword123!"})
            assert r.status_code == 409

            # Auth /me
            r = await ac.get("/api/v1/auth/me", headers=headers)
            assert r.status_code == 200 and r.json()["role"] == "administrator"

            # Create viewer user and verify RBAC blocks camera creation
            r = await ac.post(
                "/api/v1/auth/users",
                json={"email": "viewer@test.local", "password": "ViewerPassword1!", "role": "viewer"},
                headers=headers,
            )
            assert r.status_code == 201
            vr = await ac.post("/api/v1/auth/login", json={"email": "viewer@test.local", "password": "ViewerPassword1!"})
            v_headers = {"Authorization": f"Bearer {vr.json()['access_token']}"}
            assert (await ac.post("/api/v1/cameras", json={"name": "Blocked"}, headers=v_headers)).status_code == 403

            # Reject invalid RTSP protocol
            r = await ac.post(
                "/api/v1/cameras",
                json={"name": "BadCam", "camera_type": "rtsp", "stream_url": "file:///etc/passwd"},
                headers=headers,
            )
            assert r.status_code == 400

            # Create RTSP camera with password -> verify masked URL and no password leak
            r = await ac.post(
                "/api/v1/cameras",
                json={
                    "name": "Lobby RTSP",
                    "camera_type": "rtsp",
                    "stream_url": "rtsp://admin:supersecret@192.168.1.20:554/stream1",
                    "password": "supersecret",
                },
                headers=headers,
            )
            assert r.status_code == 201
            body = r.json()
            assert "supersecret" not in str(body)
            cam_id = body["id"]

            # Create counting line + reverse + delete
            r = await ac.post(
                f"/api/v1/cameras/{cam_id}/lines",
                json={"name": "Door Line", "point_a": {"x": 0.1, "y": 0.5}, "point_b": {"x": 0.9, "y": 0.5}},
                headers=headers,
            )
            assert r.status_code == 201
            line_id = r.json()["id"]
            r = await ac.patch(f"/api/v1/lines/{line_id}", json={"reversed": True}, headers=headers)
            assert r.status_code == 200 and r.json()["reversed"] is True

            # Invalid self-intersecting zone rejected
            r = await ac.post(
                f"/api/v1/cameras/{cam_id}/zones",
                json={
                    "name": "Bowtie",
                    "polygon": [{"x": 0.1, "y": 0.1}, {"x": 0.5, "y": 0.5}, {"x": 0.5, "y": 0.1}, {"x": 0.1, "y": 0.5}],
                },
                headers=headers,
            )
            assert r.status_code == 400

            # Valid zone created and read back safely
            r = await ac.post(
                f"/api/v1/cameras/{cam_id}/zones",
                json={
                    "name": "Reception",
                    "zone_type": "waiting",
                    "polygon": [{"x": 0.1, "y": 0.1}, {"x": 0.6, "y": 0.1}, {"x": 0.6, "y": 0.6}, {"x": 0.1, "y": 0.6}],
                    "max_occupancy": 5,
                },
                headers=headers,
            )
            assert r.status_code == 201
            zone_id = r.json()["id"]
            assert len(r.json()["polygon"]) == 4

            # Analytics endpoints
            assert (await ac.get("/api/v1/analytics/summary", headers=headers)).status_code == 200
            assert (await ac.get("/api/v1/analytics/traffic", headers=headers)).status_code == 200
            assert (await ac.get("/api/v1/analytics/occupancy", headers=headers)).status_code == 200
            assert (await ac.get("/api/v1/analytics/dwell-time", headers=headers)).status_code == 200
            assert (await ac.get("/api/v1/analytics/camera-health", headers=headers)).status_code == 200

            # Physical area + manual adjustment + occupancy
            ar = await ac.post("/api/v1/areas", json={"name": "Main Floor", "initial_occupancy": 3}, headers=headers)
            assert ar.status_code == 201
            area_id = ar.json()["id"]
            adj = await ac.post(f"/api/v1/areas/{area_id}/adjustments", json={"adjustment": 2, "reason": "Manual headcount"}, headers=headers)
            assert adj.status_code == 200
            occ = await ac.get(f"/api/v1/areas/{area_id}/occupancy", headers=headers)
            assert occ.status_code == 200 and occ.json()["estimated_occupancy"] == 5

            # Reports CSV export (previously crashed with UnboundLocalError!)
            for rtype in ("summary", "crossings", "zones", "alerts", "camera-health"):
                rr = await ac.get(f"/api/v1/reports/export?report_type={rtype}", headers=headers)
                assert rr.status_code == 200 and "text/csv" in rr.headers["content-type"]

            # Alert rules CRUD
            rr = await ac.post(
                "/api/v1/alerts/rules",
                json={"name": "Lobby Crowd", "alert_type": "crowd_threshold_exceeded", "threshold": 10},
                headers=headers,
            )
            assert rr.status_code == 201
            rule_id = rr.json()["id"]
            assert (await ac.delete(f"/api/v1/alerts/rules/{rule_id}", headers=headers)).status_code == 204

            # Settings GET/PATCH
            sr = await ac.get("/api/v1/settings", headers=headers)
            assert sr.status_code == 200
            sr = await ac.patch("/api/v1/settings", json={"target_fps": 12}, headers=headers)
            assert sr.status_code == 200 and sr.json()["target_fps"] == 12

            # Stream requires auth
            assert (await ac.get(f"/api/v1/cameras/{cam_id}/stream")).status_code == 401

            # Clean deletes
            assert (await ac.delete(f"/api/v1/zones/{zone_id}", headers=headers)).status_code == 204
            assert (await ac.delete(f"/api/v1/lines/{line_id}", headers=headers)).status_code == 204
            assert (await ac.delete(f"/api/v1/cameras/{cam_id}", headers=headers)).status_code == 204
    finally:
        app.dependency_overrides.clear()
        await test_engine.dispose()
        os.remove(tmp.name)
