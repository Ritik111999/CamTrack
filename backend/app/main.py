"""FastAPI application entry point."""

import asyncio
from contextlib import asynccontextmanager

from fastapi import APIRouter, FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.api.dependencies import get_camera_manager
from app.api.routes import (
    alerts,
    analytics,
    areas,
    auth,
    cameras,
    intelligence,
    lines,
    reports,
    system,
    tracking,
    videos,
    websocket,
    zones,
)
from app.config import get_allowed_origins
from app.core.database import init_db
from app.core.logging import setup_logging
from app.services.event_bus import start_event_bus, stop_event_bus


@asynccontextmanager
async def lifespan(app: FastAPI):
    setup_logging()
    await init_db()
    start_event_bus(asyncio.get_running_loop())
    cm = get_camera_manager()
    cm.start()
    yield
    cm.shutdown()
    await stop_event_bus()


app = FastAPI(
    title="VisionTrack AI",
    description="Real-time AI-powered people detection, tracking, counting, and video analytics.",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=get_allowed_origins(),
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

api_router = APIRouter(prefix="/api/v1")
api_router.include_router(auth.router)
api_router.include_router(cameras.router)
api_router.include_router(intelligence.router)
api_router.include_router(tracking.router)
api_router.include_router(lines.router)
api_router.include_router(zones.router)
api_router.include_router(analytics.router)
api_router.include_router(areas.router)
api_router.include_router(alerts.router)
api_router.include_router(reports.router)
api_router.include_router(videos.router)
api_router.include_router(system.router)
api_router.include_router(websocket.router)

app.include_router(api_router)


@app.get("/health")
async def health():
    return {"status": "ok"}
