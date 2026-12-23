"""WebSocket real-time updates with authentication, subscriptions, and snapshots."""
from __future__ import annotations

import asyncio
import json
import time
from datetime import datetime, timezone
from typing import Dict, Optional, Set

from fastapi import APIRouter, Query, WebSocket, WebSocketDisconnect, status

from app.api.dependencies import get_camera_manager
from app.core.security import decode_access_token

router = APIRouter(tags=["websocket"])


class ConnectionManager:
    def __init__(self):
        self._connections: Dict[str, WebSocket] = {}
        self._subscriptions: Dict[str, Set[str]] = {}
        self._lock = asyncio.Lock()
        self._sequence = 0

    async def connect(self, ws: WebSocket, connection_id: str, token: Optional[str] = None) -> bool:
        await ws.accept()
        if not token or decode_access_token(token) is None:
            await ws.close(code=status.WS_1008_POLICY_VIOLATION)
            return False
        async with self._lock:
            self._connections[connection_id] = ws
            self._subscriptions[connection_id] = set()  # empty => receive all events
        return True

    async def disconnect(self, connection_id: str):
        async with self._lock:
            self._connections.pop(connection_id, None)
            self._subscriptions.pop(connection_id, None)

    async def subscribe(self, connection_id: str, topics: list):
        async with self._lock:
            if connection_id in self._subscriptions:
                self._subscriptions[connection_id].update(topics)

    def _next_sequence(self) -> int:
        self._sequence += 1
        return self._sequence

    async def broadcast(
        self,
        message: dict,
        camera_id: Optional[str] = None,
        event_type: Optional[str] = None,
    ):
        message["sequence"] = self._next_sequence()
        message["timestamp"] = datetime.now(timezone.utc).isoformat()
        payload = json.dumps(message, default=str)

        async with self._lock:
            items = [(cid, ws, set(self._subscriptions.get(cid, set()))) for cid, ws in self._connections.items()]

        for cid, ws, subs in items:
            if subs:
                match = (
                    (event_type and event_type in subs)
                    or (camera_id and f"camera:{camera_id}" in subs)
                )
                if not match:
                    continue
            try:
                await asyncio.wait_for(ws.send_text(payload), timeout=2.0)
            except Exception:
                await self.disconnect(cid)

    async def send_personal(self, connection_id: str, message: dict):
        async with self._lock:
            ws = self._connections.get(connection_id)
        if ws:
            try:
                await asyncio.wait_for(ws.send_text(json.dumps(message, default=str)), timeout=2.0)
            except Exception:
                await self.disconnect(connection_id)


manager = ConnectionManager()


@router.websocket("/ws/live")
async def ws_live(
    ws: WebSocket,
    token: Optional[str] = Query(default=None),
    camera_id: Optional[str] = Query(default=None),
    event_type: Optional[str] = Query(default=None),
):
    connection_id = str(id(ws))
    ok = await manager.connect(ws, connection_id, token)
    if not ok:
        return

    topics = []
    if camera_id:
        topics.append(f"camera:{camera_id}")
    if event_type:
        topics.append(event_type)
    if topics:
        await manager.subscribe(connection_id, topics)

    # Send fresh state snapshot immediately on connect / reconnect
    cm = get_camera_manager()
    await manager.send_personal(
        connection_id,
        {
            "type": "state_snapshot",
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "data": {"cameras": cm.snapshot_all()},
        },
    )

    try:
        while True:
            data = await ws.receive_text()
            try:
                msg = json.loads(data)
            except Exception:
                msg = {}
            if msg.get("type") == "subscribe":
                await manager.subscribe(connection_id, msg.get("topics", []))
            elif msg.get("type") == "ping":
                await manager.send_personal(
                    connection_id,
                    {"type": "pong", "timestamp": time.time()},
                )
    except WebSocketDisconnect:
        await manager.disconnect(connection_id)
    except Exception:
        await manager.disconnect(connection_id)
