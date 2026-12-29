"""Real-time WebSocket connection hub for global studio events and per-project channels."""

from __future__ import annotations

import asyncio
from collections import defaultdict
from typing import Any

from fastapi import WebSocket


class WebSocketManager:
    """Thread-safe/async-safe WebSocket broadcaster supporting global and per-project rooms."""

    def __init__(self) -> None:
        self._global_connections: set[WebSocket] = set()
        self._project_connections: dict[str, set[WebSocket]] = defaultdict(set)
        self._lock = asyncio.Lock()

    async def connect_global(self, websocket: WebSocket) -> None:
        await websocket.accept()
        async with self._lock:
            self._global_connections.add(websocket)

    async def disconnect_global(self, websocket: WebSocket) -> None:
        async with self._lock:
            self._global_connections.discard(websocket)

    async def connect_project(self, project_id: str, websocket: WebSocket) -> None:
        await websocket.accept()
        async with self._lock:
            self._project_connections[project_id].add(websocket)

    async def disconnect_project(self, project_id: str, websocket: WebSocket) -> None:
        async with self._lock:
            conns = self._project_connections.get(project_id)
            if conns is not None:
                conns.discard(websocket)
                if not conns:
                    self._project_connections.pop(project_id, None)

    async def broadcast_event(self, payload: dict[str, Any], project_id: str | None = None) -> None:
        """Broadcast a JSON event to all global listeners and any project-scoped listeners."""
        async with self._lock:
            targets: set[WebSocket] = set(self._global_connections)
            if project_id and project_id in self._project_connections:
                targets.update(self._project_connections[project_id])

        stale: list[WebSocket] = []
        for ws in targets:
            try:
                await ws.send_json(payload)
            except Exception:
                stale.append(ws)

        if stale:
            async with self._lock:
                for ws in stale:
                    self._global_connections.discard(ws)
                    if project_id and project_id in self._project_connections:
                        self._project_connections[project_id].discard(ws)
