"""REST, HTTP Range streaming, and real-time WebSocket endpoints for StemForge Studio."""

from __future__ import annotations

import re
import uuid
from pathlib import Path
from typing import Optional

import aiofiles
from fastapi import (
    APIRouter,
    File,
    Header,
    HTTPException,
    Query,
    Request,
    UploadFile,
    WebSocket,
    WebSocketDisconnect,
    status,
)

from app.audio.diagnostics import inspect_system_health
from app.audio.streaming import build_audio_stream_response
from app.config import ALLOWED_AUDIO_EXTENSIONS, MAX_UPLOAD_SIZE_BYTES, Settings
from app.db.repository import ProjectRepository
from app.jobs.queue import AudioJobQueue
from app.jobs.ws_manager import WebSocketManager
from app.models.domain import (
    Project,
    ProjectStatus,
    ProjectSummary,
    SystemHealth,
    UploadResponse,
)

router = APIRouter(prefix="/api/v1")

_SAFE_FILENAME_RE = re.compile(r"[^A-Za-z0-9._\- ]+")


def _sanitize_filename(filename: str) -> str:
    base = Path(filename).name.strip()
    cleaned = _SAFE_FILENAME_RE.sub("_", base)
    return cleaned or "audio_upload.wav"


def _get_runtime(request_or_ws: Request | WebSocket) -> tuple[Settings, ProjectRepository, AudioJobQueue, WebSocketManager]:
    state = request_or_ws.app.state
    return state.settings, state.repository, state.job_queue, state.ws_manager


@router.get("/system/health", response_model=SystemHealth)
async def get_system_health(request: Request) -> SystemHealth:
    settings, _, _, _ = _get_runtime(request)
    return inspect_system_health(settings)


@router.get("/projects", response_model=list[ProjectSummary])
async def list_projects(
    request: Request,
    limit: int = Query(default=25, ge=1, le=100),
) -> list[ProjectSummary]:
    _, repository, _, _ = _get_runtime(request)
    return await repository.list_recent_projects(limit=limit)


@router.get("/projects/{project_id}", response_model=Project)
async def get_project(project_id: str, request: Request) -> Project:
    _, repository, _, _ = _get_runtime(request)
    project = await repository.get_project(project_id)
    if project is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Projeto '{project_id}' não encontrado.",
        )
    return project


@router.delete("/projects/{project_id}", status_code=status.HTTP_204_NO_CONTENT)
async def delete_project(project_id: str, request: Request) -> None:
    _, repository, _, _ = _get_runtime(request)
    deleted = await repository.delete_project(project_id)
    if not deleted:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Projeto '{project_id}' não encontrado.",
        )


@router.post(
    "/projects/upload",
    response_model=UploadResponse,
    status_code=status.HTTP_202_ACCEPTED,
)
async def upload_audio_project(
    request: Request,
    file: UploadFile = File(...),
) -> UploadResponse:
    settings, repository, job_queue, _ = _get_runtime(request)

    if not file.filename:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Nenhum nome de arquivo fornecido no upload.",
        )

    safe_name = _sanitize_filename(file.filename)
    ext = Path(safe_name).suffix.lower()
    if ext not in ALLOWED_AUDIO_EXTENSIONS:
        allowed_label = ", ".join(sorted(e.lstrip(".").upper() for e in ALLOWED_AUDIO_EXTENSIONS))
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Formato '{ext or 'desconhecido'}' não suportado. Envie arquivos {allowed_label}.",
        )

    diagnostics = inspect_system_health(settings)
    project_id = f"proj_{uuid.uuid4().hex[:12]}"
    dirs = repository.ensure_project_dirs(project_id)
    source_path = dirs["source"] / safe_name

    total_written = 0
    try:
        async with aiofiles.open(source_path, "wb") as out_file:
            while True:
                chunk = await file.read(64 * 1024)
                if not chunk:
                    break
                total_written += len(chunk)
                if total_written > MAX_UPLOAD_SIZE_BYTES:
                    raise HTTPException(
                        status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
                        detail="O arquivo excede o limite máximo permitido de 500 MB.",
                    )
                await out_file.write(chunk)
    except HTTPException:
        if source_path.exists():
            source_path.unlink(missing_ok=True)
        raise
    finally:
        await file.close()

    if total_written == 0:
        source_path.unlink(missing_ok=True)
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="O arquivo enviado está vazio.",
        )

    project_name = Path(safe_name).stem.replace("_", " ").strip() or "Projeto Sem Título"
    project = Project(
        id=project_id,
        name=project_name,
        status=ProjectStatus.QUEUED,
        original_filename=safe_name,
        original_format=ext.lstrip(".").upper(),
        source_audio_path=str(source_path),
        file_size_bytes=total_written,
        warnings=list(diagnostics.warnings),
    )

    await repository.save_project(project)
    job_id = await job_queue.enqueue_ingest(project)

    return UploadResponse(
        project=project,
        job_id=job_id,
        warnings=list(diagnostics.warnings),
    )


@router.get("/projects/{project_id}/audio/stream")
async def stream_project_audio(
    project_id: str,
    request: Request,
    track_id: Optional[str] = Query(default=None),
    range_header: Optional[str] = Header(default=None, alias="Range"),
):
    _, repository, _, _ = _get_runtime(request)
    project = await repository.get_project(project_id)
    if project is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Projeto '{project_id}' não encontrado.",
        )

    audio_path_str: Optional[str] = project.master_audio_path
    if track_id:
        match = next((t for t in project.tracks if t.id == track_id), None)
        if match is None or not match.audio_path:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Faixa '{track_id}' não encontrada neste projeto.",
            )
        audio_path_str = match.audio_path

    if not audio_path_str:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="O áudio padronizado deste projeto ainda está sendo processado.",
        )

    return build_audio_stream_response(Path(audio_path_str), range_header=range_header)


@router.websocket("/ws/events")
async def ws_global_events(websocket: WebSocket) -> None:
    settings, _, _, ws_manager = _get_runtime(websocket)
    await ws_manager.connect_global(websocket)
    try:
        health = inspect_system_health(settings)
        await websocket.send_json(
            {
                "type": "system_status",
                "health": health.model_dump(mode="json"),
            }
        )
        while True:
            msg = await websocket.receive_text()
            if msg.strip().lower() == "ping":
                await websocket.send_json({"type": "pong"})
    except WebSocketDisconnect:
        pass
    finally:
        await ws_manager.disconnect_global(websocket)


@router.websocket("/ws/projects/{project_id}")
async def ws_project_events(websocket: WebSocket, project_id: str) -> None:
    settings, _, job_queue, ws_manager = _get_runtime(websocket)
    await ws_manager.connect_project(project_id, websocket)
    try:
        health = inspect_system_health(settings)
        await websocket.send_json(
            {
                "type": "system_status",
                "project_id": project_id,
                "health": health.model_dump(mode="json"),
            }
        )
        latest = job_queue.get_latest_event(project_id)
        if latest is not None:
            await websocket.send_json(latest.model_dump(mode="json"))

        while True:
            msg = await websocket.receive_text()
            if msg.strip().lower() == "ping":
                await websocket.send_json({"type": "pong"})
    except WebSocketDisconnect:
        pass
    finally:
        await ws_manager.disconnect_project(project_id, websocket)
