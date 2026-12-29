"""REST, HTTP Range streaming, 3-stage separation, on-demand extraction/undo, and WebSocket endpoints."""

from __future__ import annotations

import asyncio
import re
import shutil
import uuid
from pathlib import Path
from typing import Optional

import aiofiles
from fastapi import (
    APIRouter,
    File,
    Form,
    Header,
    HTTPException,
    Query,
    Request,
    UploadFile,
    WebSocket,
    WebSocketDisconnect,
    status,
)
from fastapi.responses import FileResponse

from app.audio.analyzer import (
    compute_multires_peaks,
    load_peaks_pyramid,
    recompute_beat_grid_manual,
    save_peaks_pyramid,
)
from app.audio.diagnostics import inspect_system_health
from app.audio.processor import AudioProcessingError, validate_audio_invariant
from app.audio.streaming import build_audio_stream_response
from app.audio.transform import process_cached_audio_transform
from app.config import (
    ALLOWED_AUDIO_EXTENSIONS,
    MAX_UPLOAD_SIZE_BYTES,
    Settings,
    TARGET_SAMPLE_RATE,
)
from app.db.repository import ProjectRepository
from app.jobs.queue import AudioJobQueue
from app.jobs.ws_manager import WebSocketManager
from app.models.domain import (
    AsyncJobResponse,
    BeatGridUpdateRequest,
    ExportRequest,
    ExportResult,
    ExportStartResponse,
    ExtractLayerRequest,
    Project,
    ProjectStatus,
    ProjectSummary,
    SeparateRequest,
    SeparationOptions,
    SeparationProfile,
    SessionUpdateRequest,
    SystemHealth,
    TrackRole,
    TransformAudioRequest,
    TransformAudioResponse,
    UndoExtractionResponse,
    UploadResponse,
    WaveformPeaksPyramid,
)

router = APIRouter(prefix="/api/v1")

_SAFE_FILENAME_RE = re.compile(r"[^A-Za-z0-9._\- ]+")


def _sanitize_filename(filename: str) -> str:
    base = Path(filename).name.strip()
    cleaned = _SAFE_FILENAME_RE.sub("_", base)
    return cleaned or "audio_upload.wav"


def _get_runtime(
    request_or_ws: Request | WebSocket,
) -> tuple[Settings, ProjectRepository, AudioJobQueue, WebSocketManager]:
    state = request_or_ws.app.state
    return state.settings, state.repository, state.job_queue, state.ws_manager


def _resolve_extraction_bounds(
    payload: ExtractLayerRequest,
    total_samples: int,
) -> tuple[Optional[int], Optional[int]]:
    """Resolve optional sample or second bounds into validated [start_sample, end_sample)."""
    start_s: Optional[int] = payload.start_sample
    end_s: Optional[int] = payload.end_sample

    if start_s is None and payload.start_seconds is not None:
        start_s = int(round(payload.start_seconds * TARGET_SAMPLE_RATE))
    if end_s is None and payload.end_seconds is not None:
        end_s = int(round(payload.end_seconds * TARGET_SAMPLE_RATE))

    if start_s is None and end_s is None:
        return None, None

    s0 = max(0, start_s if start_s is not None else 0)
    s1 = min(total_samples, end_s if end_s is not None else total_samples)
    if s0 >= s1 or s0 >= total_samples:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Trecho inválido para extração: o início deve ser menor que o fim e estar dentro da duração do áudio.",
        )
    return s0, s1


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
    auto_separate: bool = Form(default=True),
    separation_profile: SeparationProfile = Form(default=SeparationProfile.BALANCED),
    dereverb_vocals: bool = Form(default=False),
    deep_synth_decomposition: bool = Form(default=False),
    silence_threshold_dbfs: float = Form(default=-48.0),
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
    sep_options = SeparationOptions(
        auto_separate=auto_separate,
        profile=separation_profile,
        dereverb_vocals=dereverb_vocals,
        deep_synth_decomposition=deep_synth_decomposition,
        silence_threshold_dbfs=silence_threshold_dbfs,
    )
    project = Project(
        id=project_id,
        name=project_name,
        status=ProjectStatus.QUEUED,
        original_filename=safe_name,
        original_format=ext.lstrip(".").upper(),
        source_audio_path=str(source_path),
        file_size_bytes=total_written,
        separation_options=sep_options,
        warnings=list(diagnostics.warnings),
    )

    await repository.save_project(project)
    job_id = await job_queue.enqueue_ingest(project)

    return UploadResponse(
        project=project,
        job_id=job_id,
        warnings=list(diagnostics.warnings),
    )


@router.post(
    "/projects/{project_id}/separate",
    response_model=AsyncJobResponse,
    status_code=status.HTTP_202_ACCEPTED,
)
async def trigger_three_stage_separation(
    project_id: str,
    payload: SeparateRequest,
    request: Request,
) -> AsyncJobResponse:
    _, repository, job_queue, _ = _get_runtime(request)
    project = await repository.get_project(project_id)
    if project is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=f"Projeto '{project_id}' não encontrado.")
    if not project.master_audio_path or project.num_samples <= 0:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="O áudio master padronizado ainda não está pronto para separação.",
        )

    options = SeparationOptions(
        auto_separate=True,
        profile=payload.profile,
        dereverb_vocals=payload.dereverb_vocals,
        deep_synth_decomposition=payload.deep_synth_decomposition,
        silence_threshold_dbfs=payload.silence_threshold_dbfs,
    )
    job_id = await job_queue.enqueue_separation(project, options)
    return AsyncJobResponse(
        job_id=job_id,
        project_id=project.id,
        status="queued",
        message=f"Separação em 3 estágios enfileirada (perfil: {payload.profile.value}).",
    )


@router.post(
    "/projects/{project_id}/extract",
    response_model=AsyncJobResponse,
    status_code=status.HTTP_202_ACCEPTED,
)
async def extract_layer_on_demand(
    project_id: str,
    payload: ExtractLayerRequest,
    request: Request,
) -> AsyncJobResponse:
    _, repository, job_queue, _ = _get_runtime(request)
    project = await repository.get_project(project_id)
    if project is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=f"Projeto '{project_id}' não encontrado.")
    if project.num_samples <= 0 or not project.tracks:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="O projeto ainda não possui faixas prontas para extração.",
        )

    if payload.source_track_id:
        source_track = next((t for t in project.tracks if t.id == payload.source_track_id), None)
        if source_track is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Faixa de origem '{payload.source_track_id}' não encontrada.",
            )
    else:
        source_track = next(
            (t for t in project.tracks if t.role == TrackRole.OTHER),
            next((t for t in project.tracks if t.is_residual), project.tracks[0]),
        )

    start_s, end_s = _resolve_extraction_bounds(payload, project.num_samples)

    job_id, extraction_id = await job_queue.enqueue_extraction(
        project=project,
        source_track_id=source_track.id,
        prompt=payload.prompt.strip(),
        label=payload.label,
        start_sample=start_s,
        end_sample=end_s,
        discard_if_silent=payload.discard_if_silent,
        silence_threshold_dbfs=payload.silence_threshold_dbfs,
    )
    return AsyncJobResponse(
        job_id=job_id,
        project_id=project.id,
        extraction_id=extraction_id,
        status="queued",
        message=f"Extração sob demanda de '{payload.prompt.strip()}' enfileirada a partir de '{source_track.name}'.",
    )


async def _undo_extraction_impl(
    project_id: str,
    extraction_id: Optional[str],
    request: Request,
) -> UndoExtractionResponse:
    _, repository, job_queue, _ = _get_runtime(request)
    project = await repository.get_project(project_id)
    if project is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=f"Projeto '{project_id}' não encontrado.")
    if not project.extraction_history:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Não há extrações disponíveis para desfazer neste projeto.",
        )

    if extraction_id is None:
        record_idx = len(project.extraction_history) - 1
    else:
        matches = [i for i, r in enumerate(project.extraction_history) if r.extraction_id == extraction_id]
        if not matches:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Backup de extração '{extraction_id}' não encontrado.",
            )
        record_idx = matches[-1]

    record = project.extraction_history[record_idx]

    # Enforce LIFO order per source_track_id so residual subtraction history stays mathematically exact
    newer_on_same_source = [
        r
        for r in project.extraction_history[record_idx + 1 :]
        if r.source_track_id == record.source_track_id
    ]
    if newer_on_same_source:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=(
                f"Desfaça primeiro a extração mais recente ('{newer_on_same_source[-1].extraction_id}') "
                f"realizada sobre a mesma faixa residual para manter a reconstrução exata."
            ),
        )

    source_track = next((t for t in project.tracks if t.id == record.source_track_id), None)
    if source_track is None or not source_track.audio_path:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="A faixa residual original não foi encontrada no projeto.",
        )

    backup_path = Path(record.backup_audio_path)
    if not backup_path.exists():
        raise HTTPException(
            status_code=status.HTTP_410_GONE,
            detail="Arquivo de backup para desfazer não foi encontrado em disco.",
        )

    # Restore exact pre-extraction audio and validate sample alignment invariant
    source_path = Path(source_track.audio_path)
    shutil.copy2(backup_path, source_path)
    validate_audio_invariant(source_path, expected_num_samples=project.num_samples)

    source_track.rms_dbfs = record.source_previous_rms_dbfs
    source_track.peak_dbfs = record.source_previous_peak_dbfs
    if record.source_previous_peaks:
        source_track.waveform_peaks = list(record.source_previous_peaks)

    # Remove extracted track and its WAV file
    extracted_track = next((t for t in project.tracks if t.id == record.extracted_track_id), None)
    if extracted_track is not None:
        if extracted_track.audio_path:
            Path(extracted_track.audio_path).unlink(missing_ok=True)
        project.tracks = [t for t in project.tracks if t.id != record.extracted_track_id]

    # Remove backup entry and directory
    project.extraction_history.pop(record_idx)
    if backup_path.parent.exists():
        shutil.rmtree(backup_path.parent, ignore_errors=True)

    await repository.save_project(project)
    msg = f"Extração '{record.prompt}' desfeita e faixa '{source_track.name}' restaurada com sucesso."
    await job_queue.emit_project_refresh(project, msg)

    return UndoExtractionResponse(
        project=project,
        undone_extraction_id=record.extraction_id,
        restored_track_id=source_track.id,
        removed_track_id=record.extracted_track_id,
        message=msg,
    )


@router.post("/projects/{project_id}/extractions/undo", response_model=UndoExtractionResponse)
async def undo_latest_extraction(project_id: str, request: Request) -> UndoExtractionResponse:
    return await _undo_extraction_impl(project_id, None, request)


@router.post(
    "/projects/{project_id}/extractions/{extraction_id}/undo",
    response_model=UndoExtractionResponse,
)
async def undo_specific_extraction(
    project_id: str,
    extraction_id: str,
    request: Request,
) -> UndoExtractionResponse:
    return await _undo_extraction_impl(project_id, extraction_id, request)


@router.patch("/projects/{project_id}/analysis/beatgrid", response_model=Project)
async def update_project_beat_grid(
    project_id: str,
    payload: BeatGridUpdateRequest,
    request: Request,
) -> Project:
    """Adjust BPM manually, apply half/double-time multiplier, or shift bar 1 downbeat offset."""
    _, repository, job_queue, _ = _get_runtime(request)
    project = await repository.get_project(project_id)
    if project is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Projeto '{project_id}' não encontrado.",
        )

    master_path = Path(project.master_audio_path) if project.master_audio_path else None
    project.beat_grid = recompute_beat_grid_manual(
        current=project.beat_grid,
        master_wav_path=master_path,
        num_samples=project.num_samples,
        sample_rate=project.sample_rate,
        bpm=payload.bpm,
        tempo_multiplier=payload.tempo_multiplier,
        downbeat_offset_seconds=payload.downbeat_offset_seconds,
        time_signature_numerator=payload.time_signature_numerator,
        musical_key=payload.musical_key,
        musical_scale=payload.musical_scale,
    )
    await repository.save_project(project)
    await job_queue.emit_project_refresh(
        project,
        f"Grade musical atualizada: {project.beat_grid.bpm:.1f} BPM · Offset {project.beat_grid.downbeat_offset_seconds * 1000:.0f} ms.",
    )
    return project


@router.get("/projects/{project_id}/peaks/{track_id}", response_model=WaveformPeaksPyramid)
async def get_track_multires_peaks(
    project_id: str,
    track_id: str,
    request: Request,
) -> WaveformPeaksPyramid:
    """Serve pre-computed multi-resolution (overview/medium/detail) peak pyramid for instant DAW zoom."""
    _, repository, _, _ = _get_runtime(request)
    project = await repository.get_project(project_id)
    if project is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Projeto '{project_id}' não encontrado.",
        )
    track = next((t for t in project.tracks if t.id == track_id), None)
    if track is None or not track.audio_path:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Faixa '{track_id}' não encontrada neste projeto.",
        )

    dirs = repository.ensure_project_dirs(project_id)
    cached = load_peaks_pyramid(dirs["peaks"], track_id)
    if cached is not None:
        return cached

    pyramid = compute_multires_peaks(Path(track.audio_path), track_id)
    save_peaks_pyramid(pyramid, dirs["peaks"])
    return pyramid


@router.put("/projects/{project_id}/session", response_model=Project)
async def save_daw_session(
    project_id: str,
    payload: SessionUpdateRequest,
    request: Request,
) -> Project:
    """Persist DAW timeline clips, mixer channel strips, master mixer, and beat grid."""
    _, repository, _, _ = _get_runtime(request)
    project = await repository.get_project(project_id)
    if project is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Projeto '{project_id}' não encontrado.",
        )
    if payload.tracks is not None:
        project.tracks = payload.tracks
    if payload.master_mixer is not None:
        project.master_mixer = payload.master_mixer
    if payload.beat_grid is not None:
        project.beat_grid = payload.beat_grid

    await repository.save_project(project)
    return project


@router.post("/projects/{project_id}/transform", response_model=TransformAudioResponse)
async def transform_project_audio(
    project_id: str,
    payload: TransformAudioRequest,
    request: Request,
) -> TransformAudioResponse:
    """Process studio-quality offline cached pitch (-12..+12 st), speed (0.5x..2.0x), and/or reverse for a clip, track, or entire remix."""
    settings, repository, _, _ = _get_runtime(request)
    project = await repository.get_project(project_id)
    if project is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Projeto '{project_id}' não encontrado.",
        )

    source_path_str: Optional[str] = project.master_audio_path
    offset_samples = payload.offset_samples
    duration_samples = payload.duration_samples

    if payload.scope in {"clip", "track"} and payload.track_id:
        track = next((t for t in project.tracks if t.id == payload.track_id), None)
        if track is None or not track.audio_path:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Faixa '{payload.track_id}' não encontrada.",
            )
        source_path_str = track.audio_path
        if payload.scope == "clip" and payload.clip_id and duration_samples is None:
            clip = next((c for c in track.clips if c.id == payload.clip_id), None)
            if clip is not None:
                offset_samples = clip.offset_samples
                duration_samples = clip.duration_samples

    if not source_path_str:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="O áudio de origem ainda não está pronto para transformação.",
        )

    dirs = repository.ensure_project_dirs(project_id)
    try:
        result = await asyncio.to_thread(
            process_cached_audio_transform,
            source_path=Path(source_path_str),
            cache_dir=dirs["cache_transforms"],
            pitch_semitones=payload.pitch_semitones,
            speed_ratio=payload.speed_ratio,
            reversed_flag=payload.reversed,
            offset_samples=offset_samples,
            duration_samples=duration_samples,
            settings=settings,
        )
    except AudioProcessingError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc

    stream_url = f"/api/v1/projects/{project_id}/transforms/{result.cache_key}/stream"
    return TransformAudioResponse(
        cache_key=result.cache_key,
        cached=result.cached,
        engine_used=result.engine_used,
        stream_url=stream_url,
        audio_path=str(result.audio_path),
        sample_rate=result.specs.sample_rate,
        bit_depth=result.specs.bit_depth,
        channels=result.specs.channels,
        num_samples=result.specs.num_samples,
        duration_seconds=result.specs.duration_seconds,
        pitch_semitones=result.pitch_semitones,
        speed_ratio=result.speed_ratio,
        reversed=result.reversed,
        waveform_peaks=result.waveform_peaks,
    )


@router.get("/projects/{project_id}/transforms/{cache_key}/stream")
async def stream_transformed_audio(
    project_id: str,
    cache_key: str,
    request: Request,
    range_header: Optional[str] = Header(default=None, alias="Range"),
):
    """Stream an offline cached transformed WAV with HTTP 206 Partial Content support."""
    _, repository, _, _ = _get_runtime(request)
    if not re.fullmatch(r"[a-f0-9]{16,64}", cache_key):
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Chave de cache inválida.")
    dirs = repository.ensure_project_dirs(project_id)
    wav_path = dirs["cache_transforms"] / f"{cache_key}.wav"
    return build_audio_stream_response(wav_path, range_header=range_header)


@router.post(
    "/projects/{project_id}/export",
    response_model=ExportStartResponse,
    status_code=status.HTTP_202_ACCEPTED,
)
async def start_project_export(
    project_id: str,
    payload: ExportRequest,
    request: Request,
) -> ExportStartResponse:
    """Enqueue studio-quality float64 timeline rendering (full mix, loop region, or active stems ZIP)."""
    _, repository, job_queue, _ = _get_runtime(request)
    project = await repository.get_project(project_id)
    if project is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Projeto '{project_id}' não encontrado.",
        )
    if project.num_samples <= 0 or not project.tracks:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="O projeto ainda não possui faixas prontas para renderização.",
        )

    job_id, export_id = await job_queue.enqueue_export(
        project=project,
        mode=payload.mode,
        export_format=payload.format,
        loop_start_seconds=payload.loop_start_seconds,
        loop_end_seconds=payload.loop_end_seconds,
        global_speed_ratio=payload.global_speed_ratio,
        tracks_override=payload.tracks,
        master_mixer_override=payload.master_mixer,
        beat_grid_override=payload.beat_grid,
    )
    return ExportStartResponse(
        export_id=export_id,
        job_id=job_id,
        project_id=project.id,
        status="queued",
        message=f"Renderização iniciada ({payload.mode.value} · {payload.format.value.upper()}).",
    )


@router.get("/projects/{project_id}/exports/{export_id}", response_model=ExportResult)
async def get_project_export_status(
    project_id: str,
    export_id: str,
    request: Request,
) -> ExportResult:
    _, _, job_queue, _ = _get_runtime(request)
    result = job_queue.get_export_result(project_id, export_id)
    if result is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Exportação '{export_id}' não encontrada.",
        )
    return result


@router.get("/projects/{project_id}/exports/{export_id}/download")
async def download_project_export(
    project_id: str,
    export_id: str,
    request: Request,
):
    _, _, job_queue, _ = _get_runtime(request)
    result = job_queue.get_export_result(project_id, export_id)
    if result is None or result.status != "completed" or not result.file_path:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="O arquivo exportado ainda não está pronto ou não foi encontrado.",
        )
    path = Path(result.file_path)
    if not path.exists():
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Arquivo exportado não encontrado em disco.",
        )
    return FileResponse(
        path=str(path),
        media_type=result.media_type,
        filename=result.filename,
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
