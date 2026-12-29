"""Asynchronous background queue for non-blocking audio ingestion and standardization."""

from __future__ import annotations

import asyncio
import json
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

from app.audio.diagnostics import inspect_system_health
from app.audio.processor import (
    AudioInvariantError,
    AudioProcessingError,
    MissingAudioToolError,
    compute_waveform_peaks,
    estimate_initial_beat_grid,
    standardize_to_master_wav,
)
from app.config import Settings, TARGET_BIT_DEPTH, TARGET_CHANNELS, TARGET_SAMPLE_RATE
from app.db.repository import ProjectRepository
from app.jobs.ws_manager import WebSocketManager
from app.models.domain import (
    JobProgressEvent,
    JobStage,
    MixerChannelState,
    Project,
    ProjectStatus,
    ProjectSummary,
    SystemWarning,
    TimelineClip,
    Track,
    TrackRole,
    WarningSeverity,
)


@dataclass
class IngestJob:
    job_id: str
    project_id: str


class AudioJobQueue:
    """In-process async background worker queue emitting real-time WebSocket progress events."""

    def __init__(
        self,
        settings: Settings,
        repository: ProjectRepository,
        ws_manager: WebSocketManager,
    ) -> None:
        self.settings = settings
        self.repository = repository
        self.ws_manager = ws_manager
        self._queue: asyncio.Queue[Optional[IngestJob]] = asyncio.Queue()
        self._worker_task: Optional[asyncio.Task[None]] = None
        self._latest_events: dict[str, JobProgressEvent] = {}

    async def start(self) -> None:
        if self._worker_task is None or self._worker_task.done():
            self._worker_task = asyncio.create_task(self._worker_loop(), name="stemforge-audio-worker")

    async def stop(self) -> None:
        if self._worker_task is not None and not self._worker_task.done():
            await self._queue.put(None)
            try:
                await asyncio.wait_for(self._worker_task, timeout=5.0)
            except asyncio.TimeoutError:
                self._worker_task.cancel()
        self._worker_task = None

    def get_latest_event(self, project_id: str) -> Optional[JobProgressEvent]:
        return self._latest_events.get(project_id)

    async def enqueue_ingest(self, project: Project) -> str:
        job_id = f"job_{uuid.uuid4().hex[:12]}"
        job = IngestJob(job_id=job_id, project_id=project.id)
        await self._emit(
            project_id=project.id,
            job_id=job_id,
            stage=JobStage.QUEUED,
            stage_label="Na fila de processamento",
            progress=5,
            status=ProjectStatus.QUEUED,
            message=f"Arquivo '{project.original_filename}' recebido e agendado.",
            warnings=project.warnings,
            project=project,
        )
        await self._queue.put(job)
        return job_id

    async def _emit(
        self,
        *,
        project_id: str,
        job_id: str,
        stage: JobStage,
        stage_label: str,
        progress: int,
        status: ProjectStatus,
        message: str,
        warnings: list[SystemWarning],
        project: Optional[Project] = None,
    ) -> None:
        event = JobProgressEvent(
            project_id=project_id,
            job_id=job_id,
            stage=stage,
            stage_label=stage_label,
            progress=progress,
            status=status,
            message=message,
            warnings=warnings,
            project=ProjectSummary.from_project(project) if project is not None else None,
        )
        self._latest_events[project_id] = event
        await self.ws_manager.broadcast_event(
            event.model_dump(mode="json"),
            project_id=project_id,
        )

    async def _worker_loop(self) -> None:
        while True:
            job = await self._queue.get()
            if job is None:
                self._queue.task_done()
                break
            try:
                await self._process_ingest_job(job)
            except Exception:
                # Defensive guard so a single failing job never kills the background worker.
                pass
            finally:
                self._queue.task_done()

    async def _process_ingest_job(self, job: IngestJob) -> None:
        project = await self.repository.get_project(job.project_id)
        if project is None:
            return

        diagnostics = inspect_system_health(self.settings)
        warnings: list[SystemWarning] = list(diagnostics.warnings)

        try:
            project.status = ProjectStatus.PROCESSING
            project.warnings = warnings
            await self.repository.save_project(project)

            await self._emit(
                project_id=project.id,
                job_id=job.job_id,
                stage=JobStage.VALIDATING,
                stage_label="Validando arquivo e ferramentas de áudio",
                progress=20,
                status=ProjectStatus.PROCESSING,
                message="Verificando integridade da entrada e disponibilidade do FFmpeg.",
                warnings=warnings,
                project=project,
            )

            source_path = Path(project.source_audio_path)
            if not source_path.exists():
                raise AudioProcessingError("O arquivo original salvo em disco não foi encontrado.")

            dirs = self.repository.ensure_project_dirs(project.id)
            master_path = dirs["master"] / "master_44100_24bit.wav"

            await self._emit(
                project_id=project.id,
                job_id=job.job_id,
                stage=JobStage.STANDARDIZING,
                stage_label="Padronizando para 44.1 kHz / 24-bit Estéreo",
                progress=45,
                status=ProjectStatus.PROCESSING,
                message="Convertendo áudio para PCM 24-bit estéreo e validando alinhamento de fase.",
                warnings=warnings,
                project=project,
            )

            specs, proc_warnings = await asyncio.to_thread(
                standardize_to_master_wav,
                source_path,
                master_path,
                diagnostics,
            )
            for w in proc_warnings:
                if not any(existing.code == w.code for existing in warnings):
                    warnings.append(w)

            await self._emit(
                project_id=project.id,
                job_id=job.job_id,
                stage=JobStage.ANALYZING,
                stage_label="Extraindo forma de onda, BPM e tonalidade",
                progress=75,
                status=ProjectStatus.PROCESSING,
                message=f"Áudio padronizado ({specs.num_samples:,} samples). Gerando picos e grade de batidas.",
                warnings=warnings,
                project=project,
            )

            peaks = await asyncio.to_thread(compute_waveform_peaks, master_path, 120)
            beat_grid = await asyncio.to_thread(estimate_initial_beat_grid, master_path, specs)

            peaks_path = dirs["peaks"] / "master_peaks.json"
            peaks_path.write_text(json.dumps({"peaks": peaks}), encoding="utf-8")

            await self._emit(
                project_id=project.id,
                job_id=job.job_id,
                stage=JobStage.FINALIZING,
                stage_label="Organizando sessão DAW em disco",
                progress=90,
                status=ProjectStatus.PROCESSING,
                message="Persistindo faixas, clip inicial, mixer e manifesto project.json.",
                warnings=warnings,
                project=project,
            )

            master_track_id = f"trk_{uuid.uuid4().hex[:10]}"
            master_clip = TimelineClip(
                id=f"clip_{uuid.uuid4().hex[:10]}",
                track_id=master_track_id,
                name=project.name,
                source_audio_path=str(master_path),
                start_sample=0,
                start_beat=0.0,
                duration_samples=specs.num_samples,
                offset_samples=0,
                color="#e59a3c",
            )
            master_track = Track(
                id=master_track_id,
                project_id=project.id,
                parent_track_id=None,
                name="Master Mix",
                role=TrackRole.MASTER,
                color="#e59a3c",
                order_index=0,
                is_subtrack=False,
                audio_path=str(master_path),
                sample_rate=TARGET_SAMPLE_RATE,
                bit_depth=TARGET_BIT_DEPTH,
                channels=TARGET_CHANNELS,
                num_samples=specs.num_samples,
                waveform_peaks=peaks,
                mixer=MixerChannelState(),
                clips=[master_clip],
            )

            project.master_audio_path = str(master_path)
            project.sample_rate = specs.sample_rate
            project.bit_depth = specs.bit_depth
            project.channels = specs.channels
            project.num_samples = specs.num_samples
            project.duration_seconds = specs.duration_seconds
            project.file_size_bytes = master_path.stat().st_size
            project.waveform_peaks = peaks
            project.beat_grid = beat_grid
            project.tracks = [master_track]
            project.warnings = warnings
            project.error_message = None
            project.status = ProjectStatus.READY
            await self.repository.save_project(project)

            await self._emit(
                project_id=project.id,
                job_id=job.job_id,
                stage=JobStage.COMPLETED,
                stage_label="Pronto para reprodução e separação",
                progress=100,
                status=ProjectStatus.READY,
                message=(
                    f"Projeto pronto em 44.1 kHz / 24-bit Estéreo "
                    f"({specs.duration_seconds:.2f}s · {specs.num_samples:,} samples)."
                ),
                warnings=warnings,
                project=project,
            )

        except (MissingAudioToolError, AudioProcessingError, AudioInvariantError) as exc:
            error_msg = str(exc)
            if isinstance(exc, MissingAudioToolError):
                warnings.append(
                    SystemWarning(
                        code="MISSING_TOOL_FOR_FORMAT",
                        severity=WarningSeverity.ERROR,
                        title="Ferramenta externa de áudio ausente",
                        message=error_msg,
                        suggestion="Instale o FFmpeg e envie o arquivo novamente.",
                    )
                )
            project.status = ProjectStatus.ERROR
            project.error_message = error_msg
            project.warnings = warnings
            await self.repository.save_project(project)

            await self._emit(
                project_id=project.id,
                job_id=job.job_id,
                stage=JobStage.FAILED,
                stage_label="Falha no processamento",
                progress=100,
                status=ProjectStatus.ERROR,
                message=error_msg,
                warnings=warnings,
                project=project,
            )
        except Exception as exc:
            error_msg = f"Erro inesperado ao processar áudio: {exc}"
            project.status = ProjectStatus.ERROR
            project.error_message = error_msg
            project.warnings = warnings
            await self.repository.save_project(project)

            await self._emit(
                project_id=project.id,
                job_id=job.job_id,
                stage=JobStage.FAILED,
                stage_label="Erro interno no motor de áudio",
                progress=100,
                status=ProjectStatus.ERROR,
                message=error_msg,
                warnings=warnings,
                project=project,
            )
