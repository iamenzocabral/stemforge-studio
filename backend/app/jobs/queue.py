"""Asynchronous background queue for non-blocking audio ingestion, 3-stage separation, and text-guided extraction."""

from __future__ import annotations

import asyncio
import json
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Union

import soundfile as sf

from app.ai.device import release_compute_memory
from app.ai.dsp_utils import compute_level_metrics
from app.ai.pipeline import ThreeStageSeparationPipeline
from app.audio.analyzer import (
    analyze_musical_structure,
    compute_multires_peaks,
    save_peaks_pyramid,
)
from app.audio.diagnostics import inspect_system_health
from app.audio.processor import (
    AudioInvariantError,
    AudioProcessingError,
    MissingAudioToolError,
    compute_waveform_peaks,
    estimate_initial_beat_grid,
    standardize_to_master_wav,
    validate_audio_invariant,
)
from app.audio.renderer import RenderPlanParams, render_project_export
from app.config import Settings, TARGET_BIT_DEPTH, TARGET_CHANNELS, TARGET_SAMPLE_RATE
from app.db.repository import ProjectRepository
from app.jobs.ws_manager import WebSocketManager
from app.models.domain import (
    BeatGrid,
    ExportFormat,
    ExportMode,
    ExportResult,
    JobProgressEvent,
    JobStage,
    MixerChannelState,
    Project,
    ProjectStatus,
    ProjectSummary,
    SeparationOptions,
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


@dataclass
class SeparateJob:
    job_id: str
    project_id: str
    options: SeparationOptions


@dataclass
class ExtractLayerJob:
    job_id: str
    extraction_id: str
    project_id: str
    source_track_id: str
    prompt: str
    label: Optional[str] = None
    start_sample: Optional[int] = None
    end_sample: Optional[int] = None
    discard_if_silent: bool = True
    silence_threshold_dbfs: float = -48.0


@dataclass
class ExportJob:
    job_id: str
    export_id: str
    project_id: str
    mode: ExportMode
    export_format: ExportFormat
    loop_start_seconds: Optional[float] = None
    loop_end_seconds: Optional[float] = None
    global_speed_ratio: float = 1.0
    tracks_override: Optional[list[Track]] = None
    master_mixer_override: Optional[MixerChannelState] = None
    beat_grid_override: Optional[BeatGrid] = None


QueuedJob = Union[IngestJob, SeparateJob, ExtractLayerJob, ExportJob]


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
        self._queue: asyncio.Queue[Optional[QueuedJob]] = asyncio.Queue()
        self._worker_task: Optional[asyncio.Task[None]] = None
        self._latest_events: dict[str, JobProgressEvent] = {}
        self._exports: dict[str, ExportResult] = {}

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

    async def enqueue_separation(self, project: Project, options: SeparationOptions) -> str:
        job_id = f"job_{uuid.uuid4().hex[:12]}"
        project.status = ProjectStatus.PROCESSING
        project.separation_options = options
        await self.repository.save_project(project)
        await self._emit(
            project_id=project.id,
            job_id=job_id,
            stage=JobStage.QUEUED,
            stage_label="Separação em 3 estágios na fila",
            progress=10,
            status=ProjectStatus.PROCESSING,
            message=f"Preparando pipeline completo (perfil: {options.profile.value}).",
            warnings=project.warnings,
            project=project,
        )
        await self._queue.put(SeparateJob(job_id=job_id, project_id=project.id, options=options))
        return job_id

    async def enqueue_extraction(
        self,
        *,
        project: Project,
        source_track_id: str,
        prompt: str,
        label: Optional[str] = None,
        start_sample: Optional[int] = None,
        end_sample: Optional[int] = None,
        discard_if_silent: bool = True,
        silence_threshold_dbfs: float = -48.0,
    ) -> tuple[str, str]:
        job_id = f"job_{uuid.uuid4().hex[:12]}"
        extraction_id = f"ext_{uuid.uuid4().hex[:10]}"
        project.status = ProjectStatus.PROCESSING
        await self.repository.save_project(project)
        await self._emit(
            project_id=project.id,
            job_id=job_id,
            stage=JobStage.EXTRACTING,
            stage_label="Extraindo camada sob demanda (Estágio 3)",
            progress=15,
            status=ProjectStatus.PROCESSING,
            message=f"Buscando '{prompt}' com subtração exata do residual e backup de desfazer.",
            warnings=project.warnings,
            project=project,
        )
        await self._queue.put(
            ExtractLayerJob(
                job_id=job_id,
                extraction_id=extraction_id,
                project_id=project.id,
                source_track_id=source_track_id,
                prompt=prompt,
                label=label,
                start_sample=start_sample,
                end_sample=end_sample,
                discard_if_silent=discard_if_silent,
                silence_threshold_dbfs=silence_threshold_dbfs,
            )
        )
        return job_id, extraction_id

    def get_export_result(self, project_id: str, export_id: str) -> Optional[ExportResult]:
        cached = self._exports.get(export_id)
        if cached is not None and cached.project_id == project_id:
            return cached
        dirs = self.repository.ensure_project_dirs(project_id)
        meta_file = dirs["exports"] / f"{export_id}.meta.json"
        if meta_file.exists():
            res = ExportResult.model_validate_json(meta_file.read_text(encoding="utf-8"))
            self._exports[export_id] = res
            return res
        return None

    async def enqueue_export(
        self,
        *,
        project: Project,
        mode: ExportMode,
        export_format: ExportFormat,
        loop_start_seconds: Optional[float] = None,
        loop_end_seconds: Optional[float] = None,
        global_speed_ratio: float = 1.0,
        tracks_override: Optional[list[Track]] = None,
        master_mixer_override: Optional[MixerChannelState] = None,
        beat_grid_override: Optional[BeatGrid] = None,
    ) -> tuple[str, str]:
        job_id = f"job_{uuid.uuid4().hex[:12]}"
        export_id = f"exp_{uuid.uuid4().hex[:10]}"
        pending = ExportResult(
            export_id=export_id,
            project_id=project.id,
            mode=mode,
            format=export_format,
            status="queued",
            filename="",
            file_path="",
            download_url=f"/api/v1/projects/{project.id}/exports/{export_id}/download",
            media_type="application/octet-stream",
        )
        self._exports[export_id] = pending
        await self._emit(
            project_id=project.id,
            job_id=job_id,
            stage=JobStage.RENDERING,
            stage_label="Renderização de estúdio na fila",
            progress=5,
            status=ProjectStatus.READY,
            message=f"Preparando renderização ({mode.value} · {export_format.value.upper()}) com limitador -1.0 dBTP.",
            warnings=project.warnings,
            export_result=pending,
        )
        await self._queue.put(
            ExportJob(
                job_id=job_id,
                export_id=export_id,
                project_id=project.id,
                mode=mode,
                export_format=export_format,
                loop_start_seconds=loop_start_seconds,
                loop_end_seconds=loop_end_seconds,
                global_speed_ratio=global_speed_ratio,
                tracks_override=tracks_override,
                master_mixer_override=master_mixer_override,
                beat_grid_override=beat_grid_override,
            )
        )
        return job_id, export_id

    async def emit_project_refresh(self, project: Project, message: str) -> None:
        """Broadcast an immediate project update event (e.g. after undo)."""
        await self._emit(
            project_id=project.id,
            job_id=f"sync_{uuid.uuid4().hex[:8]}",
            stage=JobStage.COMPLETED,
            stage_label="Sessão atualizada",
            progress=100,
            status=project.status,
            message=message,
            warnings=project.warnings,
            project=project,
        )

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
        export_result: Optional[ExportResult] = None,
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
            export_result=export_result,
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
                if isinstance(job, IngestJob):
                    await self._process_ingest_job(job)
                elif isinstance(job, SeparateJob):
                    await self._process_separate_job(job)
                elif isinstance(job, ExtractLayerJob):
                    await self._process_extract_job(job)
                elif isinstance(job, ExportJob):
                    await self._process_export_job(job)
            except Exception:
                pass
            finally:
                self._queue.task_done()

    async def _execute_three_stage_separation(
        self,
        *,
        project: Project,
        job_id: str,
        master_path: Path,
        dirs: dict[str, Path],
        options: SeparationOptions,
        warnings: list[SystemWarning],
    ) -> None:
        pipeline = ThreeStageSeparationPipeline(settings=self.settings)
        expected_n = project.num_samples

        await self._emit(
            project_id=project.id,
            job_id=job_id,
            stage=JobStage.STAGE1_MACRO,
            stage_label=f"Estágio 1: Separação macro em 6 camadas ({options.profile.value})",
            progress=52,
            status=ProjectStatus.PROCESSING,
            message="Separando vocais, bateria, baixo, guitarra, piano e outros elementos.",
            warnings=warnings,
            project=project,
        )

        stage1_tracks, stage1_audio = await asyncio.to_thread(
            pipeline.run_stage1_macro,
            project_id=project.id,
            master_wav_path=master_path,
            stage1_dir=dirs["stems_stage1"],
            expected_num_samples=expected_n,
            profile=options.profile,
        )

        await self._emit(
            project_id=project.id,
            job_id=job_id,
            stage=JobStage.STAGE2_SUB,
            stage_label="Estágio 2: Sub-separação (vocais, bateria + resíduo, baixo 90 Hz)",
            progress=72,
            status=ProjectStatus.PROCESSING,
            message=(
                "Dividindo vocais (principal/apoio), bateria (bumbo, caixa, chimbal, tons, pratos e resíduo) "
                "e baixo em fase linear a 90 Hz."
            ),
            warnings=warnings,
            project=project,
        )

        stage2_tracks = await asyncio.to_thread(
            pipeline.run_stage2_subseparation,
            project_id=project.id,
            stage1_tracks=stage1_tracks,
            stage1_audio=stage1_audio,
            stage2_dir=dirs["stems_stage2"],
            expected_num_samples=expected_n,
            profile=options.profile,
            dereverb_vocals=options.dereverb_vocals,
        )

        stage1_audio.clear()
        release_compute_memory()

        master_tracks = [t for t in project.tracks if t.role == TrackRole.MASTER]
        project.tracks = master_tracks + stage1_tracks + stage2_tracks
        project.extraction_history = []
        project.discarded_layers = []

        if options.deep_synth_decomposition:
            await self._emit(
                project_id=project.id,
                job_id=job_id,
                stage=JobStage.STAGE3_TEXT,
                stage_label="Estágio 3: Decomposição profunda de synths e leads",
                progress=86,
                status=ProjectStatus.PROCESSING,
                message=(
                    "Executando buscas por leads melódicos, pads, arpejos e efeitos "
                    "(descartando camadas abaixo de -48 dBFS)."
                ),
                warnings=warnings,
                project=project,
            )
            other_track = next(t for t in stage1_tracks if t.role == TrackRole.OTHER)
            _, backups, discarded = await asyncio.to_thread(
                pipeline.run_stage3_deep_synth_decomposition,
                project=project,
                other_track=other_track,
                stems_stage3_dir=dirs["stems_stage3"],
                backups_dir=dirs["backups"],
                silence_threshold_dbfs=options.silence_threshold_dbfs,
            )
            project.extraction_history.extend(backups)
            project.discarded_layers.extend(discarded)

        # Audit exact sample length and 44100 Hz / 24-bit Stereo invariant on every generated track
        for trk in project.tracks:
            if trk.audio_path:
                await asyncio.to_thread(
                    validate_audio_invariant,
                    Path(trk.audio_path),
                    expected_n,
                )

        await self._run_analysis_and_multires_peaks(
            project=project,
            job_id=job_id,
            master_path=master_path,
            dirs=dirs,
            warnings=warnings,
        )
        release_compute_memory()

    async def _run_analysis_and_multires_peaks(
        self,
        *,
        project: Project,
        job_id: str,
        master_path: Path,
        dirs: dict[str, Path],
        warnings: list[SystemWarning],
    ) -> None:
        """Run automatic BPM, harmonic-only key/scale, section detection, and 3-resolution peak generation."""
        await self._emit(
            project_id=project.id,
            job_id=job_id,
            stage=JobStage.ANALYZING,
            stage_label="Analisando BPM, tonalidade harmônica, seções e picos multi-resolução",
            progress=92,
            status=ProjectStatus.PROCESSING,
            message="Mapeando grade de batidas, tonalidade sem bateria, seções e picos para zoom fluido.",
            warnings=warnings,
            project=project,
        )

        beat_grid = await asyncio.to_thread(
            analyze_musical_structure,
            master_wav_path=master_path,
            tracks=project.tracks,
            num_samples=project.num_samples,
            sample_rate=project.sample_rate,
        )
        project.beat_grid = beat_grid

        peaks_dir = dirs["peaks"]
        for trk in project.tracks:
            if not trk.audio_path or not Path(trk.audio_path).exists():
                continue
            pyramid = await asyncio.to_thread(
                compute_multires_peaks,
                Path(trk.audio_path),
                trk.id,
            )
            peak_file = await asyncio.to_thread(save_peaks_pyramid, pyramid, peaks_dir)
            trk.peaks_file_path = str(peak_file)
            trk.waveform_peaks = pyramid.overview
            if trk.role == TrackRole.MASTER:
                project.waveform_peaks = pyramid.overview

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
                progress=15,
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
                progress=32,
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

            peaks = await asyncio.to_thread(compute_waveform_peaks, master_path, 128)
            peaks_path = dirs["peaks"] / "master_peaks.json"
            peaks_path.write_text(json.dumps({"peaks": peaks}), encoding="utf-8")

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
            master_audio_data, _ = await asyncio.to_thread(
                sf.read,
                str(master_path),
                dtype="float64",
                always_2d=True,
            )
            master_rms_db, master_peak_db = compute_level_metrics(master_audio_data)
            del master_audio_data

            master_track = Track(
                id=master_track_id,
                project_id=project.id,
                parent_track_id=None,
                name="Master Mix",
                role=TrackRole.MASTER,
                stage=0,
                color="#e59a3c",
                order_index=0,
                is_subtrack=False,
                is_leaf=not project.separation_options.auto_separate,
                audio_path=str(master_path),
                sample_rate=TARGET_SAMPLE_RATE,
                bit_depth=TARGET_BIT_DEPTH,
                channels=TARGET_CHANNELS,
                num_samples=specs.num_samples,
                rms_dbfs=master_rms_db,
                peak_dbfs=master_peak_db,
                model_used="dsp:standardizer-44100-24bit",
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
            project.tracks = [master_track]
            project.warnings = warnings

            if project.separation_options.auto_separate:
                await self._execute_three_stage_separation(
                    project=project,
                    job_id=job.job_id,
                    master_path=master_path,
                    dirs=dirs,
                    options=project.separation_options,
                    warnings=warnings,
                )
            else:
                await self._run_analysis_and_multires_peaks(
                    project=project,
                    job_id=job.job_id,
                    master_path=master_path,
                    dirs=dirs,
                    warnings=warnings,
                )

            await self._emit(
                project_id=project.id,
                job_id=job.job_id,
                stage=JobStage.FINALIZING,
                stage_label="Organizando sessão DAW em disco",
                progress=96,
                status=ProjectStatus.PROCESSING,
                message="Persistindo faixas, sub-faixas, grade musical, picos e manifesto project.json.",
                warnings=warnings,
                project=project,
            )

            project.error_message = None
            project.status = ProjectStatus.READY
            await self.repository.save_project(project)

            leaf_count = sum(1 for t in project.tracks if t.is_leaf and t.role != TrackRole.MASTER)
            discarded_count = len(project.discarded_layers)
            extra_note = (
                f" · {leaf_count} camadas ativas"
                + (f" ({discarded_count} silenciosas descartadas)" if discarded_count else "")
                if leaf_count > 0
                else ""
            )

            await self._emit(
                project_id=project.id,
                job_id=job.job_id,
                stage=JobStage.COMPLETED,
                stage_label="Pronto para reprodução e remixagem",
                progress=100,
                status=ProjectStatus.READY,
                message=(
                    f"Projeto pronto em 44.1 kHz / 24-bit Estéreo "
                    f"({specs.duration_seconds:.2f}s · {specs.num_samples:,} samples{extra_note})."
                ),
                warnings=warnings,
                project=project,
            )

        except (MissingAudioToolError, AudioProcessingError, AudioInvariantError) as exc:
            await self._fail_project(project, job.job_id, warnings, exc)
        except Exception as exc:
            await self._fail_project(project, job.job_id, warnings, exc)

    async def _process_separate_job(self, job: SeparateJob) -> None:
        project = await self.repository.get_project(job.project_id)
        if project is None or not project.master_audio_path:
            return
        warnings = list(project.warnings)
        try:
            dirs = self.repository.ensure_project_dirs(project.id)
            master_path = Path(project.master_audio_path)
            await self._execute_three_stage_separation(
                project=project,
                job_id=job.job_id,
                master_path=master_path,
                dirs=dirs,
                options=job.options,
                warnings=warnings,
            )
            project.separation_options = job.options
            project.status = ProjectStatus.READY
            project.error_message = None
            await self.repository.save_project(project)

            leaf_count = sum(1 for t in project.tracks if t.is_leaf and t.role != TrackRole.MASTER)
            await self._emit(
                project_id=project.id,
                job_id=job.job_id,
                stage=JobStage.COMPLETED,
                stage_label="Separação em 3 estágios concluída",
                progress=100,
                status=ProjectStatus.READY,
                message=f"{leaf_count} camadas especializadas prontas com alinhamento exato de samples.",
                warnings=warnings,
                project=project,
            )
        except Exception as exc:
            await self._fail_project(project, job.job_id, warnings, exc)

    async def _process_extract_job(self, job: ExtractLayerJob) -> None:
        project = await self.repository.get_project(job.project_id)
        if project is None:
            return
        warnings = list(project.warnings)
        try:
            source_track = next((t for t in project.tracks if t.id == job.source_track_id), None)
            if source_track is None:
                raise AudioProcessingError(f"Faixa de origem '{job.source_track_id}' não encontrada.")

            dirs = self.repository.ensure_project_dirs(project.id)
            pipeline = ThreeStageSeparationPipeline(settings=self.settings)

            await self._emit(
                project_id=project.id,
                job_id=job.job_id,
                stage=JobStage.EXTRACTING,
                stage_label=f"Isolando '{job.prompt}' de {source_track.name}",
                progress=55,
                status=ProjectStatus.PROCESSING,
                message="Executando extração guiada por texto e subtração exata do residual.",
                warnings=warnings,
                project=project,
            )

            result = await asyncio.to_thread(
                pipeline.extract_text_guided_layer,
                project=project,
                source_track=source_track,
                prompt=job.prompt,
                stems_stage3_dir=dirs["stems_stage3"],
                backups_dir=dirs["backups"],
                label=job.label,
                start_sample=job.start_sample,
                end_sample=job.end_sample,
                discard_if_silent=job.discard_if_silent,
                silence_threshold_dbfs=job.silence_threshold_dbfs,
                create_backup=True,
                extraction_id=job.extraction_id,
            )

            if result.discarded and result.discarded_record is not None:
                project.discarded_layers.append(result.discarded_record)
                project.status = ProjectStatus.READY
                await self.repository.save_project(project)
                await self._emit(
                    project_id=project.id,
                    job_id=job.job_id,
                    stage=JobStage.COMPLETED,
                    stage_label="Camada descartada (silenciosa)",
                    progress=100,
                    status=ProjectStatus.READY,
                    message=result.discarded_record.reason,
                    warnings=warnings,
                    project=project,
                )
                return

            if result.extracted_track is not None:
                project.tracks.append(result.extracted_track)
            if result.backup_record is not None:
                project.extraction_history.append(result.backup_record)

            project.status = ProjectStatus.READY
            project.error_message = None
            await self.repository.save_project(project)

            await self._emit(
                project_id=project.id,
                job_id=job.job_id,
                stage=JobStage.COMPLETED,
                stage_label="Camada extraída e residual atualizado",
                progress=100,
                status=ProjectStatus.READY,
                message=(
                    f"Camada '{result.extracted_track.name if result.extracted_track else job.prompt}' isolada "
                    f"com backup de desfazer ({result.extraction_id})."
                ),
                warnings=warnings,
                project=project,
            )
        except Exception as exc:
            await self._fail_project(project, job.job_id, warnings, exc)

    async def _process_export_job(self, job: ExportJob) -> None:
        project = await self.repository.get_project(job.project_id)
        if project is None:
            return
        warnings = list(project.warnings)
        loop = asyncio.get_running_loop()

        # Apply any unsaved DAW session edits passed in the export request
        render_project = project.model_copy(deep=True)
        if job.tracks_override is not None:
            render_project.tracks = job.tracks_override
        if job.master_mixer_override is not None:
            render_project.master_mixer = job.master_mixer_override
        if job.beat_grid_override is not None:
            render_project.beat_grid = job.beat_grid_override

        def _thread_progress(pct: int, msg: str) -> None:
            asyncio.run_coroutine_threadsafe(
                self._emit(
                    project_id=project.id,
                    job_id=job.job_id,
                    stage=JobStage.RENDERING,
                    stage_label="Renderizando mixagem de estúdio (-1.0 dBTP)",
                    progress=min(95, max(10, pct)),
                    status=ProjectStatus.READY,
                    message=msg,
                    warnings=warnings,
                ),
                loop,
            )

        try:
            dirs = self.repository.ensure_project_dirs(project.id)
            result = await asyncio.to_thread(
                render_project_export,
                project=render_project,
                project_dirs=dirs,
                params=RenderPlanParams(
                    export_id=job.export_id,
                    mode=job.mode,
                    export_format=job.export_format,
                    loop_start_seconds=job.loop_start_seconds,
                    loop_end_seconds=job.loop_end_seconds,
                    global_speed_ratio=job.global_speed_ratio,
                ),
                settings=self.settings,
                progress_cb=_thread_progress,
            )

            self._exports[job.export_id] = result
            meta_file = dirs["exports"] / f"{job.export_id}.meta.json"
            meta_file.write_text(result.model_dump_json(indent=2), encoding="utf-8")

            await self._emit(
                project_id=project.id,
                job_id=job.job_id,
                stage=JobStage.COMPLETED,
                stage_label="Exportação concluída e pronta para download",
                progress=100,
                status=ProjectStatus.READY,
                message=(
                    f"Arquivo '{result.filename}' renderizado "
                    f"(True Peak: {result.true_peak_dbtp:.2f} dBTP · {result.duration_seconds:.2f}s)."
                ),
                warnings=warnings,
                export_result=result,
            )
        except Exception as exc:
            err_result = ExportResult(
                export_id=job.export_id,
                project_id=project.id,
                mode=job.mode,
                format=job.export_format,
                status="error",
                filename="",
                file_path="",
                download_url="",
                media_type="application/octet-stream",
                error_message=str(exc),
            )
            self._exports[job.export_id] = err_result
            await self._emit(
                project_id=project.id,
                job_id=job.job_id,
                stage=JobStage.FAILED,
                stage_label="Falha na renderização",
                progress=100,
                status=ProjectStatus.READY,
                message=str(exc),
                warnings=warnings,
                export_result=err_result,
            )

    async def _fail_project(
        self,
        project: Project,
        job_id: str,
        warnings: list[SystemWarning],
        exc: Exception,
    ) -> None:
        error_msg = str(exc) if isinstance(exc, (MissingAudioToolError, AudioProcessingError, AudioInvariantError)) else f"Erro inesperado ao processar áudio: {exc}"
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
            job_id=job_id,
            stage=JobStage.FAILED,
            stage_label="Falha no processamento",
            progress=100,
            status=ProjectStatus.ERROR,
            message=error_msg,
            warnings=warnings,
            project=project,
        )
