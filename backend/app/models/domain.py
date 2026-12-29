"""Domain models covering projects, tracks, sub-tracks, clips, beat grid, BPM, key, and mixer state."""

from __future__ import annotations

from datetime import datetime, timezone
from enum import Enum
from typing import Optional

from pydantic import BaseModel, Field

from app.config import TARGET_BIT_DEPTH, TARGET_CHANNELS, TARGET_SAMPLE_RATE


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


class ProjectStatus(str, Enum):
    QUEUED = "queued"
    PROCESSING = "processing"
    READY = "ready"
    ERROR = "error"


class JobStage(str, Enum):
    QUEUED = "queued"
    VALIDATING = "validating"
    STANDARDIZING = "standardizing"
    ANALYZING = "analyzing"
    SEPARATING = "separating"
    FINALIZING = "finalizing"
    COMPLETED = "completed"
    FAILED = "failed"


class TrackRole(str, Enum):
    MASTER = "master"
    VOCALS = "vocals"
    LEAD_VOCALS = "lead_vocals"
    BACKING_VOCALS = "backing_vocals"
    DRUMS = "drums"
    KICK = "kick"
    SNARE = "snare"
    HIHAT = "hihat"
    PERCUSSION = "percussion"
    BASS = "bass"
    OTHER = "other"
    GUITAR = "guitar"
    PIANO = "piano"
    SYNTH = "synth"
    CUSTOM = "custom"


class WarningSeverity(str, Enum):
    INFO = "info"
    WARNING = "warning"
    ERROR = "error"


class SystemWarning(BaseModel):
    code: str
    severity: WarningSeverity = WarningSeverity.WARNING
    title: str
    message: str
    suggestion: Optional[str] = None


class MixerChannelState(BaseModel):
    """Per-track or master DAW mixer channel strip configuration."""

    volume_db: float = Field(default=0.0, ge=-60.0, le=12.0)
    pan: float = Field(default=0.0, ge=-1.0, le=1.0)
    mute: bool = False
    solo: bool = False
    eq_low_db: float = Field(default=0.0, ge=-18.0, le=18.0)
    eq_mid_db: float = Field(default=0.0, ge=-18.0, le=18.0)
    eq_high_db: float = Field(default=0.0, ge=-18.0, le=18.0)
    high_pass_hz: Optional[float] = Field(default=None, ge=20.0, le=20000.0)
    low_pass_hz: Optional[float] = Field(default=None, ge=20.0, le=20000.0)
    send_reverb: float = Field(default=0.0, ge=0.0, le=1.0)
    send_delay: float = Field(default=0.0, ge=0.0, le=1.0)
    phase_invert: bool = False


class BeatMarker(BaseModel):
    """Single sample-accurate beat marker in the project beat grid."""

    index: int = Field(ge=0)
    time_seconds: float = Field(ge=0.0)
    sample_position: int = Field(ge=0)
    bar_number: int = Field(ge=1)
    beat_in_bar: int = Field(ge=1)
    is_downbeat: bool = False


class BeatGrid(BaseModel):
    """Tempo, time signature, musical key, and sample-aligned beat grid."""

    bpm: float = Field(default=120.0, gt=20.0, lt=300.0)
    bpm_confidence: float = Field(default=0.0, ge=0.0, le=1.0)
    time_signature_numerator: int = Field(default=4, ge=1, le=16)
    time_signature_denominator: int = Field(default=4, ge=1, le=16)
    musical_key: str = "C"
    musical_scale: str = "major"
    key_confidence: float = Field(default=0.0, ge=0.0, le=1.0)
    beats: list[BeatMarker] = Field(default_factory=list)


class TimelineClip(BaseModel):
    """Audio clip placed on a DAW track timeline."""

    id: str
    track_id: str
    name: str
    source_audio_path: str
    start_sample: int = Field(default=0, ge=0)
    start_beat: float = Field(default=0.0, ge=0.0)
    duration_samples: int = Field(ge=0)
    offset_samples: int = Field(default=0, ge=0)
    gain_db: float = Field(default=0.0, ge=-60.0, le=24.0)
    fade_in_samples: int = Field(default=0, ge=0)
    fade_out_samples: int = Field(default=0, ge=0)
    time_stretch_ratio: float = Field(default=1.0, gt=0.25, lt=4.0)
    pitch_semitones: float = Field(default=0.0, ge=-24.0, le=24.0)
    muted: bool = False
    color: str = "#e59a3c"


class Track(BaseModel):
    """Track or hierarchical sub-track (parent_track_id != None)."""

    id: str
    project_id: str
    parent_track_id: Optional[str] = None
    name: str
    role: TrackRole = TrackRole.MASTER
    color: str = "#e59a3c"
    order_index: int = 0
    is_subtrack: bool = False
    audio_path: Optional[str] = None
    sample_rate: int = TARGET_SAMPLE_RATE
    bit_depth: int = TARGET_BIT_DEPTH
    channels: int = TARGET_CHANNELS
    num_samples: int = 0
    waveform_peaks: list[float] = Field(default_factory=list)
    mixer: MixerChannelState = Field(default_factory=MixerChannelState)
    clips: list[TimelineClip] = Field(default_factory=list)


class Project(BaseModel):
    """Complete StemForge Studio project manifest and DAW session state."""

    id: str
    name: str
    status: ProjectStatus = ProjectStatus.QUEUED
    created_at: datetime = Field(default_factory=utc_now)
    updated_at: datetime = Field(default_factory=utc_now)
    original_filename: str
    original_format: str
    source_audio_path: str
    master_audio_path: Optional[str] = None
    sample_rate: int = TARGET_SAMPLE_RATE
    bit_depth: int = TARGET_BIT_DEPTH
    channels: int = TARGET_CHANNELS
    num_samples: int = 0
    duration_seconds: float = 0.0
    file_size_bytes: int = 0
    waveform_peaks: list[float] = Field(default_factory=list)
    beat_grid: BeatGrid = Field(default_factory=BeatGrid)
    tracks: list[Track] = Field(default_factory=list)
    master_mixer: MixerChannelState = Field(default_factory=MixerChannelState)
    warnings: list[SystemWarning] = Field(default_factory=list)
    error_message: Optional[str] = None


class ProjectSummary(BaseModel):
    """Compact summary for recent projects list on the studio home screen."""

    id: str
    name: str
    status: ProjectStatus
    created_at: datetime
    updated_at: datetime
    original_filename: str
    original_format: str
    sample_rate: int
    bit_depth: int
    channels: int
    num_samples: int
    duration_seconds: float
    file_size_bytes: int
    bpm: float
    musical_key: str
    musical_scale: str
    track_count: int
    waveform_peaks: list[float] = Field(default_factory=list)
    warnings: list[SystemWarning] = Field(default_factory=list)
    error_message: Optional[str] = None

    @classmethod
    def from_project(cls, project: Project) -> "ProjectSummary":
        return cls(
            id=project.id,
            name=project.name,
            status=project.status,
            created_at=project.created_at,
            updated_at=project.updated_at,
            original_filename=project.original_filename,
            original_format=project.original_format,
            sample_rate=project.sample_rate,
            bit_depth=project.bit_depth,
            channels=project.channels,
            num_samples=project.num_samples,
            duration_seconds=project.duration_seconds,
            file_size_bytes=project.file_size_bytes,
            bpm=project.beat_grid.bpm,
            musical_key=project.beat_grid.musical_key,
            musical_scale=project.beat_grid.musical_scale,
            track_count=len(project.tracks),
            waveform_peaks=project.waveform_peaks,
            warnings=project.warnings,
            error_message=project.error_message,
        )


class SystemHealth(BaseModel):
    """Runtime diagnostics for external audio tools and AI acceleration."""

    status: str = "ok"
    ffmpeg_available: bool
    ffprobe_available: bool
    ffmpeg_path: Optional[str] = None
    ffprobe_path: Optional[str] = None
    compute_device: str
    compute_device_label: str
    mock_ai_mode: bool
    supported_formats: list[str]
    warnings: list[SystemWarning] = Field(default_factory=list)


class UploadResponse(BaseModel):
    project: Project
    job_id: str
    warnings: list[SystemWarning] = Field(default_factory=list)


class JobProgressEvent(BaseModel):
    """Real-time event pushed over WebSocket channels."""

    type: str = "job_progress"
    project_id: str
    job_id: str
    stage: JobStage
    stage_label: str
    progress: int = Field(ge=0, le=100)
    status: ProjectStatus
    message: str
    warnings: list[SystemWarning] = Field(default_factory=list)
    project: Optional[ProjectSummary] = None
    timestamp: datetime = Field(default_factory=utc_now)
