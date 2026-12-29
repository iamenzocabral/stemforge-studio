"""Domain models covering projects, tracks, sub-tracks, 3-stage separation, extraction undo, clips, beat grid, and mixer."""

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


class SeparationProfile(str, Enum):
    FAST = "fast"
    BALANCED = "balanced"
    MAXIMUM = "maximum"


class JobStage(str, Enum):
    QUEUED = "queued"
    VALIDATING = "validating"
    STANDARDIZING = "standardizing"
    ANALYZING = "analyzing"
    STAGE1_MACRO = "stage1_macro"
    STAGE2_SUB = "stage2_sub"
    STAGE3_TEXT = "stage3_text"
    EXTRACTING = "extracting"
    SEPARATING = "separating"
    FINALIZING = "finalizing"
    COMPLETED = "completed"
    FAILED = "failed"


class TrackRole(str, Enum):
    MASTER = "master"
    # Stage 1 — Macro Stems (6)
    VOCALS = "vocals"
    DRUMS = "drums"
    BASS = "bass"
    GUITAR = "guitar"
    PIANO = "piano"
    OTHER = "other"
    # Stage 2 — Specialized Sub-Stems
    LEAD_VOCALS = "lead_vocals"
    BACKING_VOCALS = "backing_vocals"
    KICK = "kick"
    SNARE = "snare"
    HIHAT = "hihat"
    TOMS = "toms"
    CYMBALS_PERCUSSION = "cymbals_percussion"
    DRUMS_RESIDUAL = "drums_residual"
    SUB_BASS = "sub_bass"
    MID_BASS = "mid_bass"
    # Stage 3 — Text-Guided Extracted Layers & Residuals
    SYNTH = "synth"
    LEAD_SYNTH = "lead_synth"
    PAD = "pad"
    ARPEGGIO = "arpeggio"
    STRINGS = "strings"
    BRASS = "brass"
    FX = "fx"
    PERCUSSION = "percussion"
    RESIDUAL = "residual"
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


class ExtractionRegion(BaseModel):
    """Optional sample-accurate region for localized text-guided extraction."""

    start_sample: int = Field(ge=0)
    end_sample: int = Field(gt=0)
    start_seconds: float = Field(ge=0.0)
    end_seconds: float = Field(gt=0.0)


class ExtractionBackupRecord(BaseModel):
    """Atomic undo record storing pre-extraction backup of the source/residual track."""

    extraction_id: str
    project_id: str
    source_track_id: str
    extracted_track_id: str
    prompt: str
    backup_audio_path: str
    source_previous_rms_dbfs: float = -120.0
    source_previous_peak_dbfs: float = -120.0
    source_previous_peaks: list[float] = Field(default_factory=list)
    region: Optional[ExtractionRegion] = None
    created_at: datetime = Field(default_factory=utc_now)


class DiscardedLayerRecord(BaseModel):
    """Metadata for a candidate Stage 3 layer discarded due to low energy (< -48 dBFS)."""

    prompt: str
    label: str
    rms_dbfs: float
    threshold_dbfs: float = -48.0
    reason: str


class SeparationOptions(BaseModel):
    """Configuration options controlling the 3-stage separation pipeline."""

    auto_separate: bool = True
    profile: SeparationProfile = SeparationProfile.BALANCED
    dereverb_vocals: bool = False
    deep_synth_decomposition: bool = False
    silence_threshold_dbfs: float = Field(default=-48.0, le=0.0, ge=-120.0)


class Track(BaseModel):
    """Track or hierarchical sub-track (parent_track_id != None) with full technical metadata."""

    id: str
    project_id: str
    parent_track_id: Optional[str] = None
    name: str
    role: TrackRole = TrackRole.MASTER
    stage: int = Field(default=0, ge=0, le=3)
    color: str = "#e59a3c"
    order_index: int = 0
    is_subtrack: bool = False
    is_residual: bool = False
    is_leaf: bool = True
    audio_path: Optional[str] = None
    sample_rate: int = TARGET_SAMPLE_RATE
    bit_depth: int = TARGET_BIT_DEPTH
    channels: int = TARGET_CHANNELS
    num_samples: int = 0
    rms_dbfs: float = -120.0
    peak_dbfs: float = -120.0
    model_used: Optional[str] = None
    separation_profile: Optional[SeparationProfile] = None
    dereverb_applied: bool = False
    crossover_hz: Optional[float] = None
    source_prompt: Optional[str] = None
    extraction_id: Optional[str] = None
    extraction_region: Optional[ExtractionRegion] = None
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
    separation_options: SeparationOptions = Field(default_factory=SeparationOptions)
    tracks: list[Track] = Field(default_factory=list)
    extraction_history: list[ExtractionBackupRecord] = Field(default_factory=list)
    discarded_layers: list[DiscardedLayerRecord] = Field(default_factory=list)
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
    leaf_track_count: int = 0
    separation_profile: SeparationProfile = SeparationProfile.BALANCED
    deep_synth_decomposition: bool = False
    dereverb_vocals: bool = False
    waveform_peaks: list[float] = Field(default_factory=list)
    warnings: list[SystemWarning] = Field(default_factory=list)
    error_message: Optional[str] = None

    @classmethod
    def from_project(cls, project: Project) -> "ProjectSummary":
        leaf_count = sum(1 for t in project.tracks if t.is_leaf and t.role != TrackRole.MASTER)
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
            leaf_track_count=leaf_count,
            separation_profile=project.separation_options.profile,
            deep_synth_decomposition=project.separation_options.deep_synth_decomposition,
            dereverb_vocals=project.separation_options.dereverb_vocals,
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


class SeparateRequest(BaseModel):
    profile: SeparationProfile = SeparationProfile.BALANCED
    dereverb_vocals: bool = False
    deep_synth_decomposition: bool = False
    silence_threshold_dbfs: float = Field(default=-48.0, le=0.0, ge=-120.0)


class ExtractLayerRequest(BaseModel):
    prompt: str = Field(min_length=1, max_length=200)
    label: Optional[str] = Field(default=None, max_length=80)
    source_track_id: Optional[str] = None
    start_sample: Optional[int] = Field(default=None, ge=0)
    end_sample: Optional[int] = Field(default=None, gt=0)
    start_seconds: Optional[float] = Field(default=None, ge=0.0)
    end_seconds: Optional[float] = Field(default=None, gt=0.0)
    discard_if_silent: bool = True
    silence_threshold_dbfs: float = Field(default=-48.0, le=0.0, ge=-120.0)


class AsyncJobResponse(BaseModel):
    job_id: str
    project_id: str
    status: str
    message: str
    extraction_id: Optional[str] = None


class UndoExtractionResponse(BaseModel):
    project: Project
    undone_extraction_id: str
    restored_track_id: str
    removed_track_id: str
    message: str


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
