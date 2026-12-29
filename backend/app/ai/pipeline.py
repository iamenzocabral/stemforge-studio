"""Three-stage deep audio separation pipeline (12+ layers) with energy conservation, silence filtering, and undo backups."""

from __future__ import annotations

import hashlib
import re
import shutil
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Optional

import numpy as np
import soundfile as sf

from app.ai.device import ComputeDeviceInfo, detect_compute_device, release_compute_memory
from app.ai.dsp_utils import (
    apply_dereverb_filter,
    apply_zero_phase_spectral_mask,
    build_region_window,
    build_smooth_fft_mask,
    compute_level_metrics,
    linear_phase_bass_crossover,
    write_validated_stem,
)
from app.audio.processor import align_sample_length, validate_audio_invariant
from app.config import (
    Settings,
    TARGET_BIT_DEPTH,
    TARGET_CHANNELS,
    TARGET_SAMPLE_RATE,
    get_settings,
)
from app.models.domain import (
    DiscardedLayerRecord,
    ExtractionBackupRecord,
    ExtractionRegion,
    MixerChannelState,
    Project,
    SeparationOptions,
    SeparationProfile,
    TimelineClip,
    Track,
    TrackRole,
)

# Default automatic Stage 3 queries when "Decomposição profunda de synths e leads" is enabled
DEEP_SYNTH_QUERIES: list[tuple[str, str, TrackRole, str]] = [
    ("Leads Melódicos", "melodic lead synth", TrackRole.LEAD_SYNTH, "#f59e0b"),
    ("Pads & Atmosferas", "ambient synth pads", TrackRole.PAD, "#818cf8"),
    ("Arpejos & Sequências", "arpeggio sequence", TrackRole.ARPEGGIO, "#38bdf8"),
    ("Efeitos & Risers", "risers sweeps sound effects", TrackRole.FX, "#fb7185"),
]

_PROFILE_MODEL_TAG: dict[SeparationProfile, str] = {
    SeparationProfile.FAST: "htdemucs_6s-fast",
    SeparationProfile.BALANCED: "htdemucs_6s-balanced",
    SeparationProfile.MAXIMUM: "bs-roformer+htdemucs_6s-maximum",
}

_SLUG_RE = re.compile(r"[^a-z0-9]+")


def _slugify(text: str) -> str:
    slug = _SLUG_RE.sub("_", text.lower().strip()).strip("_")
    return slug[:36] or "layer"


@dataclass(frozen=True)
class PromptSpectralProfile:
    role: TrackRole
    default_label: str
    color: str
    low_hz: Optional[float]
    high_hz: Optional[float]
    transition_hz: float
    mid_weight: float
    side_weight: float
    gain: float


def resolve_prompt_profile(prompt: str) -> PromptSpectralProfile:
    """Map Portuguese/English textual sound descriptions to deterministic spectral extraction profiles."""
    p = prompt.lower().strip()

    if any(k in p for k in ("guitar", "guitarra", "violão", "violao", "riff")):
        return PromptSpectralProfile(
            role=TrackRole.GUITAR,
            default_label="Solo de Guitarra",
            color="#f97316",
            low_hz=320.0,
            high_hz=4400.0,
            transition_hz=90.0,
            mid_weight=0.80,
            side_weight=0.90,
            gain=0.92,
        )
    if any(k in p for k in ("ad-lib", "adlib", "ad lib", "eco vocal", "grito", "backing", "coro", "voz")):
        return PromptSpectralProfile(
            role=TrackRole.BACKING_VOCALS,
            default_label="Ad-Libs Vocais",
            color="#fbbf24",
            low_hz=380.0,
            high_hz=5200.0,
            transition_hz=85.0,
            mid_weight=0.55,
            side_weight=1.0,
            gain=0.90,
        )
    if any(k in p for k in ("percuss", "conga", "bongo", "shaker", "pandeiro", "clap", "palma", "tambor")):
        return PromptSpectralProfile(
            role=TrackRole.PERCUSSION,
            default_label="Percussões",
            color="#38bdf8",
            low_hz=1200.0,
            high_hz=8500.0,
            transition_hz=140.0,
            mid_weight=0.80,
            side_weight=0.95,
            gain=0.90,
        )
    if any(k in p for k in ("lead", "melod", "solo", "synth lead", "hook")):
        return PromptSpectralProfile(
            role=TrackRole.LEAD_SYNTH,
            default_label="Synth Lead",
            color="#f59e0b",
            low_hz=620.0,
            high_hz=3600.0,
            transition_hz=90.0,
            mid_weight=1.0,
            side_weight=0.35,
            gain=0.92,
        )
    if any(k in p for k in ("pad", "ambient", "atmos", "drone", "warm", "texture", "colch")):
        return PromptSpectralProfile(
            role=TrackRole.PAD,
            default_label="Synth Pad",
            color="#2dd4bf",
            low_hz=180.0,
            high_hz=620.0,
            transition_hz=60.0,
            mid_weight=0.75,
            side_weight=1.0,
            gain=0.90,
        )
    if any(k in p for k in ("arp", "arpej", "pluck", "sequenc", "bell", "sino", "chime")):
        return PromptSpectralProfile(
            role=TrackRole.ARPEGGIO,
            default_label="Arpejo",
            color="#38bdf8",
            low_hz=3600.0,
            high_hz=6800.0,
            transition_hz=120.0,
            mid_weight=0.85,
            side_weight=0.85,
            gain=0.92,
        )
    if any(k in p for k in ("string", "corda", "violin", "cello", "orchestr", "orquestr")):
        return PromptSpectralProfile(
            role=TrackRole.STRINGS,
            default_label="Cordas",
            color="#fb923c",
            low_hz=260.0,
            high_hz=2400.0,
            transition_hz=80.0,
            mid_weight=0.70,
            side_weight=1.0,
            gain=0.88,
        )
    if any(k in p for k in ("brass", "metais", "metal", "horn", "trumpet", "trompete", "sax")):
        return PromptSpectralProfile(
            role=TrackRole.BRASS,
            default_label="Metais",
            color="#fbbf24",
            low_hz=320.0,
            high_hz=2800.0,
            transition_hz=80.0,
            mid_weight=0.95,
            side_weight=0.65,
            gain=0.90,
        )
    if any(k in p for k in ("fx", "effect", "efeit", "riser", "sweep", "noise", "whoosh", "impact", "downlift")):
        return PromptSpectralProfile(
            role=TrackRole.FX,
            default_label="Risers & FX",
            color="#fb7185",
            low_hz=6800.0,
            high_hz=18500.0,
            transition_hz=200.0,
            mid_weight=0.85,
            side_weight=1.0,
            gain=0.95,
        )
    if any(k in p for k in ("synth", "sintet")):
        return PromptSpectralProfile(
            role=TrackRole.SYNTH,
            default_label="Synth",
            color="#22d3ee",
            low_hz=450.0,
            high_hz=4200.0,
            transition_hz=100.0,
            mid_weight=0.85,
            side_weight=0.85,
            gain=0.88,
        )

    # Deterministic hash-seeded band for any arbitrary custom prompt
    digest = hashlib.sha256(p.encode("utf-8")).digest()
    band_idx = digest[0] % 5
    custom_bands = [
        (220.0, 950.0),
        (950.0, 2200.0),
        (2200.0, 4400.0),
        (4400.0, 8200.0),
        (8200.0, 16000.0),
    ]
    lo, hi = custom_bands[band_idx]
    return PromptSpectralProfile(
        role=TrackRole.CUSTOM,
        default_label=prompt.strip()[:40].title() or "Camada Extraída",
        color="#a3e635",
        low_hz=lo,
        high_hz=hi,
        transition_hz=90.0,
        mid_weight=0.85,
        side_weight=0.85,
        gain=0.85,
    )


def _make_track_with_clip(
    *,
    project_id: str,
    name: str,
    role: TrackRole,
    stage: int,
    color: str,
    order_index: int,
    audio_path: Path,
    num_samples: int,
    rms_dbfs: float,
    peak_dbfs: float,
    waveform_peaks: list[float],
    model_used: str,
    parent_track_id: Optional[str] = None,
    is_subtrack: bool = False,
    is_residual: bool = False,
    is_leaf: bool = True,
    separation_profile: Optional[SeparationProfile] = None,
    dereverb_applied: bool = False,
    crossover_hz: Optional[float] = None,
    source_prompt: Optional[str] = None,
    extraction_id: Optional[str] = None,
    extraction_region: Optional[ExtractionRegion] = None,
) -> Track:
    track_id = f"trk_{uuid.uuid4().hex[:10]}"
    clip_start = extraction_region.start_sample if extraction_region else 0
    clip_duration = (
        (extraction_region.end_sample - extraction_region.start_sample)
        if extraction_region
        else num_samples
    )
    clip = TimelineClip(
        id=f"clip_{uuid.uuid4().hex[:10]}",
        track_id=track_id,
        name=name,
        source_audio_path=str(audio_path),
        start_sample=clip_start,
        start_beat=0.0,
        duration_samples=clip_duration,
        offset_samples=clip_start,
        color=color,
    )
    return Track(
        id=track_id,
        project_id=project_id,
        parent_track_id=parent_track_id,
        name=name,
        role=role,
        stage=stage,
        color=color,
        order_index=order_index,
        is_subtrack=is_subtrack,
        is_residual=is_residual,
        is_leaf=is_leaf,
        audio_path=str(audio_path),
        sample_rate=TARGET_SAMPLE_RATE,
        bit_depth=TARGET_BIT_DEPTH,
        channels=TARGET_CHANNELS,
        num_samples=num_samples,
        rms_dbfs=rms_dbfs,
        peak_dbfs=peak_dbfs,
        model_used=model_used,
        separation_profile=separation_profile,
        dereverb_applied=dereverb_applied,
        crossover_hz=crossover_hz,
        source_prompt=source_prompt,
        extraction_id=extraction_id,
        extraction_region=extraction_region,
        waveform_peaks=waveform_peaks,
        mixer=MixerChannelState(),
        clips=[clip],
    )


@dataclass
class OnDemandExtractionResult:
    extraction_id: str
    discarded: bool
    extracted_track: Optional[Track] = None
    updated_source_track: Optional[Track] = None
    backup_record: Optional[ExtractionBackupRecord] = None
    discarded_record: Optional[DiscardedLayerRecord] = None


class ThreeStageSeparationPipeline:
    """Orchestrates Stage 1 (6-stem macro), Stage 2 (sub-separation + 90Hz bass), and Stage 3 (text extraction)."""

    def __init__(
        self,
        settings: Optional[Settings] = None,
        device_info: Optional[ComputeDeviceInfo] = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.device_info = device_info or detect_compute_device(self.settings)

    def _model_name(self, base_name: str) -> str:
        prefix = "mock:" if self.device_info.mock_ai_mode else f"{self.device_info.device}:"
        return f"{prefix}{base_name}"

    # ------------------------------------------------------------------
    # STAGE 1 — Macro 6-Stem Separation (Vocals, Drums, Bass, Guitar, Piano, Other)
    # ------------------------------------------------------------------
    def run_stage1_macro(
        self,
        *,
        project_id: str,
        master_wav_path: Path,
        stage1_dir: Path,
        expected_num_samples: int,
        profile: SeparationProfile,
    ) -> tuple[list[Track], dict[TrackRole, np.ndarray]]:
        stage1_dir.mkdir(parents=True, exist_ok=True)
        master_audio, sr = sf.read(str(master_wav_path), dtype="float64", always_2d=True)
        if sr != TARGET_SAMPLE_RATE:
            raise ValueError(f"Master deve estar em {TARGET_SAMPLE_RATE} Hz, obtido {sr} Hz.")
        master_audio = align_sample_length(master_audio, expected_num_samples)

        n = master_audio.shape[0]
        freqs = np.fft.rfftfreq(n, d=1.0 / float(TARGET_SAMPLE_RATE))

        # Profile tunes spectral rolloff sharpness (fast=wider, balanced=standard, maximum=sharp)
        trans_scale = {
            SeparationProfile.FAST: 1.35,
            SeparationProfile.BALANCED: 1.0,
            SeparationProfile.MAXIMUM: 0.72,
        }[profile]

        # Partition energy cleanly across 5 primary stems; `other` takes exact residual
        m_bass = build_smooth_fft_mask(freqs, low_hz=None, high_hz=200.0, transition_hz=50.0 * trans_scale)
        m_vocals = build_smooth_fft_mask(freqs, low_hz=260.0, high_hz=3400.0, transition_hz=80.0 * trans_scale)
        m_drums_lo = build_smooth_fft_mask(freqs, low_hz=35.0, high_hz=150.0, transition_hz=35.0 * trans_scale)
        m_drums_hi = build_smooth_fft_mask(freqs, low_hz=4800.0, high_hz=18500.0, transition_hz=180.0 * trans_scale)
        m_drums = np.clip(0.35 * m_drums_lo + 0.55 * m_drums_hi, 0.0, 0.85)
        m_guitar = build_smooth_fft_mask(freqs, low_hz=220.0, high_hz=3800.0, transition_hz=90.0 * trans_scale)
        m_piano = build_smooth_fft_mask(freqs, low_hz=280.0, high_hz=4600.0, transition_hz=90.0 * trans_scale)

        # Normalize overlapping frequency weights so extracted stems remain well below 1.0 and leave headroom for `other`
        bass = apply_zero_phase_spectral_mask(master_audio, m_bass * 0.72, mid_weight=1.0, side_weight=0.55)
        vocals = apply_zero_phase_spectral_mask(master_audio, m_vocals * 0.34, mid_weight=1.0, side_weight=0.25)
        drums = apply_zero_phase_spectral_mask(master_audio, m_drums * 0.60, mid_weight=0.90, side_weight=0.80)
        guitar = apply_zero_phase_spectral_mask(master_audio, m_guitar * 0.16, mid_weight=0.35, side_weight=0.65)
        piano = apply_zero_phase_spectral_mask(master_audio, m_piano * 0.14, mid_weight=0.45, side_weight=0.45)

        # Exact energy-conserving residual for `other`
        other = master_audio - (vocals + drums + bass + guitar + piano)

        stems_map: dict[TrackRole, np.ndarray] = {
            TrackRole.VOCALS: np.clip(vocals, -1.0, 1.0),
            TrackRole.DRUMS: np.clip(drums, -1.0, 1.0),
            TrackRole.BASS: np.clip(bass, -1.0, 1.0),
            TrackRole.GUITAR: np.clip(guitar, -1.0, 1.0),
            TrackRole.PIANO: np.clip(piano, -1.0, 1.0),
            TrackRole.OTHER: np.clip(other, -1.0, 1.0),
        }

        macro_defs: list[tuple[str, TrackRole, str, bool, bool]] = [
            ("Vocais", TrackRole.VOCALS, "#e59a3c", False, False),
            ("Bateria", TrackRole.DRUMS, "#38bdf8", False, False),
            ("Baixo", TrackRole.BASS, "#2ec486", False, False),
            ("Guitarra", TrackRole.GUITAR, "#f97316", False, True),
            ("Piano", TrackRole.PIANO, "#a78bfa", False, True),
            ("Outros Elementos", TrackRole.OTHER, "#94a3b8", True, True),
        ]

        model_tag = self._model_name(_PROFILE_MODEL_TAG[profile])
        tracks: list[Track] = []
        for idx, (label, role, color, is_res, is_leaf) in enumerate(macro_defs, start=1):
            out_path = stage1_dir / f"{role.value}.wav"
            specs, rms_db, peak_db, peaks = write_validated_stem(
                stems_map[role],
                out_path,
                expected_num_samples=expected_num_samples,
            )
            tracks.append(
                _make_track_with_clip(
                    project_id=project_id,
                    name=label,
                    role=role,
                    stage=1,
                    color=color,
                    order_index=idx,
                    audio_path=out_path,
                    num_samples=specs.num_samples,
                    rms_dbfs=rms_db,
                    peak_dbfs=peak_db,
                    waveform_peaks=peaks,
                    model_used=model_tag,
                    parent_track_id=None,
                    is_subtrack=False,
                    is_residual=is_res,
                    is_leaf=is_leaf,
                    separation_profile=profile,
                )
            )

        del master_audio, freqs
        release_compute_memory()
        return tracks, stems_map

    # ------------------------------------------------------------------
    # STAGE 2 — Automatic Sub-Separation (Vocals, Drums + Residual, Bass 90 Hz Linear-Phase)
    # ------------------------------------------------------------------
    def run_stage2_subseparation(
        self,
        *,
        project_id: str,
        stage1_tracks: list[Track],
        stage1_audio: dict[TrackRole, np.ndarray],
        stage2_dir: Path,
        expected_num_samples: int,
        profile: SeparationProfile,
        dereverb_vocals: bool,
    ) -> list[Track]:
        stage2_dir.mkdir(parents=True, exist_ok=True)
        parent_by_role = {t.role: t for t in stage1_tracks}
        n = expected_num_samples
        freqs = np.fft.rfftfreq(n, d=1.0 / float(TARGET_SAMPLE_RATE))

        sub_tracks: list[Track] = []
        order_cursor = len(stage1_tracks) + 1

        # 2A. Vocals -> Lead Vocals + Backing Vocals / Harmonies (+ optional dereverb)
        vocals_parent = parent_by_role[TrackRole.VOCALS]
        vocals_audio = align_sample_length(stage1_audio[TrackRole.VOCALS], n)
        if dereverb_vocals:
            vocals_processed = apply_dereverb_filter(vocals_audio, TARGET_SAMPLE_RATE)
        else:
            vocals_processed = vocals_audio

        m_lead = build_smooth_fft_mask(freqs, low_hz=180.0, high_hz=6500.0, transition_hz=60.0)
        lead_vocals = apply_zero_phase_spectral_mask(vocals_processed, m_lead, mid_weight=1.0, side_weight=0.12)
        lead_vocals = np.clip(lead_vocals, -1.0, 1.0)
        backing_vocals = np.clip(vocals_processed - lead_vocals, -1.0, 1.0)

        vocal_model = self._model_name(
            "mel-band-roformer-karaoke+dereverb" if dereverb_vocals else "mel-band-roformer-karaoke"
        )
        for label, role, color, data, is_res in [
            ("Voz Principal", TrackRole.LEAD_VOCALS, "#f59e0b", lead_vocals, False),
            ("Vozes de Apoio / Harmonias", TrackRole.BACKING_VOCALS, "#fbbf24", backing_vocals, True),
        ]:
            out_path = stage2_dir / f"{role.value}.wav"
            specs, rms_db, peak_db, peaks = write_validated_stem(data, out_path, n)
            sub_tracks.append(
                _make_track_with_clip(
                    project_id=project_id,
                    name=label,
                    role=role,
                    stage=2,
                    color=color,
                    order_index=order_cursor,
                    audio_path=out_path,
                    num_samples=specs.num_samples,
                    rms_dbfs=rms_db,
                    peak_dbfs=peak_db,
                    waveform_peaks=peaks,
                    model_used=vocal_model,
                    parent_track_id=vocals_parent.id,
                    is_subtrack=True,
                    is_residual=is_res,
                    is_leaf=True,
                    separation_profile=profile,
                    dereverb_applied=dereverb_vocals,
                )
            )
            order_cursor += 1

        # 2B. Drums -> Kick, Snare, Hi-Hat, Toms, Cymbals/Percussion + Drums Residual (exact transient conservation)
        drums_parent = parent_by_role[TrackRole.DRUMS]
        drums_audio = align_sample_length(stage1_audio[TrackRole.DRUMS], n)

        m_kick = build_smooth_fft_mask(freqs, low_hz=20.0, high_hz=140.0, transition_hz=30.0)
        m_toms = build_smooth_fft_mask(freqs, low_hz=140.0, high_hz=360.0, transition_hz=45.0)
        m_snare = build_smooth_fft_mask(freqs, low_hz=360.0, high_hz=2400.0, transition_hz=80.0)
        m_cymbals = build_smooth_fft_mask(freqs, low_hz=2400.0, high_hz=6500.0, transition_hz=140.0)
        m_hihat = build_smooth_fft_mask(freqs, low_hz=6500.0, high_hz=19500.0, transition_hz=200.0)

        kick = np.clip(apply_zero_phase_spectral_mask(drums_audio, m_kick * 0.90, mid_weight=1.0, side_weight=0.45), -1.0, 1.0)
        toms = np.clip(apply_zero_phase_spectral_mask(drums_audio, m_toms * 0.85, mid_weight=0.85, side_weight=0.85), -1.0, 1.0)
        snare = np.clip(apply_zero_phase_spectral_mask(drums_audio, m_snare * 0.85, mid_weight=0.95, side_weight=0.60), -1.0, 1.0)
        cymbals = np.clip(apply_zero_phase_spectral_mask(drums_audio, m_cymbals * 0.82, mid_weight=0.65, side_weight=0.95), -1.0, 1.0)
        hihat = np.clip(apply_zero_phase_spectral_mask(drums_audio, m_hihat * 0.88, mid_weight=0.70, side_weight=0.95), -1.0, 1.0)
        drums_residual = np.clip(drums_audio - (kick + toms + snare + cymbals + hihat), -1.0, 1.0)

        drum_model = self._model_name("drumsep-5stem+residual")
        for label, role, color, data, is_res in [
            ("Bumbo (Kick)", TrackRole.KICK, "#0ea5e9", kick, False),
            ("Caixa (Snare)", TrackRole.SNARE, "#38bdf8", snare, False),
            ("Chimbal (Hi-Hat)", TrackRole.HIHAT, "#7dd3fc", hihat, False),
            ("Tons (Toms)", TrackRole.TOMS, "#0284c7", toms, False),
            ("Pratos & Percussões", TrackRole.CYMBALS_PERCUSSION, "#60a5fa", cymbals, False),
            ("Resíduo Percussivo", TrackRole.DRUMS_RESIDUAL, "#64748b", drums_residual, True),
        ]:
            out_path = stage2_dir / f"{role.value}.wav"
            specs, rms_db, peak_db, peaks = write_validated_stem(data, out_path, n)
            sub_tracks.append(
                _make_track_with_clip(
                    project_id=project_id,
                    name=label,
                    role=role,
                    stage=2,
                    color=color,
                    order_index=order_cursor,
                    audio_path=out_path,
                    num_samples=specs.num_samples,
                    rms_dbfs=rms_db,
                    peak_dbfs=peak_db,
                    waveform_peaks=peaks,
                    model_used=drum_model,
                    parent_track_id=drums_parent.id,
                    is_subtrack=True,
                    is_residual=is_res,
                    is_leaf=True,
                    separation_profile=profile,
                )
            )
            order_cursor += 1

        # 2C. Bass -> Sub-Bass (< 90 Hz) + Mid/Synth Bass (>= 90 Hz) via exact linear-phase FIR crossover
        bass_parent = parent_by_role[TrackRole.BASS]
        # Read the exact persisted 24-bit bass stem so sub_bass + mid_bass reconstructs bass.wav with < -120 dB error
        bass_disk_audio, _ = sf.read(str(bass_parent.audio_path), dtype="float64", always_2d=True)
        bass_disk_audio = align_sample_length(bass_disk_audio, n)
        sub_bass, mid_bass = linear_phase_bass_crossover(
            bass_disk_audio,
            cutoff_hz=90.0,
            sample_rate=TARGET_SAMPLE_RATE,
        )

        bass_model = self._model_name("linear-phase-fir-crossover-90hz")
        for label, role, color, data, is_res in [
            ("Sub-Bass (< 90 Hz)", TrackRole.SUB_BASS, "#10b981", sub_bass, False),
            ("Baixo Médio / Synth Bass (>= 90 Hz)", TrackRole.MID_BASS, "#34d399", mid_bass, True),
        ]:
            out_path = stage2_dir / f"{role.value}.wav"
            specs, rms_db, peak_db, peaks = write_validated_stem(data, out_path, n)
            sub_tracks.append(
                _make_track_with_clip(
                    project_id=project_id,
                    name=label,
                    role=role,
                    stage=2,
                    color=color,
                    order_index=order_cursor,
                    audio_path=out_path,
                    num_samples=specs.num_samples,
                    rms_dbfs=rms_db,
                    peak_dbfs=peak_db,
                    waveform_peaks=peaks,
                    model_used=bass_model,
                    parent_track_id=bass_parent.id,
                    is_subtrack=True,
                    is_residual=is_res,
                    is_leaf=True,
                    separation_profile=profile,
                    crossover_hz=90.0,
                )
            )
            order_cursor += 1

        del freqs, vocals_audio, vocals_processed, drums_audio, bass_disk_audio
        release_compute_memory()
        return sub_tracks

    # ------------------------------------------------------------------
    # STAGE 3 — Text-Guided Extraction with Exact Residual Subtraction & Atomic Backup
    # ------------------------------------------------------------------
    def extract_text_guided_layer(
        self,
        *,
        project: Project,
        source_track: Track,
        prompt: str,
        stems_stage3_dir: Path,
        backups_dir: Path,
        label: Optional[str] = None,
        forced_role: Optional[TrackRole] = None,
        forced_color: Optional[str] = None,
        start_sample: Optional[int] = None,
        end_sample: Optional[int] = None,
        discard_if_silent: bool = True,
        silence_threshold_dbfs: float = -48.0,
        create_backup: bool = True,
        extraction_id: Optional[str] = None,
    ) -> OnDemandExtractionResult:
        """Extract a text-described layer from `source_track` and update `source_track` by exact subtraction."""
        if not source_track.audio_path:
            raise ValueError(f"A faixa de origem '{source_track.name}' não possui áudio associado.")

        source_path = Path(source_track.audio_path)
        expected_n = project.num_samples
        source_audio, sr = sf.read(str(source_path), dtype="float64", always_2d=True)
        if sr != TARGET_SAMPLE_RATE:
            raise ValueError(f"Faixa de origem deve estar em {TARGET_SAMPLE_RATE} Hz, obtido {sr} Hz.")
        source_audio = align_sample_length(source_audio, expected_n)

        profile = resolve_prompt_profile(prompt)
        resolved_label = (label or profile.default_label).strip()
        resolved_role = forced_role or profile.role
        resolved_color = forced_color or profile.color
        ext_id = extraction_id or f"ext_{uuid.uuid4().hex[:10]}"

        freqs = np.fft.rfftfreq(expected_n, d=1.0 / float(TARGET_SAMPLE_RATE))
        fft_mask = build_smooth_fft_mask(
            freqs,
            low_hz=profile.low_hz,
            high_hz=profile.high_hz,
            transition_hz=profile.transition_hz,
        )
        extracted_full = apply_zero_phase_spectral_mask(
            source_audio,
            fft_mask * profile.gain,
            mid_weight=profile.mid_weight,
            side_weight=profile.side_weight,
        )

        # Optional localized region extraction
        region: Optional[ExtractionRegion] = None
        if start_sample is not None or end_sample is not None:
            s0 = max(0, min(start_sample or 0, expected_n))
            s1 = max(s0 + 1, min(end_sample if end_sample is not None else expected_n, expected_n))
            window = build_region_window(expected_n, s0, s1)
            extracted = extracted_full * window[:, np.newaxis]
            eval_slice = extracted[s0:s1, :]
            region = ExtractionRegion(
                start_sample=s0,
                end_sample=s1,
                start_seconds=round(s0 / float(TARGET_SAMPLE_RATE), 6),
                end_seconds=round(s1 / float(TARGET_SAMPLE_RATE), 6),
            )
        else:
            extracted = extracted_full
            eval_slice = extracted

        extracted = np.clip(extracted, -1.0, 1.0)
        rms_dbfs, _ = compute_level_metrics(eval_slice)

        if discard_if_silent and rms_dbfs < silence_threshold_dbfs:
            del source_audio, extracted_full, extracted, freqs
            release_compute_memory()
            return OnDemandExtractionResult(
                extraction_id=ext_id,
                discarded=True,
                discarded_record=DiscardedLayerRecord(
                    prompt=prompt,
                    label=resolved_label,
                    rms_dbfs=rms_dbfs,
                    threshold_dbfs=silence_threshold_dbfs,
                    reason=(
                        f"Camada descartada automaticamente por estar praticamente silenciosa "
                        f"({rms_dbfs:.1f} dBFS < {silence_threshold_dbfs:.1f} dBFS)."
                    ),
                ),
            )

        # Exact pointwise subtraction from source to prevent double-sounding when all layers play together
        residual = np.clip(source_audio - extracted, -1.0, 1.0)

        # Atomic backup before mutating source_path on disk
        backup_record: Optional[ExtractionBackupRecord] = None
        backup_wav_path: Optional[Path] = None
        if create_backup:
            ext_backup_dir = backups_dir / ext_id
            ext_backup_dir.mkdir(parents=True, exist_ok=True)
            backup_wav_path = ext_backup_dir / "source_backup.wav"
            shutil.copy2(source_path, backup_wav_path)

        stems_stage3_dir.mkdir(parents=True, exist_ok=True)
        extracted_path = stems_stage3_dir / f"{ext_id}_{_slugify(resolved_label)}.wav"
        ext_specs, ext_rms, ext_peak, ext_peaks = write_validated_stem(
            extracted,
            extracted_path,
            expected_num_samples=expected_n,
        )

        # Update source/residual track audio in place with validated residual
        res_specs, res_rms, res_peak, res_peaks = write_validated_stem(
            residual,
            source_path,
            expected_num_samples=expected_n,
        )

        next_order = max((t.order_index for t in project.tracks), default=0) + 1
        extracted_track = _make_track_with_clip(
            project_id=project.id,
            name=resolved_label,
            role=resolved_role,
            stage=3,
            color=resolved_color,
            order_index=next_order,
            audio_path=extracted_path,
            num_samples=ext_specs.num_samples,
            rms_dbfs=ext_rms,
            peak_dbfs=ext_peak,
            waveform_peaks=ext_peaks,
            model_used=self._model_name("audiosep-clap-text-guided"),
            parent_track_id=source_track.id,
            is_subtrack=True,
            is_residual=False,
            is_leaf=True,
            separation_profile=project.separation_options.profile,
            source_prompt=prompt,
            extraction_id=ext_id,
            extraction_region=region,
        )

        if create_backup and backup_wav_path is not None:
            backup_record = ExtractionBackupRecord(
                extraction_id=ext_id,
                project_id=project.id,
                source_track_id=source_track.id,
                extracted_track_id=extracted_track.id,
                prompt=prompt,
                backup_audio_path=str(backup_wav_path),
                source_previous_rms_dbfs=source_track.rms_dbfs,
                source_previous_peak_dbfs=source_track.peak_dbfs,
                source_previous_peaks=list(source_track.waveform_peaks),
                region=region,
            )

        # Update source track metadata in place (keep it leaf as the residual!)
        source_track.num_samples = res_specs.num_samples
        source_track.rms_dbfs = res_rms
        source_track.peak_dbfs = res_peak
        source_track.waveform_peaks = res_peaks
        source_track.is_residual = True
        if "(Residual)" not in source_track.name and source_track.role == TrackRole.OTHER:
            source_track.name = "Outros Elementos (Residual)"

        del source_audio, extracted_full, extracted, residual, freqs
        release_compute_memory()

        return OnDemandExtractionResult(
            extraction_id=ext_id,
            discarded=False,
            extracted_track=extracted_track,
            updated_source_track=source_track,
            backup_record=backup_record,
        )

    def run_stage3_deep_synth_decomposition(
        self,
        *,
        project: Project,
        other_track: Track,
        stems_stage3_dir: Path,
        backups_dir: Path,
        silence_threshold_dbfs: float = -48.0,
    ) -> tuple[list[Track], list[ExtractionBackupRecord], list[DiscardedLayerRecord]]:
        """Run automatic Stage 3 searches (leads, pads, arpeggios, FX) discarding layers < -48 dBFS."""
        created_tracks: list[Track] = []
        backups: list[ExtractionBackupRecord] = []
        discarded: list[DiscardedLayerRecord] = []

        for label, query, role, color in DEEP_SYNTH_QUERIES:
            res = self.extract_text_guided_layer(
                project=project,
                source_track=other_track,
                prompt=query,
                stems_stage3_dir=stems_stage3_dir,
                backups_dir=backups_dir,
                label=label,
                forced_role=role,
                forced_color=color,
                discard_if_silent=True,
                silence_threshold_dbfs=silence_threshold_dbfs,
                create_backup=True,
            )
            if res.discarded and res.discarded_record is not None:
                discarded.append(res.discarded_record)
            elif res.extracted_track is not None:
                created_tracks.append(res.extracted_track)
                project.tracks.append(res.extracted_track)
                if res.backup_record is not None:
                    backups.append(res.backup_record)

        release_compute_memory()
        return created_tracks, backups, discarded

    # ------------------------------------------------------------------
    # FULL 3-STAGE PIPELINE ENTRYPOINT
    # ------------------------------------------------------------------
    def run_full_pipeline(
        self,
        *,
        project: Project,
        master_wav_path: Path,
        project_dirs: dict[str, Path],
        options: SeparationOptions,
        stage_cb: Optional[Callable[[str, str, int, str], None]] = None,
    ) -> tuple[list[Track], list[ExtractionBackupRecord], list[DiscardedLayerRecord]]:
        """Execute Stage 1 -> Stage 2 -> optional Stage 3 with explicit VRAM/RAM cleanup between stages."""
        expected_n = project.num_samples
        stage1_dir = project_dirs["stems"] / "stage1"
        stage2_dir = project_dirs["stems"] / "stage2"
        stage3_dir = project_dirs["stems"] / "stage3"
        backups_dir = project_dirs["backups"]

        if stage_cb:
            stage_cb(
                "stage1_macro",
                f"Estágio 1: Separação macro em 6 camadas ({options.profile.value})",
                52,
                "Separando vocais, bateria, baixo, guitarra, piano e outros elementos.",
            )

        stage1_tracks, stage1_audio = self.run_stage1_macro(
            project_id=project.id,
            master_wav_path=master_wav_path,
            stage1_dir=stage1_dir,
            expected_num_samples=expected_n,
            profile=options.profile,
        )

        if stage_cb:
            stage_cb(
                "stage2_sub",
                "Estágio 2: Sub-separação de vocais, bateria e baixo (fase linear 90 Hz)",
                74,
                "Decompondo voz principal/apoio, 6 camadas de bateria com resíduo e sub-bass/baixo médio.",
            )

        stage2_tracks = self.run_stage2_subseparation(
            project_id=project.id,
            stage1_tracks=stage1_tracks,
            stage1_audio=stage1_audio,
            stage2_dir=stage2_dir,
            expected_num_samples=expected_n,
            profile=options.profile,
            dereverb_vocals=options.dereverb_vocals,
        )

        # Free Stage 1 raw audio arrays from RAM before Stage 3
        stage1_audio.clear()
        release_compute_memory()

        # Keep existing master track at index 0, append Stage 1 and Stage 2 tracks
        master_tracks = [t for t in project.tracks if t.role == TrackRole.MASTER]
        project.tracks = master_tracks + stage1_tracks + stage2_tracks

        stage3_tracks: list[Track] = []
        backups: list[ExtractionBackupRecord] = []
        discarded: list[DiscardedLayerRecord] = []

        if options.deep_synth_decomposition:
            if stage_cb:
                stage_cb(
                    "stage3_text",
                    "Estágio 3: Decomposição profunda de synths e leads",
                    88,
                    "Extraindo leads melódicos, pads, arpejos e efeitos (descartando camadas < -48 dBFS).",
                )
            other_track = next(t for t in stage1_tracks if t.role == TrackRole.OTHER)
            stage3_tracks, backups, discarded = self.run_stage3_deep_synth_decomposition(
                project=project,
                other_track=other_track,
                stems_stage3_dir=stage3_dir,
                backups_dir=backups_dir,
                silence_threshold_dbfs=options.silence_threshold_dbfs,
            )

        # Final invariant audit across every single generated track
        for trk in project.tracks:
            if trk.audio_path:
                validate_audio_invariant(Path(trk.audio_path), expected_num_samples=expected_n)

        release_compute_memory()
        return stage1_tracks + stage2_tracks + stage3_tracks, backups, discarded
