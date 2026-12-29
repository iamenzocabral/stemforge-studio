"""Automatic rhythmic & harmonic analyzer: BPM (+/-1 BPM), beat/bar grid, harmonic-only key/scale, sections, and multi-res peaks."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Optional

import numpy as np
import soundfile as sf

from app.config import TARGET_SAMPLE_RATE
from app.models.domain import (
    BeatGrid,
    BeatMarker,
    SectionType,
    SongSection,
    Track,
    TrackRole,
    WaveformPeaksPyramid,
)

_PITCH_CLASSES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]

# Krumhansl-Schmuckler perceptual key profiles (major & minor)
_MAJOR_PROFILE = np.array(
    [6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88],
    dtype=np.float64,
)
_MINOR_PROFILE = np.array(
    [6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17],
    dtype=np.float64,
)

# Harmonic stem roles used for key/scale estimation (explicitly EXCLUDING drums & drum sub-stems)
_HARMONIC_STAGE1_ROLES: frozenset[TrackRole] = frozenset(
    {
        TrackRole.BASS,
        TrackRole.GUITAR,
        TrackRole.PIANO,
        TrackRole.OTHER,
        TrackRole.VOCALS,
    }
)

_DRUM_ROLES: frozenset[TrackRole] = frozenset(
    {
        TrackRole.DRUMS,
        TrackRole.KICK,
        TrackRole.SNARE,
        TrackRole.HIHAT,
        TrackRole.TOMS,
        TrackRole.CYMBALS_PERCUSSION,
        TrackRole.DRUMS_RESIDUAL,
        TrackRole.PERCUSSION,
    }
)

_SECTION_META: dict[SectionType, tuple[str, str]] = {
    SectionType.INTRO: ("Introdução", "#64748b"),
    SectionType.VERSE: ("Verso", "#4ea1e8"),
    SectionType.CHORUS: ("Refrão", "#e29b38"),
    SectionType.DROP: ("Drop", "#ef4444"),
    SectionType.BRIDGE: ("Ponte", "#a78bfa"),
    SectionType.OUTRO: ("Encerramento", "#475569"),
}


def compute_multires_peaks(
    wav_path: Path,
    track_id: str,
    resolutions: tuple[int, int, int] = (128, 512, 2048),
) -> WaveformPeaksPyramid:
    """Compute lightweight 3-level peak pyramid (overview/medium/detail) for instant zoom rendering."""
    data, sr = sf.read(str(wav_path), dtype="float32", always_2d=True)
    num_samples = int(data.shape[0])
    if num_samples == 0:
        return WaveformPeaksPyramid(
            track_id=track_id,
            num_samples=0,
            sample_rate=int(sr),
            overview=[0.0] * resolutions[0],
            medium=[0.0] * resolutions[1],
            detail=[0.0] * resolutions[2],
        )

    mono_abs = np.max(np.abs(data), axis=1)
    global_max = float(np.max(mono_abs))
    scale = (1.0 / global_max) if global_max > 1e-6 else 0.0

    def _downsample(target_bars: int) -> list[float]:
        bars = min(target_bars, num_samples)
        if bars <= 0:
            return []
        # Fast vectorized block-max reduction
        trimmed_len = (num_samples // bars) * bars
        if trimmed_len == num_samples:
            blocks = mono_abs.reshape(bars, num_samples // bars)
            peaks = np.max(blocks, axis=1) * scale
            return [round(float(v), 4) for v in peaks]
        edges = np.linspace(0, num_samples, bars + 1, dtype=int)
        out: list[float] = []
        for i in range(bars):
            s0, s1 = int(edges[i]), int(edges[i + 1])
            seg = mono_abs[s0:s1] if s1 > s0 else mono_abs[s0 : s0 + 1]
            out.append(round(float(np.max(seg)) * scale, 4) if seg.size > 0 else 0.0)
        return out

    return WaveformPeaksPyramid(
        track_id=track_id,
        num_samples=num_samples,
        sample_rate=int(sr),
        overview=_downsample(resolutions[0]),
        medium=_downsample(resolutions[1]),
        detail=_downsample(resolutions[2]),
    )


def save_peaks_pyramid(pyramid: WaveformPeaksPyramid, peaks_dir: Path) -> Path:
    """Persist multi-resolution waveform peak pyramid JSON in peaks/<track_id>_peaks.json."""
    peaks_dir.mkdir(parents=True, exist_ok=True)
    out_path = peaks_dir / f"{pyramid.track_id}_peaks.json"
    out_path.write_text(pyramid.model_dump_json(), encoding="utf-8")
    return out_path


def load_peaks_pyramid(peaks_dir: Path, track_id: str) -> Optional[WaveformPeaksPyramid]:
    path = peaks_dir / f"{track_id}_peaks.json"
    if not path.exists():
        return None
    return WaveformPeaksPyramid.model_validate_json(path.read_text(encoding="utf-8"))


def _compute_onset_envelope(mono: np.ndarray, sample_rate: int, hop: int = 256) -> tuple[np.ndarray, float]:
    """Compute high-resolution half-wave rectified spectral-flux + RMS onset strength envelope."""
    n = mono.shape[0]
    win = 1024
    if n < win + hop * 8:
        return np.zeros(0, dtype=np.float64), float(sample_rate) / float(hop)

    num_frames = 1 + (n - win) // hop
    fps = float(sample_rate) / float(hop)
    window = np.hanning(win).astype(np.float64)

    # Strided frame matrix for fast vectorized STFT magnitude
    stride = mono.strides[0]
    frames = np.lib.stride_tricks.as_strided(
        mono,
        shape=(num_frames, win),
        strides=(hop * stride, stride),
    )
    spec = np.abs(np.fft.rfft(frames * window[np.newaxis, :], axis=1))
    # Log compression accentuates percussive transients cleanly
    log_spec = np.log1p(10.0 * spec)
    flux = np.sum(np.maximum(0.0, np.diff(log_spec, axis=0, prepend=log_spec[:1])), axis=1)

    rms = np.sqrt(np.mean(frames**2, axis=1))
    rms_onset = np.maximum(0.0, np.diff(rms, prepend=rms[0]))
    if float(np.max(flux)) > 1e-9:
        flux = flux / float(np.max(flux))
    if float(np.max(rms_onset)) > 1e-9:
        rms_onset = rms_onset / float(np.max(rms_onset))

    env = 0.65 * flux + 0.35 * rms_onset
    return env.astype(np.float64), fps


def detect_bpm_and_downbeat(
    mono: np.ndarray,
    sample_rate: int = TARGET_SAMPLE_RATE,
    min_bpm: float = 65.0,
    max_bpm: float = 195.0,
) -> tuple[float, float, float]:
    """Detect global BPM (+/-1 BPM precision), confidence, and downbeat phase offset in seconds."""
    env, fps = _compute_onset_envelope(mono, sample_rate, hop=256)
    if env.size < 32 or float(np.max(env)) <= 1e-6:
        return 120.0, 0.25, 0.0

    # Zero-mean onset envelope for unbiased autocorrelation
    centered = env - float(np.mean(env))
    n_fft = 1 << int(math.ceil(math.log2(centered.size * 2)))
    fft_env = np.fft.rfft(centered, n=n_fft)
    ac = np.fft.irfft(fft_env * np.conj(fft_env), n=n_fft)[: centered.size]
    if ac[0] <= 1e-12:
        return 120.0, 0.25, 0.0
    ac = ac / ac[0]

    min_lag = max(1, int(math.floor(fps * 60.0 / max_bpm)))
    max_lag = min(ac.size - 2, int(math.ceil(fps * 60.0 / min_bpm)))
    if max_lag <= min_lag + 2:
        return 120.0, 0.25, 0.0

    # Score candidate lags combining direct correlation + harmonic pulse comb (2x and 4x bar lags)
    # with gentle perceptual tempo prior around 120 BPM to resolve octave ambiguities cleanly
    lags = np.arange(min_lag, max_lag + 1, dtype=np.int64)
    scores = np.zeros(lags.shape[0], dtype=np.float64)
    for i, lag in enumerate(lags):
        s = float(ac[lag])
        if 2 * lag < ac.size:
            s += 0.55 * float(ac[2 * lag])
        if 3 * lag < ac.size:
            s += 0.25 * float(ac[3 * lag])
        if 4 * lag < ac.size:
            s += 0.35 * float(ac[4 * lag])
        cand_bpm = 60.0 * fps / float(lag)
        # Gentle Gaussian preference centered at 122 BPM (wide sigma=48 BPM) avoids spurious 2x/0.5x jumps
        prior = math.exp(-0.5 * ((math.log2(cand_bpm / 122.0)) / 0.65) ** 2)
        scores[i] = max(0.0, s) * (0.82 + 0.18 * prior)

    best_idx = int(np.argmax(scores))
    best_lag = int(lags[best_idx])

    # Parabolic sub-frame interpolation around autocorrelation peak for sub-0.2 BPM accuracy
    refined_lag = float(best_lag)
    if 1 <= best_lag < ac.size - 1:
        y0, y1, y2 = float(ac[best_lag - 1]), float(ac[best_lag]), float(ac[best_lag + 1])
        denom = (y0 - 2.0 * y1 + y2)
        if abs(denom) > 1e-12:
            delta = 0.5 * (y0 - y2) / denom
            if -0.5 <= delta <= 0.5:
                refined_lag = float(best_lag) + delta

    bpm = round(60.0 * fps / refined_lag, 2)
    confidence = round(float(np.clip(ac[best_lag], 0.0, 1.0)), 3)

    # Phase-align beat 1 (downbeat offset) by scanning phase within [0, period)
    period_frames = refined_lag
    phase_steps = max(16, int(round(period_frames)))
    best_phase = 0.0
    best_phase_energy = -1.0
    for step in range(phase_steps):
        phase = (float(step) / float(phase_steps)) * period_frames
        positions = np.arange(phase, env.size, period_frames)
        idx = np.clip(np.round(positions).astype(int), 0, env.size - 1)
        energy = float(np.mean(env[idx]))
        if energy > best_phase_energy:
            best_phase_energy = energy
            best_phase = phase

    downbeat_offset_seconds = round(best_phase / fps, 6)
    if downbeat_offset_seconds < 0.015:
        downbeat_offset_seconds = 0.0

    return bpm, confidence, downbeat_offset_seconds


def detect_harmonic_key_and_scale(
    harmonic_mono: np.ndarray,
    sample_rate: int = TARGET_SAMPLE_RATE,
) -> tuple[str, str, float]:
    """Identify musical key and scale (major/minor) using 12-bin Chroma + Krumhansl-Schmuckler correlation."""
    n = harmonic_mono.shape[0]
    if n < 2048 or float(np.max(np.abs(harmonic_mono))) <= 1e-6:
        return "C", "major", 0.2

    # Multi-frame STFT chroma for strong frequency resolution (~5.4 Hz/bin at 8192 window)
    win = min(8192, n)
    hop = max(2048, win // 2)
    window = np.hanning(win).astype(np.float64)
    freqs = np.fft.rfftfreq(win, d=1.0 / float(sample_rate))
    valid_mask = (freqs >= 55.0) & (freqs <= 4200.0)
    valid_freqs = freqs[valid_mask]
    midi_float = 69.0 + 12.0 * np.log2(valid_freqs / 440.0)
    pitch_classes = np.round(midi_float).astype(int) % 12
    # Weight pitch bins closer to exact equal-tempered semitones higher
    tuning_weight = np.exp(-0.5 * ((midi_float - np.round(midi_float)) / 0.28) ** 2)

    chroma = np.zeros(12, dtype=np.float64)
    pos = 0
    while pos + win <= n:
        frame = harmonic_mono[pos : pos + win] * window
        power = (np.abs(np.fft.rfft(frame))[valid_mask] ** 2) * tuning_weight
        np.add.at(chroma, pitch_classes, power)
        pos += hop

    if pos == 0:
        frame = harmonic_mono[:win] * window
        power = (np.abs(np.fft.rfft(frame))[valid_mask] ** 2) * tuning_weight
        np.add.at(chroma, pitch_classes, power)

    total_energy = float(np.sum(chroma))
    if total_energy <= 1e-12:
        return "C", "major", 0.2

    # Root-compressed chroma balances chord roots and upper harmonics evenly
    chroma_norm = np.sqrt(chroma / total_energy)

    best_score = -1e9
    best_key = "C"
    best_scale = "major"

    def _corrcoef(a: np.ndarray, b: np.ndarray) -> float:
        a0 = a - np.mean(a)
        b0 = b - np.mean(b)
        denom = float(np.linalg.norm(a0) * np.linalg.norm(b0))
        return float(np.dot(a0, b0) / denom) if denom > 1e-12 else 0.0

    for root in range(12):
        rotated = np.roll(chroma_norm, -root)
        # Combine Krumhansl-Schmuckler profile correlation with explicit triad presence boost
        maj_triad = 0.20 * (rotated[0] + 0.85 * rotated[4] + 0.90 * rotated[7]) - 0.15 * rotated[3]
        min_triad = 0.20 * (rotated[0] + 0.85 * rotated[3] + 0.90 * rotated[7]) - 0.15 * rotated[4]

        maj_score = _corrcoef(rotated, _MAJOR_PROFILE) + maj_triad
        min_score = _corrcoef(rotated, _MINOR_PROFILE) + min_triad

        if maj_score > best_score:
            best_score = maj_score
            best_key = _PITCH_CLASSES[root]
            best_scale = "major"
        if min_score > best_score:
            best_score = min_score
            best_key = _PITCH_CLASSES[root]
            best_scale = "minor"

    confidence = round(float(np.clip((best_score + 1.0) / 2.4, 0.1, 0.99)), 3)
    return best_key, best_scale, confidence


def build_beat_markers(
    *,
    bpm: float,
    num_samples: int,
    sample_rate: int = TARGET_SAMPLE_RATE,
    downbeat_offset_seconds: float = 0.0,
    beats_per_bar: int = 4,
) -> list[BeatMarker]:
    """Generate exact sample-aligned beat markers and bar downbeats from BPM and downbeat offset."""
    if bpm <= 0 or num_samples <= 0:
        return []
    samples_per_beat = (60.0 / float(bpm)) * float(sample_rate)
    offset_samples = max(0.0, float(downbeat_offset_seconds) * float(sample_rate))

    markers: list[BeatMarker] = []
    idx = 0
    while True:
        sample_pos = int(round(offset_samples + idx * samples_per_beat))
        if sample_pos >= num_samples:
            break
        bar_num = (idx // beats_per_bar) + 1
        beat_in_bar = (idx % beats_per_bar) + 1
        markers.append(
            BeatMarker(
                index=idx,
                time_seconds=round(sample_pos / float(sample_rate), 6),
                sample_position=sample_pos,
                bar_number=bar_num,
                beat_in_bar=beat_in_bar,
                is_downbeat=(beat_in_bar == 1),
            )
        )
        idx += 1
    return markers


def detect_song_sections(
    *,
    mono: np.ndarray,
    num_samples: int,
    beats: list[BeatMarker],
    sample_rate: int = TARGET_SAMPLE_RATE,
    beats_per_bar: int = 4,
) -> list[SongSection]:
    """Detect musical sections (intro, verse, chorus, drop, bridge, outro) aligned to bar boundaries."""
    if num_samples <= 0:
        return []

    downbeats = [b for b in beats if b.is_downbeat]
    duration_sec = float(num_samples) / float(sample_rate)

    if len(downbeats) < 2:
        rms = float(np.sqrt(np.mean(mono**2))) if mono.size > 0 else 0.0
        e_db = round(20.0 * math.log10(rms), 1) if rms > 1e-6 else -120.0
        label, color = _SECTION_META[SectionType.VERSE]
        return [
            SongSection(
                id="sec_1",
                label=label,
                section_type=SectionType.VERSE,
                start_seconds=0.0,
                end_seconds=round(duration_sec, 4),
                start_sample=0,
                end_sample=num_samples,
                start_bar=1,
                end_bar=1,
                energy_db=e_db,
                color=color,
            )
        ]

    # Compute RMS energy per bar
    bar_bounds: list[tuple[int, int, int]] = []
    for i, db in enumerate(downbeats):
        s0 = 0 if i == 0 else db.sample_position
        s1 = downbeats[i + 1].sample_position if i + 1 < len(downbeats) else num_samples
        if s1 > s0:
            bar_bounds.append((db.bar_number, s0, s1))

    bar_energies: list[float] = []
    for _, s0, s1 in bar_bounds:
        seg = mono[s0:s1]
        rms = float(np.sqrt(np.mean(seg**2))) if seg.size > 0 else 0.0
        bar_energies.append(20.0 * math.log10(rms) if rms > 1e-6 else -90.0)

    e_arr = np.array(bar_energies, dtype=np.float64)
    med_e = float(np.median(e_arr))
    max_e = float(np.max(e_arr))
    span_e = max(1.0, max_e - float(np.min(e_arr)))

    # Group adjacent bars with similar energy into contiguous structural segments
    num_bars = len(bar_bounds)
    min_bars_per_sec = 1 if num_bars <= 8 else (2 if num_bars <= 20 else 4)

    def _classify_bar_level(e_db: float, bar_idx: int) -> SectionType:
        norm = (e_db - (med_e - 0.5 * span_e)) / max(span_e, 1e-3)
        if bar_idx == 0 and e_db < med_e - 1.5:
            return SectionType.INTRO
        if bar_idx == num_bars - 1 and e_db < med_e - 1.5:
            return SectionType.OUTRO
        if e_db >= max_e - 1.8 and span_e >= 3.0:
            return SectionType.DROP if norm > 0.85 else SectionType.CHORUS
        if e_db >= med_e + 1.0:
            return SectionType.CHORUS
        if bar_idx > num_bars * 0.55 and bar_idx < num_bars - 1 and e_db < med_e - 1.0:
            return SectionType.BRIDGE
        return SectionType.VERSE

    raw_types = [_classify_bar_level(bar_energies[i], i) for i in range(num_bars)]

    # Merge contiguous bars of identical type (or enforce minimum segment length)
    segments: list[tuple[SectionType, int, int]] = []
    cur_type = raw_types[0]
    cur_start = 0
    for i in range(1, num_bars):
        if raw_types[i] != cur_type and (i - cur_start) >= min_bars_per_sec:
            segments.append((cur_type, cur_start, i - 1))
            cur_type = raw_types[i]
            cur_start = i
    segments.append((cur_type, cur_start, num_bars - 1))

    # Ensure sensible labeling if entire song has uniform energy
    if len(segments) == 1 and num_bars >= 4:
        q = max(1, num_bars // 4)
        segments = [
            (SectionType.INTRO, 0, q - 1),
            (SectionType.VERSE, q, min(num_bars - 2, 2 * q - 1)),
            (SectionType.CHORUS, min(num_bars - 2, 2 * q), max(min(num_bars - 2, 2 * q), num_bars - 2)),
            (SectionType.OUTRO, num_bars - 1, num_bars - 1),
        ]

    sections: list[SongSection] = []
    type_counts: dict[SectionType, int] = {}
    for idx, (sec_type, b_start, b_end) in enumerate(segments, start=1):
        type_counts[sec_type] = type_counts.get(sec_type, 0) + 1
        base_label, color = _SECTION_META[sec_type]
        label = (
            f"{base_label} {type_counts[sec_type]}"
            if sec_type in {SectionType.VERSE, SectionType.CHORUS, SectionType.DROP} and type_counts[sec_type] > 1
            else base_label
        )
        start_bar, s0, _ = bar_bounds[b_start]
        end_bar, _, s1 = bar_bounds[b_end]
        seg_e = round(float(np.mean(bar_energies[b_start : b_end + 1])), 1)
        sections.append(
            SongSection(
                id=f"sec_{idx}",
                label=label,
                section_type=sec_type,
                start_seconds=round(s0 / float(sample_rate), 4),
                end_seconds=round(s1 / float(sample_rate), 4),
                start_sample=s0,
                end_sample=s1,
                start_bar=start_bar,
                end_bar=end_bar,
                energy_db=seg_e,
                color=color,
            )
        )

    return sections


def analyze_musical_structure(
    *,
    master_wav_path: Path,
    tracks: list[Track],
    num_samples: int,
    sample_rate: int = TARGET_SAMPLE_RATE,
    beats_per_bar: int = 4,
) -> BeatGrid:
    """Run full rhythmic & harmonic analysis:
    - BPM + downbeat using percussion/drums stem when available (fallback: master mix)
    - Key & scale strictly on the sum of harmonic tracks WITHOUT drums
    - Exact beat grid & bar downbeats
    - Automatic song section segmentation
    """
    master_data, _ = sf.read(str(master_wav_path), dtype="float64", always_2d=True)
    master_mono = np.mean(master_data, axis=1)

    # Prefer drums track for rhythmic onset detection if it carries energy; otherwise use master mix
    rhythm_mono = master_mono
    drums_track = next((t for t in tracks if t.role == TrackRole.DRUMS and t.audio_path), None)
    if drums_track is not None and drums_track.audio_path and Path(drums_track.audio_path).exists():
        drums_data, _ = sf.read(drums_track.audio_path, dtype="float64", always_2d=True)
        drums_mono = np.mean(drums_data, axis=1)
        if float(np.sqrt(np.mean(drums_mono**2))) > 1e-3:
            # Blend 75% drums + 25% master so rhythmic attacks on harmonic instruments also reinforce tempo
            n_min = min(drums_mono.shape[0], master_mono.shape[0])
            rhythm_mono = 0.75 * drums_mono[:n_min] + 0.25 * master_mono[:n_min]

    bpm, bpm_conf, downbeat_offset = detect_bpm_and_downbeat(rhythm_mono, sample_rate=sample_rate)

    # Build harmonic sum strictly WITHOUT drums for accurate key & scale detection
    harmonic_tracks = [
        t
        for t in tracks
        if t.stage == 1
        and t.role in _HARMONIC_STAGE1_ROLES
        and t.role not in _DRUM_ROLES
        and t.audio_path
        and Path(t.audio_path).exists()
    ]

    harmonic_sources_used: list[str] = []
    if harmonic_tracks:
        harmonic_sum = np.zeros(num_samples, dtype=np.float64)
        for trk in harmonic_tracks:
            data, _ = sf.read(str(trk.audio_path), dtype="float64", always_2d=True)
            mono_t = np.mean(data, axis=1)
            length = min(num_samples, mono_t.shape[0])
            harmonic_sum[:length] += mono_t[:length]
            harmonic_sources_used.append(trk.role.value)
        harmonic_mono = harmonic_sum
    else:
        harmonic_mono = master_mono
        harmonic_sources_used = ["master"]

    key_name, scale_name, key_conf = detect_harmonic_key_and_scale(harmonic_mono, sample_rate=sample_rate)

    beats = build_beat_markers(
        bpm=bpm,
        num_samples=num_samples,
        sample_rate=sample_rate,
        downbeat_offset_seconds=downbeat_offset,
        beats_per_bar=beats_per_bar,
    )

    sections = detect_song_sections(
        mono=master_mono,
        num_samples=num_samples,
        beats=beats,
        sample_rate=sample_rate,
        beats_per_bar=beats_per_bar,
    )

    return BeatGrid(
        bpm=bpm,
        detected_bpm=bpm,
        tempo_multiplier=1.0,
        bpm_confidence=bpm_conf,
        downbeat_offset_seconds=downbeat_offset,
        downbeat_offset_samples=int(round(downbeat_offset * sample_rate)),
        time_signature_numerator=beats_per_bar,
        time_signature_denominator=4,
        musical_key=key_name,
        musical_scale=scale_name,
        key_confidence=key_conf,
        harmonic_sources_used=harmonic_sources_used,
        beats=beats,
        sections=sections,
    )


def recompute_beat_grid_manual(
    *,
    current: BeatGrid,
    master_wav_path: Optional[Path],
    num_samples: int,
    sample_rate: int = TARGET_SAMPLE_RATE,
    bpm: Optional[float] = None,
    tempo_multiplier: Optional[float] = None,
    downbeat_offset_seconds: Optional[float] = None,
    time_signature_numerator: Optional[int] = None,
    musical_key: Optional[str] = None,
    musical_scale: Optional[str] = None,
) -> BeatGrid:
    """Apply manual BPM, half/double-time correction, or downbeat shift and rebuild exact beat markers & sections."""
    new_multiplier = tempo_multiplier if tempo_multiplier is not None else current.tempo_multiplier
    if bpm is not None:
        new_bpm = round(float(bpm), 2)
    elif tempo_multiplier is not None:
        new_bpm = round(float(current.detected_bpm) * float(tempo_multiplier), 2)
    else:
        new_bpm = current.bpm

    new_bpm = float(np.clip(new_bpm, 25.0, 350.0))
    new_offset = (
        round(float(downbeat_offset_seconds), 6)
        if downbeat_offset_seconds is not None
        else current.downbeat_offset_seconds
    )
    new_beats_per_bar = (
        int(time_signature_numerator)
        if time_signature_numerator is not None
        else current.time_signature_numerator
    )

    beats = build_beat_markers(
        bpm=new_bpm,
        num_samples=num_samples,
        sample_rate=sample_rate,
        downbeat_offset_seconds=new_offset,
        beats_per_bar=new_beats_per_bar,
    )

    sections = current.sections
    if master_wav_path is not None and master_wav_path.exists():
        master_data, _ = sf.read(str(master_wav_path), dtype="float64", always_2d=True)
        master_mono = np.mean(master_data, axis=1)
        sections = detect_song_sections(
            mono=master_mono,
            num_samples=num_samples,
            beats=beats,
            sample_rate=sample_rate,
            beats_per_bar=new_beats_per_bar,
        )

    return BeatGrid(
        bpm=new_bpm,
        detected_bpm=current.detected_bpm,
        tempo_multiplier=new_multiplier,
        bpm_confidence=current.bpm_confidence,
        downbeat_offset_seconds=new_offset,
        downbeat_offset_samples=int(round(new_offset * sample_rate)),
        time_signature_numerator=new_beats_per_bar,
        time_signature_denominator=current.time_signature_denominator,
        musical_key=musical_key or current.musical_key,
        musical_scale=musical_scale or current.musical_scale,
        key_confidence=current.key_confidence,
        harmonic_sources_used=list(current.harmonic_sources_used),
        beats=beats,
        sections=sections,
    )
