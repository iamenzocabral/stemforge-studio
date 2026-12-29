"""Offline studio-quality cached audio transforms: pitch-shift (-12..+12 st), time-stretch (0.5x..2.0x), and reverse."""

from __future__ import annotations

import hashlib
import subprocess
from dataclasses import dataclass
from math import gcd
from pathlib import Path
from typing import Optional

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

from app.audio.diagnostics import inspect_system_health
from app.audio.processor import (
    AudioProcessingError,
    AudioSpecs,
    align_sample_length,
    compute_waveform_peaks,
    validate_audio_invariant,
)
from app.config import Settings, TARGET_PCM_SUBTYPE, TARGET_SAMPLE_RATE, get_settings


@dataclass(frozen=True)
class TransformResult:
    cache_key: str
    cached: bool
    audio_path: Path
    specs: AudioSpecs
    waveform_peaks: list[float]
    engine_used: str
    pitch_semitones: float
    speed_ratio: float
    reversed: bool


def compute_transform_cache_key(
    *,
    source_path: Path,
    offset_samples: int,
    duration_samples: Optional[int],
    pitch_semitones: float,
    speed_ratio: float,
    reversed_flag: bool,
) -> str:
    """Compute a deterministic SHA-256 cache key for a clip/track/remix audio transform."""
    stat = source_path.stat()
    raw = (
        f"v1|{source_path.resolve()}|{stat.st_mtime_ns}|{stat.st_size}|"
        f"{offset_samples}|{duration_samples or 'full'}|"
        f"pitch={pitch_semitones:.4f}|speed={speed_ratio:.4f}|rev={int(reversed_flag)}"
    )
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:20]


def _ffmpeg_supports_rubberband(ffmpeg_path: str) -> bool:
    proc = subprocess.run(
        [ffmpeg_path, "-hide_banner", "-filters"],
        capture_output=True,
        text=True,
        check=False,
    )
    return proc.returncode == 0 and "rubberband" in proc.stdout


def _build_atempo_chain(ratio: float) -> list[str]:
    """Chain FFmpeg atempo filters (each bounded to [0.5, 2.0]) for smooth WSOLA speed changes."""
    chain: list[str] = []
    remaining = float(ratio)
    while remaining > 2.0:
        chain.append("atempo=2.0")
        remaining /= 2.0
    while remaining < 0.5:
        chain.append("atempo=0.5")
        remaining /= 0.5
    if abs(remaining - 1.0) > 1e-4:
        chain.append(f"atempo={remaining:.6f}")
    return chain


def _transform_via_ffmpeg(
    *,
    input_wav: Path,
    output_wav: Path,
    ffmpeg_path: str,
    pitch_semitones: float,
    speed_ratio: float,
    reversed_flag: bool,
) -> str:
    """Render studio-quality pitch/speed/reverse via FFmpeg rubberband (preferred) or atempo+asetrate."""
    filters: list[str] = []
    engine = "ffmpeg:passthrough"

    if reversed_flag:
        filters.append("areverse")
        engine = "ffmpeg:areverse"

    has_pitch = abs(pitch_semitones) > 1e-4
    has_speed = abs(speed_ratio - 1.0) > 1e-4

    if has_pitch or has_speed:
        pitch_scale = float(2.0 ** (pitch_semitones / 12.0))
        if _ffmpeg_supports_rubberband(ffmpeg_path):
            # Studio-grade Rubber Band filter preserving transients and natural formants (zero robotic artifacts)
            rb_filter = (
                f"rubberband=tempo={speed_ratio:.6f}:pitch={pitch_scale:.6f}:"
                f"transients=crisp:detector=compound:phase=laminar:formant=preserved"
            )
            filters.append(rb_filter)
            engine = "ffmpeg:rubberband"
        else:
            if has_pitch:
                new_rate = int(round(TARGET_SAMPLE_RATE * pitch_scale))
                filters.append(f"asetrate={new_rate}")
                filters.append(f"aresample={TARGET_SAMPLE_RATE}")
                # Compensate tempo change introduced by pitch resampling, combined with requested speed
                comp_tempo = speed_ratio / pitch_scale
                filters.extend(_build_atempo_chain(comp_tempo))
                engine = "ffmpeg:asetrate+atempo"
            else:
                filters.extend(_build_atempo_chain(speed_ratio))
                engine = "ffmpeg:atempo"

    cmd = [
        ffmpeg_path,
        "-y",
        "-v",
        "error",
        "-i",
        str(input_wav),
    ]
    if filters:
        cmd.extend(["-af", ",".join(filters)])
    cmd.extend(
        [
            "-ar",
            str(TARGET_SAMPLE_RATE),
            "-ac",
            "2",
            "-c:a",
            "pcm_s24le",
            str(output_wav),
        ]
    )

    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        detail = proc.stderr.strip() or "Erro desconhecido no FFmpeg."
        raise AudioProcessingError(f"Falha ao processar áudio offline: {detail}")
    return engine


def _wsola_time_stretch(audio: np.ndarray, speed_ratio: float) -> np.ndarray:
    """Clean overlap-add time-stretch fallback when FFmpeg is unavailable (avoids phase-vocoder metallic buzz)."""
    if abs(speed_ratio - 1.0) <= 1e-4 or audio.shape[0] < 512:
        return audio
    n = audio.shape[0]
    target_n = max(1, int(round(n / speed_ratio)))
    win = min(2048, max(256, (n // 8) * 2))
    hop_out = win // 4
    hop_in = max(1, int(round(hop_out * speed_ratio)))
    hann = np.hanning(win).astype(np.float64)[:, np.newaxis]

    out = np.zeros((target_n + win, 2), dtype=np.float64)
    norm = np.zeros((target_n + win, 1), dtype=np.float64)

    in_pos = 0
    out_pos = 0
    while out_pos < target_n and in_pos < n:
        end_in = min(n, in_pos + win)
        chunk = audio[in_pos:end_in, :]
        if chunk.shape[0] < win:
            chunk = np.vstack([chunk, np.zeros((win - chunk.shape[0], 2), dtype=np.float64)])
        out[out_pos : out_pos + win, :] += chunk * hann
        norm[out_pos : out_pos + win, :] += hann
        in_pos += hop_in
        out_pos += hop_out

    safe_norm = np.where(norm > 1e-6, norm, 1.0)
    return (out / safe_norm)[:target_n, :]


def _transform_via_python_fallback(
    *,
    audio: np.ndarray,
    output_wav: Path,
    pitch_semitones: float,
    speed_ratio: float,
    reversed_flag: bool,
) -> str:
    """Native Python DSP fallback for pitch-shift, time-stretch, and reverse."""
    data = audio.copy()
    if reversed_flag:
        data = data[::-1, :].copy()

    if abs(pitch_semitones) > 1e-4:
        pitch_scale = float(2.0 ** (pitch_semitones / 12.0))
        # Resample to shift pitch, then WSOLA-stretch back to preserve requested speed
        denom = 1000
        numer = max(200, int(round(denom / pitch_scale)))
        g = gcd(numer, denom)
        data = resample_poly(data, up=numer // g, down=denom // g, axis=0)
        comp_speed = speed_ratio / pitch_scale
        data = _wsola_time_stretch(data, comp_speed)
    elif abs(speed_ratio - 1.0) > 1e-4:
        data = _wsola_time_stretch(data, speed_ratio)

    data = np.clip(data, -1.0, 1.0)
    sf.write(str(output_wav), data, TARGET_SAMPLE_RATE, subtype=TARGET_PCM_SUBTYPE)
    return "python:wsola+polyphase"


def process_cached_audio_transform(
    *,
    source_path: Path,
    cache_dir: Path,
    pitch_semitones: float = 0.0,
    speed_ratio: float = 1.0,
    reversed_flag: bool = False,
    offset_samples: int = 0,
    duration_samples: Optional[int] = None,
    settings: Optional[Settings] = None,
) -> TransformResult:
    """Apply studio-quality pitch-shift (-12..+12 st), speed (0.5x..2.0x), and/or reverse with disk caching."""
    if not source_path.exists():
        raise AudioProcessingError(f"Arquivo de áudio de origem não encontrado: {source_path}")

    pitch = float(np.clip(pitch_semitones, -12.0, 12.0))
    speed = float(np.clip(speed_ratio, 0.5, 2.0))
    offset = max(0, int(offset_samples))

    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_key = compute_transform_cache_key(
        source_path=source_path,
        offset_samples=offset,
        duration_samples=duration_samples,
        pitch_semitones=pitch,
        speed_ratio=speed,
        reversed_flag=reversed_flag,
    )
    cached_wav = cache_dir / f"{cache_key}.wav"

    # Instant disk cache hit
    if cached_wav.exists():
        specs = validate_audio_invariant(cached_wav)
        peaks = compute_waveform_peaks(cached_wav, num_bars=96)
        return TransformResult(
            cache_key=cache_key,
            cached=True,
            audio_path=cached_wav,
            specs=specs,
            waveform_peaks=peaks,
            engine_used="cache",
            pitch_semitones=pitch,
            speed_ratio=speed,
            reversed=reversed_flag,
        )

    # Read exact source slice
    src_audio, sr = sf.read(str(source_path), dtype="float64", always_2d=True)
    if sr != TARGET_SAMPLE_RATE:
        raise AudioProcessingError(f"Origem deve estar em {TARGET_SAMPLE_RATE} Hz, obtido {sr} Hz.")

    total_src = src_audio.shape[0]
    start = min(offset, max(0, total_src - 1))
    end = total_src if duration_samples is None else min(total_src, start + max(1, int(duration_samples)))
    slice_audio = src_audio[start:end, :]
    if slice_audio.shape[0] == 0:
        raise AudioProcessingError("Trecho de áudio vazio para transformação.")

    expected_out_samples = max(1, int(round(slice_audio.shape[0] / speed)))

    # Fast exact sample-reversal path when ONLY reverse is requested (bit-exact & instantaneous)
    if reversed_flag and abs(pitch) <= 1e-4 and abs(speed - 1.0) <= 1e-4:
        rev_audio = np.clip(slice_audio[::-1, :].copy(), -1.0, 1.0)
        sf.write(str(cached_wav), rev_audio, TARGET_SAMPLE_RATE, subtype=TARGET_PCM_SUBTYPE)
        engine_used = "dsp:exact-reverse"
    else:
        cfg = settings or get_settings()
        health = inspect_system_health(cfg)
        if health.ffmpeg_available and health.ffmpeg_path:
            tmp_in = cache_dir / f"_{cache_key}_in.wav"
            tmp_out = cache_dir / f"_{cache_key}_out.wav"
            try:
                sf.write(str(tmp_in), np.clip(slice_audio, -1.0, 1.0), TARGET_SAMPLE_RATE, subtype=TARGET_PCM_SUBTYPE)
                engine_used = _transform_via_ffmpeg(
                    input_wav=tmp_in,
                    output_wav=tmp_out,
                    ffmpeg_path=health.ffmpeg_path,
                    pitch_semitones=pitch,
                    speed_ratio=speed,
                    reversed_flag=reversed_flag,
                )
                # Align exact output sample length to guarantee zero drift across clips/tracks
                rendered, _ = sf.read(str(tmp_out), dtype="float64", always_2d=True)
                aligned = align_sample_length(np.clip(rendered, -1.0, 1.0), expected_out_samples)
                sf.write(str(cached_wav), aligned, TARGET_SAMPLE_RATE, subtype=TARGET_PCM_SUBTYPE)
            finally:
                tmp_in.unlink(missing_ok=True)
                tmp_out.unlink(missing_ok=True)
        else:
            tmp_out = cache_dir / f"_{cache_key}_py.wav"
            try:
                engine_used = _transform_via_python_fallback(
                    audio=slice_audio,
                    output_wav=tmp_out,
                    pitch_semitones=pitch,
                    speed_ratio=speed,
                    reversed_flag=reversed_flag,
                )
                rendered, _ = sf.read(str(tmp_out), dtype="float64", always_2d=True)
                aligned = align_sample_length(np.clip(rendered, -1.0, 1.0), expected_out_samples)
                sf.write(str(cached_wav), aligned, TARGET_SAMPLE_RATE, subtype=TARGET_PCM_SUBTYPE)
            finally:
                tmp_out.unlink(missing_ok=True)

    specs = validate_audio_invariant(cached_wav, expected_num_samples=expected_out_samples)
    peaks = compute_waveform_peaks(cached_wav, num_bars=96)
    return TransformResult(
        cache_key=cache_key,
        cached=False,
        audio_path=cached_wav,
        specs=specs,
        waveform_peaks=peaks,
        engine_used=engine_used,
        pitch_semitones=pitch,
        speed_ratio=speed,
        reversed=reversed_flag,
    )
