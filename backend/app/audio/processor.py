"""Audio standardization, phase/sample-count invariant enforcement, waveform peaks, and beat grid."""

from __future__ import annotations

import math
import subprocess
from dataclasses import dataclass
from math import gcd
from pathlib import Path
from typing import Optional

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

from app.config import (
    TARGET_BIT_DEPTH,
    TARGET_CHANNELS,
    TARGET_PCM_SUBTYPE,
    TARGET_SAMPLE_RATE,
)
from app.models.domain import BeatGrid, BeatMarker, SystemHealth, SystemWarning, WarningSeverity


class AudioProcessingError(RuntimeError):
    """Raised when audio cannot be decoded or standardized."""


class MissingAudioToolError(AudioProcessingError):
    """Raised when an external binary (such as FFmpeg) is required for the input format."""


class AudioInvariantError(ValueError):
    """Raised when a standardized master or generated stem violates StemForge audio invariants."""


@dataclass(frozen=True)
class AudioSpecs:
    """Verified audio stream parameters."""

    sample_rate: int
    bit_depth: int
    channels: int
    num_samples: int
    duration_seconds: float
    subtype: str


_SUBTYPE_TO_BITS: dict[str, int] = {
    "PCM_S8": 8,
    "PCM_U8": 8,
    "PCM_16": 16,
    "PCM_24": 24,
    "PCM_32": 32,
    "FLOAT": 32,
    "DOUBLE": 64,
}


def inspect_wav_specs(wav_path: Path) -> AudioSpecs:
    """Inspect a WAV file's exact sample rate, bit depth, channels, and sample frame count."""
    info = sf.info(str(wav_path))
    bit_depth = _SUBTYPE_TO_BITS.get(info.subtype, 0)
    duration = float(info.frames) / float(info.samplerate) if info.samplerate > 0 else 0.0
    return AudioSpecs(
        sample_rate=int(info.samplerate),
        bit_depth=bit_depth,
        channels=int(info.channels),
        num_samples=int(info.frames),
        duration_seconds=round(duration, 6),
        subtype=str(info.subtype),
    )


def validate_audio_invariant(
    wav_path: Path,
    expected_num_samples: Optional[int] = None,
) -> AudioSpecs:
    """Enforce mandatory StemForge invariant: 44100 Hz, 24-bit PCM, Stereo, exact sample count."""
    if not wav_path.exists():
        raise AudioInvariantError(f"Arquivo de áudio não encontrado para validação: {wav_path}")

    specs = inspect_wav_specs(wav_path)
    errors: list[str] = []

    if specs.sample_rate != TARGET_SAMPLE_RATE:
        errors.append(
            f"Taxa de amostragem inválida: esperado {TARGET_SAMPLE_RATE} Hz, obtido {specs.sample_rate} Hz."
        )
    if specs.bit_depth != TARGET_BIT_DEPTH or specs.subtype != TARGET_PCM_SUBTYPE:
        errors.append(
            f"Profundidade de bits inválida: esperado {TARGET_BIT_DEPTH}-bit ({TARGET_PCM_SUBTYPE}), "
            f"obtido {specs.bit_depth}-bit ({specs.subtype})."
        )
    if specs.channels != TARGET_CHANNELS:
        errors.append(
            f"Layout de canais inválido: esperado {TARGET_CHANNELS} (estéreo), obtido {specs.channels}."
        )
    if specs.num_samples <= 0:
        errors.append("O arquivo de áudio padronizado não contém samples válidos.")
    if expected_num_samples is not None and specs.num_samples != expected_num_samples:
        errors.append(
            f"Desalinhamento de fase/sincronização detectado: esperado exatamente "
            f"{expected_num_samples} samples, obtido {specs.num_samples} samples."
        )

    if errors:
        raise AudioInvariantError(" ".join(errors))

    return specs


def align_sample_length(audio: np.ndarray, expected_num_samples: int) -> np.ndarray:
    """Trim or zero-pad a (frames, channels) float array so its length equals expected_num_samples."""
    if audio.ndim == 1:
        audio = np.column_stack([audio, audio])
    current = audio.shape[0]
    if current == expected_num_samples:
        return audio
    if current > expected_num_samples:
        return audio[:expected_num_samples, :]
    pad_len = expected_num_samples - current
    padding = np.zeros((pad_len, audio.shape[1]), dtype=audio.dtype)
    return np.vstack([audio, padding])


def _to_stereo(data: np.ndarray) -> np.ndarray:
    """Ensure 2D float64 array with exactly 2 stereo channels."""
    if data.ndim == 1:
        return np.column_stack([data, data])
    channels = data.shape[1]
    if channels == 2:
        return data
    if channels == 1:
        return np.repeat(data, 2, axis=1)
    # Deterministic downmix for >2 channels
    left = np.mean(data[:, 0::2], axis=1)
    right = np.mean(data[:, 1::2], axis=1)
    return np.column_stack([left, right])


def _standardize_via_ffmpeg(source_path: Path, output_path: Path, ffmpeg_path: str) -> None:
    """Transcode any FFmpeg-supported input to exact 44100 Hz / 24-bit Stereo PCM WAV."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        ffmpeg_path,
        "-y",
        "-v",
        "error",
        "-i",
        str(source_path),
        "-vn",
        "-ar",
        str(TARGET_SAMPLE_RATE),
        "-ac",
        str(TARGET_CHANNELS),
        "-c:a",
        "pcm_s24le",
        str(output_path),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        detail = proc.stderr.strip() or "Erro desconhecido ao converter áudio com FFmpeg."
        raise AudioProcessingError(f"Falha ao padronizar áudio com FFmpeg: {detail}")


def _standardize_via_python_fallback(source_path: Path, output_path: Path) -> None:
    """Native Python DSP fallback for WAV/FLAC when FFmpeg is unavailable."""
    ext = source_path.suffix.lower()
    if ext == ".mp3":
        raise MissingAudioToolError(
            "Não foi possível decodificar o arquivo MP3 porque o FFmpeg não está instalado no sistema. "
            "Instale o FFmpeg ou envie o áudio em formato WAV/FLAC."
        )
    try:
        data, sample_rate = sf.read(str(source_path), dtype="float64", always_2d=True)
    except Exception as exc:
        raise AudioProcessingError(
            f"Não foi possível ler o arquivo de áudio '{source_path.name}' no modo nativo: {exc}"
        ) from exc

    stereo = _to_stereo(data)
    if sample_rate != TARGET_SAMPLE_RATE:
        divisor = gcd(int(sample_rate), TARGET_SAMPLE_RATE)
        up = TARGET_SAMPLE_RATE // divisor
        down = int(sample_rate) // divisor
        stereo = resample_poly(stereo, up=up, down=down, axis=0)

    stereo = np.clip(stereo, -1.0, 1.0)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(output_path), stereo, TARGET_SAMPLE_RATE, subtype=TARGET_PCM_SUBTYPE)


def standardize_to_master_wav(
    source_path: Path,
    output_path: Path,
    diagnostics: SystemHealth,
) -> tuple[AudioSpecs, list[SystemWarning]]:
    """Standardize an input audio file to 44100 Hz / 24-bit Stereo WAV and enforce invariants."""
    warnings: list[SystemWarning] = []

    if diagnostics.ffmpeg_available and diagnostics.ffmpeg_path:
        _standardize_via_ffmpeg(source_path, output_path, diagnostics.ffmpeg_path)
    else:
        warnings.append(
            SystemWarning(
                code="FFMPEG_FALLBACK_USED",
                severity=WarningSeverity.WARNING,
                title="Conversão executada em modo nativo (sem FFmpeg)",
                message=(
                    "O FFmpeg não foi encontrado. Este arquivo foi padronizado usando o motor "
                    "Python nativo para 44.1 kHz / 24-bit Estéreo."
                ),
                suggestion="Instale o FFmpeg para habilitar suporte completo a arquivos MP3.",
            )
        )
        _standardize_via_python_fallback(source_path, output_path)

    specs = validate_audio_invariant(output_path)
    return specs, warnings


def compute_waveform_peaks(wav_path: Path, num_bars: int = 120) -> list[float]:
    """Compute normalized [0.0..1.0] visual amplitude peaks for fast DAW waveform preview."""
    data, _ = sf.read(str(wav_path), dtype="float32", always_2d=True)
    if data.shape[0] == 0:
        return [0.0] * num_bars

    mono_abs = np.max(np.abs(data), axis=1)
    total = mono_abs.shape[0]
    bars = min(num_bars, total) if total > 0 else 1
    edges = np.linspace(0, total, bars + 1, dtype=int)
    peaks: list[float] = []
    for i in range(bars):
        start, end = int(edges[i]), int(edges[i + 1])
        segment = mono_abs[start:end] if end > start else mono_abs[start : start + 1]
        peaks.append(float(np.max(segment)) if segment.size > 0 else 0.0)

    max_peak = max(peaks) if peaks else 0.0
    if max_peak > 1e-6:
        peaks = [round(p / max_peak, 4) for p in peaks]
    else:
        peaks = [0.0 for _ in peaks]
    return peaks


_PITCH_CLASSES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]


def estimate_initial_beat_grid(wav_path: Path, specs: AudioSpecs) -> BeatGrid:
    """Estimate initial musical key and beat grid with sample-accurate BeatMarker positions."""
    data, sr = sf.read(str(wav_path), dtype="float32", always_2d=True)
    mono = np.mean(data, axis=1) if data.size > 0 else np.zeros(1, dtype=np.float32)

    # Lightweight spectral key estimate from dominant pitch class
    key_name = "C"
    key_conf = 0.25
    if mono.size >= 2048:
        window_size = min(65536, mono.size)
        segment = mono[:window_size] * np.hanning(window_size)
        spectrum = np.abs(np.fft.rfft(segment))
        freqs = np.fft.rfftfreq(window_size, d=1.0 / float(sr))
        valid = (freqs >= 65.0) & (freqs <= 2000.0)
        if np.any(valid):
            sub_spec = spectrum[valid]
            sub_freqs = freqs[valid]
            peak_idx = int(np.argmax(sub_spec))
            peak_freq = float(sub_freqs[peak_idx])
            if peak_freq > 0 and float(sub_spec[peak_idx]) > 1e-4:
                midi = int(round(69 + 12 * math.log2(peak_freq / 440.0)))
                key_name = _PITCH_CLASSES[midi % 12]
                key_conf = 0.55

    # Lightweight onset-envelope tempo estimate with musical fallback (120 BPM)
    bpm = 120.0
    bpm_conf = 0.35
    hop = 512
    if mono.size > hop * 40:
        num_frames = mono.size // hop
        framed = mono[: num_frames * hop].reshape(num_frames, hop)
        rms = np.sqrt(np.mean(framed**2, axis=1))
        onset = np.maximum(0.0, np.diff(rms, prepend=rms[0]))
        if float(np.max(onset)) > 1e-5:
            onset = onset - float(np.mean(onset))
            ac = np.correlate(onset, onset, mode="full")[onset.size - 1 :]
            fps = float(sr) / float(hop)
            min_lag = max(1, int(round(fps * 60.0 / 180.0)))
            max_lag = min(ac.size - 1, int(round(fps * 60.0 / 70.0)))
            if max_lag > min_lag:
                best_lag = min_lag + int(np.argmax(ac[min_lag : max_lag + 1]))
                if ac[0] > 0 and ac[best_lag] > 0.15 * ac[0]:
                    bpm = round(60.0 * fps / float(best_lag), 1)
                    bpm_conf = round(min(0.9, float(ac[best_lag] / ac[0])), 2)

    beats: list[BeatMarker] = []
    seconds_per_beat = 60.0 / bpm
    samples_per_beat = seconds_per_beat * float(sr)
    total_samples = specs.num_samples
    beats_per_bar = 4

    beat_idx = 0
    while True:
        sample_pos = int(round(beat_idx * samples_per_beat))
        if sample_pos >= total_samples:
            break
        bar_number = (beat_idx // beats_per_bar) + 1
        beat_in_bar = (beat_idx % beats_per_bar) + 1
        beats.append(
            BeatMarker(
                index=beat_idx,
                time_seconds=round(sample_pos / float(sr), 6),
                sample_position=sample_pos,
                bar_number=bar_number,
                beat_in_bar=beat_in_bar,
                is_downbeat=(beat_in_bar == 1),
            )
        )
        beat_idx += 1

    return BeatGrid(
        bpm=bpm,
        bpm_confidence=bpm_conf,
        time_signature_numerator=beats_per_bar,
        time_signature_denominator=4,
        musical_key=key_name,
        musical_scale="major",
        key_confidence=key_conf,
        beats=beats,
    )
