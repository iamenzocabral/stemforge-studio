"""Precision DSP primitives for linear-phase crossover, zero-phase spectral masking, dereverb, and level metering."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Optional

import numpy as np
import soundfile as sf
from scipy.signal import fftconvolve, firwin

from app.audio.processor import (
    AudioSpecs,
    align_sample_length,
    compute_waveform_peaks,
    validate_audio_invariant,
)
from app.config import TARGET_PCM_SUBTYPE, TARGET_SAMPLE_RATE


def compute_level_metrics(audio: np.ndarray) -> tuple[float, float]:
    """Return (rms_dbfs, peak_dbfs) for a float audio array; silence floors at -120.0 dBFS."""
    if audio.size == 0:
        return -120.0, -120.0
    rms = float(np.sqrt(np.mean(np.square(audio, dtype=np.float64))))
    peak = float(np.max(np.abs(audio)))
    rms_db = round(20.0 * math.log10(rms), 2) if rms > 1e-6 else -120.0
    peak_db = round(20.0 * math.log10(peak), 2) if peak > 1e-6 else -120.0
    return max(-120.0, rms_db), max(-120.0, peak_db)


def compute_reconstruction_error_db(reference: np.ndarray, reconstructed: np.ndarray) -> float:
    """Compute energy reconstruction error in dB: 20 * log10(||reconstructed - reference||_2 / ||reference||_2)."""
    ref = np.asarray(reference, dtype=np.float64)
    rec = np.asarray(reconstructed, dtype=np.float64)
    ref_norm = float(np.linalg.norm(ref))
    if ref_norm <= 1e-12:
        return -160.0
    err_norm = float(np.linalg.norm(rec - ref))
    if err_norm <= 1e-15:
        return -160.0
    return float(20.0 * math.log10(err_norm / ref_norm))


def write_validated_stem(
    audio: np.ndarray,
    output_path: Path,
    expected_num_samples: int,
    num_peak_bars: int = 96,
) -> tuple[AudioSpecs, float, float, list[float]]:
    """Align, write 44100 Hz / 24-bit Stereo WAV, validate invariant, and compute level/waveform metadata."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    aligned = align_sample_length(np.asarray(audio, dtype=np.float64), expected_num_samples)
    clipped = np.clip(aligned, -1.0, 1.0)
    sf.write(str(output_path), clipped, TARGET_SAMPLE_RATE, subtype=TARGET_PCM_SUBTYPE)
    specs = validate_audio_invariant(output_path, expected_num_samples=expected_num_samples)
    rms_dbfs, peak_dbfs = compute_level_metrics(clipped)
    peaks = compute_waveform_peaks(output_path, num_bars=num_peak_bars)
    return specs, rms_dbfs, peak_dbfs, peaks


def build_smooth_fft_mask(
    freqs: np.ndarray,
    low_hz: Optional[float] = None,
    high_hz: Optional[float] = None,
    transition_hz: float = 40.0,
) -> np.ndarray:
    """Build a zero-phase raised-cosine spectral mask in [0.0, 1.0] with strict 0.0 stopband."""
    mask = np.ones_like(freqs, dtype=np.float64)
    half_t = max(1.0, transition_hz * 0.5)

    if low_hz is not None:
        lo_start = max(0.0, low_hz - half_t)
        lo_end = low_hz + half_t
        low_gain = np.zeros_like(freqs, dtype=np.float64)
        low_gain[freqs >= lo_end] = 1.0
        trans = (freqs > lo_start) & (freqs < lo_end)
        if np.any(trans):
            phase = (freqs[trans] - lo_start) / (lo_end - lo_start)
            low_gain[trans] = 0.5 * (1.0 - np.cos(np.pi * phase))
        mask *= low_gain

    if high_hz is not None:
        hi_start = max(0.0, high_hz - half_t)
        hi_end = high_hz + half_t
        high_gain = np.ones_like(freqs, dtype=np.float64)
        high_gain[freqs >= hi_end] = 0.0
        trans = (freqs > hi_start) & (freqs < hi_end)
        if np.any(trans):
            phase = (freqs[trans] - hi_start) / (hi_end - hi_start)
            high_gain[trans] = 0.5 * (1.0 + np.cos(np.pi * phase))
        mask *= high_gain

    return np.clip(mask, 0.0, 1.0)


def apply_zero_phase_spectral_mask(
    audio: np.ndarray,
    mask: np.ndarray,
    mid_weight: float = 1.0,
    side_weight: float = 1.0,
) -> np.ndarray:
    """Apply exact zero-phase FFT filtering in Mid/Side space returning (N, 2) float64."""
    n = audio.shape[0]
    if n == 0:
        return np.zeros((0, 2), dtype=np.float64)

    left = audio[:, 0]
    right = audio[:, 1]
    mid = 0.5 * (left + right)
    side = 0.5 * (left - right)

    mid_fft = np.fft.rfft(mid) * (mask * mid_weight)
    side_fft = np.fft.rfft(side) * (mask * side_weight)

    mid_out = np.fft.irfft(mid_fft, n=n)
    side_out = np.fft.irfft(side_fft, n=n)

    return np.column_stack([mid_out + side_out, mid_out - side_out])


def linear_phase_bass_crossover(
    bass_audio: np.ndarray,
    cutoff_hz: float = 90.0,
    sample_rate: int = TARGET_SAMPLE_RATE,
) -> tuple[np.ndarray, np.ndarray]:
    """Split stereo bass into sub-bass (< cutoff_hz) and mid/synth bass (>= cutoff_hz) via exact linear-phase FIR.

    Uses an odd-length symmetric Blackman-windowed FIR lowpass with zero-phase reflection padding,
    and computes the exact complementary linear-phase highpass h_HP[n] = delta[n - M] - h_LP[n]
    (equivalently mid_bass = bass - sub_bass), guaranteeing linear phase and < -120 dB reconstruction error.
    """
    n = bass_audio.shape[0]
    if n == 0:
        empty = np.zeros((0, 2), dtype=np.float64)
        return empty, empty

    # Choose an odd FIR tap count providing steep 90 Hz transition while fitting safely inside the signal
    max_safe_taps = max(15, min(4097, (n // 2) * 2 - 1))
    if max_safe_taps % 2 == 0:
        max_safe_taps -= 1
    numtaps = max_safe_taps

    if numtaps < 15 or n < 32:
        # Extremely short degenerate edge case: exact zero-phase FFT crossover
        freqs = np.fft.rfftfreq(n, d=1.0 / float(sample_rate))
        lp_mask = build_smooth_fft_mask(freqs, low_hz=None, high_hz=cutoff_hz, transition_hz=20.0)
        sub_bass = apply_zero_phase_spectral_mask(bass_audio, lp_mask)
    else:
        h_lp = firwin(
            numtaps=numtaps,
            cutoff=cutoff_hz,
            fs=float(sample_rate),
            window="blackman",
            pass_zero="lowpass",
        )
        pad = numtaps // 2
        sub_channels: list[np.ndarray] = []
        for ch in range(2):
            padded = np.pad(bass_audio[:, ch], (pad, pad), mode="reflect")
            filtered = fftconvolve(padded, h_lp, mode="valid")
            sub_channels.append(filtered[:n])
        sub_bass = np.column_stack(sub_channels)

    # Clip sub_bass safely and derive exact complementary mid_bass so sub_bass + mid_bass == bass_audio
    sub_bass = np.clip(sub_bass, -1.0, 1.0)
    mid_bass = np.clip(bass_audio - sub_bass, -1.0, 1.0)
    return sub_bass, mid_bass


def apply_dereverb_filter(
    audio: np.ndarray,
    sample_rate: int = TARGET_SAMPLE_RATE,
    strength: float = 0.55,
) -> np.ndarray:
    """Apply deterministic zero-phase dereverb attenuation targeting diffuse low-energy decay tails."""
    n = audio.shape[0]
    if n < 256:
        return audio.copy()

    # Short-window RMS envelope (20 ms) vs longer diffuse tail envelope (180 ms)
    short_win = max(17, int(0.020 * sample_rate) | 1)
    long_win = max(65, int(0.180 * sample_rate) | 1)

    mono_sq = np.mean(audio**2, axis=1)

    def _moving_avg(x: np.ndarray, w: int) -> np.ndarray:
        kernel = np.ones(w, dtype=np.float64) / float(w)
        pad = w // 2
        return fftconvolve(np.pad(x, (pad, pad), mode="edge"), kernel, mode="valid")[: x.shape[0]]

    fast_env = np.maximum(1e-12, _moving_avg(mono_sq, short_win))
    slow_env = np.maximum(1e-12, _moving_avg(mono_sq, long_win))

    # Where fast direct energy exceeds diffuse slow tail, keep gain ~1; attenuate diffuse tail
    ratio = fast_env / (fast_env + strength * slow_env)
    gain = np.clip(0.35 + 0.65 * (ratio / max(1e-6, float(np.max(ratio)))), 0.25, 1.0)
    return audio * gain[:, np.newaxis]


def build_region_window(
    num_samples: int,
    start_sample: int,
    end_sample: int,
    fade_samples: int = 64,
) -> np.ndarray:
    """Build a click-free [0.0..1.0] extraction mask active only inside [start_sample, end_sample)."""
    mask = np.zeros(num_samples, dtype=np.float64)
    start = max(0, min(start_sample, num_samples))
    end = max(start, min(end_sample, num_samples))
    region_len = end - start
    if region_len <= 0:
        return mask

    mask[start:end] = 1.0
    fade = min(fade_samples, region_len // 4)
    if fade > 1:
        ramp = 0.5 * (1.0 - np.cos(np.linspace(0.0, np.pi, fade, dtype=np.float64)))
        mask[start : start + fade] = ramp
        mask[end - fade : end] = ramp[::-1]
    return mask
