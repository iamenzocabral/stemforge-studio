"""High-precision float64 multitrack timeline renderer with RBJ 3-band EQ, DJ filter, Mute/Solo, and -1.0 dBTP true-peak limiter."""

from __future__ import annotations

import json
import math
import re
import subprocess
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Optional

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly, sosfilt

from app.ai.dsp_utils import compute_level_metrics
from app.audio.diagnostics import inspect_system_health
from app.audio.processor import (
    AudioProcessingError,
    align_sample_length,
    validate_audio_invariant,
)
from app.audio.transform import process_cached_audio_transform
from app.config import (
    Settings,
    TARGET_BIT_DEPTH,
    TARGET_CHANNELS,
    TARGET_PCM_SUBTYPE,
    TARGET_SAMPLE_RATE,
    get_settings,
)
from app.models.domain import (
    ExportFormat,
    ExportMode,
    ExportResult,
    MixerChannelState,
    Project,
    Track,
    TrackRole,
)

# -1.0 dBTP true-peak ceiling (~0.8912509)
TRUE_PEAK_CEILING_DB: float = -1.0
TRUE_PEAK_CEILING_LINEAR: float = float(10.0 ** (TRUE_PEAK_CEILING_DB / 20.0))

_SAFE_SLUG_RE = re.compile(r"[^A-Za-z0-9_\-]+")


def _slug(name: str) -> str:
    return _SAFE_SLUG_RE.sub("_", name.strip()).strip("_")[:48] or "stemforge"


def db_to_linear(db: float) -> float:
    if not math.isfinite(db) or db <= -60.0:
        return 0.0
    return float(10.0 ** (min(24.0, max(-60.0, db)) / 20.0))


def resolve_audible_tracks(tracks: list[Track]) -> list[Track]:
    """Return playable leaf tracks obeying exact DAW Mute & multi-Solo rules."""
    leaf_tracks = [t for t in tracks if t.is_leaf and t.role != TrackRole.MASTER]
    candidates = leaf_tracks if leaf_tracks else list(tracks)
    any_solo = any(t.mixer.solo for t in candidates)
    audible: list[Track] = []
    for trk in candidates:
        is_audible = (trk.mixer.solo and not trk.mixer.mute) if any_solo else (not trk.mixer.mute)
        if is_audible:
            audible.append(trk)
    return audible


# ------------------------------------------------------------------
# RBJ Audio EQ Cookbook Second-Order Biquad Filters (float64)
# ------------------------------------------------------------------
def _rbj_lowshelf_sos(freq_hz: float, gain_db: float, sr: int = TARGET_SAMPLE_RATE, q: float = 0.707) -> np.ndarray:
    a_val = 10.0 ** (gain_db / 40.0)
    w0 = 2.0 * math.pi * freq_hz / float(sr)
    cos_w0 = math.cos(w0)
    sin_w0 = math.sin(w0)
    alpha = sin_w0 / (2.0 * q)
    two_sqrt_a_alpha = 2.0 * math.sqrt(a_val) * alpha

    b0 = a_val * ((a_val + 1.0) - (a_val - 1.0) * cos_w0 + two_sqrt_a_alpha)
    b1 = 2.0 * a_val * ((a_val - 1.0) - (a_val + 1.0) * cos_w0)
    b2 = a_val * ((a_val + 1.0) - (a_val - 1.0) * cos_w0 - two_sqrt_a_alpha)
    a0 = (a_val + 1.0) + (a_val - 1.0) * cos_w0 + two_sqrt_a_alpha
    a1 = -2.0 * ((a_val - 1.0) + (a_val + 1.0) * cos_w0)
    a2 = (a_val + 1.0) + (a_val - 1.0) * cos_w0 - two_sqrt_a_alpha
    return np.array([[b0 / a0, b1 / a0, b2 / a0, 1.0, a1 / a0, a2 / a0]], dtype=np.float64)


def _rbj_highshelf_sos(freq_hz: float, gain_db: float, sr: int = TARGET_SAMPLE_RATE, q: float = 0.707) -> np.ndarray:
    a_val = 10.0 ** (gain_db / 40.0)
    w0 = 2.0 * math.pi * freq_hz / float(sr)
    cos_w0 = math.cos(w0)
    sin_w0 = math.sin(w0)
    alpha = sin_w0 / (2.0 * q)
    two_sqrt_a_alpha = 2.0 * math.sqrt(a_val) * alpha

    b0 = a_val * ((a_val + 1.0) + (a_val - 1.0) * cos_w0 + two_sqrt_a_alpha)
    b1 = -2.0 * a_val * ((a_val - 1.0) + (a_val + 1.0) * cos_w0)
    b2 = a_val * ((a_val + 1.0) + (a_val - 1.0) * cos_w0 - two_sqrt_a_alpha)
    a0 = (a_val + 1.0) - (a_val - 1.0) * cos_w0 + two_sqrt_a_alpha
    a1 = 2.0 * ((a_val - 1.0) - (a_val + 1.0) * cos_w0)
    a2 = (a_val + 1.0) - (a_val - 1.0) * cos_w0 - two_sqrt_a_alpha
    return np.array([[b0 / a0, b1 / a0, b2 / a0, 1.0, a1 / a0, a2 / a0]], dtype=np.float64)


def _rbj_peaking_sos(freq_hz: float, gain_db: float, sr: int = TARGET_SAMPLE_RATE, q: float = 1.0) -> np.ndarray:
    a_val = 10.0 ** (gain_db / 40.0)
    w0 = 2.0 * math.pi * freq_hz / float(sr)
    cos_w0 = math.cos(w0)
    sin_w0 = math.sin(w0)
    alpha = sin_w0 / (2.0 * q)

    b0 = 1.0 + alpha * a_val
    b1 = -2.0 * cos_w0
    b2 = 1.0 - alpha * a_val
    a0 = 1.0 + alpha / a_val
    a1 = -2.0 * cos_w0
    a2 = 1.0 - alpha / a_val
    return np.array([[b0 / a0, b1 / a0, b2 / a0, 1.0, a1 / a0, a2 / a0]], dtype=np.float64)


def _rbj_lowpass_sos(freq_hz: float, q: float, sr: int = TARGET_SAMPLE_RATE) -> np.ndarray:
    fc = min(sr * 0.45, max(20.0, freq_hz))
    w0 = 2.0 * math.pi * fc / float(sr)
    cos_w0 = math.cos(w0)
    sin_w0 = math.sin(w0)
    alpha = sin_w0 / (2.0 * max(0.2, q))

    b0 = (1.0 - cos_w0) * 0.5
    b1 = 1.0 - cos_w0
    b2 = (1.0 - cos_w0) * 0.5
    a0 = 1.0 + alpha
    a1 = -2.0 * cos_w0
    a2 = 1.0 - alpha
    return np.array([[b0 / a0, b1 / a0, b2 / a0, 1.0, a1 / a0, a2 / a0]], dtype=np.float64)


def _rbj_highpass_sos(freq_hz: float, q: float, sr: int = TARGET_SAMPLE_RATE) -> np.ndarray:
    fc = min(sr * 0.45, max(20.0, freq_hz))
    w0 = 2.0 * math.pi * fc / float(sr)
    cos_w0 = math.cos(w0)
    sin_w0 = math.sin(w0)
    alpha = sin_w0 / (2.0 * max(0.2, q))

    b0 = (1.0 + cos_w0) * 0.5
    b1 = -(1.0 + cos_w0)
    b2 = (1.0 + cos_w0) * 0.5
    a0 = 1.0 + alpha
    a1 = -2.0 * cos_w0
    a2 = 1.0 - alpha
    return np.array([[b0 / a0, b1 / a0, b2 / a0, 1.0, a1 / a0, a2 / a0]], dtype=np.float64)


def apply_track_channel_strip(
    audio: np.ndarray,
    mixer: MixerChannelState,
    sample_rate: int = TARGET_SAMPLE_RATE,
) -> np.ndarray:
    """Apply phase invert, 3-band EQ, bipolar DJ filter, explicit HPF/LPF, stereo pan, and natural dB volume."""
    if audio.shape[0] == 0:
        return audio

    out = audio.astype(np.float64, copy=True)

    if mixer.phase_invert:
        out = -out

    # 3-Band EQ (matches Web Audio engine: Low 100Hz, Mid 1000Hz, High 8000Hz)
    if abs(mixer.eq_low_db) > 0.05:
        out = sosfilt(_rbj_lowshelf_sos(100.0, mixer.eq_low_db, sample_rate), out, axis=0)
    if abs(mixer.eq_mid_db) > 0.05:
        out = sosfilt(_rbj_peaking_sos(1000.0, mixer.eq_mid_db, sample_rate, q=1.0), out, axis=0)
    if abs(mixer.eq_high_db) > 0.05:
        out = sosfilt(_rbj_highshelf_sos(8000.0, mixer.eq_high_db, sample_rate), out, axis=0)

    # Single Bipolar DJ Filter (matches frontend computeDjFilterParams)
    dj = float(mixer.dj_filter or 0.0)
    if abs(dj) >= 0.02:
        amount = abs(dj)
        q = 1.0 + 2.4 * amount
        if dj < 0:
            freq = 18000.0 * ((85.0 / 18000.0) ** amount)
            out = sosfilt(_rbj_lowpass_sos(freq, q, sample_rate), out, axis=0)
        else:
            freq = 30.0 * ((9500.0 / 30.0) ** amount)
            out = sosfilt(_rbj_highpass_sos(freq, q, sample_rate), out, axis=0)

    # Optional explicit high-pass / low-pass filters
    if mixer.high_pass_hz is not None and mixer.high_pass_hz > 20.0:
        out = sosfilt(_rbj_highpass_sos(mixer.high_pass_hz, 0.707, sample_rate), out, axis=0)
    if mixer.low_pass_hz is not None and mixer.low_pass_hz < 19500.0:
        out = sosfilt(_rbj_lowpass_sos(mixer.low_pass_hz, 0.707, sample_rate), out, axis=0)

    # Equal-power stereo panning (matching Web Audio StereoPannerNode balance)
    pan = float(np.clip(mixer.pan, -1.0, 1.0))
    if abs(pan) > 1e-4:
        if pan <= 0.0:
            x = (pan + 1.0) * math.pi * 0.5  # 0 .. pi/2
            gain_l = 1.0
            gain_r = math.sin(x)
            cross_r_to_l = math.cos(x)
            left = out[:, 0] * gain_l + out[:, 1] * cross_r_to_l
            right = out[:, 1] * gain_r
        else:
            x = pan * math.pi * 0.5  # 0 .. pi/2
            gain_l = math.cos(x)
            gain_r = 1.0
            cross_l_to_r = math.sin(x)
            left = out[:, 0] * gain_l
            right = out[:, 1] * gain_r + out[:, 0] * cross_l_to_r
        out = np.column_stack([left, right])

    gain = db_to_linear(mixer.volume_db)
    return out * gain


def measure_true_peak_linear(audio: np.ndarray, oversample: int = 4) -> float:
    """Measure inter-sample true peak amplitude using 4x polyphase oversampling (ITU-R BS.1770 style)."""
    if audio.shape[0] == 0:
        return 0.0
    if audio.shape[0] < 16:
        return float(np.max(np.abs(audio)))
    upsampled = resample_poly(audio, up=oversample, down=1, axis=0)
    return float(np.max(np.abs(upsampled)))


def apply_true_peak_limiter(
    audio: np.ndarray,
    ceiling_dbtp: float = TRUE_PEAK_CEILING_DB,
    sample_rate: int = TARGET_SAMPLE_RATE,
) -> tuple[np.ndarray, float, float]:
    """Apply a smooth lookahead soft-knee True-Peak limiter guaranteeing <= -1.0 dBTP (zero clipping)."""
    if audio.shape[0] == 0:
        return audio, -120.0, -120.0

    ceiling = float(10.0 ** (ceiling_dbtp / 20.0))
    # Slightly conservative internal target (-1.08 dBTP) so inter-sample reconstruction stays strictly <= -1.0 dBTP
    target_ceiling = float(10.0 ** ((ceiling_dbtp - 0.08) / 20.0))
    n = audio.shape[0]

    # Step 1: Measure 4x oversampled peak envelope mapped back to per-sample peak demand
    upsampled = resample_poly(audio, up=4, down=1, axis=0)
    up_abs = np.max(np.abs(upsampled), axis=1)
    # Reshape into blocks of 4 oversampled points per original sample
    usable = (up_abs.shape[0] // 4) * 4
    sample_tp_env = np.max(up_abs[:usable].reshape(-1, 4), axis=1)
    if sample_tp_env.shape[0] < n:
        sample_tp_env = np.pad(sample_tp_env, (0, n - sample_tp_env.shape[0]), mode="edge")
    else:
        sample_tp_env = sample_tp_env[:n]

    # Step 2: Short lookahead max window (3 ms) so transients are anticipated smoothly without overshoot
    lookahead = max(1, int(round(0.003 * sample_rate)))
    if lookahead > 1 and n > lookahead:
        # Fast sliding-window max via chunked stride or max-filter
        from scipy.ndimage import maximum_filter1d

        peak_env = maximum_filter1d(sample_tp_env, size=lookahead, mode="nearest")
    else:
        peak_env = sample_tp_env

    # Step 3: Compute desired gain curve with smooth exponential release (~55 ms)
    desired_gain = np.where(peak_env > target_ceiling, target_ceiling / np.maximum(peak_env, 1e-12), 1.0)
    attack_coeff = math.exp(-1.0 / max(1.0, 0.0015 * sample_rate))
    release_coeff = math.exp(-1.0 / max(1.0, 0.055 * sample_rate))

    smoothed_gain = np.ones(n, dtype=np.float64)
    g = 1.0
    for i in range(n):
        target_g = float(desired_gain[i])
        if target_g < g:
            g = attack_coeff * g + (1.0 - attack_coeff) * target_g
            if target_g < g:
                g = min(g, target_g)  # instant brickwall safety on sharp transients
        else:
            g = release_coeff * g + (1.0 - release_coeff) * target_g
        smoothed_gain[i] = g

    limited = audio * smoothed_gain[:, np.newaxis]

    # Step 4: Gentle soft-clipping knee approaching ceiling + exact true-peak ceiling verification pass
    soft_knee = target_ceiling * 0.96
    abs_lim = np.abs(limited)
    over_mask = abs_lim > soft_knee
    if np.any(over_mask):
        headroom = max(1e-6, target_ceiling - soft_knee)
        excess = (abs_lim[over_mask] - soft_knee) / headroom
        shaped = soft_knee + headroom * np.tanh(excess)
        limited[over_mask] = np.sign(limited[over_mask]) * shaped

    # Final exact true-peak check: if 4x inter-sample peak still slightly nudges above ceiling, apply micro-trim
    tp_lin = measure_true_peak_linear(limited, oversample=4)
    if tp_lin > ceiling:
        limited = limited * (ceiling / tp_lin) * 0.999
        tp_lin = measure_true_peak_linear(limited, oversample=4)

    sample_peak_lin = float(np.max(np.abs(limited)))
    sample_peak_db = round(20.0 * math.log10(sample_peak_lin), 2) if sample_peak_lin > 1e-6 else -120.0
    true_peak_db = round(20.0 * math.log10(tp_lin), 2) if tp_lin > 1e-6 else -120.0
    return limited, sample_peak_db, true_peak_db


def _encode_audio_file(
    *,
    audio: np.ndarray,
    output_path: Path,
    export_format: ExportFormat,
    settings: Settings,
) -> tuple[Path, str]:
    """Write float64 stereo audio to WAV 24-bit, FLAC, or MP3 320 kbps."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    safe = np.clip(audio, -1.0, 1.0)

    if export_format == ExportFormat.WAV24:
        sf.write(str(output_path), safe, TARGET_SAMPLE_RATE, subtype=TARGET_PCM_SUBTYPE)
        validate_audio_invariant(output_path, expected_num_samples=safe.shape[0])
        return output_path, "audio/wav"

    if export_format == ExportFormat.FLAC:
        sf.write(str(output_path), safe, TARGET_SAMPLE_RATE, format="FLAC", subtype="PCM_24")
        return output_path, "audio/flac"

    if export_format == ExportFormat.MP3_320:
        health = inspect_system_health(settings)
        if not health.ffmpeg_available or not health.ffmpeg_path:
            raise AudioProcessingError(
                "FFmpeg não encontrado no sistema para codificar MP3 320 kbps. "
                "Instale o FFmpeg ou exporte em WAV 24-bit / FLAC."
            )
        tmp_wav = output_path.with_suffix(".tmp.wav")
        try:
            sf.write(str(tmp_wav), safe, TARGET_SAMPLE_RATE, subtype=TARGET_PCM_SUBTYPE)
            cmd = [
                health.ffmpeg_path,
                "-y",
                "-v",
                "error",
                "-i",
                str(tmp_wav),
                "-ar",
                str(TARGET_SAMPLE_RATE),
                "-ac",
                "2",
                "-c:a",
                "libmp3lame",
                "-b:a",
                "320k",
                str(output_path),
            ]
            proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
            if proc.returncode != 0:
                raise AudioProcessingError(f"Falha ao codificar MP3 320 kbps: {proc.stderr.strip()}")
        finally:
            tmp_wav.unlink(missing_ok=True)
        return output_path, "audio/mpeg"

    raise AudioProcessingError(f"Formato de exportação não suportado: {export_format}")


def _compute_timeline_total_samples(tracks: list[Track], fallback_num_samples: int) -> int:
    max_end = max(1, fallback_num_samples)
    for trk in tracks:
        for clip in trk.clips:
            if clip.muted or clip.duration_samples <= 0:
                continue
            rate = 1.0 if clip.processed_cache_key else (clip.time_stretch_ratio if clip.time_stretch_ratio > 0 else 1.0)
            clip_end = clip.start_sample + int(round(clip.duration_samples / rate))
            if clip_end > max_end:
                max_end = clip_end
    return max_end


def _render_single_track_timeline(
    *,
    track: Track,
    total_samples: int,
    cache_dir: Path,
    settings: Settings,
) -> np.ndarray:
    """Reconstruct a single track's timeline from all its clips in float64 precision and apply track mixer DSP."""
    buf = np.zeros((total_samples, 2), dtype=np.float64)

    for clip in track.clips:
        if clip.muted or clip.duration_samples <= 0:
            continue

        # Resolve clip audio (either pre-cached offline transform, on-the-fly cached transform, or raw source slice)
        src_path = Path(clip.source_audio_path) if clip.source_audio_path else (Path(track.audio_path) if track.audio_path else None)
        if src_path is None or not src_path.exists():
            continue

        needs_transform = (
            abs(clip.pitch_semitones) > 1e-4
            or abs(clip.time_stretch_ratio - 1.0) > 1e-4
            or bool(clip.reversed)
        )

        if clip.processed_cache_key and (cache_dir / f"{clip.processed_cache_key}.wav").exists():
            clip_audio, _ = sf.read(str(cache_dir / f"{clip.processed_cache_key}.wav"), dtype="float64", always_2d=True)
        elif needs_transform:
            res = process_cached_audio_transform(
                source_path=src_path,
                cache_dir=cache_dir,
                pitch_semitones=clip.pitch_semitones,
                speed_ratio=clip.time_stretch_ratio,
                reversed_flag=bool(clip.reversed),
                offset_samples=clip.offset_samples,
                duration_samples=clip.duration_samples,
                settings=settings,
            )
            clip_audio, _ = sf.read(str(res.audio_path), dtype="float64", always_2d=True)
        else:
            full_src, _ = sf.read(str(src_path), dtype="float64", always_2d=True)
            s0 = min(max(0, clip.offset_samples), full_src.shape[0])
            s1 = min(full_src.shape[0], s0 + clip.duration_samples)
            clip_audio = full_src[s0:s1, :].copy()

        if clip_audio.shape[0] == 0:
            continue

        # Clip gain
        clip_audio *= db_to_linear(clip.gain_db)

        # Clip fades (smooth cosine ramps + micro anti-click fade when fade is tiny)
        c_len = clip_audio.shape[0]
        fade_in = min(max(0, clip.fade_in_samples), c_len // 2)
        fade_out = min(max(0, clip.fade_out_samples), c_len // 2)
        if fade_in > 1:
            ramp_in = 0.5 * (1.0 - np.cos(np.linspace(0.0, np.pi, fade_in, dtype=np.float64)))
            clip_audio[:fade_in, :] *= ramp_in[:, np.newaxis]
        if fade_out > 1:
            ramp_out = 0.5 * (1.0 + np.cos(np.linspace(0.0, np.pi, fade_out, dtype=np.float64)))
            clip_audio[c_len - fade_out :, :] *= ramp_out[:, np.newaxis]

        # Accumulate into track buffer at exact clip.start_sample
        dest_start = max(0, clip.start_sample)
        dest_end = min(total_samples, dest_start + c_len)
        write_len = dest_end - dest_start
        if write_len > 0:
            buf[dest_start:dest_end, :] += clip_audio[:write_len, :]

    return apply_track_channel_strip(buf, track.mixer, sample_rate=TARGET_SAMPLE_RATE)


@dataclass(frozen=True)
class RenderPlanParams:
    export_id: str
    mode: ExportMode
    export_format: ExportFormat
    loop_start_seconds: Optional[float] = None
    loop_end_seconds: Optional[float] = None
    global_speed_ratio: float = 1.0


def render_project_export(
    *,
    project: Project,
    project_dirs: dict[str, Path],
    params: RenderPlanParams,
    settings: Optional[Settings] = None,
    progress_cb: Optional[Callable[[int, str], None]] = None,
) -> ExportResult:
    """Render full remix, loop region, or active stems ZIP in float64 with -1.0 dBTP true-peak master limiting."""
    cfg = settings or get_settings()
    exports_dir = project_dirs["exports"]
    exports_dir.mkdir(parents=True, exist_ok=True)
    cache_dir = project_dirs["cache_transforms"]
    cache_dir.mkdir(parents=True, exist_ok=True)

    audible_tracks = resolve_audible_tracks(project.tracks)
    total_samples = _compute_timeline_total_samples(project.tracks, project.num_samples)

    if progress_cb:
        progress_cb(15, f"Reconstruindo timeline em float64 ({len(audible_tracks)} faixas ativas)...")

    # Determine output slice bounds (full timeline vs loop region)
    slice_start = 0
    slice_end = total_samples
    if params.mode == ExportMode.LOOP_REGION:
        if params.loop_start_seconds is None or params.loop_end_seconds is None:
            raise AudioProcessingError("Informe início e fim da região de loop para exportar apenas o loop.")
        slice_start = max(0, int(round(params.loop_start_seconds * TARGET_SAMPLE_RATE)))
        slice_end = min(total_samples, int(round(params.loop_end_seconds * TARGET_SAMPLE_RATE)))
        if slice_end <= slice_start:
            raise AudioProcessingError("A região de loop selecionada é inválida ou vazia.")

    rendered_tracks: list[tuple[Track, np.ndarray]] = []
    num_audible = max(1, len(audible_tracks))
    for idx, trk in enumerate(audible_tracks, start=1):
        trk_audio = _render_single_track_timeline(
            track=trk,
            total_samples=total_samples,
            cache_dir=cache_dir,
            settings=cfg,
        )
        rendered_tracks.append((trk, trk_audio))
        if progress_cb:
            pct = 15 + int((idx / num_audible) * 50)
            progress_cb(pct, f"Renderizando faixa {idx}/{len(audible_tracks)}: {trk.name}")

    safe_proj = _slug(project.name)
    ext_map = {
        ExportFormat.WAV24: "wav",
        ExportFormat.FLAC: "flac",
        ExportFormat.MP3_320: "mp3",
    }
    ext = ext_map[params.export_format]

    # ------------------------------------------------------------------
    # MODE 3: Active Stems Pack (.ZIP)
    # ------------------------------------------------------------------
    if params.mode == ExportMode.STEMS_ZIP:
        if progress_cb:
            progress_cb(75, "Limitando faixas ativas (-1.0 dBTP) e empacotando ZIP para estúdio...")
        zip_name = f"{safe_proj}_stems_{params.export_id}.{ext}.zip" if params.export_format != ExportFormat.WAV24 else f"{safe_proj}_stems_{params.export_id}.zip"
        zip_path = exports_dir / zip_name
        exported_names: list[str] = []
        max_sample_pk = -120.0
        max_true_pk = -120.0
        manifest_tracks: list[dict] = []

        tmp_stem_dir = exports_dir / f"_tmp_{params.export_id}"
        tmp_stem_dir.mkdir(parents=True, exist_ok=True)
        try:
            with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
                for idx, (trk, trk_audio) in enumerate(rendered_tracks, start=1):
                    seg = trk_audio[slice_start:slice_end, :]
                    if abs(params.global_speed_ratio - 1.0) > 1e-4:
                        tmp_raw = tmp_stem_dir / f"_raw_{idx}.wav"
                        sf.write(str(tmp_raw), np.clip(seg, -1.0, 1.0), TARGET_SAMPLE_RATE, subtype=TARGET_PCM_SUBTYPE)
                        tr = process_cached_audio_transform(
                            source_path=tmp_raw,
                            cache_dir=cache_dir,
                            speed_ratio=params.global_speed_ratio,
                            settings=cfg,
                        )
                        seg, _ = sf.read(str(tr.audio_path), dtype="float64", always_2d=True)
                        tmp_raw.unlink(missing_ok=True)

                    limited_trk, spk_db, tpk_db = apply_true_peak_limiter(seg, TRUE_PEAK_CEILING_DB)
                    max_sample_pk = max(max_sample_pk, spk_db)
                    max_true_pk = max(max_true_pk, tpk_db)

                    stem_filename = f"{idx:02d}_{_slug(trk.name)}.{ext}"
                    stem_out = tmp_stem_dir / stem_filename
                    _encode_audio_file(
                        audio=limited_trk,
                        output_path=stem_out,
                        export_format=params.export_format,
                        settings=cfg,
                    )
                    zf.write(stem_out, arcname=stem_filename)
                    exported_names.append(trk.name)
                    manifest_tracks.append(
                        {
                            "file": stem_filename,
                            "track_id": trk.id,
                            "name": trk.name,
                            "role": trk.role.value,
                            "num_samples": int(limited_trk.shape[0]),
                            "sample_peak_dbfs": spk_db,
                            "true_peak_dbtp": tpk_db,
                        }
                    )

                manifest_payload = {
                    "project_id": project.id,
                    "project_name": project.name,
                    "bpm": round(project.beat_grid.bpm * params.global_speed_ratio, 2),
                    "musical_key": f"{project.beat_grid.musical_key} {project.beat_grid.musical_scale}",
                    "sample_rate": TARGET_SAMPLE_RATE,
                    "bit_depth": TARGET_BIT_DEPTH,
                    "format": params.export_format.value,
                    "tracks": manifest_tracks,
                }
                zf.writestr("session_manifest.json", json.dumps(manifest_payload, ensure_ascii=False, indent=2))
        finally:
            import shutil

            shutil.rmtree(tmp_stem_dir, ignore_errors=True)

        out_samples = int(round((slice_end - slice_start) / params.global_speed_ratio))
        return ExportResult(
            export_id=params.export_id,
            project_id=project.id,
            mode=params.mode,
            format=params.export_format,
            status="completed",
            filename=zip_name,
            file_path=str(zip_path),
            download_url=f"/api/v1/projects/{project.id}/exports/{params.export_id}/download",
            media_type="application/zip",
            file_size_bytes=zip_path.stat().st_size,
            sample_rate=TARGET_SAMPLE_RATE,
            bit_depth=TARGET_BIT_DEPTH,
            channels=TARGET_CHANNELS,
            num_samples=out_samples,
            duration_seconds=round(out_samples / float(TARGET_SAMPLE_RATE), 4),
            sample_peak_dbfs=max_sample_pk,
            true_peak_dbtp=max_true_pk,
            rms_dbfs=-120.0,
            exported_tracks=exported_names,
        )

    # ------------------------------------------------------------------
    # MODE 1 (Full Mix) & MODE 2 (Loop Region) — Master Bus + -1.0 dBTP Limiter
    # ------------------------------------------------------------------
    if progress_cb:
        progress_cb(72, "Somando barramento mestre e aplicando limitador true-peak em -1.0 dBTP...")

    master_bus = np.zeros((total_samples, 2), dtype=np.float64)
    for _, trk_audio in rendered_tracks:
        master_bus += trk_audio

    # Slice exact full timeline or loop region
    mix_slice = master_bus[slice_start:slice_end, :]

    # Apply master fader / master mute
    if project.master_mixer.mute:
        mix_slice = np.zeros_like(mix_slice)
    else:
        mix_slice = mix_slice * db_to_linear(project.master_mixer.volume_db)

    # Optional global remix speed stretch
    if abs(params.global_speed_ratio - 1.0) > 1e-4 and mix_slice.shape[0] > 0:
        # Normalize temporarily if > 1.0 before sending through 24-bit WAV transform, then restore scale before limiter
        peak_pre = float(np.max(np.abs(mix_slice)))
        headroom_scale = (0.95 / peak_pre) if peak_pre > 0.95 else 1.0
        tmp_speed_in = exports_dir / f"_speed_{params.export_id}.wav"
        try:
            sf.write(
                str(tmp_speed_in),
                np.clip(mix_slice * headroom_scale, -1.0, 1.0),
                TARGET_SAMPLE_RATE,
                subtype=TARGET_PCM_SUBTYPE,
            )
            tr = process_cached_audio_transform(
                source_path=tmp_speed_in,
                cache_dir=cache_dir,
                speed_ratio=params.global_speed_ratio,
                settings=cfg,
            )
            stretched, _ = sf.read(str(tr.audio_path), dtype="float64", always_2d=True)
            mix_slice = stretched / headroom_scale
        finally:
            tmp_speed_in.unlink(missing_ok=True)

    # Smooth True-Peak Limiter at -1.0 dBTP (strictly preventing any clipping above 0.0 dBFS)
    limited_mix, sample_peak_db, true_peak_db = apply_true_peak_limiter(
        mix_slice,
        ceiling_dbtp=TRUE_PEAK_CEILING_DB,
        sample_rate=TARGET_SAMPLE_RATE,
    )
    rms_db, _ = compute_level_metrics(limited_mix)

    if progress_cb:
        progress_cb(88, f"Codificando arquivo final ({params.export_format.value.upper()})...")

    suffix = "loop" if params.mode == ExportMode.LOOP_REGION else "remix"
    filename = f"{safe_proj}_{suffix}_{params.export_id}.{ext}"
    output_path = exports_dir / filename
    final_path, media_type = _encode_audio_file(
        audio=limited_mix,
        output_path=output_path,
        export_format=params.export_format,
        settings=cfg,
    )

    out_samples = int(limited_mix.shape[0])
    return ExportResult(
        export_id=params.export_id,
        project_id=project.id,
        mode=params.mode,
        format=params.export_format,
        status="completed",
        filename=filename,
        file_path=str(final_path),
        download_url=f"/api/v1/projects/{project.id}/exports/{params.export_id}/download",
        media_type=media_type,
        file_size_bytes=final_path.stat().st_size,
        sample_rate=TARGET_SAMPLE_RATE,
        bit_depth=TARGET_BIT_DEPTH,
        channels=TARGET_CHANNELS,
        num_samples=out_samples,
        duration_seconds=round(out_samples / float(TARGET_SAMPLE_RATE), 4),
        sample_peak_dbfs=sample_peak_db,
        true_peak_dbtp=true_peak_db,
        rms_dbfs=rms_db,
        exported_tracks=[t.name for t, _ in rendered_tracks],
    )
