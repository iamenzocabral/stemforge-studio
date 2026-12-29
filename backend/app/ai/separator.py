"""AI stem separation abstraction and fast phase-aligned MockSeparator (STEMFORGE_MOCK_AI=1)."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Optional

import numpy as np
import soundfile as sf
from scipy.signal import butter, sosfiltfilt

from app.ai.device import ComputeDeviceInfo, detect_compute_device
from app.audio.processor import (
    align_sample_length,
    compute_waveform_peaks,
    validate_audio_invariant,
)
from app.config import (
    Settings,
    TARGET_PCM_SUBTYPE,
    TARGET_SAMPLE_RATE,
    get_settings,
)
from app.models.domain import TrackRole


@dataclass(frozen=True)
class SeparatedStemResult:
    """Validated stem file produced by a separation engine."""

    name: str
    role: TrackRole
    color: str
    audio_path: Path
    num_samples: int
    waveform_peaks: list[float]
    parent_role: Optional[TrackRole] = None


class BaseSeparator(ABC):
    """Contract for all AI stem separation engines (HTDemucs, BS-RoFormer, Mock)."""

    def __init__(self, device_info: ComputeDeviceInfo) -> None:
        self.device_info = device_info

    @abstractmethod
    def separate(
        self,
        master_wav_path: Path,
        stems_dir: Path,
        expected_num_samples: int,
        progress_cb: Optional[Callable[[int, str], None]] = None,
    ) -> list[SeparatedStemResult]:
        """Separate a standardized master WAV into phase-aligned 44100 Hz / 24-bit Stereo stems."""


class MockSeparator(BaseSeparator):
    """Fast deterministic CPU separator for tests/CI without downloading heavy model weights.

    Produces frequency-partitioned stereo stems that strictly preserve:
    - 44100 Hz sample rate
    - 24-bit PCM_24 depth
    - 2 stereo channels
    - exact same num_samples as the standardized master audio
    """

    def separate(
        self,
        master_wav_path: Path,
        stems_dir: Path,
        expected_num_samples: int,
        progress_cb: Optional[Callable[[int, str], None]] = None,
    ) -> list[SeparatedStemResult]:
        stems_dir.mkdir(parents=True, exist_ok=True)
        audio, sr = sf.read(str(master_wav_path), dtype="float64", always_2d=True)
        if sr != TARGET_SAMPLE_RATE:
            raise ValueError(f"Master esperado em {TARGET_SAMPLE_RATE} Hz, recebido {sr} Hz.")

        audio = align_sample_length(audio, expected_num_samples)

        # Zero-phase Butterworth filters keep linear phase alignment across stems.
        can_filter = audio.shape[0] > 64
        if can_filter:
            sos_bass = butter(4, 250.0, btype="lowpass", fs=TARGET_SAMPLE_RATE, output="sos")
            sos_mid = butter(4, [250.0, 3500.0], btype="bandpass", fs=TARGET_SAMPLE_RATE, output="sos")
            sos_high = butter(4, 3500.0, btype="highpass", fs=TARGET_SAMPLE_RATE, output="sos")

            bass = sosfiltfilt(sos_bass, audio, axis=0)
            mid_band = sosfiltfilt(sos_mid, audio, axis=0)
            high_band = sosfiltfilt(sos_high, audio, axis=0)

            # Mid-channel extraction approximates centered vocals; residual becomes other.
            mono_mid = np.mean(mid_band, axis=1, keepdims=True)
            vocals = np.repeat(mono_mid * 0.65, 2, axis=1)
            drums = high_band * 0.75 + (mid_band - vocals) * 0.25
            other = audio - (bass + vocals + drums)
        else:
            bass = audio * 0.25
            vocals = audio * 0.25
            drums = audio * 0.25
            other = audio - (bass + vocals + drums)

        stem_specs: list[tuple[str, TrackRole, str, np.ndarray]] = [
            ("Vocals", TrackRole.VOCALS, "#e59a3c", vocals),
            ("Drums", TrackRole.DRUMS, "#38bdf8", drums),
            ("Bass", TrackRole.BASS, "#2ec486", bass),
            ("Other", TrackRole.OTHER, "#e06c75", other),
        ]

        results: list[SeparatedStemResult] = []
        total = len(stem_specs)
        for idx, (label, role, color, stem_audio) in enumerate(stem_specs, start=1):
            aligned = align_sample_length(np.clip(stem_audio, -1.0, 1.0), expected_num_samples)
            out_path = stems_dir / f"{role.value}.wav"
            sf.write(str(out_path), aligned, TARGET_SAMPLE_RATE, subtype=TARGET_PCM_SUBTYPE)
            verified = validate_audio_invariant(out_path, expected_num_samples=expected_num_samples)
            peaks = compute_waveform_peaks(out_path, num_bars=96)
            results.append(
                SeparatedStemResult(
                    name=label,
                    role=role,
                    color=color,
                    audio_path=out_path,
                    num_samples=verified.num_samples,
                    waveform_peaks=peaks,
                )
            )
            if progress_cb is not None:
                pct = int((idx / total) * 100)
                progress_cb(pct, f"Stem simulado gerado e validado: {label}")

        return results


def get_separator(settings: Optional[Settings] = None) -> BaseSeparator:
    """Resolve the active AI separator respecting STEMFORGE_MOCK_AI and detected hardware."""
    cfg = settings or get_settings()
    device_info = detect_compute_device(cfg)
    if device_info.mock_ai_mode:
        return MockSeparator(device_info)
    # Phase 2 will plug in HTDemucs / BS-RoFormer adapters here; fallback to MockSeparator for now.
    return MockSeparator(device_info)
