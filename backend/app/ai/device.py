"""Automatic compute device detection (CUDA -> MPS -> CPU), VRAM/RAM cleanup, and fast mock AI mode."""

from __future__ import annotations

import gc
import importlib.util
from dataclasses import dataclass
from typing import Optional

from app.config import Settings, get_settings


@dataclass(frozen=True)
class ComputeDeviceInfo:
    """Resolved compute backend for AI audio inference."""

    device: str  # "cuda" | "mps" | "cpu"
    label: str
    mock_ai_mode: bool
    vram_gb: Optional[float] = None


def detect_compute_device(settings: Optional[Settings] = None) -> ComputeDeviceInfo:
    """Detect GPU (CUDA or Apple MPS) automatically with CPU fallback and mock-mode support."""
    cfg = settings or get_settings()

    if cfg.mock_ai_mode:
        return ComputeDeviceInfo(
            device="cpu",
            label="Modo Simulado Rápido (STEMFORGE_MOCK_AI=1)",
            mock_ai_mode=True,
            vram_gb=None,
        )

    if importlib.util.find_spec("torch") is not None:
        try:
            import torch  # type: ignore[import-not-found]

            if torch.cuda.is_available():
                props = torch.cuda.get_device_properties(0)
                vram_gb = round(props.total_memory / (1024**3), 1)
                return ComputeDeviceInfo(
                    device="cuda",
                    label=f"GPU CUDA · {props.name} ({vram_gb} GB)",
                    mock_ai_mode=False,
                    vram_gb=vram_gb,
                )

            if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
                return ComputeDeviceInfo(
                    device="mps",
                    label="GPU Apple Silicon (MPS)",
                    mock_ai_mode=False,
                    vram_gb=None,
                )
        except Exception:
            pass

    return ComputeDeviceInfo(
        device="cpu",
        label="CPU (Fallback Automático)",
        mock_ai_mode=False,
        vram_gb=None,
    )


def release_compute_memory() -> dict[str, bool]:
    """Explicitly release RAM and GPU VRAM caches between heavy separation stages."""
    gc.collect()
    cuda_cleared = False
    mps_cleared = False

    if importlib.util.find_spec("torch") is not None:
        try:
            import torch  # type: ignore[import-not-found]

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
                if hasattr(torch.cuda, "ipc_collect"):
                    torch.cuda.ipc_collect()
                cuda_cleared = True

            if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
                if hasattr(torch, "mps") and hasattr(torch.mps, "empty_cache"):
                    torch.mps.empty_cache()
                    mps_cleared = True
        except Exception:
            pass

    return {
        "gc_collected": True,
        "cuda_cleared": cuda_cleared,
        "mps_cleared": mps_cleared,
    }
