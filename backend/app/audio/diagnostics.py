"""External audio tool diagnostics and user-friendly warning builder."""

from __future__ import annotations

import shutil
from typing import Optional

from app.ai.device import detect_compute_device
from app.config import Settings, get_settings
from app.models.domain import SystemHealth, SystemWarning, WarningSeverity


def _resolve_binary(binary_name: str) -> Optional[str]:
    """Return absolute path to executable if found and executable, else None."""
    if not binary_name or not binary_name.strip():
        return None
    return shutil.which(binary_name.strip())


def inspect_system_health(settings: Optional[Settings] = None) -> SystemHealth:
    """Inspect external audio dependencies (FFmpeg/FFprobe) and AI compute capabilities."""
    cfg = settings or get_settings()
    ffmpeg_path = _resolve_binary(cfg.ffmpeg_bin)
    ffprobe_path = _resolve_binary(cfg.ffprobe_bin)
    ffmpeg_available = ffmpeg_path is not None
    ffprobe_available = ffprobe_path is not None

    device_info = detect_compute_device(cfg)
    warnings: list[SystemWarning] = []

    if not ffmpeg_available:
        warnings.append(
            SystemWarning(
                code="FFMPEG_MISSING",
                severity=WarningSeverity.WARNING,
                title="FFmpeg não encontrado no sistema",
                message=(
                    "O FFmpeg não está disponível no PATH. Arquivos WAV e FLAC sem compressão "
                    "continuam sendo processados via motor nativo, mas arquivos MP3 exigem o FFmpeg."
                ),
                suggestion=(
                    "Instale o FFmpeg (Linux: 'sudo apt install ffmpeg', macOS: 'brew install ffmpeg', "
                    "Windows: 'winget install Gyan.FFmpeg') e reinicie o servidor."
                ),
            )
        )

    if not ffprobe_available:
        warnings.append(
            SystemWarning(
                code="FFPROBE_MISSING",
                severity=WarningSeverity.INFO,
                title="FFprobe não encontrado no sistema",
                message=(
                    "O FFprobe não foi detectado. A leitura de metadados avançados de contêineres "
                    "usará o inspetor interno de áudio."
                ),
                suggestion="O FFprobe normalmente é instalado junto com o pacote oficial do FFmpeg.",
            )
        )

    supported_formats = ["WAV", "MP3", "FLAC"] if ffmpeg_available else ["WAV", "FLAC"]

    return SystemHealth(
        status="ok" if ffmpeg_available else "degraded",
        ffmpeg_available=ffmpeg_available,
        ffprobe_available=ffprobe_available,
        ffmpeg_path=ffmpeg_path,
        ffprobe_path=ffprobe_path,
        compute_device=device_info.device,
        compute_device_label=device_info.label,
        mock_ai_mode=device_info.mock_ai_mode,
        supported_formats=supported_formats,
        warnings=warnings,
    )
