"""Runtime configuration and immutable audio invariants for StemForge Studio."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

# Mandatory project audio invariants (AGENTS.md §2.1)
TARGET_SAMPLE_RATE: int = 44100
TARGET_BIT_DEPTH: int = 24
TARGET_CHANNELS: int = 2
TARGET_PCM_SUBTYPE: str = "PCM_24"

ALLOWED_AUDIO_EXTENSIONS: frozenset[str] = frozenset({".wav", ".mp3", ".flac"})
MAX_UPLOAD_SIZE_BYTES: int = 500 * 1024 * 1024  # 500 MB
STREAM_CHUNK_SIZE_BYTES: int = 64 * 1024  # 64 KiB


def _env_truthy(name: str, default: bool = False) -> bool:
    raw = os.getenv(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


@dataclass(frozen=True)
class Settings:
    """Application settings resolved dynamically from environment variables."""

    data_dir: Path
    mock_ai_mode: bool
    ffmpeg_bin: str
    ffprobe_bin: str
    host: str
    port: int

    @property
    def projects_dir(self) -> Path:
        return self.data_dir / "projects"

    @property
    def db_path(self) -> Path:
        return self.data_dir / "stemforge.db"


def get_settings() -> Settings:
    """Read current environment configuration."""
    default_data = Path(__file__).resolve().parents[2] / "data"
    data_dir = Path(os.getenv("STEMFORGE_DATA_DIR", str(default_data))).expanduser().resolve()
    return Settings(
        data_dir=data_dir,
        mock_ai_mode=_env_truthy("STEMFORGE_MOCK_AI", default=False),
        ffmpeg_bin=os.getenv("STEMFORGE_FFMPEG_BIN", "ffmpeg"),
        ffprobe_bin=os.getenv("STEMFORGE_FFPROBE_BIN", "ffprobe"),
        host=os.getenv("STEMFORGE_HOST", "127.0.0.1"),
        port=int(os.getenv("STEMFORGE_PORT", "8000")),
    )
