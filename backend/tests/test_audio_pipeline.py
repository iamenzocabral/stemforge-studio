"""Automated test suite for StemForge Studio using synthetic in-memory audio."""

from __future__ import annotations

import io
import json
import time
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf
from fastapi.testclient import TestClient

from app.ai.device import detect_compute_device
from app.ai.separator import MockSeparator, get_separator
from app.audio.processor import AudioInvariantError, inspect_wav_specs, validate_audio_invariant
from app.config import Settings, TARGET_BIT_DEPTH, TARGET_CHANNELS, TARGET_SAMPLE_RATE
from app.main import create_app
from app.models.domain import (
    MixerChannelState,
    Project,
    TimelineClip,
    Track,
    TrackRole,
)


def generate_synthetic_wav_bytes(
    *,
    sample_rate: int = 48000,
    duration_seconds: float = 1.5,
    channels: int = 1,
    subtype: str = "PCM_16",
    bpm: float = 120.0,
) -> bytes:
    """Generate a synthetic musical chord + rhythmic pulse WAV strictly in memory."""
    num_frames = int(round(sample_rate * duration_seconds))
    t = np.linspace(0.0, duration_seconds, num_frames, endpoint=False, dtype=np.float64)

    # A4 (440 Hz) + C#5 (554.37 Hz) + E5 (659.25 Hz) chord with rhythmic envelope
    chord = (
        0.35 * np.sin(2.0 * np.pi * 440.0 * t)
        + 0.25 * np.sin(2.0 * np.pi * 554.37 * t)
        + 0.20 * np.sin(2.0 * np.pi * 659.25 * t)
        + 0.15 * np.sin(2.0 * np.pi * 110.0 * t)
    )
    beat_freq = bpm / 60.0
    pulse = 0.55 + 0.45 * np.maximum(0.0, np.sin(2.0 * np.pi * beat_freq * t))
    signal = np.clip(chord * pulse * 0.8, -0.95, 0.95)

    if channels == 2:
        data = np.column_stack([signal, signal * 0.9])
    else:
        data = signal[:, np.newaxis]

    buffer = io.BytesIO()
    sf.write(buffer, data, sample_rate, format="WAV", subtype=subtype)
    return buffer.getvalue()


def _wait_until_project_terminal(client: TestClient, project_id: str, timeout: float = 15.0) -> dict:
    deadline = time.monotonic() + timeout
    last_payload: dict = {}
    while time.monotonic() < deadline:
        resp = client.get(f"/api/v1/projects/{project_id}")
        assert resp.status_code == 200
        last_payload = resp.json()
        if last_payload["status"] in {"ready", "error"}:
            return last_payload
        time.sleep(0.05)
    raise AssertionError(f"Projeto {project_id} não finalizou no tempo limite. Último estado: {last_payload}")


def test_full_ingestion_standardization_streaming_and_websocket(tmp_path: Path) -> None:
    """Validate upload, 44.1kHz/24-bit stereo standardization, disk layout, Range 206, and WS progress."""
    settings = Settings(
        data_dir=tmp_path / "data",
        mock_ai_mode=True,
        ffmpeg_bin="ffmpeg",
        ffprobe_bin="ffprobe",
        host="127.0.0.1",
        port=8000,
    )
    app = create_app(settings)

    # Synthetic 48 kHz mono 16-bit audio -> must be standardized to 44100 Hz, 24-bit, stereo.
    wav_bytes = generate_synthetic_wav_bytes(
        sample_rate=48000,
        duration_seconds=1.25,
        channels=1,
        subtype="PCM_16",
    )

    ws_events: list[dict] = []
    with TestClient(app) as client:
        with client.websocket_connect("/api/v1/ws/events") as ws:
            initial_msg = ws.receive_json()
            assert initial_msg["type"] == "system_status"
            assert initial_msg["health"]["mock_ai_mode"] is True

            upload_resp = client.post(
                "/api/v1/projects/upload",
                files={"file": ("synth_session_48k_mono.wav", wav_bytes, "audio/wav")},
                data={"auto_separate": "false"},
            )
            assert upload_resp.status_code == 202
            upload_data = upload_resp.json()
            project_id = upload_data["project"]["id"]
            assert upload_data["job_id"].startswith("job_")

            # Collect real-time WebSocket progress events until terminal completed event
            deadline = time.monotonic() + 15.0
            while time.monotonic() < deadline:
                event = ws.receive_json()
                ws_events.append(event)
                if event.get("type") == "job_progress" and event.get("project_id") == project_id:
                    if event.get("stage") in {"completed", "failed"}:
                        break

        # Verify WebSocket progress lifecycle
        job_events = [
            e for e in ws_events if e.get("type") == "job_progress" and e.get("project_id") == project_id
        ]
        assert len(job_events) >= 3
        stages = [e["stage"] for e in job_events]
        assert "standardizing" in stages
        assert stages[-1] == "completed"
        assert job_events[-1]["progress"] == 100

        # Verify project record and full data model
        project_data = _wait_until_project_terminal(client, project_id)
        assert project_data["status"] == "ready"
        assert project_data["sample_rate"] == TARGET_SAMPLE_RATE
        assert project_data["bit_depth"] == TARGET_BIT_DEPTH
        assert project_data["channels"] == TARGET_CHANNELS
        assert project_data["num_samples"] > 0
        assert len(project_data["waveform_peaks"]) > 0
        assert project_data["beat_grid"]["bpm"] > 20.0
        assert len(project_data["beat_grid"]["beats"]) >= 1
        assert len(project_data["tracks"]) == 1
        assert len(project_data["tracks"][0]["clips"]) == 1
        assert project_data["tracks"][0]["mixer"]["volume_db"] == 0.0

        # Verify deterministic disk layout & bit-exact WAV invariant
        project_dir = settings.projects_dir / project_id
        master_wav = project_dir / "master" / "master_44100_24bit.wav"
        manifest_path = project_dir / "project.json"
        peaks_path = project_dir / "peaks" / "master_peaks.json"
        assert (project_dir / "source" / "synth_session_48k_mono.wav").exists()
        assert master_wav.exists()
        assert (project_dir / "stems").is_dir()
        assert manifest_path.exists()
        assert peaks_path.exists()

        specs = validate_audio_invariant(master_wav)
        assert specs.sample_rate == 44100
        assert specs.bit_depth == 24
        assert specs.channels == 2
        assert specs.num_samples == project_data["num_samples"]

        manifest_json = json.loads(manifest_path.read_text(encoding="utf-8"))
        assert manifest_json["id"] == project_id

        # Verify on-demand partial HTTP Range streaming (206 Partial Content)
        r1 = client.get(
            f"/api/v1/projects/{project_id}/audio/stream",
            headers={"Range": "bytes=0-4095"},
        )
        assert r1.status_code == 206
        assert r1.headers["accept-ranges"] == "bytes"
        assert r1.headers["content-range"].startswith("bytes 0-4095/")
        assert len(r1.content) == 4096
        assert r1.content[:4] == b"RIFF"

        r2 = client.get(
            f"/api/v1/projects/{project_id}/audio/stream",
            headers={"Range": "bytes=4096-8191"},
        )
        assert r2.status_code == 206
        assert len(r2.content) == 4096

        r_invalid = client.get(
            f"/api/v1/projects/{project_id}/audio/stream",
            headers={"Range": "bytes=999999999-1000000000"},
        )
        assert r_invalid.status_code == 416

        # Verify recent projects list & cleanup delete
        recent = client.get("/api/v1/projects")
        assert recent.status_code == 200
        assert any(p["id"] == project_id for p in recent.json())

        del_resp = client.delete(f"/api/v1/projects/{project_id}")
        assert del_resp.status_code == 204
        assert not project_dir.exists()


def test_mock_ai_separator_enforces_exact_sample_count_and_phase_invariant(tmp_path: Path) -> None:
    """Validate STEMFORGE_MOCK_AI=1 produces 44100 Hz / 24-bit Stereo stems with exact master num_samples."""
    settings = Settings(
        data_dir=tmp_path / "data",
        mock_ai_mode=True,
        ffmpeg_bin="ffmpeg",
        ffprobe_bin="ffprobe",
        host="127.0.0.1",
        port=8000,
    )
    device_info = detect_compute_device(settings)
    assert device_info.mock_ai_mode is True

    separator = get_separator(settings)
    assert isinstance(separator, MockSeparator)

    # Create a 44100 Hz / 24-bit stereo master WAV in tmp_path
    master_wav = tmp_path / "master_44100_24bit.wav"
    wav_bytes = generate_synthetic_wav_bytes(
        sample_rate=44100,
        duration_seconds=1.0,
        channels=2,
        subtype="PCM_24",
    )
    master_wav.write_bytes(wav_bytes)
    master_specs = validate_audio_invariant(master_wav)

    progress_updates: list[int] = []
    stems = separator.separate(
        master_wav_path=master_wav,
        stems_dir=tmp_path / "stems",
        expected_num_samples=master_specs.num_samples,
        progress_cb=lambda pct, _msg: progress_updates.append(pct),
    )

    assert len(stems) == 4
    assert progress_updates[-1] == 100
    for stem in stems:
        stem_specs = inspect_wav_specs(stem.audio_path)
        assert stem_specs.sample_rate == TARGET_SAMPLE_RATE
        assert stem_specs.bit_depth == TARGET_BIT_DEPTH
        assert stem_specs.channels == TARGET_CHANNELS
        assert stem_specs.num_samples == master_specs.num_samples

    # Verify invariant validator catches sample-count drift
    with pytest.raises(AudioInvariantError):
        validate_audio_invariant(stems[0].audio_path, expected_num_samples=master_specs.num_samples + 1)


def test_missing_ffmpeg_warnings_and_native_wav_fallback(tmp_path: Path) -> None:
    """Validate friendly warnings when FFmpeg is absent, native WAV fallback, and graceful MP3 error."""
    settings = Settings(
        data_dir=tmp_path / "data",
        mock_ai_mode=True,
        ffmpeg_bin="/nonexistent/path/to/ffmpeg",
        ffprobe_bin="/nonexistent/path/to/ffprobe",
        host="127.0.0.1",
        port=8000,
    )
    app = create_app(settings)

    with TestClient(app) as client:
        health_resp = client.get("/api/v1/system/health")
        assert health_resp.status_code == 200
        health = health_resp.json()
        assert health["status"] == "degraded"
        assert health["ffmpeg_available"] is False
        warning_codes = [w["code"] for w in health["warnings"]]
        assert "FFMPEG_MISSING" in warning_codes

        # WAV still succeeds via native Python fallback and obeys 44100 Hz / 24-bit Stereo invariant
        wav_bytes = generate_synthetic_wav_bytes(sample_rate=22050, duration_seconds=0.8, channels=1)
        wav_resp = client.post(
            "/api/v1/projects/upload",
            files={"file": ("native_fallback.wav", wav_bytes, "audio/wav")},
        )
        assert wav_resp.status_code == 202
        wav_proj_id = wav_resp.json()["project"]["id"]
        wav_proj = _wait_until_project_terminal(client, wav_proj_id)
        assert wav_proj["status"] == "ready"
        assert wav_proj["sample_rate"] == 44100
        assert wav_proj["bit_depth"] == 24
        assert wav_proj["channels"] == 2
        assert any(w["code"] == "FFMPEG_FALLBACK_USED" for w in wav_proj["warnings"])

        # MP3 without FFmpeg fails gracefully with a clear user-friendly warning
        mp3_resp = client.post(
            "/api/v1/projects/upload",
            files={"file": ("requires_ffmpeg.mp3", b"ID3dummy-mp3-payload", "audio/mpeg")},
        )
        assert mp3_resp.status_code == 202
        mp3_proj_id = mp3_resp.json()["project"]["id"]
        mp3_proj = _wait_until_project_terminal(client, mp3_proj_id)
        assert mp3_proj["status"] == "error"
        assert "FFmpeg" in (mp3_proj["error_message"] or "")
        assert any(w["code"] == "MISSING_TOOL_FOR_FORMAT" for w in mp3_proj["warnings"])


def test_domain_model_supports_subtracks_clips_beatgrid_and_mixer() -> None:
    """Validate hierarchical tracks/sub-tracks, timeline clips, beat grid, and full mixer serialization."""
    parent_track = Track(
        id="trk_drums",
        project_id="proj_model_test",
        parent_track_id=None,
        name="Drums",
        role=TrackRole.DRUMS,
        num_samples=44100,
        mixer=MixerChannelState(volume_db=-1.5, pan=0.0, eq_low_db=2.0, send_reverb=0.15),
    )
    sub_track = Track(
        id="trk_kick",
        project_id="proj_model_test",
        parent_track_id="trk_drums",
        name="Kick",
        role=TrackRole.KICK,
        is_subtrack=True,
        num_samples=44100,
        mixer=MixerChannelState(volume_db=0.5, pan=0.0, high_pass_hz=30.0, phase_invert=True),
        clips=[
            TimelineClip(
                id="clip_kick_1",
                track_id="trk_kick",
                name="Kick Intro",
                source_audio_path="/tmp/kick.wav",
                start_sample=0,
                start_beat=0.0,
                duration_samples=44100,
                fade_in_samples=256,
                fade_out_samples=512,
                time_stretch_ratio=1.0,
                pitch_semitones=0.0,
            )
        ],
    )
    project = Project(
        id="proj_model_test",
        name="Model Coverage Check",
        original_filename="test.wav",
        original_format="WAV",
        source_audio_path="/tmp/test.wav",
        num_samples=44100,
        tracks=[parent_track, sub_track],
    )

    restored = Project.model_validate_json(project.model_dump_json())
    assert len(restored.tracks) == 2
    assert restored.tracks[1].is_subtrack is True
    assert restored.tracks[1].parent_track_id == "trk_drums"
    assert restored.tracks[1].mixer.phase_invert is True
    assert restored.tracks[1].clips[0].fade_out_samples == 512


def test_rejects_unsupported_extension(tmp_path: Path) -> None:
    """Reject non-audio file extensions at upload boundary with HTTP 400."""
    settings = Settings(
        data_dir=tmp_path / "data",
        mock_ai_mode=True,
        ffmpeg_bin="ffmpeg",
        ffprobe_bin="ffprobe",
        host="127.0.0.1",
        port=8000,
    )
    app = create_app(settings)
    with TestClient(app) as client:
        resp = client.post(
            "/api/v1/projects/upload",
            files={"file": ("notes.txt", b"not audio", "text/plain")},
        )
        assert resp.status_code == 400
        assert "WAV" in resp.json()["detail"]


def test_flac_ingestion_standardizes_to_44100_24bit_stereo(tmp_path: Path) -> None:
    """Validate FLAC upload generated in memory standardizes cleanly to 44100 Hz / 24-bit Stereo."""
    settings = Settings(
        data_dir=tmp_path / "data",
        mock_ai_mode=True,
        ffmpeg_bin="ffmpeg",
        ffprobe_bin="ffprobe",
        host="127.0.0.1",
        port=8000,
    )
    app = create_app(settings)

    sr = 48000
    t = np.linspace(0.0, 0.75, int(sr * 0.75), endpoint=False, dtype=np.float64)
    stereo = np.column_stack([0.5 * np.sin(2.0 * np.pi * 330.0 * t), 0.5 * np.sin(2.0 * np.pi * 495.0 * t)])
    buf = io.BytesIO()
    sf.write(buf, stereo, sr, format="FLAC", subtype="PCM_16")
    flac_bytes = buf.getvalue()

    with TestClient(app) as client:
        resp = client.post(
            "/api/v1/projects/upload",
            files={"file": ("session_lossless.flac", flac_bytes, "audio/flac")},
        )
        assert resp.status_code == 202
        proj_id = resp.json()["project"]["id"]
        project_data = _wait_until_project_terminal(client, proj_id)
        assert project_data["status"] == "ready"
        assert project_data["original_format"] == "FLAC"
        assert project_data["sample_rate"] == 44100
        assert project_data["bit_depth"] == 24
        assert project_data["channels"] == 2
        assert project_data["num_samples"] > 0

