"""Integration tests for the float64 multitrack timeline renderer, -1.0 dBTP true-peak limiter, and 3 export modes."""

from __future__ import annotations

import io
import json
import math
import time
import zipfile
from pathlib import Path

import numpy as np
import soundfile as sf
from fastapi.testclient import TestClient

from app.audio.processor import validate_audio_invariant
from app.audio.renderer import measure_true_peak_linear
from app.config import Settings, TARGET_BIT_DEPTH, TARGET_CHANNELS, TARGET_SAMPLE_RATE
from app.main import create_app


def _write_tone_wav(path: Path, freq_hz: float, duration_sec: float = 1.0, amplitude: float = 0.75) -> int:
    n = int(round(TARGET_SAMPLE_RATE * duration_sec))
    t = np.linspace(0.0, duration_sec, n, endpoint=False, dtype=np.float64)
    sig = amplitude * np.sin(2.0 * np.pi * freq_hz * t)
    stereo = np.column_stack([sig, sig])
    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(path), stereo, TARGET_SAMPLE_RATE, subtype="PCM_24")
    return n


def _tone_level_dbfs(audio: np.ndarray, target_hz: float, sr: int = TARGET_SAMPLE_RATE) -> float:
    mono = np.mean(audio, axis=1)
    win = np.hanning(len(mono))
    spec = np.abs(np.fft.rfft(mono * win)) / (np.sum(win) * 0.5)
    freqs = np.fft.rfftfreq(len(mono), d=1.0 / float(sr))
    band = (freqs >= target_hz - 12.0) & (freqs <= target_hz + 12.0)
    peak = float(np.max(spec[band])) if np.any(band) else 0.0
    return 20.0 * math.log10(peak) if peak > 1e-9 else -160.0


def _wait_project_ready(client: TestClient, project_id: str, timeout: float = 20.0) -> dict:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        r = client.get(f"/api/v1/projects/{project_id}")
        assert r.status_code == 200
        d = r.json()
        if d["status"] in {"ready", "error"}:
            return d
        time.sleep(0.05)
    raise AssertionError("Timeout aguardando projeto.")


def _wait_export_done(client: TestClient, project_id: str, export_id: str, timeout: float = 25.0) -> dict:
    deadline = time.monotonic() + timeout
    last: dict = {}
    while time.monotonic() < deadline:
        r = client.get(f"/api/v1/projects/{project_id}/exports/{export_id}")
        assert r.status_code == 200
        last = r.json()
        if last["status"] in {"completed", "error"}:
            return last
        time.sleep(0.05)
    raise AssertionError(f"Timeout aguardando exportação {export_id}: {last}")


def _build_controlled_remixed_project(client: TestClient, settings: Settings) -> tuple[str, int]:
    """Create a project and replace its timeline with a controlled 3-track remix:
    - Track A (active, 220 Hz, boosted +6 dB track & +6 dB clip): clip 1 at 0.0s (1.0s), clip 2 moved to 1.5s (1.0s) -> exact 2.5s timeline!
    - Track B (active, 880 Hz, panned +0.5, EQ high +3 dB, reversed): clip moved to 0.5s (1.0s).
    - Track C (MUTED, loud 3500 Hz probe): must contribute absolute 0.0 silence!
    """
    n_base = TARGET_SAMPLE_RATE  # 1.0 second
    t = np.linspace(0.0, 1.0, n_base, endpoint=False, dtype=np.float64)
    buf = io.BytesIO()
    sf.write(buf, np.column_stack([0.3 * np.sin(2 * np.pi * 220 * t)] * 2), TARGET_SAMPLE_RATE, format="WAV", subtype="PCM_24")

    up = client.post(
        "/api/v1/projects/upload",
        files={"file": ("remix_integration.wav", buf.getvalue(), "audio/wav")},
        data={"auto_separate": "false"},
    )
    assert up.status_code == 202
    proj_id = up.json()["project"]["id"]
    proj = _wait_project_ready(client, proj_id)
    assert proj["status"] == "ready"

    stems_dir = settings.projects_dir / proj_id / "stems" / "stage1"
    wav_a = stems_dir / "track_a_220.wav"
    wav_b = stems_dir / "track_b_880.wav"
    wav_c = stems_dir / "track_c_muted_3500.wav"
    _write_tone_wav(wav_a, freq_hz=220.0, duration_sec=1.0, amplitude=0.80)
    _write_tone_wav(wav_b, freq_hz=880.0, duration_sec=1.0, amplitude=0.70)
    _write_tone_wav(wav_c, freq_hz=3500.0, duration_sec=1.0, amplitude=0.85)

    expected_total_samples = int(round(2.5 * TARGET_SAMPLE_RATE))  # 110,250 samples

    remixed_tracks = [
        {
            "id": "trk_a_bass",
            "project_id": proj_id,
            "name": "Baixo Remixed",
            "role": "bass",
            "stage": 1,
            "color": "#2cc487",
            "order_index": 1,
            "is_subtrack": False,
            "is_residual": False,
            "is_leaf": True,
            "audio_path": str(wav_a),
            "sample_rate": TARGET_SAMPLE_RATE,
            "bit_depth": TARGET_BIT_DEPTH,
            "channels": TARGET_CHANNELS,
            "num_samples": n_base,
            "mixer": {
                "volume_db": 6.0,  # Heavy gain boost to stress-test -1.0 dBTP limiter
                "pan": -0.25,
                "mute": False,
                "solo": False,
                "eq_low_db": 2.0,
                "eq_mid_db": 0.0,
                "eq_high_db": 0.0,
                "dj_filter": 0.0,
            },
            "clips": [
                {
                    "id": "clip_a1",
                    "track_id": "trk_a_bass",
                    "name": "Bass Part 1",
                    "source_audio_path": str(wav_a),
                    "start_sample": 0,
                    "start_beat": 0.0,
                    "duration_samples": n_base,
                    "offset_samples": 0,
                    "gain_db": 6.0,  # Total +12 dB drive -> guaranteed to hit limiter!
                    "fade_in_samples": 220,
                    "fade_out_samples": 220,
                    "time_stretch_ratio": 1.0,
                    "pitch_semitones": 0.0,
                    "reversed": False,
                    "muted": False,
                    "color": "#2cc487",
                },
                {
                    "id": "clip_a2_moved",
                    "track_id": "trk_a_bass",
                    "name": "Bass Moved 1.5s",
                    "source_audio_path": str(wav_a),
                    "start_sample": int(round(1.5 * TARGET_SAMPLE_RATE)),
                    "start_beat": 3.0,
                    "duration_samples": n_base,
                    "offset_samples": 0,
                    "gain_db": 4.0,
                    "fade_in_samples": 441,
                    "fade_out_samples": 441,
                    "time_stretch_ratio": 1.0,
                    "pitch_semitones": 0.0,
                    "reversed": False,
                    "muted": False,
                    "color": "#2cc487",
                },
            ],
        },
        {
            "id": "trk_b_synth",
            "project_id": proj_id,
            "name": "Synth Lead",
            "role": "lead_synth",
            "stage": 3,
            "color": "#f97316",
            "order_index": 2,
            "is_subtrack": True,
            "is_residual": False,
            "is_leaf": True,
            "audio_path": str(wav_b),
            "sample_rate": TARGET_SAMPLE_RATE,
            "bit_depth": TARGET_BIT_DEPTH,
            "channels": TARGET_CHANNELS,
            "num_samples": n_base,
            "mixer": {
                "volume_db": 2.0,
                "pan": 0.5,
                "mute": False,
                "solo": False,
                "eq_low_db": 0.0,
                "eq_mid_db": 0.0,
                "eq_high_db": 3.0,
                "dj_filter": 0.0,
            },
            "clips": [
                {
                    "id": "clip_b1_moved",
                    "track_id": "trk_b_synth",
                    "name": "Synth Reversed 0.5s",
                    "source_audio_path": str(wav_b),
                    "start_sample": int(round(0.5 * TARGET_SAMPLE_RATE)),
                    "start_beat": 1.0,
                    "duration_samples": n_base,
                    "offset_samples": 0,
                    "gain_db": 0.0,
                    "fade_in_samples": 220,
                    "fade_out_samples": 220,
                    "time_stretch_ratio": 1.0,
                    "pitch_semitones": 0.0,
                    "reversed": True,
                    "muted": False,
                    "color": "#f97316",
                }
            ],
        },
        {
            "id": "trk_c_muted",
            "project_id": proj_id,
            "name": "Faixa Mutada Probe",
            "role": "other",
            "stage": 1,
            "color": "#94a3b8",
            "order_index": 3,
            "is_subtrack": False,
            "is_residual": True,
            "is_leaf": True,
            "audio_path": str(wav_c),
            "sample_rate": TARGET_SAMPLE_RATE,
            "bit_depth": TARGET_BIT_DEPTH,
            "channels": TARGET_CHANNELS,
            "num_samples": n_base,
            "mixer": {
                "volume_db": 0.0,
                "pan": 0.0,
                "mute": True,  # MUTED -> must be 100% silent in mixdown and excluded from stems ZIP!
                "solo": False,
                "eq_low_db": 0.0,
                "eq_mid_db": 0.0,
                "eq_high_db": 0.0,
                "dj_filter": 0.0,
            },
            "clips": [
                {
                    "id": "clip_c1",
                    "track_id": "trk_c_muted",
                    "name": "Muted 3500Hz Probe",
                    "source_audio_path": str(wav_c),
                    "start_sample": 0,
                    "start_beat": 0.0,
                    "duration_samples": n_base,
                    "offset_samples": 0,
                    "gain_db": 0.0,
                    "fade_in_samples": 0,
                    "fade_out_samples": 0,
                    "time_stretch_ratio": 1.0,
                    "pitch_semitones": 0.0,
                    "reversed": False,
                    "muted": False,
                    "color": "#94a3b8",
                }
            ],
        },
    ]

    save_resp = client.put(f"/api/v1/projects/{proj_id}/session", json={"tracks": remixed_tracks})
    assert save_resp.status_code == 200
    return proj_id, expected_total_samples


def test_remixed_timeline_exact_duration_muted_track_silence_and_zero_clipping(tmp_path: Path) -> None:
    """Validate exact remixed duration, absolute silence of muted track, active tones present, and -1.0 dBTP zero clipping."""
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
        proj_id, expected_n = _build_controlled_remixed_project(client, settings)

        # Render full_mix WAV 24-bit
        start = client.post(
            f"/api/v1/projects/{proj_id}/export",
            json={"mode": "full_mix", "format": "wav24"},
        )
        assert start.status_code == 202
        export_id = start.json()["export_id"]
        res = _wait_export_done(client, proj_id, export_id)
        assert res["status"] == "completed", f"Export falhou: {res}"
        assert res["num_samples"] == expected_n
        assert abs(res["duration_seconds"] - 2.5) < 0.001
        assert res["true_peak_dbtp"] <= -0.95
        assert "Faixa Mutada Probe" not in res["exported_tracks"]

        # Download final WAV and audit samples directly
        dl = client.get(res["download_url"])
        assert dl.status_code == 200
        assert dl.content[:4] == b"RIFF"

        out_wav = tmp_path / "downloaded_remix.wav"
        out_wav.write_bytes(dl.content)
        specs = validate_audio_invariant(out_wav, expected_num_samples=expected_n)
        assert specs.duration_seconds == 2.5

        rendered, _ = sf.read(str(out_wav), dtype="float64", always_2d=True)

        # 1. Zero clipping & strict -1.0 dBTP ceiling (even under +12 dB drive!)
        sample_peak = float(np.max(np.abs(rendered)))
        true_peak = measure_true_peak_linear(rendered, oversample=4)
        true_peak_db = 20.0 * math.log10(true_peak)
        assert sample_peak < 0.90, f"Pico de sample excedeu teto -1.0 dBTP: {sample_peak:.4f}"
        assert true_peak_db <= -0.95, f"True peak excedeu -1.0 dBTP: {true_peak_db:.2f} dBTP"

        # 2. Absolute silence of the muted track (3500 Hz probe)
        muted_probe_db = _tone_level_dbfs(rendered[:TARGET_SAMPLE_RATE], target_hz=3500.0)
        assert muted_probe_db < -75.0, f"Faixa mutada vazou sinal em 3500 Hz: {muted_probe_db:.1f} dBFS"

        # 3. Active tracks present at their moved positions
        bass_first_db = _tone_level_dbfs(rendered[: TARGET_SAMPLE_RATE // 2], target_hz=220.0)
        bass_moved_db = _tone_level_dbfs(rendered[int(1.6 * TARGET_SAMPLE_RATE) : int(2.4 * TARGET_SAMPLE_RATE)], target_hz=220.0)
        synth_moved_db = _tone_level_dbfs(rendered[int(0.6 * TARGET_SAMPLE_RATE) : int(1.4 * TARGET_SAMPLE_RATE)], target_hz=880.0)
        assert bass_first_db > -18.0
        assert bass_moved_db > -18.0
        assert synth_moved_db > -25.0


def test_export_modes_loop_region_flac_mp3_and_stems_zip(tmp_path: Path) -> None:
    """Validate loop_region exact length, FLAC & MP3 320 kbps exports, and active-only stems ZIP package."""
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
        proj_id, expected_n = _build_controlled_remixed_project(client, settings)

        # 1. Loop region only (0.5s .. 1.5s -> exact 44100 samples)
        r_loop = client.post(
            f"/api/v1/projects/{proj_id}/export",
            json={
                "mode": "loop_region",
                "format": "wav24",
                "loop_start_seconds": 0.5,
                "loop_end_seconds": 1.5,
            },
        )
        assert r_loop.status_code == 202
        loop_res = _wait_export_done(client, proj_id, r_loop.json()["export_id"])
        assert loop_res["status"] == "completed"
        assert loop_res["num_samples"] == TARGET_SAMPLE_RATE
        dl_loop = client.get(loop_res["download_url"])
        assert dl_loop.status_code == 200
        assert dl_loop.content[:4] == b"RIFF"

        # 2. Full mix in FLAC (lossless)
        r_flac = client.post(
            f"/api/v1/projects/{proj_id}/export",
            json={"mode": "full_mix", "format": "flac"},
        )
        assert r_flac.status_code == 202
        flac_res = _wait_export_done(client, proj_id, r_flac.json()["export_id"])
        assert flac_res["status"] == "completed"
        dl_flac = client.get(flac_res["download_url"])
        assert dl_flac.status_code == 200
        assert dl_flac.content[:4] == b"fLaC"
        flac_audio, flac_sr = sf.read(io.BytesIO(dl_flac.content), dtype="float64", always_2d=True)
        assert flac_sr == TARGET_SAMPLE_RATE
        assert flac_audio.shape[0] == expected_n
        assert float(np.max(np.abs(flac_audio))) < 0.90

        # 3. Full mix in MP3 320 kbps
        r_mp3 = client.post(
            f"/api/v1/projects/{proj_id}/export",
            json={"mode": "full_mix", "format": "mp3_320"},
        )
        assert r_mp3.status_code == 202
        mp3_res = _wait_export_done(client, proj_id, r_mp3.json()["export_id"])
        assert mp3_res["status"] == "completed"
        dl_mp3 = client.get(mp3_res["download_url"])
        assert dl_mp3.status_code == 200
        assert len(dl_mp3.content) > 10_000

        # 4. Active stems ZIP package (excludes muted track, includes session_manifest.json + exact-length 24-bit WAVs)
        r_zip = client.post(
            f"/api/v1/projects/{proj_id}/export",
            json={"mode": "stems_zip", "format": "wav24"},
        )
        assert r_zip.status_code == 202
        zip_res = _wait_export_done(client, proj_id, r_zip.json()["export_id"])
        assert zip_res["status"] == "completed"
        dl_zip = client.get(zip_res["download_url"])
        assert dl_zip.status_code == 200

        with zipfile.ZipFile(io.BytesIO(dl_zip.content), "r") as zf:
            names = zf.namelist()
            assert "session_manifest.json" in names
            wav_entries = [n for n in names if n.endswith(".wav")]
            # Only the 2 active audible tracks (Baixo Remixed + Synth Lead), NOT the muted probe track!
            assert len(wav_entries) == 2
            assert not any("Mutada" in n for n in wav_entries)

            manifest = json.loads(zf.read("session_manifest.json").decode("utf-8"))
            assert len(manifest["tracks"]) == 2
            for entry in wav_entries:
                stem_bytes = zf.read(entry)
                stem_path = tmp_path / entry
                stem_path.write_bytes(stem_bytes)
                validate_audio_invariant(stem_path, expected_num_samples=expected_n)
                stem_audio, _ = sf.read(str(stem_path), dtype="float64", always_2d=True)
                assert float(np.max(np.abs(stem_audio))) < 0.90
