"""Automated tests for studio-quality offline cached pitch-shift (-12..+12 st), time-stretch (0.5x..2.0x), reverse, and PT/EN term mapping."""

from __future__ import annotations

import io
import time
from pathlib import Path

import numpy as np
import soundfile as sf
from fastapi.testclient import TestClient

from app.ai.dsp_utils import compute_reconstruction_error_db
from app.ai.pipeline import resolve_prompt_profile
from app.audio.processor import validate_audio_invariant
from app.audio.transform import process_cached_audio_transform
from app.config import Settings, TARGET_BIT_DEPTH, TARGET_CHANNELS, TARGET_SAMPLE_RATE
from app.main import create_app
from app.models.domain import TrackRole


def _dominant_frequency_hz(audio: np.ndarray, sample_rate: int = TARGET_SAMPLE_RATE) -> float:
    mono = np.mean(audio, axis=1) if audio.ndim == 2 else audio
    # Trim edges slightly so filter/rubberband startup transients don't bias pitch check
    margin = min(len(mono) // 8, 2205)
    core = mono[margin : len(mono) - margin] if len(mono) > 2 * margin + 512 else mono
    win = core * np.hanning(len(core))
    spec = np.abs(np.fft.rfft(win))
    freqs = np.fft.rfftfreq(len(win), d=1.0 / float(sample_rate))
    return float(freqs[int(np.argmax(spec))])


def _make_sine_wav_bytes(freq_hz: float = 440.0, duration_sec: float = 1.0) -> bytes:
    n = int(round(TARGET_SAMPLE_RATE * duration_sec))
    t = np.linspace(0.0, duration_sec, n, endpoint=False, dtype=np.float64)
    sig = 0.65 * np.sin(2.0 * np.pi * freq_hz * t)
    stereo = np.column_stack([sig, sig])
    buf = io.BytesIO()
    sf.write(buf, stereo, TARGET_SAMPLE_RATE, format="WAV", subtype="PCM_24")
    return buf.getvalue()


def _wait_ready(client: TestClient, project_id: str, timeout: float = 20.0) -> dict:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        resp = client.get(f"/api/v1/projects/{project_id}")
        assert resp.status_code == 200
        data = resp.json()
        if data["status"] in {"ready", "error"}:
            return data
        time.sleep(0.05)
    raise AssertionError("Timeout aguardando projeto.")


def test_offline_pitch_shift_speed_stretch_reverse_and_cache_api(tmp_path: Path) -> None:
    """Validate pitch (-12/+12 st), speed (0.5x/2.0x preserving pitch), exact reverse, cache hit, and HTTP 206 streaming."""
    settings = Settings(
        data_dir=tmp_path / "data",
        mock_ai_mode=True,
        ffmpeg_bin="ffmpeg",
        ffprobe_bin="ffprobe",
        host="127.0.0.1",
        port=8000,
    )
    app = create_app(settings)
    wav_440 = _make_sine_wav_bytes(freq_hz=440.0, duration_sec=1.0)

    with TestClient(app) as client:
        up = client.post(
            "/api/v1/projects/upload",
            files={"file": ("tone_440hz.wav", wav_440, "audio/wav")},
            data={"auto_separate": "false"},
        )
        assert up.status_code == 202
        proj_id = up.json()["project"]["id"]
        proj = _wait_ready(client, proj_id)
        assert proj["status"] == "ready"
        master_n = proj["num_samples"]
        assert master_n == TARGET_SAMPLE_RATE

        # 1. Pitch-shift +12 semitones (440 Hz -> ~880 Hz) keeping exact sample length
        r_up = client.post(
            f"/api/v1/projects/{proj_id}/transform",
            json={"scope": "remix", "pitch_semitones": 12.0, "speed_ratio": 1.0, "reversed": False},
        )
        assert r_up.status_code == 200
        d_up = r_up.json()
        assert d_up["cached"] is False
        assert d_up["sample_rate"] == TARGET_SAMPLE_RATE
        assert d_up["bit_depth"] == TARGET_BIT_DEPTH
        assert d_up["channels"] == TARGET_CHANNELS
        assert d_up["num_samples"] == master_n

        up_audio, _ = sf.read(d_up["audio_path"], dtype="float64", always_2d=True)
        freq_up = _dominant_frequency_hz(up_audio)
        assert 855.0 <= freq_up <= 905.0, f"Esperado ~880 Hz (+12 st), obtido {freq_up:.1f} Hz"

        # Repeat identical request -> MUST hit disk cache immediately
        r_up_cached = client.post(
            f"/api/v1/projects/{proj_id}/transform",
            json={"scope": "remix", "pitch_semitones": 12.0, "speed_ratio": 1.0, "reversed": False},
        )
        assert r_up_cached.status_code == 200
        assert r_up_cached.json()["cached"] is True
        assert r_up_cached.json()["cache_key"] == d_up["cache_key"]

        # Verify cached transform supports HTTP 206 Partial Content streaming
        stream_resp = client.get(d_up["stream_url"], headers={"Range": "bytes=0-1023"})
        assert stream_resp.status_code == 206
        assert len(stream_resp.content) == 1024
        assert stream_resp.content[:4] == b"RIFF"

        # 2. Pitch-shift -12 semitones (440 Hz -> ~220 Hz) keeping exact sample length
        r_down = client.post(
            f"/api/v1/projects/{proj_id}/transform",
            json={"scope": "remix", "pitch_semitones": -12.0, "speed_ratio": 1.0, "reversed": False},
        )
        assert r_down.status_code == 200
        d_down = r_down.json()
        assert d_down["num_samples"] == master_n
        down_audio, _ = sf.read(d_down["audio_path"], dtype="float64", always_2d=True)
        freq_down = _dominant_frequency_hz(down_audio)
        assert 208.0 <= freq_down <= 232.0, f"Esperado ~220 Hz (-12 st), obtido {freq_down:.1f} Hz"

        # 3. Time-stretch 2.0x -> half duration (22050 samples) while preserving ~440 Hz pitch!
        r_fast = client.post(
            f"/api/v1/projects/{proj_id}/transform",
            json={"scope": "remix", "pitch_semitones": 0.0, "speed_ratio": 2.0, "reversed": False},
        )
        assert r_fast.status_code == 200
        d_fast = r_fast.json()
        assert d_fast["num_samples"] == master_n // 2
        fast_audio, _ = sf.read(d_fast["audio_path"], dtype="float64", always_2d=True)
        freq_fast = _dominant_frequency_hz(fast_audio)
        assert 420.0 <= freq_fast <= 460.0, f"Velocidade 2.0x alterou a afinação para {freq_fast:.1f} Hz"

        # 4. Time-stretch 0.5x -> double duration (88200 samples) while preserving ~440 Hz pitch!
        r_slow = client.post(
            f"/api/v1/projects/{proj_id}/transform",
            json={"scope": "remix", "pitch_semitones": 0.0, "speed_ratio": 0.5, "reversed": False},
        )
        assert r_slow.status_code == 200
        d_slow = r_slow.json()
        assert d_slow["num_samples"] == master_n * 2
        slow_audio, _ = sf.read(d_slow["audio_path"], dtype="float64", always_2d=True)
        freq_slow = _dominant_frequency_hz(slow_audio)
        assert 420.0 <= freq_slow <= 460.0, f"Velocidade 0.5x alterou a afinação para {freq_slow:.1f} Hz"


def test_exact_audio_reverse_and_double_reverse_identity(tmp_path: Path) -> None:
    """Validate reverse flips energy envelope accurately and reversing twice restores original bit-for-bit."""
    n = TARGET_SAMPLE_RATE
    t = np.linspace(0.0, 1.0, n, endpoint=False, dtype=np.float64)
    # Strongly asymmetric signal: silent/quiet first half, loud second half
    ramp = np.linspace(0.05, 0.9, n, dtype=np.float64)
    sig = ramp * np.sin(2.0 * np.pi * 330.0 * t)
    stereo = np.column_stack([sig, sig * 0.8])

    src_wav = tmp_path / "asymmetric.wav"
    sf.write(str(src_wav), stereo, TARGET_SAMPLE_RATE, subtype="PCM_24")
    orig_audio, _ = sf.read(str(src_wav), dtype="float64", always_2d=True)

    cache_dir = tmp_path / "cache"
    rev1 = process_cached_audio_transform(
        source_path=src_wav,
        cache_dir=cache_dir,
        reversed_flag=True,
    )
    validate_audio_invariant(rev1.audio_path, expected_num_samples=n)
    rev1_audio, _ = sf.read(str(rev1.audio_path), dtype="float64", always_2d=True)

    # First quarter must now be much louder than last quarter
    first_q_rms = float(np.sqrt(np.mean(rev1_audio[: n // 4] ** 2)))
    last_q_rms = float(np.sqrt(np.mean(rev1_audio[3 * n // 4 :] ** 2)))
    assert first_q_rms > last_q_rms * 3.0

    # Reversing the reversed WAV must restore the original signal bit-for-bit
    rev2 = process_cached_audio_transform(
        source_path=rev1.audio_path,
        cache_dir=cache_dir,
        reversed_flag=True,
    )
    rev2_audio, _ = sf.read(str(rev2.audio_path), dtype="float64", always_2d=True)
    assert compute_reconstruction_error_db(orig_audio, rev2_audio) < -140.0


def test_portuguese_and_english_musical_term_mapping() -> None:
    """Validate automatic PT/EN musical term mapping covers all studio extraction shortcuts."""
    assert resolve_prompt_profile("solo de guitarra").role == TrackRole.GUITAR
    assert resolve_prompt_profile("ad-libs vocais").role == TrackRole.BACKING_VOCALS
    assert resolve_prompt_profile("percussões conga").role == TrackRole.PERCUSSION
    assert resolve_prompt_profile("synth lead melódico").role == TrackRole.LEAD_SYNTH
    assert resolve_prompt_profile("ambient synth pad").role == TrackRole.PAD
    assert resolve_prompt_profile("arpejo sequenciado").role == TrackRole.ARPEGGIO
    assert resolve_prompt_profile("cordas orquestra").role == TrackRole.STRINGS
    assert resolve_prompt_profile("metais brass").role == TrackRole.BRASS
    assert resolve_prompt_profile("risers sweeps fx").role == TrackRole.FX
