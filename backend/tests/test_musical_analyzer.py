"""Automated tests for the rhythmic & harmonic musical brain: 128 BPM (+/-1 BPM), harmonic-only key/scale, sections, peaks, and manual grid edits."""

from __future__ import annotations

import io
import time
from pathlib import Path

import numpy as np
import soundfile as sf
from fastapi.testclient import TestClient

from app.audio.analyzer import analyze_musical_structure
from app.config import Settings, TARGET_SAMPLE_RATE
from app.main import create_app
from app.models.domain import Track, TrackRole


def _synthesize_128bpm_song_wav(
    *,
    bpm: float = 128.0,
    chord_freqs: tuple[float, ...] = (220.0, 261.6256, 329.6276),  # A minor (A3, C4, E4)
    duration_seconds: float = 7.5,  # 16 beats = 4 full 4/4 bars at 128 BPM
    sample_rate: int = TARGET_SAMPLE_RATE,
) -> bytes:
    """Synthesize a clean 128 BPM song with bar-structured energy sections and a known harmonic chord."""
    n = int(round(sample_rate * duration_seconds))
    t = np.linspace(0.0, duration_seconds, n, endpoint=False, dtype=np.float64)

    beat_period = 60.0 / bpm
    bar_period = beat_period * 4.0

    # Sharp four-on-the-floor kick + transient click on every exact 128 BPM beat
    kick = np.zeros(n, dtype=np.float64)
    beat_idx = 0
    while True:
        start_s = int(round(beat_idx * beat_period * sample_rate))
        if start_s >= n:
            break
        hit_len = min(int(0.11 * sample_rate), n - start_s)
        ht = np.arange(hit_len, dtype=np.float64) / float(sample_rate)
        # Pitch-swept kick body (120 Hz -> 52 Hz) + crisp click transient
        phase = 2.0 * np.pi * (52.0 * ht + (68.0 / 28.0) * (1.0 - np.exp(-28.0 * ht)))
        accent = 1.0 if (beat_idx % 4 == 0) else 0.78
        env = np.exp(-ht * 24.0)
        click = 0.25 * np.exp(-ht * 240.0) * np.sin(2.0 * np.pi * 2400.0 * ht)
        kick[start_s : start_s + hit_len] += accent * (0.42 * np.sin(phase) * env + click)
        beat_idx += 1

    # Harmonic triad pad/chord with distinct bar energy envelope (Intro -> Verse -> Drop/Chorus -> Outro)
    chord_raw = np.zeros(n, dtype=np.float64)
    weights = [0.42, 0.30, 0.28] + [0.15] * max(0, len(chord_freqs) - 3)
    for freq, w in zip(chord_freqs, weights):
        chord_raw += w * np.sin(2.0 * np.pi * freq * t)
        chord_raw += (w * 0.22) * np.sin(2.0 * np.pi * (freq * 2.0) * t)

    # Dynamic energy envelope across 4 bars so sections are clearly distinct
    bar_index = np.floor(t / bar_period).astype(int)
    section_gain = np.where(
        bar_index == 0,
        0.35,  # Bar 1: Intro (quieter)
        np.where(
            bar_index == 1,
            0.65,  # Bar 2: Verse (medium)
            np.where(bar_index == 2, 1.0, 0.32),  # Bar 3: Chorus/Drop (loud), Bar 4: Outro (quiet)
        ),
    )

    left = np.clip((kick + 0.55 * chord_raw) * section_gain, -0.92, 0.92)
    right = np.clip((kick + 0.52 * chord_raw) * section_gain, -0.92, 0.92)
    stereo = np.column_stack([left, right])

    buf = io.BytesIO()
    sf.write(buf, stereo, sample_rate, format="WAV", subtype="PCM_24")
    return buf.getvalue()


def _wait_ready(client: TestClient, project_id: str, timeout: float = 25.0) -> dict:
    deadline = time.monotonic() + timeout
    last: dict = {}
    while time.monotonic() < deadline:
        resp = client.get(f"/api/v1/projects/{project_id}")
        assert resp.status_code == 200
        last = resp.json()
        if last["status"] in {"ready", "error"}:
            return last
        time.sleep(0.05)
    raise AssertionError(f"Timeout aguardando projeto {project_id}: {last}")


def test_128_bpm_a_minor_detection_sections_peaks_and_manual_grid_adjustments(tmp_path: Path) -> None:
    """Validate +/-1 BPM accuracy on 128 BPM synthetic audio, A minor key/scale without drums, sections, peaks, and manual grid edits."""
    settings = Settings(
        data_dir=tmp_path / "data",
        mock_ai_mode=True,
        ffmpeg_bin="ffmpeg",
        ffprobe_bin="ffprobe",
        host="127.0.0.1",
        port=8000,
    )
    app = create_app(settings)

    # 128 BPM + A minor triad (A3=220 Hz, C4=261.63 Hz, E4=329.63 Hz)
    wav_bytes = _synthesize_128bpm_song_wav(
        bpm=128.0,
        chord_freqs=(220.0, 261.6256, 329.6276),
        duration_seconds=7.5,
    )

    with TestClient(app) as client:
        up = client.post(
            "/api/v1/projects/upload",
            files={"file": ("house_128bpm_aminor.wav", wav_bytes, "audio/wav")},
            data={
                "auto_separate": "true",
                "separation_profile": "fast",
                "deep_synth_decomposition": "false",
            },
        )
        assert up.status_code == 202
        proj_id = up.json()["project"]["id"]
        project = _wait_ready(client, proj_id)
        assert project["status"] == "ready"

        bg = project["beat_grid"]
        # Precision within +/- 1 BPM of 128.0 BPM
        assert 127.0 <= bg["bpm"] <= 129.0, f"BPM fora da tolerância 128 +/- 1: {bg['bpm']}"
        assert bg["musical_key"] == "A", f"Tonalidade esperada A, obtida {bg['musical_key']}"
        assert bg["musical_scale"] == "minor", f"Escala esperada minor, obtida {bg['musical_scale']}"

        # Key analysis MUST use harmonic tracks strictly WITHOUT drums
        assert "drums" not in bg["harmonic_sources_used"]
        assert len(bg["harmonic_sources_used"]) >= 3

        # Exact beat grid and bar downbeats
        assert len(bg["beats"]) >= 14
        downbeats = [b for b in bg["beats"] if b["is_downbeat"]]
        assert len(downbeats) >= 3

        # Automatic song section detection covering the song
        assert len(bg["sections"]) >= 2
        assert bg["sections"][0]["start_sample"] == 0
        assert bg["sections"][-1]["end_sample"] == project["num_samples"]

        # Pre-computed multi-resolution peak pyramid endpoint & files on disk
        sample_track = next(t for t in project["tracks"] if t["is_leaf"] and t["role"] != "master")
        assert sample_track["peaks_file_path"] is not None
        assert Path(sample_track["peaks_file_path"]).exists()

        peaks_resp = client.get(f"/api/v1/projects/{proj_id}/peaks/{sample_track['id']}")
        assert peaks_resp.status_code == 200
        pyr = peaks_resp.json()
        assert len(pyr["overview"]) == 128
        assert len(pyr["medium"]) == 512
        assert len(pyr["detail"]) == 2048

        # Half-time (÷2) and Double-time (×2) correction
        half_resp = client.patch(
            f"/api/v1/projects/{proj_id}/analysis/beatgrid",
            json={"tempo_multiplier": 0.5},
        )
        assert half_resp.status_code == 200
        assert 63.5 <= half_resp.json()["beat_grid"]["bpm"] <= 64.5

        double_resp = client.patch(
            f"/api/v1/projects/{proj_id}/analysis/beatgrid",
            json={"tempo_multiplier": 2.0},
        )
        assert double_resp.status_code == 200
        assert 254.0 <= double_resp.json()["beat_grid"]["bpm"] <= 258.0

        # Manual BPM & Downbeat Offset adjustment
        manual_resp = client.patch(
            f"/api/v1/projects/{proj_id}/analysis/beatgrid",
            json={"bpm": 128.0, "downbeat_offset_seconds": 0.125},
        )
        assert manual_resp.status_code == 200
        manual_bg = manual_resp.json()["beat_grid"]
        assert manual_bg["bpm"] == 128.0
        assert manual_bg["downbeat_offset_samples"] == int(round(0.125 * TARGET_SAMPLE_RATE))
        assert manual_bg["beats"][0]["sample_position"] == int(round(0.125 * TARGET_SAMPLE_RATE))

        # DAW Session persistence (edited clips + mixer DJ filter + Mute/Solo)
        edited_tracks = manual_resp.json()["tracks"]
        edited_tracks[1]["mixer"]["dj_filter"] = -0.65
        edited_tracks[1]["mixer"]["solo"] = True
        save_resp = client.put(
            f"/api/v1/projects/{proj_id}/session",
            json={"tracks": edited_tracks},
        )
        assert save_resp.status_code == 200
        reloaded = client.get(f"/api/v1/projects/{proj_id}").json()
        assert reloaded["tracks"][1]["mixer"]["dj_filter"] == -0.65
        assert reloaded["tracks"][1]["mixer"]["solo"] is True


def test_harmonic_only_key_detection_excludes_dissonant_drums_c_major(tmp_path: Path) -> None:
    """Confirm key/scale detection sums harmonic tracks WITHOUT drums so dissonant drum hits never pollute C major."""
    sr = TARGET_SAMPLE_RATE
    duration = 4.0
    n = int(sr * duration)
    t = np.linspace(0.0, duration, n, endpoint=False, dtype=np.float64)

    # Pure C major harmonic stems: bass (C2=65.41 Hz + G2=98 Hz), piano (C4=261.63 + E4=329.63 + G4=392.00)
    bass_sig = 0.35 * np.sin(2.0 * np.pi * 65.406 * t) + 0.20 * np.sin(2.0 * np.pi * 97.999 * t)
    piano_sig = (
        0.30 * np.sin(2.0 * np.pi * 261.626 * t)
        + 0.28 * np.sin(2.0 * np.pi * 329.628 * t)
        + 0.28 * np.sin(2.0 * np.pi * 391.995 * t)
    )
    # Deliberately dissonant loud F#/Db tonal drum noise (should be EXCLUDED from key estimation!)
    drums_sig = 0.65 * np.sin(2.0 * np.pi * 369.994 * t) + 0.65 * np.sin(2.0 * np.pi * 277.183 * t)
    master_sig = np.clip(0.35 * (bass_sig + piano_sig + drums_sig), -0.95, 0.95)

    def _write_stereo(name: str, mono: np.ndarray) -> Path:
        p = tmp_path / name
        sf.write(str(p), np.column_stack([mono, mono]), sr, subtype="PCM_24")
        return p

    master_p = _write_stereo("master.wav", master_sig)
    bass_p = _write_stereo("bass.wav", bass_sig)
    piano_p = _write_stereo("piano.wav", piano_sig)
    drums_p = _write_stereo("drums.wav", drums_sig)

    tracks = [
        Track(id="t_bass", project_id="p1", name="Baixo", role=TrackRole.BASS, stage=1, audio_path=str(bass_p), num_samples=n),
        Track(id="t_piano", project_id="p1", name="Piano", role=TrackRole.PIANO, stage=1, audio_path=str(piano_p), num_samples=n),
        Track(id="t_drums", project_id="p1", name="Bateria", role=TrackRole.DRUMS, stage=1, audio_path=str(drums_p), num_samples=n),
    ]

    beat_grid = analyze_musical_structure(
        master_wav_path=master_p,
        tracks=tracks,
        num_samples=n,
        sample_rate=sr,
    )

    assert "drums" not in beat_grid.harmonic_sources_used
    assert set(beat_grid.harmonic_sources_used) == {"bass", "piano"}
    assert beat_grid.musical_key == "C"
    assert beat_grid.musical_scale == "major"
