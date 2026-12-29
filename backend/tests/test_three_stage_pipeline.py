"""Comprehensive automated tests for the 3-stage deep separation pipeline, energy conservation, silence discard, and undo."""

from __future__ import annotations

import io
import time
from pathlib import Path

import numpy as np
import soundfile as sf
from fastapi.testclient import TestClient

from app.ai import pipeline as pipeline_module
from app.ai.dsp_utils import compute_reconstruction_error_db
from app.audio.processor import validate_audio_invariant
from app.config import Settings, TARGET_BIT_DEPTH, TARGET_CHANNELS, TARGET_SAMPLE_RATE
from app.jobs import queue as queue_module
from app.main import create_app


def _make_rich_multiband_wav_bytes(
    *,
    sample_rate: int = 44100,
    duration_seconds: float = 1.5,
    include_high_fx: bool = True,
) -> bytes:
    """Synthesize a stereo rich multi-band musical signal in memory covering sub-bass through air/FX."""
    n = int(round(sample_rate * duration_seconds))
    t = np.linspace(0.0, duration_seconds, n, endpoint=False, dtype=np.float64)

    # Sub-bass (< 90 Hz: 55 Hz) + Mid/Synth bass (> 90 Hz: 145 Hz)
    sub = 0.24 * np.sin(2.0 * np.pi * 55.0 * t)
    mid_bass = 0.20 * np.sin(2.0 * np.pi * 145.0 * t)

    # Warm stereo pad (~320 Hz + ~420 Hz)
    pad_l = 0.14 * np.sin(2.0 * np.pi * 320.0 * t)
    pad_r = 0.14 * np.sin(2.0 * np.pi * 420.0 * t + 0.7)

    # Centered lead melody (~1100 Hz + ~1650 Hz)
    lead = 0.18 * np.sin(2.0 * np.pi * 1100.0 * t) + 0.10 * np.sin(2.0 * np.pi * 1650.0 * t)

    # Bright arpeggio (~4600 Hz)
    arp_env = 0.5 + 0.5 * np.sin(2.0 * np.pi * 8.0 * t)
    arp = 0.14 * arp_env * np.sin(2.0 * np.pi * 4600.0 * t)

    # High-frequency FX / riser (> 8000 Hz) — omitted when testing silent-layer discard
    fx = 0.10 * np.sin(2.0 * np.pi * 9200.0 * t) if include_high_fx else np.zeros_like(t)

    left = np.clip(sub + mid_bass + pad_l + lead + arp + fx, -0.92, 0.92)
    right = np.clip(sub + mid_bass + pad_r + lead + arp * 0.92 - fx * 0.85, -0.92, 0.92)
    stereo = np.column_stack([left, right])

    buf = io.BytesIO()
    sf.write(buf, stereo, sample_rate, format="WAV", subtype="PCM_24")
    return buf.getvalue()


def _wait_ready(client: TestClient, project_id: str, timeout: float = 20.0) -> dict:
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


def _make_settings(tmp_path: Path) -> Settings:
    return Settings(
        data_dir=tmp_path / "data",
        mock_ai_mode=True,
        ffmpeg_bin="ffmpeg",
        ffprobe_bin="ffprobe",
        host="127.0.0.1",
        port=8000,
    )


def test_three_stage_pipeline_12plus_layers_exact_samples_and_bass_reconstruction(
    tmp_path: Path,
    monkeypatch,
) -> None:
    """Validate 12+ layers, exact sample alignment, linear-phase 90Hz bass (< -60 dB error), dereverb, and memory cleanup."""
    memory_releases: list[str] = []
    real_release_p = pipeline_module.release_compute_memory
    real_release_q = queue_module.release_compute_memory

    def spy_release_p():
        memory_releases.append("pipeline")
        return real_release_p()

    def spy_release_q():
        memory_releases.append("queue")
        return real_release_q()

    monkeypatch.setattr(pipeline_module, "release_compute_memory", spy_release_p)
    monkeypatch.setattr(queue_module, "release_compute_memory", spy_release_q)

    settings = _make_settings(tmp_path)
    app = create_app(settings)
    wav_bytes = _make_rich_multiband_wav_bytes(duration_seconds=1.5, include_high_fx=True)

    with TestClient(app) as client:
        upload = client.post(
            "/api/v1/projects/upload",
            files={"file": ("full_arrangement.wav", wav_bytes, "audio/wav")},
            data={
                "auto_separate": "true",
                "separation_profile": "maximum",
                "dereverb_vocals": "true",
                "deep_synth_decomposition": "true",
            },
        )
        assert upload.status_code == 202
        proj_id = upload.json()["project"]["id"]
        project = _wait_ready(client, proj_id)
        assert project["status"] == "ready"

        master_n = project["num_samples"]
        assert master_n == int(44100 * 1.5)

        tracks = project["tracks"]
        tracks_by_role = {t["role"]: t for t in tracks}

        # Verify Stage 1 (6 macro stems)
        for role in ("vocals", "drums", "bass", "guitar", "piano", "other"):
            assert role in tracks_by_role
            assert tracks_by_role[role]["stage"] == 1
            assert tracks_by_role[role]["separation_profile"] == "maximum"

        # Verify Stage 2 (10 specialized sub-stems)
        for role in (
            "lead_vocals",
            "backing_vocals",
            "kick",
            "snare",
            "hihat",
            "toms",
            "cymbals_percussion",
            "drums_residual",
            "sub_bass",
            "mid_bass",
        ):
            assert role in tracks_by_role
            assert tracks_by_role[role]["stage"] == 2
            assert tracks_by_role[role]["is_subtrack"] is True

        # Verify dereverb flag recorded on vocal sub-stems
        assert tracks_by_role["lead_vocals"]["dereverb_applied"] is True
        assert tracks_by_role["backing_vocals"]["dereverb_applied"] is True
        assert tracks_by_role["drums_residual"]["is_residual"] is True
        assert tracks_by_role["sub_bass"]["crossover_hz"] == 90.0
        assert tracks_by_role["mid_bass"]["crossover_hz"] == 90.0

        # Verify > 12 specialized active leaf layers
        leaf_tracks = [t for t in tracks if t["is_leaf"] and t["role"] != "master"]
        assert len(leaf_tracks) >= 13

        # Verify EVERY single track enforces exact 44100 Hz / 24-bit Stereo / master num_samples invariant
        for trk in tracks:
            specs = validate_audio_invariant(Path(trk["audio_path"]), expected_num_samples=master_n)
            assert specs.sample_rate == TARGET_SAMPLE_RATE
            assert specs.bit_depth == TARGET_BIT_DEPTH
            assert specs.channels == TARGET_CHANNELS
            assert specs.num_samples == master_n
            assert trk["num_samples"] == master_n
            assert trk["model_used"] is not None

        # Verify linear-phase 90 Hz bass crossover reconstruction error < -60 dB
        bass_audio, _ = sf.read(tracks_by_role["bass"]["audio_path"], dtype="float64", always_2d=True)
        sub_audio, _ = sf.read(tracks_by_role["sub_bass"]["audio_path"], dtype="float64", always_2d=True)
        mid_audio, _ = sf.read(tracks_by_role["mid_bass"]["audio_path"], dtype="float64", always_2d=True)

        bass_err_db = compute_reconstruction_error_db(bass_audio, sub_audio + mid_audio)
        assert bass_err_db < -60.0, f"Erro de reconstrução do baixo excedeu -60 dB: {bass_err_db:.2f} dB"

        # Confirm frequency separation: sub_bass dominates at 55 Hz, mid_bass dominates at 145 Hz
        freqs = np.fft.rfftfreq(master_n, d=1.0 / 44100.0)
        sub_spec = np.abs(np.fft.rfft(sub_audio[:, 0]))
        mid_spec = np.abs(np.fft.rfft(mid_audio[:, 0]))
        idx_55 = int(np.argmin(np.abs(freqs - 55.0)))
        idx_145 = int(np.argmin(np.abs(freqs - 145.0)))
        assert sub_spec[idx_55] > mid_spec[idx_55] * 4.0
        assert mid_spec[idx_145] > sub_spec[idx_145] * 4.0

        # Verify drum sub-stems + drums_residual reconstruct drums with < -60 dB error
        drums_audio, _ = sf.read(tracks_by_role["drums"]["audio_path"], dtype="float64", always_2d=True)
        drum_parts = [
            sf.read(tracks_by_role[r]["audio_path"], dtype="float64", always_2d=True)[0]
            for r in ("kick", "snare", "hihat", "toms", "cymbals_percussion", "drums_residual")
        ]
        drums_err_db = compute_reconstruction_error_db(drums_audio, sum(drum_parts))
        assert drums_err_db < -60.0

        # Confirm RAM/VRAM cleanup ran between stages
        assert len(memory_releases) >= 3


def test_consecutive_text_extractions_mathematical_reconstruction_and_undo(tmp_path: Path) -> None:
    """Validate 2 consecutive Stage 3 extractions + residual == original source (< -60 dB) and exact bit-for-bit undo."""
    settings = _make_settings(tmp_path)
    app = create_app(settings)
    wav_bytes = _make_rich_multiband_wav_bytes(duration_seconds=1.2, include_high_fx=True)

    with TestClient(app) as client:
        upload = client.post(
            "/api/v1/projects/upload",
            files={"file": ("extract_chain.wav", wav_bytes, "audio/wav")},
            data={
                "auto_separate": "true",
                "separation_profile": "fast",
                "deep_synth_decomposition": "false",
            },
        )
        assert upload.status_code == 202
        proj_id = upload.json()["project"]["id"]
        proj_before = _wait_ready(client, proj_id)
        assert proj_before["status"] == "ready"
        master_n = proj_before["num_samples"]

        other_track = next(t for t in proj_before["tracks"] if t["role"] == "other")
        other_path = Path(other_track["audio_path"])
        other_original_audio, _ = sf.read(str(other_path), dtype="float64", always_2d=True)
        other_original_bytes = other_path.read_bytes()

        # Extraction #1: melodic lead synth
        r1 = client.post(
            f"/api/v1/projects/{proj_id}/extract",
            json={
                "prompt": "melodic lead synth",
                "source_track_id": other_track["id"],
            },
        )
        assert r1.status_code == 202
        ext1_id = r1.json()["extraction_id"]
        proj_after_1 = _wait_ready(client, proj_id)
        assert proj_after_1["status"] == "ready"

        ext1_track = next(t for t in proj_after_1["tracks"] if t.get("extraction_id") == ext1_id)
        assert ext1_track["num_samples"] == master_n
        res1_bytes = other_path.read_bytes()
        assert res1_bytes != other_original_bytes

        # Extraction #2 (consecutive on the updated residual): arpeggio sequence
        r2 = client.post(
            f"/api/v1/projects/{proj_id}/extract",
            json={
                "prompt": "arpeggio sequence",
                "source_track_id": other_track["id"],
            },
        )
        assert r2.status_code == 202
        ext2_id = r2.json()["extraction_id"]
        proj_after_2 = _wait_ready(client, proj_id)
        assert proj_after_2["status"] == "ready"

        ext2_track = next(t for t in proj_after_2["tracks"] if t.get("extraction_id") == ext2_id)
        assert ext2_track["num_samples"] == master_n
        assert len(proj_after_2["extraction_history"]) == 2

        # Mathematical reconstruction: ext_1 + ext_2 + residual_2 == other_original
        ext1_audio, _ = sf.read(ext1_track["audio_path"], dtype="float64", always_2d=True)
        ext2_audio, _ = sf.read(ext2_track["audio_path"], dtype="float64", always_2d=True)
        res2_audio, _ = sf.read(str(other_path), dtype="float64", always_2d=True)

        assert ext1_audio.shape[0] == master_n
        assert ext2_audio.shape[0] == master_n
        assert res2_audio.shape[0] == master_n

        reconstructed = ext1_audio + ext2_audio + res2_audio
        err_db = compute_reconstruction_error_db(other_original_audio, reconstructed)
        assert err_db < -60.0, f"Reconstrução de 2 extrações + residual falhou: {err_db:.2f} dB"

        # Attempting out-of-order undo of ext1 before ext2 must return 409 Conflict
        bad_undo = client.post(f"/api/v1/projects/{proj_id}/extractions/{ext1_id}/undo")
        assert bad_undo.status_code == 409

        # Undo Extraction #2 -> restores exact res1 bytes and removes ext2 track & file
        undo2 = client.post(f"/api/v1/projects/{proj_id}/extractions/{ext2_id}/undo")
        assert undo2.status_code == 200
        assert undo2.json()["undone_extraction_id"] == ext2_id
        assert not Path(ext2_track["audio_path"]).exists()
        assert other_path.read_bytes() == res1_bytes

        # Undo Extraction #1 (via latest-undo endpoint) -> restores exact original bytes bit-for-bit
        undo1 = client.post(f"/api/v1/projects/{proj_id}/extractions/undo")
        assert undo1.status_code == 200
        assert undo1.json()["undone_extraction_id"] == ext1_id
        assert not Path(ext1_track["audio_path"]).exists()
        assert other_path.read_bytes() == other_original_bytes
        assert len(undo1.json()["project"]["extraction_history"]) == 0


def test_silent_layer_discard_below_minus_48_dbfs(tmp_path: Path) -> None:
    """Verify deep synth decomposition and on-demand extraction discard silent layers (< -48 dBFS)."""
    settings = _make_settings(tmp_path)
    app = create_app(settings)

    # Synthesize signal with ZERO energy above 6800 Hz so FX/riser band is silent (< -48 dBFS)
    wav_bytes = _make_rich_multiband_wav_bytes(duration_seconds=1.2, include_high_fx=False)

    with TestClient(app) as client:
        upload = client.post(
            "/api/v1/projects/upload",
            files={"file": ("no_high_fx.wav", wav_bytes, "audio/wav")},
            data={
                "auto_separate": "true",
                "separation_profile": "balanced",
                "deep_synth_decomposition": "true",
            },
        )
        assert upload.status_code == 202
        proj_id = upload.json()["project"]["id"]
        project = _wait_ready(client, proj_id)
        assert project["status"] == "ready"

        # FX layer must NOT be present in tracks and MUST be recorded in discarded_layers (< -48 dBFS)
        track_roles = [t["role"] for t in project["tracks"]]
        assert "fx" not in track_roles
        discarded = project["discarded_layers"]
        fx_discard = next((d for d in discarded if "effect" in d["prompt"] or "riser" in d["prompt"]), None)
        assert fx_discard is not None
        assert fx_discard["rms_dbfs"] < -48.0

        # Active layers with real energy (leads, pads, arpeggios) were kept
        assert "lead_synth" in track_roles
        assert "pad" in track_roles
        assert "arpeggio" in track_roles

        # On-demand extraction of a silent band must also discard without mutating the residual
        other_track = next(t for t in project["tracks"] if t["role"] == "other")
        other_bytes_before = Path(other_track["audio_path"]).read_bytes()
        track_count_before = len(project["tracks"])

        ext_silent = client.post(
            f"/api/v1/projects/{proj_id}/extract",
            json={
                "prompt": "risers sweeps sound effects",
                "source_track_id": other_track["id"],
                "discard_if_silent": True,
                "silence_threshold_dbfs": -48.0,
            },
        )
        assert ext_silent.status_code == 202
        project_after = _wait_ready(client, proj_id)
        assert len(project_after["tracks"]) == track_count_before
        assert Path(other_track["audio_path"]).read_bytes() == other_bytes_before


def test_region_specific_extraction_and_undo(tmp_path: Path) -> None:
    """Validate localized segment extraction preserves exact silence outside region and reconstructs cleanly."""
    settings = _make_settings(tmp_path)
    app = create_app(settings)
    wav_bytes = _make_rich_multiband_wav_bytes(duration_seconds=1.2, include_high_fx=True)

    with TestClient(app) as client:
        upload = client.post(
            "/api/v1/projects/upload",
            files={"file": ("region_test.wav", wav_bytes, "audio/wav")},
            data={
                "auto_separate": "true",
                "separation_profile": "fast",
                "deep_synth_decomposition": "false",
            },
        )
        assert upload.status_code == 202
        proj_id = upload.json()["project"]["id"]
        proj = _wait_ready(client, proj_id)
        master_n = proj["num_samples"]

        other_track = next(t for t in proj["tracks"] if t["role"] == "other")
        other_path = Path(other_track["audio_path"])
        orig_audio, _ = sf.read(str(other_path), dtype="float64", always_2d=True)

        start_sec, end_sec = 0.25, 0.75
        resp = client.post(
            f"/api/v1/projects/{proj_id}/extract",
            json={
                "prompt": "synth lead solo",
                "source_track_id": other_track["id"],
                "start_seconds": start_sec,
                "end_seconds": end_sec,
            },
        )
        assert resp.status_code == 202
        ext_id = resp.json()["extraction_id"]
        proj_after = _wait_ready(client, proj_id)

        ext_track = next(t for t in proj_after["tracks"] if t.get("extraction_id") == ext_id)
        assert ext_track["extraction_region"] is not None
        s0 = ext_track["extraction_region"]["start_sample"]
        s1 = ext_track["extraction_region"]["end_sample"]

        ext_audio, _ = sf.read(ext_track["audio_path"], dtype="float64", always_2d=True)
        res_audio, _ = sf.read(str(other_path), dtype="float64", always_2d=True)

        assert ext_audio.shape[0] == master_n
        # Outside region, extracted audio must be identically zero
        assert float(np.max(np.abs(ext_audio[:s0]))) == 0.0
        assert float(np.max(np.abs(ext_audio[s1:]))) == 0.0
        # Full reconstruction (extracted + residual == original) must be < -60 dB
        assert compute_reconstruction_error_db(orig_audio, ext_audio + res_audio) < -60.0

        # Undo restores exact pre-extraction state
        undo_resp = client.post(f"/api/v1/projects/{proj_id}/extractions/{ext_id}/undo")
        assert undo_resp.status_code == 200
        restored_audio, _ = sf.read(str(other_path), dtype="float64", always_2d=True)
        assert compute_reconstruction_error_db(orig_audio, restored_audio) < -140.0
