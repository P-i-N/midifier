"""Comprehensive Phase 1 unit & integration tests for midifier-ref."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import mido
import numpy as np
import torch

PYTHON_ROOT = Path(__file__).resolve().parent.parent
SCRIPTS_DIR = PYTHON_ROOT / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from dump_golden import generate_golden_suite  # noqa: E402
from midifier_ref.cli import main as cli_main  # noqa: E402
from midifier_ref.dsp import (  # noqa: E402
    adtof_log_spec,
    beat_this_log_mel,
    istft_complex,
    stft_complex,
)
from midifier_ref.gguf_writer import GGMLType, GGUFReader, GGUFWriter  # noqa: E402
from midifier_ref.midi_io import write_smf_type1  # noqa: E402
from midifier_ref.postprocess import (  # noqa: E402
    decode_basic_pitch_posteriors,
    resolve_track_notes,
    suppress_cross_stem_bleed,
)
from midifier_ref.synth_fixture import synthesize_test_song  # noqa: E402
from midifier_ref.tempo import build_tempo_grid, pick_beats_and_downbeats  # noqa: E402
from midifier_ref.types import (  # noqa: E402
    MidiTrackData,
    NoteEvent,
    PitchBendPoint,
    RawTrackTranscription,
    StemKind,
    TrackCleanupParams,
    UserEditOverlay,
)


def test_stft_istft_matches_pytorch_and_reconstructs() -> None:
    rng = np.random.default_rng(123)
    wav = rng.uniform(-0.8, 0.8, size=(2, 44100)).astype(np.float32)

    spec_np = stft_complex(wav, n_fft=4096, hop_length=1024, normalized=True, center=True)
    win_t = torch.hann_window(4096, periodic=True, dtype=torch.float32)
    spec_pt = torch.stft(
        torch.from_numpy(wav),
        n_fft=4096,
        hop_length=1024,
        window=win_t,
        center=True,
        normalized=True,
        return_complex=True,
    ).numpy()

    assert spec_np.shape == spec_pt.shape == (2, 2049, 44)
    np.testing.assert_allclose(np.abs(spec_np), np.abs(spec_pt), rtol=1e-4, atol=1e-4)

    recon = istft_complex(spec_np, n_fft=4096, hop_length=1024, length=44100, normalized=True, center=True)
    assert recon.shape == wav.shape
    np.testing.assert_allclose(recon, wav, rtol=1e-4, atol=1e-4)


def test_mel_and_adtof_filterbank_shapes() -> None:
    stems = synthesize_test_song(duration_sec=2.0, sr=44100, bpm=120.0)
    bt_mel = beat_this_log_mel(stems["mix"], sr=44100)
    assert bt_mel.ndim == 2 and bt_mel.shape[1] == 128
    assert 98 <= bt_mel.shape[0] <= 103  # ~50 fps * 2.0 s

    drum_spec = adtof_log_spec(stems["drums"], sr=44100)
    assert drum_spec.ndim == 2 and drum_spec.shape[0] >= 198  # ~100 fps * 2.0 s
    assert 80 <= drum_spec.shape[1] <= 88


def test_gguf_v3_roundtrip_f32_f16_q8_0(tmp_path: Path) -> None:
    rng = np.random.default_rng(7)
    a_f32 = rng.standard_normal((16, 32)).astype(np.float32)
    b_f16 = rng.standard_normal((8, 64)).astype(np.float32)
    c_q8 = rng.uniform(-2.0, 2.0, size=(12, 64)).astype(np.float32)

    gguf_path = tmp_path / "roundtrip.gguf"
    w = GGUFWriter("midifier.test")
    w.add_uint32("test.sample_rate", 44100)
    w.add_float32("test.threshold", 0.5)
    w.add_bool("test.offline", True)
    w.add_string_list("test.stems", ["drums", "bass", "piano"])
    w.add_tensor("a_f32", a_f32, GGMLType.F32)
    w.add_tensor("b_f16", b_f16, GGMLType.F16)
    w.add_tensor("c_q8", c_q8, GGMLType.Q8_0)
    w.write(gguf_path)

    r = GGUFReader(gguf_path)
    assert r.metadata["general.architecture"] == "midifier.test"
    assert r.metadata["test.sample_rate"] == 44100
    assert r.metadata["test.offline"] is True
    assert r.metadata["test.stems"] == ["drums", "bass", "piano"]

    np.testing.assert_allclose(r.load_tensor("a_f32"), a_f32, atol=1e-7)
    np.testing.assert_allclose(r.load_tensor("b_f16"), b_f16, atol=2e-3)
    np.testing.assert_allclose(r.load_tensor("c_q8"), c_q8, atol=3e-2)


def test_beat_this_peak_picker_and_tempo_grid() -> None:
    # 120 BPM = beat every 25 frames at 50 fps, downbeat every 100 frames (4/4)
    n_frames = 320
    beat_logits = np.full(n_frames, -4.0, dtype=np.float32)
    downbeat_logits = np.full(n_frames, -4.0, dtype=np.float32)
    for f in range(10, n_frames, 25):
        beat_logits[f] = 3.5
    for f in range(10, n_frames, 100):
        downbeat_logits[f] = 4.0

    beats, downbeats = pick_beats_and_downbeats(beat_logits, downbeat_logits, fps=50.0)
    grid = build_tempo_grid(beats, downbeats, duration_sec=n_frames / 50.0, dynamic_tempo=True)

    assert grid.beats_per_bar == 4
    assert abs(grid.median_bpm - 120.0) < 0.2
    assert len(grid.tempo_segments) >= 1


def test_two_layer_non_destructive_edit_overlay_and_debleed() -> None:
    # Synthetic posteriorgram with 2 notes at MIDI 60 (C4) and MIDI 64 (E4)
    fps = 50.0
    onset = np.zeros((100, 88), dtype=np.float32)
    frame = np.zeros((100, 88), dtype=np.float32)
    contour = np.zeros((100, 264), dtype=np.float32)

    k_c4 = 60 - 21
    k_e4 = 64 - 21
    onset[10, k_c4] = 0.90
    frame[10:30, k_c4] = 0.80
    contour[10:30, k_c4 * 3 + 2] = 0.95  # +1/3 semitone pitch bend

    onset[40, k_e4] = 0.55  # moderate confidence note
    frame[40:60, k_e4] = 0.50

    notes, bends = decode_basic_pitch_posteriors(onset, frame, contour, frame_rate_hz=fps)
    assert len(notes) == 2
    assert len(bends) >= 1

    raw_tx = RawTrackTranscription(
        stem=StemKind.E_GUITAR,
        backend_id="basic_pitch_onnx",
        notes=notes,
        pitch_bends=bends,
        frame_rate_hz=fps,
        onset_posterior=onset,
        frame_posterior=frame,
        contour_posterior=contour,
    )
    grid = build_tempo_grid(np.arange(0.0, 3.0, 0.5), np.arange(0.0, 3.0, 2.0), duration_sec=2.5)
    overlay = UserEditOverlay()

    # Lock & transpose note 1 (MIDI 64 -> 67) and draw a brand-new user note (MIDI 72)
    edited_note = NoteEvent(
        pitch=67, onset_sec=0.80, offset_sec=1.25, velocity=110, raw_note_id=notes[1].raw_note_id
    )
    overlay.modify_note(edited_note)
    drawn = overlay.add_drawn_note(pitch=72, onset_sec=1.50, offset_sec=1.90, velocity=100)

    # Crank onset_threshold up to 0.80 — auto note 1 would normally vanish, PLUS delete auto note 0!
    overlay.delete_note(notes[0].raw_note_id)
    strict_params = TrackCleanupParams(onset_threshold=0.80, quantize_strength=1.0)
    resolved, _ = resolve_track_notes(raw_tx, strict_params, grid, overlay=overlay)

    pitches = [n.pitch for n in resolved]
    assert pitches == [67, 72]
    assert all(n.user_locked for n in resolved)
    assert drawn.raw_note_id < 0

    # Cross-stem bleed suppression: loud C4 on Piano vs -25 dB leaked C4 on Keys
    sr = 44100
    t = np.arange(sr, dtype=np.float32) / sr
    c4_tone = (0.5 * np.sin(2.0 * np.pi * 261.63 * t)).astype(np.float32)
    stems_audio = {
        StemKind.PIANO: np.stack([c4_tone, c4_tone]),
        StemKind.KEYS: np.stack([c4_tone * 0.03, c4_tone * 0.03]),  # ~30 dB quieter bleed
    }
    tracks_in = {
        StemKind.PIANO: [NoteEvent(pitch=60, onset_sec=0.10, offset_sec=0.50, velocity=95)],
        StemKind.KEYS: [NoteEvent(pitch=60, onset_sec=0.11, offset_sec=0.45, velocity=40)],
    }
    debleeded = suppress_cross_stem_bleed(tracks_in, stems_audio, sr=sr, margin_db=12.0)
    assert len(debleeded[StemKind.PIANO]) == 1
    assert len(debleeded[StemKind.KEYS]) == 0


def test_smf_type1_writer_handles_drums_pitchbend_and_overlaps(tmp_path: Path) -> None:
    grid = build_tempo_grid(np.arange(0.0, 4.0, 0.5), np.arange(0.0, 4.0, 2.0), duration_sec=4.0)
    tracks = [
        MidiTrackData(
            stem=StemKind.DRUMS,
            name="Drums",
            midi_channel=9,
            gm_program=0,
            notes=[
                NoteEvent(pitch=36, onset_sec=0.0, offset_sec=0.1, velocity=110),
                NoteEvent(pitch=38, onset_sec=0.5, offset_sec=0.6, velocity=105),
            ],
        ),
        MidiTrackData(
            stem=StemKind.E_GUITAR,
            name="Electric Guitar",
            midi_channel=4,
            gm_program=29,
            notes=[
                # Intentionally overlapping same-pitch notes to verify anti-stuck-note guard
                NoteEvent(pitch=64, onset_sec=0.0, offset_sec=0.8, velocity=95),
                NoteEvent(pitch=64, onset_sec=0.5, offset_sec=1.2, velocity=100),
            ],
            pitch_bends=[PitchBendPoint(0.25, 0.5), PitchBendPoint(0.75, 0.0)],
        ),
    ]
    mid_path = write_smf_type1(tmp_path / "song.mid", grid, tracks)
    parsed = mido.MidiFile(str(mid_path))

    assert parsed.type == 1
    assert len(parsed.tracks) == 3  # Conductor + Drums + E.Guitar
    # Verify balanced note_on / note_off pairs on Electric Guitar
    gtr_ons = [m for m in parsed.tracks[2] if m.type == "note_on" and m.velocity > 0]
    gtr_offs = [m for m in parsed.tracks[2] if m.type == "note_off" or (m.type == "note_on" and m.velocity == 0)]
    assert len(gtr_ons) == len(gtr_offs) == 2


def test_golden_parity_generator_and_cli_end_to_end(tmp_path: Path) -> None:
    golden_dir = tmp_path / "golden"
    manifest_p = generate_golden_suite(golden_dir, seed=2026)
    assert manifest_p.is_file()

    manifest = json.loads(manifest_p.read_text(encoding="utf-8"))
    assert abs(manifest["expected_song_metrics"]["detected_bpm"] - 120.0) <= 2.5

    gguf = GGUFReader(golden_dir / "golden_tensors.gguf")
    assert "nn.deformer.stem_masks" in gguf.tensors
    assert gguf.tensors["nn.deformer.stem_masks"].shape_np == (12, 4, 64, 44)
    assert "nn.beat_this.beat_logits" in gguf.tensors
    assert "nn.basic_pitch.contour" in gguf.tensors
    assert "nn.adtof.probs" in gguf.tensors

    # Exercise CLI end-to-end on the generated golden_clip.wav
    cli_mid = tmp_path / "cli_out.mid"
    cli_summary = tmp_path / "cli_summary.json"
    rc = cli_main([
        str(golden_dir / "golden_clip.wav"),
        "-o",
        str(cli_mid),
        "--summary-json",
        str(cli_summary),
        "--dsp-fallback",
    ])
    assert rc == 0
    assert cli_mid.is_file() and cli_mid.stat().st_size > 80
    assert cli_summary.is_file()
