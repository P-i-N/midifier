"""Deterministic synthetic multi-instrument song generator for repeatable parity & MIDI tests."""

from __future__ import annotations

import numpy as np


def _midi_to_hz(midi_pitch: int) -> float:
    return 440.0 * (2.0 ** ((midi_pitch - 69) / 12.0))


def synthesize_test_song(
    duration_sec: float = 5.0,
    sr: int = 44100,
    bpm: float = 120.0,
    seed: int = 42,
) -> dict[str, np.ndarray]:
    """Synthesize a clean 120 BPM 4/4 stereo test clip with known ground-truth stems.

    Returns dict with keys: "mix", "drums", "bass", "piano" (each float32 [2, N]).
    """
    rng = np.random.default_rng(seed)
    n_samples = int(round(duration_sec * sr))
    beat_sec = 60.0 / bpm

    drums_l = np.zeros(n_samples, dtype=np.float64)
    drums_r = np.zeros(n_samples, dtype=np.float64)
    bass_m = np.zeros(n_samples, dtype=np.float64)
    piano_l = np.zeros(n_samples, dtype=np.float64)
    piano_r = np.zeros(n_samples, dtype=np.float64)

    n_beats = int(duration_sec / beat_sec)

    # 1. Drums: Kick on beats 0, 2; Snare on beats 1, 3; Closed HH on every 1/8 note
    for b in range(n_beats):
        t0 = int(round(b * beat_sec * sr))
        if b % 2 == 0:
            # Kick: 110 -> 42 Hz pitch drop
            k_len = min(int(0.14 * sr), n_samples - t0)
            if k_len > 0:
                tk = np.arange(k_len, dtype=np.float64) / sr
                phase = 2.0 * np.pi * (42.0 * tk + 68.0 * 0.025 * (1.0 - np.exp(-tk / 0.025)))
                kick = 0.55 * np.sin(phase) * np.exp(-tk / 0.055)
                drums_l[t0 : t0 + k_len] += kick
                drums_r[t0 : t0 + k_len] += kick
        else:
            # Snare: 185 Hz body + crisp noise burst
            s_len = min(int(0.13 * sr), n_samples - t0)
            if s_len > 0:
                ts = np.arange(s_len, dtype=np.float64) / sr
                body = 0.25 * np.sin(2.0 * np.pi * 185.0 * ts) * np.exp(-ts / 0.035)
                noise = 0.32 * rng.standard_normal(s_len) * np.exp(-ts / 0.045)
                drums_l[t0 : t0 + s_len] += body + noise
                drums_r[t0 : t0 + s_len] += body + noise * 0.95

    # Closed Hi-Hat every 1/8th note (high-frequency modulated noise 7-11 kHz)
    eighth_sec = beat_sec * 0.5
    n_eighths = int(duration_sec / eighth_sec)
    for e in range(n_eighths):
        t0 = int(round(e * eighth_sec * sr))
        h_len = min(int(0.045 * sr), n_samples - t0)
        if h_len > 0:
            th = np.arange(h_len, dtype=np.float64) / sr
            carrier = np.sin(2.0 * np.pi * 8800.0 * th) + 0.6 * np.sin(2.0 * np.pi * 10700.0 * th)
            hh = 0.14 * rng.standard_normal(h_len) * carrier * np.exp(-th / 0.014)
            drums_l[t0 : t0 + h_len] += hh * 1.05
            drums_r[t0 : t0 + h_len] += hh * 0.90

    # 2. Bass: Quarter-note bass line [E2(40), E2(40), G2(43), A2(45)]
    bass_pattern = [40, 40, 43, 45, 47, 47, 45, 43]
    for b in range(n_beats):
        t0 = int(round(b * beat_sec * sr))
        b_len = min(int(beat_sec * 0.85 * sr), n_samples - t0)
        if b_len > 0:
            tb = np.arange(b_len, dtype=np.float64) / sr
            f0 = _midi_to_hz(bass_pattern[b % len(bass_pattern)])
            env = (1.0 - np.exp(-tb / 0.006)) * np.exp(-tb / 0.28)
            tone = 0.36 * (np.sin(2.0 * np.pi * f0 * tb) + 0.40 * np.sin(2.0 * np.pi * 2.0 * f0 * tb))
            bass_m[t0 : t0 + b_len] += tone * env

    # 3. Piano: Half-note triads [Em (64,67,71), C (60,64,67), G (62,67,71), D (62,66,69)]
    chords = [(64, 67, 71), (60, 64, 67), (62, 67, 71), (62, 66, 69)]
    chord_dur = beat_sec * 2.0
    n_chords = int(np.ceil(duration_sec / chord_dur))
    for c_idx in range(n_chords):
        t0 = int(round(c_idx * chord_dur * sr))
        c_len = min(int(chord_dur * 0.92 * sr), n_samples - t0)
        if c_len <= 0:
            continue
        tc = np.arange(c_len, dtype=np.float64) / sr
        env = (1.0 - np.exp(-tc / 0.004)) * np.exp(-tc / 0.55)
        triad = chords[c_idx % len(chords)]
        for v_i, pitch in enumerate(triad):
            f0 = _midi_to_hz(pitch)
            voice = 0.14 * (
                np.sin(2.0 * np.pi * f0 * tc)
                + 0.25 * np.sin(2.0 * np.pi * 2.0 * f0 * tc)
                + 0.08 * np.sin(2.0 * np.pi * 3.0 * f0 * tc)
            ) * env
            pan = 0.35 + 0.30 * (v_i / 2.0)
            piano_l[t0 : t0 + c_len] += voice * (1.0 - pan * 0.3)
            piano_r[t0 : t0 + c_len] += voice * (0.7 + pan * 0.3)

    drums = np.stack([drums_l, drums_r], axis=0).astype(np.float32)
    bass = np.stack([bass_m, bass_m], axis=0).astype(np.float32)
    piano = np.stack([piano_l, piano_r], axis=0).astype(np.float32)
    mix = np.clip(drums + bass + piano, -0.98, 0.98).astype(np.float32)
    return {"mix": mix, "drums": drums, "bass": bass, "piano": piano}
