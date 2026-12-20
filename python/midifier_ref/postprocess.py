"""Posteriorgram decoders, drum velocity/spectral splitting, cross-stem de-bleed,
beat-grid soft quantization, and Two-Layer non-destructive edit resolution.
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np
from scipy.ndimage import maximum_filter1d

from .dsp import narrowband_pitch_energy_db, stft_complex, to_mono
from .types import (
    STEM_ROUTING,
    BeatGrid,
    NoteEvent,
    PitchBendPoint,
    RawTrackTranscription,
    StemKind,
    SubdivisionMode,
    TrackCleanupParams,
    UserEditOverlay,
)

PIANO_MIDI_MIN = 21  # A0
PIANO_NUM_KEYS = 88  # A0..C8 (21..108)


def decode_basic_pitch_posteriors(
    onset_post: np.ndarray,
    frame_post: np.ndarray,
    contour_post: np.ndarray | None,
    frame_rate_hz: float,
    onset_threshold: float = 0.50,
    frame_threshold: float = 0.30,
    min_duration_ms: float = 40.0,
    extract_pitch_bends: bool = True,
    pitch_bend_range_semitones: int = 2,
) -> tuple[list[NoteEvent], list[PitchBendPoint]]:
    """Decode Basic Pitch [T, 88] onset/frame and [T, 264] contour posteriors into notes + bends."""
    n_frames, n_keys = frame_post.shape
    if n_frames == 0:
        return [], []

    min_frames = max(1, int(round((min_duration_ms / 1000.0) * frame_rate_hz)))
    onset_peaks = maximum_filter1d(onset_post, size=3, axis=0, mode="constant") == onset_post

    notes: list[NoteEvent] = []
    note_windows: list[tuple[int, int, int]] = []  # (t_start, t_end, key_idx)
    next_id = 0

    # Greedy high-to-low onset tracking matching Basic Pitch's note creation algorithm
    used = np.zeros_like(frame_post, dtype=bool)
    candidate_t, candidate_k = np.where(onset_peaks & (onset_post >= onset_threshold))
    order = np.argsort(-onset_post[candidate_t, candidate_k])

    for idx in order:
        t0 = int(candidate_t[idx])
        k = int(candidate_k[idx])
        if used[t0, k]:
            continue

        t1 = t0 + 1
        slack = 2  # tolerate 1-frame dips
        dip_count = 0
        while t1 < n_frames and not used[t1, k]:
            if frame_post[t1, k] >= frame_threshold:
                dip_count = 0
                t1 += 1
            elif dip_count < slack and (t1 + 1 < n_frames and frame_post[t1 + 1, k] >= frame_threshold):
                dip_count += 1
                t1 += 1
            else:
                break

        if (t1 - t0) < min_frames:
            continue

        used[t0:t1, k] = True
        peak_act = float(max(onset_post[t0, k], np.max(frame_post[t0:t1, k])))
        vel = int(np.clip(round(24.0 + 103.0 * np.sqrt(np.clip(peak_act, 0.0, 1.0))), 1, 127))

        notes.append(
            NoteEvent(
                pitch=PIANO_MIDI_MIN + k,
                onset_sec=t0 / frame_rate_hz,
                offset_sec=t1 / frame_rate_hz,
                velocity=vel,
                confidence=peak_act,
                raw_note_id=next_id,
            )
        )
        note_windows.append((t0, t1, k))
        next_id += 1

    notes.sort(key=lambda n: (n.onset_sec, n.pitch))
    for new_id, n in enumerate(notes):
        n.raw_note_id = new_id

    bends: list[PitchBendPoint] = []
    if extract_pitch_bends and contour_post is not None and contour_post.shape[1] >= n_keys * 3:
        # Channel-wide pitch bend works best on dominant active note per frame
        frame_bend_sum = np.zeros(n_frames, dtype=np.float64)
        frame_bend_weight = np.zeros(n_frames, dtype=np.float64)
        max_bins = pitch_bend_range_semitones * 3  # 3 contour bins per semitone

        for t0, t1, k in note_windows:
            center_bin = k * 3 + 1
            lo = max(0, center_bin - max_bins)
            hi = min(contour_post.shape[1], center_bin + max_bins + 1)
            if hi <= lo:
                continue
            bins = np.arange(lo, hi, dtype=np.float64)
            offsets_st = (bins - center_bin) / 3.0
            sub = contour_post[t0:t1, lo:hi].astype(np.float64)
            weights = np.sum(sub, axis=1)
            valid = weights > 0.15
            if np.any(valid):
                weighted_st = (sub[valid] @ offsets_st) / weights[valid]
                t_indices = np.arange(t0, t1)[valid]
                frame_bend_sum[t_indices] += weighted_st * weights[valid]
                frame_bend_weight[t_indices] += weights[valid]

        active_frames = np.flatnonzero(frame_bend_weight > 0.0)
        last_val = 0.0
        for t in active_frames:
            st = float(np.clip(
                frame_bend_sum[t] / frame_bend_weight[t],
                -pitch_bend_range_semitones,
                pitch_bend_range_semitones,
            ))
            if abs(st - last_val) >= 0.03:
                bends.append(PitchBendPoint(time_sec=float(t / frame_rate_hz), semitones=round(st, 4)))
                last_val = st
            # Reset bend to 0 right after note block ends
            if (t + 1 < n_frames) and frame_bend_weight[t + 1] == 0.0 and abs(last_val) > 1e-4:
                bends.append(PitchBendPoint(time_sec=float((t + 1) / frame_rate_hz), semitones=0.0))
                last_val = 0.0

    return notes, bends


# ADTOF 5-class standard order: [Kick, Snare, Hi-Hat, Tom, Cymbal]
ADTOF_DEFAULT_THRESHOLDS = (0.22, 0.24, 0.32, 0.22, 0.30)


def decode_adtof_activations(
    class_probs: np.ndarray,
    drum_audio: np.ndarray,
    sr: int = 44100,
    fps: float = 100.0,
    thresholds: tuple[float, float, float, float, float] = ADTOF_DEFAULT_THRESHOLDS,
) -> list[NoteEvent]:
    """Decode [T, 5] ADTOF drum probabilities into GM Channel 10 notes with stem-RMS
    velocity and spectral Tom (48/45/41) & Crash/Ride (49/51) splitting.
    """
    if class_probs.size == 0:
        return []

    mono = to_mono(drum_audio)
    spec = np.abs(stft_complex(mono, n_fft=2048, hop_length=441, center=True))  # [1025, T_spec]
    freqs = np.linspace(0.0, sr / 2.0, spec.shape[0], dtype=np.float64)

    # Normalize global 98th percentile onset energy for velocity scaling
    frame_rms = np.sqrt(np.mean(spec * spec, axis=0) + 1e-12)
    ref_rms = float(np.percentile(frame_rms, 98)) if frame_rms.size > 0 else 1.0
    ref_rms = max(ref_rms, 1e-6)

    notes: list[NoteEvent] = []
    next_id = 0

    for cls_idx in range(min(5, class_probs.shape[1])):
        prob = np.asarray(class_probs[:, cls_idx], dtype=np.float64)
        thresh = thresholds[cls_idx]
        local_max = maximum_filter1d(prob, size=5, mode="constant", cval=0.0)
        peaks = np.flatnonzero((prob >= thresh) & (prob == local_max))

        last_t = -1.0
        for f_idx in peaks:
            onset_sec = float(f_idx / fps)
            if onset_sec - last_t < 0.035:  # 35 ms double-trigger guard
                continue
            last_t = onset_sec

            sf_idx = min(spec.shape[1] - 1, max(0, int(round(onset_sec * sr / 441.0))))
            win_end = min(spec.shape[1], sf_idx + 5)
            local_rms = float(np.max(frame_rms[sf_idx:win_end])) if win_end > sf_idx else 0.1
            norm_e = float(np.clip(local_rms / ref_rms, 0.05, 1.25))
            vel = int(np.clip(round(28.0 + 95.0 * (norm_e ** 0.55)), 20, 127))

            if cls_idx == 0:
                pitch = 36  # Bass Drum 1
            elif cls_idx == 1:
                pitch = 38  # Acoustic Snare
            elif cls_idx == 2:
                # Open vs Closed Hi-Hat via 6-14 kHz tail sustain (80..180 ms vs 0..50 ms)
                hi_mask = (freqs >= 6000.0) & (freqs <= 14000.0)
                atk = float(np.mean(spec[hi_mask, sf_idx : min(spec.shape[1], sf_idx + 5)])) + 1e-9
                tail_s = min(spec.shape[1], sf_idx + 8)
                tail_e = min(spec.shape[1], sf_idx + 18)
                tail = float(np.mean(spec[hi_mask, tail_s:tail_e])) if tail_e > tail_s else 0.0
                pitch = 46 if (tail / atk) > 0.52 else 42  # 46 Open HH, 42 Closed HH
            elif cls_idx == 3:
                # High (48) / Mid (45) / Low Floor Tom (41) via 70..450 Hz spectral centroid
                tom_mask = (freqs >= 70.0) & (freqs <= 450.0)
                slice_mag = np.mean(spec[tom_mask, sf_idx:win_end], axis=1) + 1e-12
                centroid = float(np.sum(freqs[tom_mask] * slice_mag) / np.sum(slice_mag))
                if centroid >= 210.0:
                    pitch = 48  # Hi-Mid Tom
                elif centroid >= 135.0:
                    pitch = 45  # Low Tom
                else:
                    pitch = 41  # Low Floor Tom
            else:
                # Crash (49) vs Ride (51): Crash has broad mid-high splash (1.5-5 kHz) + high attack
                mid_cym = (freqs >= 1500.0) & (freqs <= 5000.0)
                bell_cym = (freqs > 5000.0) & (freqs <= 12000.0)
                e_splash = float(np.mean(spec[mid_cym, sf_idx : min(spec.shape[1], sf_idx + 12)])) + 1e-9
                e_ping = float(np.mean(spec[bell_cym, sf_idx : min(spec.shape[1], sf_idx + 12)])) + 1e-9
                pitch = 49 if (e_splash / e_ping) > 1.35 else 51

            notes.append(
                NoteEvent(
                    pitch=pitch,
                    onset_sec=onset_sec,
                    offset_sec=onset_sec + 0.10,
                    velocity=vel,
                    confidence=float(prob[f_idx]),
                    raw_note_id=next_id,
                )
            )
            next_id += 1

    notes.sort(key=lambda n: (n.onset_sec, n.pitch))
    for idx, n in enumerate(notes):
        n.raw_note_id = idx
    return notes


def heal_and_filter_notes(
    notes: list[NoteEvent],
    min_duration_ms: float = 40.0,
    min_velocity: int = 18,
    gap_heal_ms: float = 25.0,
    mono_priority: bool = False,
    is_drums: bool = False,
) -> list[NoteEvent]:
    """Apply note gap-healing, duration/velocity hygiene filters, and optional monophonic priority."""
    if not notes:
        return []

    sorted_notes = sorted((replace(n) for n in notes), key=lambda n: (n.pitch, n.onset_sec))
    healed: list[NoteEvent] = []

    if is_drums:
        healed = [n for n in sorted_notes if n.velocity >= min_velocity]
    else:
        max_gap = gap_heal_ms / 1000.0
        for n in sorted_notes:
            if (
                healed
                and healed[-1].pitch == n.pitch
                and not healed[-1].user_locked
                and not n.user_locked
                and (n.onset_sec - healed[-1].offset_sec) <= max_gap
            ):
                healed[-1].offset_sec = max(healed[-1].offset_sec, n.offset_sec)
                healed[-1].velocity = max(healed[-1].velocity, n.velocity)
                healed[-1].confidence = max(healed[-1].confidence, n.confidence)
            else:
                healed.append(n)

        min_dur = min_duration_ms / 1000.0
        healed = [
            n for n in healed
            if n.user_locked or (n.duration_sec >= min_dur and n.velocity >= min_velocity)
        ]

    healed.sort(key=lambda n: (n.onset_sec, -n.velocity, n.pitch))

    if mono_priority and not is_drums and len(healed) > 1:
        mono: list[NoteEvent] = []
        for n in healed:
            if not mono:
                mono.append(n)
                continue
            prev = mono[-1]
            if n.onset_sec < prev.offset_sec - 1e-4:
                # Trim previous note if new note has strong onset, else drop weaker overlap
                if n.user_locked or n.velocity >= prev.velocity - 10 or (n.onset_sec - prev.onset_sec) >= 0.05:
                    prev.offset_sec = max(prev.onset_sec + 0.02, n.onset_sec)
                    mono.append(n)
            else:
                mono.append(n)
        healed = [n for n in mono if n.duration_sec >= 0.015]

    return healed


def suppress_cross_stem_bleed(
    tracks_notes: dict[StemKind, list[NoteEvent]],
    stems_audio: dict[StemKind, np.ndarray],
    sr: int = 44100,
    margin_db: float = 12.0,
    onset_tolerance_sec: float = 0.030,
) -> dict[StemKind, list[NoteEvent]]:
    """Suppress ghost harmonic bleed notes across sibling DeFormer stem groups."""
    groups: dict[str, list[StemKind]] = {}
    for stem, notes in tracks_notes.items():
        grp = STEM_ROUTING[stem].bleed_group
        if grp and notes and stem in stems_audio:
            groups.setdefault(grp, []).append(stem)

    if not any(len(stems) >= 2 for stems in groups.values()):
        return tracks_notes

    n_fft, hop = 2048, 512
    spec_cache: dict[StemKind, np.ndarray] = {}
    for stems in groups.values():
        if len(stems) < 2:
            continue
        for st in stems:
            spec_cache[st] = np.abs(stft_complex(to_mono(stems_audio[st]), n_fft=n_fft, hop_length=hop))

    out = {k: list(v) for k, v in tracks_notes.items()}

    for stems in groups.values():
        if len(stems) < 2:
            continue
        for stem_a in stems:
            kept: list[NoteEvent] = []
            for note_a in out[stem_a]:
                if note_a.user_locked:
                    kept.append(note_a)
                    continue
                e_a: float | None = None
                suppressed = False
                for stem_b in stems:
                    if stem_b == stem_a:
                        continue
                    for note_b in out[stem_b]:
                        pitch_diff = abs(note_a.pitch - note_b.pitch)
                        if pitch_diff in (0, 12) and abs(note_a.onset_sec - note_b.onset_sec) <= onset_tolerance_sec:
                            if e_a is None:
                                e_a = narrowband_pitch_energy_db(
                                    spec_cache[stem_a], sr, n_fft, hop, note_a.pitch, note_a.onset_sec
                                )
                            e_b = narrowband_pitch_energy_db(
                                spec_cache[stem_b], sr, n_fft, hop, note_b.pitch, note_b.onset_sec
                            )
                            if (e_b - e_a) >= margin_db:
                                suppressed = True
                                break
                    if suppressed:
                        break
                if not suppressed:
                    kept.append(note_a)
            out[stem_a] = kept

    return out


_SUBDIV_DIVISORS: dict[str, int] = {
    "1/4": 1,
    "1/8": 2,
    "1/16": 4,
    "1/8T": 3,
    "1/16T": 6,
}


def soft_quantize_notes(
    notes: list[NoteEvent],
    beat_grid: BeatGrid,
    subdivision: SubdivisionMode = "1/16",
    strength: float = 0.65,
    is_drums: bool = False,
) -> list[NoteEvent]:
    """Soft-quantize note onsets along local beat phase while preserving duration & human pocket."""
    if not notes or subdivision == "off" or strength <= 0.0 or beat_grid.beats_sec.size < 2:
        return [replace(n) for n in notes]

    alpha = float(np.clip(strength, 0.0, 1.0))
    beats = beat_grid.beats_sec
    out: list[NoteEvent] = []

    for n in notes:
        if n.user_locked:
            out.append(replace(n))
            continue

        dur = max(0.015, n.duration_sec)
        b_idx = int(np.searchsorted(beats, n.onset_sec, side="right")) - 1
        b_idx = max(0, min(beats.size - 2, b_idx))
        b0 = float(beats[b_idx])
        b1 = float(beats[b_idx + 1])
        beat_len = max(1e-4, b1 - b0)
        phase = (n.onset_sec - b0) / beat_len

        if subdivision == "auto":
            # Compare fit to 1/16 duple grid (4) vs 1/8T triplet grid (3)
            snap_4 = round(phase * 4.0) / 4.0
            snap_3 = round(phase * 3.0) / 3.0
            # Slight prior preference for duple unless triplet is distinctly closer
            target_phase = snap_3 if (abs(phase - snap_3) + 0.025 < abs(phase - snap_4)) else snap_4
        else:
            div = _SUBDIV_DIVISORS.get(subdivision, 4)
            target_phase = round(phase * div) / div

        snapped_onset = b0 + target_phase * beat_len
        new_onset = max(0.0, n.onset_sec + alpha * (snapped_onset - n.onset_sec))
        new_offset = new_onset + (0.10 if is_drums else dur)
        out.append(replace(n, onset_sec=new_onset, offset_sec=new_offset))

    out.sort(key=lambda x: (x.onset_sec, x.pitch))
    return out


def resolve_track_notes(
    raw_tx: RawTrackTranscription,
    params: TrackCleanupParams,
    beat_grid: BeatGrid,
    overlay: UserEditOverlay | None = None,
) -> tuple[list[NoteEvent], list[PitchBendPoint]]:
    """Resolve Layer 0 raw transcription + live parameters + Layer 1 user locked edits."""
    spec = STEM_ROUTING[raw_tx.stem]
    is_drums = raw_tx.stem == StemKind.DRUMS
    pb_enabled = spec.pitch_bend_default if params.pitch_bend_enabled is None else params.pitch_bend_enabled
    mono_pref = spec.mono_priority_default if params.mono_priority is None else params.mono_priority

    if (
        not is_drums
        and raw_tx.onset_posterior is not None
        and raw_tx.frame_posterior is not None
        and raw_tx.frame_rate_hz > 0.0
    ):
        base_notes, bends = decode_basic_pitch_posteriors(
            raw_tx.onset_posterior,
            raw_tx.frame_posterior,
            raw_tx.contour_posterior,
            frame_rate_hz=raw_tx.frame_rate_hz,
            onset_threshold=params.onset_threshold,
            frame_threshold=params.frame_threshold,
            min_duration_ms=params.min_duration_ms,
            extract_pitch_bends=pb_enabled,
            pitch_bend_range_semitones=spec.pitch_bend_range_semitones,
        )
    else:
        base_notes = [replace(n) for n in raw_tx.notes]
        bends = list(raw_tx.pitch_bends) if pb_enabled else []

    if overlay is not None:
        base_notes = [
            n for n in base_notes
            if n.raw_note_id not in overlay.deleted_raw_ids and n.raw_note_id not in overlay.locked_notes
        ]

    cleaned = heal_and_filter_notes(
        base_notes,
        min_duration_ms=params.min_duration_ms,
        min_velocity=params.min_velocity,
        gap_heal_ms=params.gap_heal_ms,
        mono_priority=mono_pref,
        is_drums=is_drums,
    )
    quantized = soft_quantize_notes(
        cleaned,
        beat_grid=beat_grid,
        subdivision=params.quantize_subdivision,
        strength=params.quantize_strength,
        is_drums=is_drums,
    )

    if overlay is not None and overlay.locked_notes:
        quantized.extend(replace(n) for n in overlay.locked_notes.values())
        quantized.sort(key=lambda x: (x.onset_sec, x.pitch))

    return quantized, bends
