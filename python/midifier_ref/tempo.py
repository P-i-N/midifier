"""DBN-free beat/downbeat peak picking (beat_this) and musical Tempo Map builder."""

from __future__ import annotations

import numpy as np
from scipy.ndimage import maximum_filter1d

from .types import BeatGrid, TempoSegment


def _sigmoid(x: np.ndarray) -> np.ndarray:
    x64 = np.clip(np.asarray(x, dtype=np.float64), -60.0, 60.0)
    return 1.0 / (1.0 + np.exp(-x64))


def pick_beats_and_downbeats(
    beat_logits: np.ndarray,
    downbeat_logits: np.ndarray,
    fps: float = 50.0,
    beat_threshold: float = 0.5,
    downbeat_threshold: float = 0.5,
    neighborhood_frames: int = 7,
    from_probabilities: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """DBN-free peak picking matching CPJKU/beat_this (ISMIR 2024).

    1. Convert logits to probabilities (unless already probabilities).
    2. Local maxima within `neighborhood_frames` (default 7 frames = ±70 ms at 50 fps)
       above `threshold`, with parabolic sub-frame interpolation for tight timing.
    3. Snap detected downbeats to the nearest detected beat within ±70 ms.
    """
    b_prob = np.asarray(beat_logits, dtype=np.float64) if from_probabilities else _sigmoid(beat_logits)
    d_prob = np.asarray(downbeat_logits, dtype=np.float64) if from_probabilities else _sigmoid(downbeat_logits)

    def pick_peaks(prob: np.ndarray, thresh: float) -> np.ndarray:
        if prob.size == 0:
            return np.empty(0, dtype=np.float64)
        local_max = maximum_filter1d(prob, size=neighborhood_frames, mode="constant", cval=0.0)
        is_peak = (prob >= thresh) & (prob == local_max)

        # Collapse flat plateau ties to center index
        indices: list[float] = []
        idx = np.flatnonzero(is_peak)
        if idx.size == 0:
            return np.empty(0, dtype=np.float64)

        i = 0
        while i < idx.size:
            j = i
            while j + 1 < idx.size and idx[j + 1] == idx[j] + 1:
                j += 1
            center = int((idx[i] + idx[j]) // 2)
            # Parabolic sub-frame refinement when interior
            offset = 0.0
            if 0 < center < prob.size - 1 and i == j:
                y0, y1, y2 = prob[center - 1], prob[center], prob[center + 1]
                denom = y0 - 2.0 * y1 + y2
                if abs(denom) > 1e-9:
                    offset = float(np.clip(0.5 * (y0 - y2) / denom, -0.45, 0.45))
            indices.append((center + offset) / fps)
            i = j + 1

        # Enforce minimum inter-peak spacing (neighborhood_frames // 2)
        min_dt = (neighborhood_frames // 2) / fps
        filtered: list[float] = []
        for t in indices:
            if not filtered or (t - filtered[-1]) >= min_dt:
                filtered.append(t)
        return np.array(filtered, dtype=np.float64)

    beats = pick_peaks(b_prob, beat_threshold)
    raw_downbeats = pick_peaks(d_prob, downbeat_threshold)

    if beats.size == 0 or raw_downbeats.size == 0:
        return beats, raw_downbeats

    # Snap each downbeat to nearest beat within ±80 ms
    snapped: list[float] = []
    for db in raw_downbeats:
        nearest_idx = int(np.argmin(np.abs(beats - db)))
        candidate = float(beats[nearest_idx]) if abs(beats[nearest_idx] - db) <= 0.08 else float(db)
        if not snapped or abs(candidate - snapped[-1]) > 0.15:
            snapped.append(candidate)

    return beats, np.array(snapped, dtype=np.float64)


def build_tempo_grid(
    beats_sec: np.ndarray,
    downbeats_sec: np.ndarray,
    duration_sec: float,
    dynamic_tempo: bool = True,
    fallback_bpm: float = 120.0,
) -> BeatGrid:
    """Build a complete BeatGrid with inferred meter, extrapolated edge beats, and MIDI tempo map."""
    beats = np.sort(np.asarray(beats_sec, dtype=np.float64))
    downbeats = np.sort(np.asarray(downbeats_sec, dtype=np.float64))

    if beats.size < 2:
        period = 60.0 / fallback_bpm
        synth_beats = np.arange(0.0, max(duration_sec, period) + period, period, dtype=np.float64)
        synth_downbeats = synth_beats[::4]
        return BeatGrid(
            beats_sec=synth_beats,
            downbeats_sec=synth_downbeats,
            beats_per_bar=4,
            beat_unit=4,
            median_bpm=fallback_bpm,
            tempo_segments=[TempoSegment(time_sec=0.0, bpm=fallback_bpm)],
        )

    ibis = np.diff(beats)
    valid_ibis = ibis[(ibis >= 0.18) & (ibis <= 2.0)]  # 30..333 BPM
    median_ibi = float(np.median(valid_ibis)) if valid_ibis.size > 0 else (60.0 / fallback_bpm)
    median_bpm = float(np.clip(60.0 / median_ibi, 30.0, 300.0))

    # Infer beats_per_bar from inter-downbeat beat counts
    beats_per_bar = 4
    if downbeats.size >= 2:
        bar_counts: list[int] = []
        for k in range(downbeats.size - 1):
            t0, t1 = downbeats[k], downbeats[k + 1]
            in_bar = np.sum((beats >= t0 - 0.04) & (beats < t1 - 0.04))
            if 2 <= in_bar <= 12:
                bar_counts.append(int(in_bar))
        if bar_counts:
            vals, counts = np.unique(bar_counts, return_counts=True)
            beats_per_bar = int(vals[int(np.argmax(counts))])

    # Extrapolate pickup beats before beats[0] and tail beats up to duration_sec
    head_ibi = float(ibis[0]) if 0.18 <= ibis[0] <= 2.0 else median_ibi
    pre_beats: list[float] = []
    t = float(beats[0]) - head_ibi
    while t >= -1e-4:
        pre_beats.append(max(0.0, t))
        t -= head_ibi
    pre_beats.reverse()

    tail_ibi = float(ibis[-1]) if 0.18 <= ibis[-1] <= 2.0 else median_ibi
    post_beats: list[float] = []
    t = float(beats[-1]) + tail_ibi
    while t <= duration_sec + tail_ibi:
        post_beats.append(t)
        t += tail_ibi

    full_beats = np.unique(np.concatenate([
        np.array(pre_beats, dtype=np.float64),
        beats,
        np.array(post_beats, dtype=np.float64),
    ]))

    if downbeats.size == 0:
        downbeats = full_beats[::beats_per_bar]

    if not dynamic_tempo or full_beats.size < 3:
        segments = [TempoSegment(time_sec=0.0, bpm=round(median_bpm, 3))]
    else:
        # Smooth beat-to-beat tempo slightly (3-beat median) to prevent micro-jitter
        full_ibis = np.diff(full_beats)
        raw_bpms = np.clip(60.0 / np.maximum(full_ibis, 1e-3), 30.0, 300.0)
        smoothed_bpms = raw_bpms.copy()
        if raw_bpms.size >= 3:
            for idx in range(1, raw_bpms.size - 1):
                smoothed_bpms[idx] = float(np.median(raw_bpms[idx - 1 : idx + 2]))

        segments: list[TempoSegment] = []
        for idx, bpm_val in enumerate(smoothed_bpms):
            t_seg = float(full_beats[idx]) if idx > 0 else 0.0
            rounded = round(float(bpm_val), 2)
            # Only emit a new SetTempo event when tempo shifts by >= 0.35 BPM
            if not segments or abs(rounded - segments[-1].bpm) >= 0.35:
                segments.append(TempoSegment(time_sec=max(0.0, t_seg), bpm=rounded))

    return BeatGrid(
        beats_sec=full_beats,
        downbeats_sec=downbeats,
        beats_per_bar=beats_per_bar,
        beat_unit=4,
        median_bpm=round(median_bpm, 3),
        tempo_segments=segments,
    )
