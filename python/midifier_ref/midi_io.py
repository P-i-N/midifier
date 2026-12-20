"""Standard MIDI File (SMF) Type 1 multi-track assembler with dynamic Tempo Map."""

from __future__ import annotations

from pathlib import Path

import mido

from .types import BeatGrid, MidiTrackData, TempoSegment

DEFAULT_TPQN = 480


class _TempoClock:
    """Piecewise-linear seconds <-> MIDI ticks converter across dynamic SetTempo segments."""

    def __init__(self, segments: list[TempoSegment], tpqn: int = DEFAULT_TPQN) -> None:
        self.tpqn = tpqn
        ordered = sorted(segments, key=lambda s: s.time_sec) if segments else [TempoSegment(0.0, 120.0)]
        if ordered[0].time_sec > 0.0:
            ordered.insert(0, TempoSegment(0.0, ordered[0].bpm))

        self.times: list[float] = []
        self.ticks: list[float] = []
        self.bpms: list[float] = []

        acc_ticks = 0.0
        for idx, seg in enumerate(ordered):
            if idx > 0:
                dt = max(0.0, seg.time_sec - self.times[-1])
                acc_ticks += dt * (self.bpms[-1] / 60.0) * tpqn
            self.times.append(seg.time_sec)
            self.ticks.append(acc_ticks)
            self.bpms.append(max(20.0, min(360.0, seg.bpm)))

    def sec_to_tick(self, time_sec: float) -> int:
        t = max(0.0, float(time_sec))
        idx = 0
        while idx + 1 < len(self.times) and self.times[idx + 1] <= t:
            idx += 1
        dt = t - self.times[idx]
        tick_f = self.ticks[idx] + dt * (self.bpms[idx] / 60.0) * self.tpqn
        return max(0, int(round(tick_f)))


def write_smf_type1(
    output_path: str | Path,
    beat_grid: BeatGrid,
    tracks: list[MidiTrackData],
    tpqn: int = DEFAULT_TPQN,
    include_empty_tracks: bool = False,
) -> Path:
    """Write a multi-track Standard MIDI File (Type 1) with conductor tempo map and RPN pitch-bend setup."""
    target = Path(output_path)
    target.parent.mkdir(parents=True, exist_ok=True)

    mid = mido.MidiFile(type=1, ticks_per_beat=tpqn)
    clock = _TempoClock(beat_grid.tempo_segments, tpqn=tpqn)

    # Track 0: Conductor track (Time Signature + Dynamic/Static SetTempo map)
    conductor = mido.MidiTrack()
    mid.tracks.append(conductor)
    conductor_events: list[tuple[int, int, mido.Message | mido.MetaMessage]] = [
        (0, 0, mido.MetaMessage("track_name", name="midifier Tempo Map", time=0)),
        (
            0,
            1,
            mido.MetaMessage(
                "time_signature",
                numerator=max(1, beat_grid.beats_per_bar),
                denominator=max(1, beat_grid.beat_unit),
                clocks_per_click=24,
                notated_32nd_notes_per_beat=8,
                time=0,
            ),
        ),
    ]
    segs = beat_grid.tempo_segments or [TempoSegment(0.0, beat_grid.median_bpm)]
    for seg in segs:
        tick = clock.sec_to_tick(seg.time_sec)
        conductor_events.append(
            (tick, 2, mido.MetaMessage("set_tempo", tempo=mido.bpm2tempo(seg.bpm), time=0))
        )

    conductor_events.sort(key=lambda item: (item[0], item[1]))
    prev_tick = 0
    for abs_tick, _, msg in conductor_events:
        msg.time = max(0, abs_tick - prev_tick)
        conductor.append(msg)
        prev_tick = abs_tick
    conductor.append(mido.MetaMessage("end_of_track", time=0))

    # Tracks 1..N: Instrument tracks
    for trk in tracks:
        if trk.gated or (not trk.notes and not include_empty_tracks):
            continue

        mtrk = mido.MidiTrack()
        mid.tracks.append(mtrk)
        ch = int(trk.midi_channel) & 0x0F

        # Priority tuple: (abs_tick, order_priority, message)
        # Note-off MUST precede Note-on at identical ticks to prevent zero-length cutoffs!
        ev: list[tuple[int, int, mido.Message | mido.MetaMessage]] = [
            (0, 0, mido.MetaMessage("track_name", name=trk.name, time=0)),
        ]
        if ch != 9:
            ev.append((0, 1, mido.Message("program_change", channel=ch, program=int(trk.gm_program) & 0x7F, time=0)))

        if trk.pitch_bends and ch != 9:
            # RPN 0,0 Pitch Bend Sensitivity = trk.pitch_bend_range_semitones, 0 cents
            rng = max(1, min(24, int(trk.pitch_bend_range_semitones)))
            ev.extend([
                (0, 2, mido.Message("control_change", channel=ch, control=101, value=0, time=0)),
                (0, 3, mido.Message("control_change", channel=ch, control=100, value=0, time=0)),
                (0, 4, mido.Message("control_change", channel=ch, control=6, value=rng, time=0)),
                (0, 5, mido.Message("control_change", channel=ch, control=38, value=0, time=0)),
                (0, 6, mido.Message("control_change", channel=ch, control=101, value=127, time=0)),
                (0, 7, mido.Message("control_change", channel=ch, control=100, value=127, time=0)),
            ])
            for pb in trk.pitch_bends:
                pb_tick = clock.sec_to_tick(pb.time_sec)
                norm = max(-1.0, min(1.0, pb.semitones / float(rng)))
                wheel = int(round(norm * 8191.0))
                ev.append((pb_tick, 15, mido.Message("pitchwheel", channel=ch, pitch=wheel, time=0)))

        for sus in trk.sustains:
            s_tick = clock.sec_to_tick(sus.time_sec)
            ev.append(
                (s_tick, 12, mido.Message("control_change", channel=ch, control=64, value=int(sus.value) & 0x7F, time=0))
            )

        # Prevent overlapping same-pitch notes on the same MIDI channel
        by_pitch: dict[int, list[tuple[int, int, int]]] = {}
        for note in sorted(trk.notes, key=lambda n: (n.onset_sec, n.pitch)):
            on_tick = clock.sec_to_tick(note.onset_sec)
            off_tick = max(on_tick + 12, clock.sec_to_tick(note.offset_sec))
            pitch = max(0, min(127, int(note.pitch)))
            vel = max(1, min(127, int(note.velocity)))

            plist = by_pitch.setdefault(pitch, [])
            if plist and on_tick < plist[-1][1]:
                prev_on, _, prev_vel = plist[-1]
                if on_tick <= prev_on:
                    plist[-1] = (prev_on, off_tick, max(prev_vel, vel))
                    continue
                plist[-1] = (prev_on, on_tick, prev_vel)
            plist.append((on_tick, off_tick, vel))

        for pitch, intervals in by_pitch.items():
            for on_t, off_t, vel in intervals:
                ev.append((on_t, 20, mido.Message("note_on", channel=ch, note=pitch, velocity=vel, time=0)))
                ev.append((off_t, 10, mido.Message("note_off", channel=ch, note=pitch, velocity=0, time=0)))

        ev.sort(key=lambda item: (item[0], item[1]))
        prev_tick = 0
        for abs_tick, _, msg in ev:
            msg.time = max(0, abs_tick - prev_tick)
            mtrk.append(msg)
            prev_tick = abs_tick
        mtrk.append(mido.MetaMessage("end_of_track", time=0))

    mid.save(str(target))
    return target
