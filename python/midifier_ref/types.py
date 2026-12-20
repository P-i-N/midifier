"""Canonical data structures, stem routing table, and non-destructive state model."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import IntEnum
from typing import Literal

import numpy as np


class StemKind(IntEnum):
    """Exact 12-stem slot order produced by Meta's DeFormer."""

    DRUMS = 0
    BASS = 1
    VOCALS = 2
    PIANO = 3
    AC_GUITAR = 4
    E_GUITAR = 5
    WIND = 6
    PITCHED_PERC = 7
    KEYS = 8
    SITAR = 9
    SFX = 10
    STRINGS = 11

    @property
    def slug(self) -> str:
        return STEM_SLUGS[self]


STEM_SLUGS: dict[StemKind, str] = {
    StemKind.DRUMS: "drums",
    StemKind.BASS: "bass",
    StemKind.VOCALS: "vocals",
    StemKind.PIANO: "piano",
    StemKind.AC_GUITAR: "ac_guitar",
    StemKind.E_GUITAR: "e_guitar",
    StemKind.WIND: "wind",
    StemKind.PITCHED_PERC: "pitched_perc",
    StemKind.KEYS: "keys",
    StemKind.SITAR: "sitar",
    StemKind.SFX: "sfx",
    StemKind.STRINGS: "strings",
}

SLUG_TO_STEM: dict[str, StemKind] = {v: k for k, v in STEM_SLUGS.items()}


@dataclass(frozen=True)
class StemRoutingSpec:
    stem: StemKind
    slug: str
    display_name: str
    default_backend: Literal["adtof", "basic_pitch", "none"]
    midi_channel: int  # 0-indexed (0..15); 9 == GM Channel 10 Drums
    gm_program: int  # 0-indexed (0..127)
    pitch_bend_default: bool
    pitch_bend_range_semitones: int = 2
    mono_priority_default: bool = False
    bleed_group: str | None = None


STEM_ROUTING: dict[StemKind, StemRoutingSpec] = {
    StemKind.DRUMS: StemRoutingSpec(
        StemKind.DRUMS, "drums", "Drums", "adtof",
        midi_channel=9, gm_program=0, pitch_bend_default=False,
    ),
    StemKind.BASS: StemRoutingSpec(
        StemKind.BASS, "bass", "Bass", "basic_pitch",
        midi_channel=1, gm_program=33, pitch_bend_default=True,
        mono_priority_default=True,
    ),
    StemKind.VOCALS: StemRoutingSpec(
        StemKind.VOCALS, "vocals", "Vocals", "basic_pitch",
        midi_channel=2, gm_program=52, pitch_bend_default=True,
        mono_priority_default=True, bleed_group="sustained_melody",
    ),
    StemKind.PIANO: StemRoutingSpec(
        StemKind.PIANO, "piano", "Piano", "basic_pitch",
        midi_channel=0, gm_program=0, pitch_bend_default=False,
        bleed_group="piano_keys",
    ),
    StemKind.AC_GUITAR: StemRoutingSpec(
        StemKind.AC_GUITAR, "ac_guitar", "Acoustic Guitar", "basic_pitch",
        midi_channel=3, gm_program=25, pitch_bend_default=True,
        bleed_group="guitars",
    ),
    StemKind.E_GUITAR: StemRoutingSpec(
        StemKind.E_GUITAR, "e_guitar", "Electric Guitar", "basic_pitch",
        midi_channel=4, gm_program=29, pitch_bend_default=True,
        bleed_group="guitars",
    ),
    StemKind.WIND: StemRoutingSpec(
        StemKind.WIND, "wind", "Wind & Brass", "basic_pitch",
        midi_channel=5, gm_program=65, pitch_bend_default=True,
        bleed_group="sustained_melody",
    ),
    StemKind.PITCHED_PERC: StemRoutingSpec(
        StemKind.PITCHED_PERC, "pitched_perc", "Pitched Percussion", "basic_pitch",
        midi_channel=6, gm_program=11, pitch_bend_default=False,
    ),
    StemKind.KEYS: StemRoutingSpec(
        StemKind.KEYS, "keys", "Keys & Synth", "basic_pitch",
        midi_channel=7, gm_program=4, pitch_bend_default=False,
        bleed_group="piano_keys",
    ),
    StemKind.SITAR: StemRoutingSpec(
        StemKind.SITAR, "sitar", "Sitar", "basic_pitch",
        midi_channel=8, gm_program=104, pitch_bend_default=True,
    ),
    StemKind.SFX: StemRoutingSpec(
        StemKind.SFX, "sfx", "SFX", "none",
        midi_channel=11, gm_program=122, pitch_bend_default=False,
    ),
    StemKind.STRINGS: StemRoutingSpec(
        StemKind.STRINGS, "strings", "Strings", "basic_pitch",
        midi_channel=10, gm_program=48, pitch_bend_default=True,
        bleed_group="sustained_melody",
    ),
}


@dataclass
class NoteEvent:
    """Single MIDI note event in seconds with optional lock tracking."""

    pitch: int  # 0..127
    onset_sec: float
    offset_sec: float
    velocity: int  # 1..127
    confidence: float = 1.0
    raw_note_id: int = -1
    user_locked: bool = False

    @property
    def duration_sec(self) -> float:
        return max(0.0, self.offset_sec - self.onset_sec)


@dataclass
class PitchBendPoint:
    """Continuous pitch bend sample relative to track bend range (in semitones)."""

    time_sec: float
    semitones: float


@dataclass
class SustainEvent:
    """CC64 sustain pedal state change."""

    time_sec: float
    value: int  # 0..127 (>=64 on)


@dataclass
class RawTrackTranscription:
    """Layer 0 immutable neural output cached per stem for instant re-thresholding."""

    stem: StemKind
    backend_id: str
    notes: list[NoteEvent] = field(default_factory=list)
    pitch_bends: list[PitchBendPoint] = field(default_factory=list)
    sustains: list[SustainEvent] = field(default_factory=list)
    # Optional raw posteriorgrams for instant live threshold re-decoding
    frame_rate_hz: float = 0.0
    onset_posterior: np.ndarray | None = None  # [T, 88] or [T, 5]
    frame_posterior: np.ndarray | None = None  # [T, 88]
    contour_posterior: np.ndarray | None = None  # [T, 264]


SubdivisionMode = Literal["off", "1/4", "1/8", "1/16", "1/8T", "1/16T", "auto"]


@dataclass
class TrackCleanupParams:
    """Non-destructive post-processing parameters matching the right-hand UI inspector."""

    energy_gate_db: float = -45.0
    onset_threshold: float = 0.50
    frame_threshold: float = 0.30
    min_duration_ms: float = 40.0
    min_velocity: int = 18
    gap_heal_ms: float = 25.0
    debleed_enabled: bool = True
    debleed_margin_db: float = 12.0
    quantize_subdivision: SubdivisionMode = "1/16"
    quantize_strength: float = 0.65  # 0.0 = raw timing, 1.0 = hard grid snap
    pitch_bend_enabled: bool | None = None  # None -> use STEM_ROUTING default
    mono_priority: bool | None = None  # None -> use STEM_ROUTING default


@dataclass
class UserEditOverlay:
    """Layer 1 Piano Roll manual edits preserved across Layer 0 slider adjustments."""

    locked_notes: dict[int, NoteEvent] = field(default_factory=dict)  # key: raw_note_id or negative user id
    deleted_raw_ids: set[int] = field(default_factory=set)
    next_user_id: int = -1000

    def add_drawn_note(self, pitch: int, onset_sec: float, offset_sec: float, velocity: int = 96) -> NoteEvent:
        uid = self.next_user_id
        self.next_user_id -= 1
        note = NoteEvent(
            pitch=pitch,
            onset_sec=onset_sec,
            offset_sec=offset_sec,
            velocity=velocity,
            confidence=1.0,
            raw_note_id=uid,
            user_locked=True,
        )
        self.locked_notes[uid] = note
        return note

    def modify_note(self, note: NoteEvent) -> None:
        locked = NoteEvent(
            pitch=note.pitch,
            onset_sec=note.onset_sec,
            offset_sec=note.offset_sec,
            velocity=note.velocity,
            confidence=note.confidence,
            raw_note_id=note.raw_note_id,
            user_locked=True,
        )
        self.locked_notes[note.raw_note_id] = locked
        self.deleted_raw_ids.discard(note.raw_note_id)

    def delete_note(self, raw_note_id: int) -> None:
        self.locked_notes.pop(raw_note_id, None)
        if raw_note_id >= 0:
            self.deleted_raw_ids.add(raw_note_id)

    def clear(self) -> None:
        self.locked_notes.clear()
        self.deleted_raw_ids.clear()


@dataclass(frozen=True)
class TempoSegment:
    """Tempo change event at a specific musical timestamp."""

    time_sec: float
    bpm: float


@dataclass
class BeatGrid:
    """Musical meter, beat timestamps, and tempo map extracted by beat_this."""

    beats_sec: np.ndarray  # 1D sorted float64 timestamps
    downbeats_sec: np.ndarray  # 1D sorted float64 timestamps
    beats_per_bar: int = 4
    beat_unit: int = 4
    median_bpm: float = 120.0
    tempo_segments: list[TempoSegment] = field(default_factory=list)


@dataclass
class MidiTrackData:
    """Resolved MIDI track ready for SoundFont playback or SMF Type 1 export."""

    stem: StemKind
    name: str
    midi_channel: int
    gm_program: int
    notes: list[NoteEvent]
    pitch_bends: list[PitchBendPoint] = field(default_factory=list)
    sustains: list[SustainEvent] = field(default_factory=list)
    pitch_bend_range_semitones: int = 2
    rms_db: float = -120.0
    gated: bool = False
