"""End-to-end reference Audio-to-MIDI pipeline orchestrator."""

from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import soundfile as sf

from .backends import (
    AdtofPytorchBackend,
    BasicPitchOnnxBackend,
    BeatThisTracker,
    DeFormerSeparator,
    HarmonicPeakAmtBackend,
    IAmtBackend,
    IBeatBackend,
    ISeparatorBackend,
    OnsetAutocorrBeatBackend,
    SpectralBandSeparator,
)
from .dsp import compute_rms_db, load_audio
from .midi_io import write_smf_type1
from .postprocess import resolve_track_notes, suppress_cross_stem_bleed
from .types import (
    STEM_ROUTING,
    BeatGrid,
    MidiTrackData,
    RawTrackTranscription,
    StemKind,
    TrackCleanupParams,
    UserEditOverlay,
)


@dataclass
class PipelineConfig:
    dynamic_tempo: bool = True
    cleanup: TrackCleanupParams = field(default_factory=TrackCleanupParams)
    deformer_variant: str = "deformer_s.pt"
    beat_checkpoint: str = "final0"
    device: str = "cpu"
    allow_dsp_fallback: bool = False


@dataclass
class PipelineSession:
    """Complete in-memory session mirroring the Phase 3 DAW project state."""

    source_path: Path | None
    sample_rate: int
    duration_sec: float
    beat_grid: BeatGrid
    stems_audio: dict[StemKind, np.ndarray]
    stem_rms_db: dict[StemKind, float]
    raw_transcriptions: dict[StemKind, RawTrackTranscription]
    overlays: dict[StemKind, UserEditOverlay]
    tracks: list[MidiTrackData]
    timings_sec: dict[str, float] = field(default_factory=dict)

    def recompute_tracks(self, params: TrackCleanupParams) -> list[MidiTrackData]:
        """Re-resolve all MIDI tracks in < 2 ms without re-running neural inference."""
        preliminary_notes = {}
        bends_by_stem = {}

        for stem in StemKind:
            rms = self.stem_rms_db.get(stem, -120.0)
            raw_tx = self.raw_transcriptions.get(stem)
            if raw_tx is None or rms < params.energy_gate_db:
                preliminary_notes[stem] = []
                bends_by_stem[stem] = []
                continue
            notes, bends = resolve_track_notes(
                raw_tx,
                params=params,
                beat_grid=self.beat_grid,
                overlay=self.overlays.get(stem),
            )
            preliminary_notes[stem] = notes
            bends_by_stem[stem] = bends

        if params.debleed_enabled:
            resolved_notes = suppress_cross_stem_bleed(
                preliminary_notes,
                stems_audio=self.stems_audio,
                sr=self.sample_rate,
                margin_db=params.debleed_margin_db,
            )
        else:
            resolved_notes = preliminary_notes

        tracks: list[MidiTrackData] = []
        for stem in StemKind:
            spec = STEM_ROUTING[stem]
            rms = self.stem_rms_db.get(stem, -120.0)
            gated = (rms < params.energy_gate_db) or (spec.default_backend == "none")
            raw_tx = self.raw_transcriptions.get(stem)
            tracks.append(
                MidiTrackData(
                    stem=stem,
                    name=spec.display_name,
                    midi_channel=spec.midi_channel,
                    gm_program=spec.gm_program,
                    notes=resolved_notes.get(stem, []),
                    pitch_bends=bends_by_stem.get(stem, []),
                    sustains=list(raw_tx.sustains) if raw_tx is not None else [],
                    pitch_bend_range_semitones=spec.pitch_bend_range_semitones,
                    rms_db=round(rms, 2),
                    gated=gated,
                )
            )

        self.tracks = tracks
        return tracks

    def export_midi(self, output_path: str | Path) -> Path:
        return write_smf_type1(output_path, self.beat_grid, self.tracks)

    def export_stems(self, output_dir: str | Path, include_gated: bool = False) -> list[Path]:
        out_dir = Path(output_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        written: list[Path] = []
        gated_map = {t.stem: t.gated for t in self.tracks}
        for stem, wav in self.stems_audio.items():
            if not include_gated and gated_map.get(stem, False):
                continue
            p = out_dir / f"{int(stem):02d}_{stem.slug}.wav"
            sf.write(str(p), wav.T, self.sample_rate)
            written.append(p)
        return written

    def save_summary_json(self, path: str | Path) -> Path:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        summary = {
            "source": str(self.source_path) if self.source_path else None,
            "sample_rate": self.sample_rate,
            "duration_sec": round(self.duration_sec, 3),
            "median_bpm": self.beat_grid.median_bpm,
            "time_signature": f"{self.beat_grid.beats_per_bar}/{self.beat_grid.beat_unit}",
            "num_beats": int(self.beat_grid.beats_sec.size),
            "num_downbeats": int(self.beat_grid.downbeats_sec.size),
            "tempo_segments": [asdict(s) for s in self.beat_grid.tempo_segments[:32]],
            "timings_sec": {k: round(v, 4) for k, v in self.timings_sec.items()},
            "tracks": [
                {
                    "stem": t.stem.slug,
                    "name": t.name,
                    "midi_channel_1idx": t.midi_channel + 1,
                    "gm_program_1idx": t.gm_program + 1,
                    "rms_db": t.rms_db,
                    "gated": t.gated,
                    "note_count": len(t.notes),
                    "pitch_bend_points": len(t.pitch_bends),
                }
                for t in self.tracks
            ],
        }
        target.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        return target


class MidifierPipeline:
    """Composable end-to-end Audio-to-MIDI pipeline."""

    def __init__(
        self,
        separator: ISeparatorBackend,
        beat_tracker: IBeatBackend,
        pitched_amt: IAmtBackend,
        drum_amt: IAmtBackend,
        config: PipelineConfig | None = None,
    ) -> None:
        self.separator = separator
        self.beat_tracker = beat_tracker
        self.pitched_amt = pitched_amt
        self.drum_amt = drum_amt
        self.config = config or PipelineConfig()

    @classmethod
    def create_default(cls, config: PipelineConfig | None = None) -> MidifierPipeline:
        cfg = config or PipelineConfig()
        try:
            sep: ISeparatorBackend = DeFormerSeparator(variant=cfg.deformer_variant, device=cfg.device)
            beat: IBeatBackend = BeatThisTracker(checkpoint=cfg.beat_checkpoint, device=cfg.device)
            pitched: IAmtBackend = BasicPitchOnnxBackend()
            drums: IAmtBackend = AdtofPytorchBackend(device=cfg.device)
        except RuntimeError:
            if not cfg.allow_dsp_fallback:
                raise
            sep = SpectralBandSeparator()
            beat = OnsetAutocorrBeatBackend()
            fallback_amt = HarmonicPeakAmtBackend()
            pitched = fallback_amt
            drums = fallback_amt

        return cls(sep, beat, pitched, drums, config=cfg)

    def run_array(
        self,
        audio_stereo_44k: np.ndarray,
        sr: int = 44100,
        source_path: Path | None = None,
    ) -> PipelineSession:
        timings: dict[str, float] = {}
        t_start = time.perf_counter()

        if audio_stereo_44k.ndim == 1:
            audio_stereo_44k = np.stack([audio_stereo_44k, audio_stereo_44k], axis=0)

        duration_sec = float(audio_stereo_44k.shape[1] / sr)

        t0 = time.perf_counter()
        stems_audio = self.separator.separate(audio_stereo_44k, sr=sr)
        timings["separation"] = time.perf_counter() - t0

        t0 = time.perf_counter()
        beat_grid = self.beat_tracker.track(audio_stereo_44k, sr=sr, dynamic_tempo=self.config.dynamic_tempo)
        timings["beat_tracking"] = time.perf_counter() - t0

        stem_rms_db = {stem: compute_rms_db(wav) for stem, wav in stems_audio.items()}
        raw_tx: dict[StemKind, RawTrackTranscription] = {}
        overlays = {stem: UserEditOverlay() for stem in StemKind}

        t0 = time.perf_counter()
        gate_db = self.config.cleanup.energy_gate_db
        for stem in StemKind:
            spec = STEM_ROUTING[stem]
            if spec.default_backend == "none":
                continue
            wav = stems_audio.get(stem)
            if wav is None or stem_rms_db.get(stem, -120.0) < gate_db:
                continue

            backend = self.drum_amt if stem == StemKind.DRUMS else self.pitched_amt
            raw_tx[stem] = backend.transcribe(
                wav,
                sr=sr,
                stem=stem,
                onset_threshold=self.config.cleanup.onset_threshold,
                frame_threshold=self.config.cleanup.frame_threshold,
            )
        timings["amt_transcription"] = time.perf_counter() - t0

        session = PipelineSession(
            source_path=source_path,
            sample_rate=sr,
            duration_sec=duration_sec,
            beat_grid=beat_grid,
            stems_audio=stems_audio,
            stem_rms_db=stem_rms_db,
            raw_transcriptions=raw_tx,
            overlays=overlays,
            tracks=[],
            timings_sec=timings,
        )

        t0 = time.perf_counter()
        session.recompute_tracks(self.config.cleanup)
        session.timings_sec["postprocess"] = time.perf_counter() - t0
        session.timings_sec["total"] = time.perf_counter() - t_start
        return session

    def run_file(self, input_path: str | Path) -> PipelineSession:
        p = Path(input_path)
        audio, sr = load_audio(p, target_sr=44100, mono=False)
        return self.run_array(audio, sr=sr, source_path=p)
