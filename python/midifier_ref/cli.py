"""CLI entry point for the Phase 1 midifier reference pipeline."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from .pipeline import MidifierPipeline, PipelineConfig
from .types import TrackCleanupParams


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="midifier-ref",
        description="midifier Phase 1 Reference Audio-to-MIDI Pipeline",
    )
    p.add_argument("input", type=Path, help="Input audio file (WAV, MP3, FLAC, OGG)")
    p.add_argument("-o", "--output", type=Path, required=True, help="Output SMF Type 1 MIDI file (.mid)")
    p.add_argument("--export-stems", type=Path, default=None, help="Optional directory to write active separated stems")
    p.add_argument("--summary-json", type=Path, default=None, help="Optional JSON report of detected BPM and tracks")
    p.add_argument("--energy-gate-db", type=float, default=-45.0, help="RMS gate in dBFS for skipping silent stems")
    p.add_argument("--onset-threshold", type=float, default=0.50, help="Note onset probability threshold (0..1)")
    p.add_argument("--frame-threshold", type=float, default=0.30, help="Note frame sustain threshold (0..1)")
    p.add_argument(
        "--quantize",
        choices=["off", "1/4", "1/8", "1/16", "1/8T", "1/16T", "auto"],
        default="1/16",
        help="Beat subdivision grid for soft quantization",
    )
    p.add_argument("--quantize-strength", type=float, default=0.65, help="Soft quantization pull (0.0..1.0)")
    p.add_argument("--fixed-tempo", action="store_true", help="Emit constant median BPM instead of dynamic tempo map")
    p.add_argument("--no-debleed", action="store_true", help="Disable cross-stem harmonic bleed suppression")
    p.add_argument("--deformer-variant", default="deformer_s.pt", help="DeFormer checkpoint (deformer_s.pt or deformer_m.pt)")
    p.add_argument("--beat-checkpoint", default="final0", help="beat_this checkpoint (final0 or small0)")
    p.add_argument("--device", default="cpu", help="PyTorch execution device (cpu)")
    p.add_argument(
        "--dsp-fallback",
        action="store_true",
        help="Allow deterministic spectral DSP fallback if neural checkpoints are not downloaded",
    )
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if not args.input.is_file():
        print(f"Error: input file not found: {args.input}", file=sys.stderr)
        return 1

    cleanup = TrackCleanupParams(
        energy_gate_db=args.energy_gate_db,
        onset_threshold=args.onset_threshold,
        frame_threshold=args.frame_threshold,
        debleed_enabled=not args.no_debleed,
        quantize_subdivision=args.quantize,
        quantize_strength=args.quantize_strength,
    )
    cfg = PipelineConfig(
        dynamic_tempo=not args.fixed_tempo,
        cleanup=cleanup,
        deformer_variant=args.deformer_variant,
        beat_checkpoint=args.beat_checkpoint,
        device=args.device,
        allow_dsp_fallback=args.dsp_fallback,
    )

    pipeline = MidifierPipeline.create_default(cfg)
    session = pipeline.run_file(args.input)
    out_mid = session.export_midi(args.output)

    active_tracks = [t for t in session.tracks if not t.gated and t.notes]
    total_notes = sum(len(t.notes) for t in active_tracks)
    print(
        f"[midifier-ref] Wrote {out_mid} | {session.beat_grid.median_bpm:.1f} BPM "
        f"({session.beat_grid.beats_per_bar}/{session.beat_grid.beat_unit}) | "
        f"{len(active_tracks)} active tracks, {total_notes} MIDI notes "
        f"in {session.timings_sec['total']:.2f}s"
    )

    if args.export_stems is not None:
        stems = session.export_stems(args.export_stems)
        print(f"[midifier-ref] Exported {len(stems)} active stems to {args.export_stems}")

    if args.summary_json is not None:
        session.save_summary_json(args.summary_json)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
