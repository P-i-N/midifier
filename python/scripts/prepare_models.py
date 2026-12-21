#!/usr/bin/env python3
"""Prepare the offline `models/` directory for Stem.

Modes:
  1. Full production mode (default):
     - Downloads open-weight separation & beat checkpoints:
       * Meta HTDemucs 6-stem (`htdemucs_6s`, MIT)
       * KimberleyJSN Mel-Band RoFormer (`MelBandRoformer.ckpt`, MIT — ultra-clean vocals/karaoke)
       * Sony / Facebook Research DeFormer-S/M (`deformer_s.pt`, 12-stem)
       * CPJKU BeatThis! (`final0.ckpt` / `small0.ckpt`, MIT)
     - Converts checkpoints into verified `.gguf` files and writes `models/manifest.json`.
  2. Deterministic CI / test mode (`--tiny-ci`):
     - Generates a miniature offline `models/` bundle (< 1 second) with deterministic GGUF
       weights for testing C++20 `stem_core` loaders and `ggml-vulkan` execution without network.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
import urllib.request
from pathlib import Path

import torch

SCRIPT_DIR = Path(__file__).resolve().parent
PYTHON_ROOT = SCRIPT_DIR.parent
if str(PYTHON_ROOT) not in sys.path:
    sys.path.insert(0, str(PYTHON_ROOT))
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from export_gguf import (  # noqa: E402
    export_beat_this_gguf,
    export_deformer_gguf,
    export_htdemucs_gguf,
    export_roformer_gguf,
)
from midifier_ref.backends import (  # noqa: E402
    VENDOR_DIR,
    ReferenceBeatTinyNet,
    ReferenceDeFormerTinyNet,
)
from midifier_ref.gguf_writer import GGMLType  # noqa: E402

BEAT_THIS_CKPT_URLS = {
    "final0": "https://cloud.cp.jku.at/index.php/s/7ik4RrBKTS273gp/download?path=%2F&files=final0.ckpt",
    "small0": "https://cloud.cp.jku.at/index.php/s/7ik4RrBKTS273gp/download?path=%2F&files=small0.ckpt",
}
HTDEMUCS_6S_URL = "https://dl.fbaipublicfiles.com/demucs/hybrid_transformer/5c90dfd2-34c22ccb.th"
MEL_BAND_ROFORMER_URL = "https://huggingface.co/KimberleyJSN/melbandroformer/resolve/main/MelBandRoformer.ckpt"


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(1024 * 1024):
            h.update(chunk)
    return h.hexdigest()


def _download_url(url: str, dest: Path) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.is_file() and dest.stat().st_size > 0:
        return dest
    print(f"[prepare_models] Downloading {url} -> {dest}")
    tmp = dest.with_suffix(dest.suffix + ".part")
    req = urllib.request.Request(url, headers={"User-Agent": "stem-model-prep/1.0"})
    with urllib.request.urlopen(req, timeout=180) as resp, tmp.open("wb") as out:
        while buf := resp.read(256 * 1024):
            out.write(buf)
    tmp.replace(dest)
    return dest


def _shallow_clone(repo_url: str, target_dir: Path) -> Path:
    if (target_dir / ".git").exists():
        return target_dir
    target_dir.parent.mkdir(parents=True, exist_ok=True)
    print(f"[prepare_models] Cloning {repo_url} -> {target_dir}")
    subprocess.run(["git", "clone", "--depth", "1", repo_url, str(target_dir)], check=True)
    return target_dir


def _write_manifest(output_dir: Path, entries: dict[str, tuple[Path, str]], profile: str) -> Path:
    manifest_files = {}
    for role, (path, license_str) in entries.items():
        rel = path.relative_to(output_dir).as_posix()
        manifest_files[role] = {
            "path": rel,
            "size_bytes": path.stat().st_size,
            "sha256": _sha256_file(path),
            "license": license_str,
        }

    manifest = {
        "schema_version": 2,
        "generator": "stem/prepare_models.py",
        "profile": profile,
        "files": manifest_files,
    }
    manifest_path = output_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest_path


def prepare_tiny_ci(output_dir: Path, seed: int = 2026) -> Path:
    """Build an offline, deterministic miniature `models/` bundle for unit & C++ parity CI."""
    torch.manual_seed(seed)
    output_dir.mkdir(parents=True, exist_ok=True)

    deformer_p = export_deformer_gguf(
        ReferenceDeFormerTinyNet().eval(),
        output_dir / "deformer-s-f16.gguf",
        ggml_type=GGMLType.F16,
    )
    beat_p = export_beat_this_gguf(
        ReferenceBeatTinyNet().eval(),
        output_dir / "beat-this-final0-f16.gguf",
        ggml_type=GGMLType.F16,
    )
    return _write_manifest(
        output_dir,
        {
            "separator": (deformer_p, "CI synthetic fixture"),
            "beat_tracker": (beat_p, "CI synthetic fixture"),
        },
        profile="tiny-ci",
    )


def prepare_production(
    output_dir: Path,
    deformer_variant: str = "s",
    fast_beat: bool = False,
    with_roformer: bool = True,
    roformer_dtype: str = "f16",
) -> Path:
    from huggingface_hub import hf_hub_download

    output_dir.mkdir(parents=True, exist_ok=True)
    cache_dir = output_dir / ".cache"
    cache_dir.mkdir(parents=True, exist_ok=True)

    entries: dict[str, tuple[Path, str]] = {}

    # 1. Meta HTDemucs 6-Stem (MIT)
    ht_gguf = output_dir / "htdemucs-6s-f16.gguf"
    if not ht_gguf.is_file():
        _shallow_clone("https://github.com/facebookresearch/demucs.git", VENDOR_DIR / "demucs")
        ht_ckpt = _download_url(HTDEMUCS_6S_URL, cache_dir / "htdemucs" / "htdemucs_6s.th")
        export_htdemucs_gguf(ht_ckpt, ht_gguf, ggml_type=GGMLType.F16)
    entries["fast_separator"] = (ht_gguf, "MIT (Meta Research HTDemucs 6-Stem)")

    # 2. KimberleyJSN Mel-Band RoFormer Karaoke Vocals (MIT)
    if with_roformer:
        rf_gtype = GGMLType.Q8_0 if roformer_dtype == "q8_0" else GGMLType.F16
        rf_gguf = output_dir / f"mel-band-roformer-vocal-{roformer_dtype}.gguf"
        if not rf_gguf.is_file():
            rf_ckpt = _download_url(MEL_BAND_ROFORMER_URL, cache_dir / "mel_band_roformer" / "MelBandRoformer.ckpt")
            export_roformer_gguf(rf_ckpt, rf_gguf, ggml_type=rf_gtype)
        entries["karaoke_separator"] = (rf_gguf, "MIT (KimberleyJSN Mel-Band RoFormer)")

    # 3. DeFormer 12-Stem
    deformer_pt_name = "deformer_m.pt" if deformer_variant == "m" else "deformer_s.pt"
    deformer_gguf = output_dir / ("deformer-m-f16.gguf" if deformer_variant == "m" else "deformer-s-f16.gguf")
    if not deformer_gguf.is_file():
        cached_deformer = cache_dir / "deformer" / deformer_pt_name
        if cached_deformer.is_file():
            deformer_ckpt = cached_deformer
        else:
            print(f"[prepare_models] Fetching facebook/DeFormer ({deformer_pt_name})...")
            deformer_ckpt = Path(hf_hub_download("facebook/DeFormer", deformer_pt_name, local_dir=str(cache_dir / "deformer")))
        export_deformer_gguf(deformer_ckpt, deformer_gguf, ggml_type=GGMLType.F16)
    entries["separator"] = (deformer_gguf, "CC-BY-NC 4.0 (Meta/Sony DeFormer 12-Stem)")

    # 4. CPJKU BeatThis! (MIT)
    beat_tier = "small0" if fast_beat else "final0"
    beat_gguf = output_dir / f"beat-this-{beat_tier}-f16.gguf"
    if not beat_gguf.is_file():
        beat_ckpt = _download_url(BEAT_THIS_CKPT_URLS[beat_tier], cache_dir / f"beat_this_{beat_tier}.ckpt")
        export_beat_this_gguf(beat_ckpt, beat_gguf, ggml_type=GGMLType.F16)
    entries["beat_tracker"] = (beat_gguf, "MIT (CPJKU BeatThis!)")

    profile = f"stem_htdemucs6_deformer-{deformer_variant}_beat-{beat_tier}"
    if with_roformer:
        profile += f"_roformer-{roformer_dtype}"
    return _write_manifest(output_dir, entries, profile=profile)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Download and convert open-weight models into Stem models/ folder")
    p.add_argument("--output", type=Path, default=Path("../models"), help="Target models/ directory")
    p.add_argument("--deformer-variant", choices=["s", "m"], default="s", help="DeFormer checkpoint size (s=46M, m=152.5M)")
    p.add_argument("--fast", action="store_true", help="Use smaller beat_this small0 checkpoint instead of final0")
    p.add_argument("--no-roformer", dest="with_roformer", action="store_false", default=True, help="Skip Mel-Band RoFormer")
    p.add_argument("--roformer-dtype", choices=["f16", "q8_0"], default="f16", help="Mel-Band RoFormer weight dtype")
    p.add_argument("--tiny-ci", action="store_true", help="Generate offline deterministic miniature models/ bundle for CI")
    args = p.parse_args(argv)

    out_dir = args.output.resolve()
    if args.tiny_ci:
        manifest = prepare_tiny_ci(out_dir)
    else:
        manifest = prepare_production(
            out_dir,
            deformer_variant=args.deformer_variant,
            fast_beat=args.fast,
            with_roformer=args.with_roformer,
            roformer_dtype=args.roformer_dtype,
        )

    print(f"[prepare_models] Ready! Manifest written to {manifest}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
