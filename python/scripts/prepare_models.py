#!/usr/bin/env python3
"""Prepare the offline `models/` directory for midifier.

Modes:
  1. Full production mode (default):
     - Shallow-clones upstream model repos into `python/.vendor/` (DeFormer, beat_this, ADTOF-pytorch).
     - Downloads open-weight checkpoints (`deformer_s.pt` or `deformer_m.pt`, `beat_this` `final0`/`small0`,
       Basic Pitch `nmp.onnx`, ADTOF `Frame_RNN`, optional `muscriptor` GGUF) and a permissive
       General MIDI `.sf2` SoundFont.
     - Converts all checkpoints into verified `.gguf` files and writes `models/manifest.json`.
  2. Deterministic CI / test mode (`--tiny-ci`):
     - Generates a complete, valid, miniature `models/` directory (100% offline, < 1 second)
       with verified `.gguf` graphs, minimal valid RIFF/sfbk `.sf2` stub, and `manifest.json`
       for testing C++20 `midifier_core` loaders and `ggml-vulkan` execution without network.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import struct
import subprocess
import sys
import urllib.request
from pathlib import Path

import torch

# Ensure sibling scripts & midifier_ref package resolve cleanly
SCRIPT_DIR = Path(__file__).resolve().parent
PYTHON_ROOT = SCRIPT_DIR.parent
if str(PYTHON_ROOT) not in sys.path:
    sys.path.insert(0, str(PYTHON_ROOT))
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from export_gguf import (  # noqa: E402
    export_adtof_gguf,
    export_basic_pitch_gguf,
    export_beat_this_gguf,
    export_deformer_gguf,
    requantize_muscriptor_gguf_q8_0,
)
from midifier_ref.backends import (  # noqa: E402
    VENDOR_DIR,
    ReferenceAdtofTinyNet,
    ReferenceBasicPitchTinyNet,
    ReferenceBeatTinyNet,
    ReferenceDeFormerTinyNet,
)
from midifier_ref.gguf_writer import GGMLType  # noqa: E402

BASIC_PITCH_ONNX_URL = (
    "https://raw.githubusercontent.com/spotify/basic-pitch/main/"
    "basic_pitch/saved_models/icassp_2022/nmp.onnx"
)
BEAT_THIS_CKPT_URLS = {
    "final0": "https://cloud.cp.jku.at/index.php/s/7ik4RrBKTS273gp/download?path=%2F&files=final0.ckpt",
    "small0": "https://cloud.cp.jku.at/index.php/s/7ik4RrBKTS273gp/download?path=%2F&files=small0.ckpt",
}
# Permissive GPL/MIT-friendly compact GM SoundFont mirror (TimGM6mb from MuseScore 1.x / Debian timgm6mb-soundfont)
DEFAULT_SF2_URL = (
    "https://raw.githubusercontent.com/craffel/pretty-midi/main/pretty_midi/TimGM6mb.sf2"
)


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
    req = urllib.request.Request(url, headers={"User-Agent": "midifier-model-prep/0.1"})
    with urllib.request.urlopen(req, timeout=120) as resp, tmp.open("wb") as out:
        while buf := resp.read(256 * 1024):
            out.write(buf)
    tmp.replace(dest)
    return dest


def _shallow_clone(repo_url: str, target_dir: Path) -> Path:
    if (target_dir / ".git").exists():
        return target_dir
    target_dir.parent.mkdir(parents=True, exist_ok=True)
    print(f"[prepare_models] Cloning {repo_url} -> {target_dir}")
    subprocess.run(
        ["git", "clone", "--depth", "1", repo_url, str(target_dir)],
        check=True,
    )
    return target_dir


def _write_minimal_sf2_stub(dest: Path) -> Path:
    """Write a minimal structurally valid RIFF 'sfbk' SoundFont 2 container for offline CI tests."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    ifil = struct.pack("<HH", 2, 1)  # SoundFont v2.01
    info_payload = b"INFO" + b"ifil" + struct.pack("<I", len(ifil)) + ifil
    inAM = b"midifier-ci-stub\x00\x00"
    info_payload += b"INAM" + struct.pack("<I", len(inAM)) + inAM
    info_list = b"LIST" + struct.pack("<I", len(info_payload)) + info_payload

    smpl = struct.pack("<64h", *([0] * 64))
    sdta_payload = b"sdta" + b"smpl" + struct.pack("<I", len(smpl)) + smpl
    sdta_list = b"LIST" + struct.pack("<I", len(sdta_payload)) + sdta_payload

    pdta_payload = b"pdta"
    for chunk_id, rec_size in (
        (b"phdr", 38),
        (b"pbag", 4),
        (b"pmod", 10),
        (b"pgen", 4),
        (b"inst", 22),
        (b"ibag", 4),
        (b"imod", 10),
        (b"igen", 4),
        (b"shdr", 46),
    ):
        pdta_payload += chunk_id + struct.pack("<I", rec_size) + (b"\x00" * rec_size)
    pdta_list = b"LIST" + struct.pack("<I", len(pdta_payload)) + pdta_payload

    body = b"sfbk" + info_list + sdta_list + pdta_list
    riff = b"RIFF" + struct.pack("<I", len(body)) + body
    dest.write_bytes(riff)
    return dest


def _write_manifest(output_dir: Path, entries: dict[str, Path], profile: str) -> Path:
    manifest_files = {}
    for role, path in entries.items():
        rel = path.relative_to(output_dir).as_posix()
        manifest_files[role] = {
            "path": rel,
            "size_bytes": path.stat().st_size,
            "sha256": _sha256_file(path),
        }

    manifest = {
        "schema_version": 1,
        "generator": "midifier/prepare_models.py",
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
    bp_p = export_basic_pitch_gguf(
        ReferenceBasicPitchTinyNet().eval(),
        output_dir / "basic-pitch-f32.gguf",
    )
    adtof_p = export_adtof_gguf(
        ReferenceAdtofTinyNet().eval(),
        output_dir / "adtof-f16.gguf",
        ggml_type=GGMLType.F16,
    )
    sf2_p = _write_minimal_sf2_stub(output_dir / "soundfonts" / "default_gm.sf2")

    return _write_manifest(
        output_dir,
        {
            "separator": deformer_p,
            "beat_tracker": beat_p,
            "pitched_amt": bp_p,
            "drum_amt": adtof_p,
            "soundfont": sf2_p,
        },
        profile="tiny-ci",
    )


def _find_adtof_weights(adtof_repo: Path) -> Path:
    for ext in ("*.pt", "*.pth", "*.ckpt", "*.bin"):
        matches = sorted(adtof_repo.rglob(ext))
        if matches:
            return matches[0]
    raise FileNotFoundError(f"Could not find bundled PyTorch weights in {adtof_repo}")


def prepare_production(
    output_dir: Path,
    deformer_variant: str = "s",
    fast_beat: bool = False,
    with_muscriptor: bool = True,
    muscriptor_size: str = "large",
) -> Path:
    from huggingface_hub import hf_hub_download

    output_dir.mkdir(parents=True, exist_ok=True)
    cache_dir = output_dir / ".cache"
    cache_dir.mkdir(parents=True, exist_ok=True)

    # 1. Shallow-clone upstream reference source repositories into python/.vendor/
    _shallow_clone("https://github.com/facebookresearch/DeFormer.git", VENDOR_DIR / "DeFormer")
    _shallow_clone("https://github.com/CPJKU/beat_this.git", VENDOR_DIR / "beat_this")
    adtof_repo = _shallow_clone("https://github.com/xavriley/ADTOF-pytorch.git", VENDOR_DIR / "ADTOF-pytorch")

    # 2. DeFormer checkpoint -> GGUF
    deformer_pt_name = "deformer_m.pt" if deformer_variant == "m" else "deformer_s.pt"
    deformer_gguf_name = "deformer-m-f16.gguf" if deformer_variant == "m" else "deformer-s-f16.gguf"
    cached_deformer = cache_dir / "deformer" / deformer_pt_name
    if cached_deformer.is_file():
        deformer_ckpt = cached_deformer
    else:
        print(f"[prepare_models] Fetching facebook/DeFormer ({deformer_pt_name})...")
        deformer_ckpt = Path(hf_hub_download("facebook/DeFormer", deformer_pt_name, local_dir=str(cache_dir / "deformer")))
    deformer_p = export_deformer_gguf(deformer_ckpt, output_dir / deformer_gguf_name, ggml_type=GGMLType.F16)

    # 3. beat_this checkpoint -> GGUF
    beat_tier = "small0" if fast_beat else "final0"
    beat_ckpt = _download_url(BEAT_THIS_CKPT_URLS[beat_tier], cache_dir / f"beat_this_{beat_tier}.ckpt")
    beat_p = export_beat_this_gguf(beat_ckpt, output_dir / f"beat-this-{beat_tier}-f16.gguf", ggml_type=GGMLType.F16)

    # 4. Basic Pitch nmp.onnx -> F32 GGUF
    bp_onnx = _download_url(BASIC_PITCH_ONNX_URL, cache_dir / "basic_pitch_nmp.onnx")
    bp_p = export_basic_pitch_gguf(bp_onnx, output_dir / "basic-pitch-f32.gguf")

    # 5. ADTOF Frame_RNN -> F16 GGUF
    adtof_ckpt = _find_adtof_weights(adtof_repo)
    adtof_p = export_adtof_gguf(adtof_ckpt, output_dir / "adtof-f16.gguf", ggml_type=GGMLType.F16)

    # 6. Permissive General MIDI SoundFont (.sf2)
    sf2_p = _download_url(DEFAULT_SF2_URL, output_dir / "soundfonts" / "default_gm.sf2")

    entries: dict[str, Path] = {
        "separator": deformer_p,
        "beat_tracker": beat_p,
        "pitched_amt": bp_p,
        "drum_amt": adtof_p,
        "soundfont": sf2_p,
    }

    if with_muscriptor:
        mus_f16_name = f"v1/muscriptor-{muscriptor_size}-f16.gguf"
        mus_q8_dest = output_dir / f"muscriptor-{muscriptor_size}-q8_0.gguf"
        if not mus_q8_dest.is_file():
            print(
                f"[prepare_models] Fetching DamRsn/muscriptor-gguf ({mus_f16_name}, CC BY-NC 4.0) "
                f"and converting to Q8_0..."
            )
            mus_f16_cached = Path(
                hf_hub_download(
                    "DamRsn/muscriptor-gguf",
                    mus_f16_name,
                    local_dir=str(cache_dir / "muscriptor"),
                )
            )
            requantize_muscriptor_gguf_q8_0(mus_f16_cached, mus_q8_dest)
        entries["muscriptor_amt"] = mus_q8_dest

    profile = f"deformer-{deformer_variant}_beat-{beat_tier}"
    if with_muscriptor:
        profile += f"_muscriptor-{muscriptor_size}-q8"
    return _write_manifest(output_dir, entries, profile=profile)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Download and convert open-weight models into midifier models/ folder")
    p.add_argument("--output", type=Path, default=Path("../models"), help="Target models/ directory")
    p.add_argument("--deformer-variant", choices=["s", "m"], default="s", help="DeFormer checkpoint size (s=46M, m=152.5M)")
    p.add_argument("--fast", action="store_true", help="Use smaller beat_this small0 checkpoint instead of final0")
    p.add_argument("--with-muscriptor", dest="with_muscriptor", action="store_true", default=True, help="Fetch & quantize MuScriptor GGUF (default: enabled)")
    p.add_argument("--no-muscriptor", dest="with_muscriptor", action="store_false", help="Skip MuScriptor (use Basic Pitch + ADTOF only)")
    p.add_argument("--muscriptor-size", choices=["small", "medium", "large"], default="large", help="MuScriptor model size (default: large 1.4B)")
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
            with_muscriptor=args.with_muscriptor,
            muscriptor_size=args.muscriptor_size,
        )

    print(f"[prepare_models] Ready! Manifest written to {manifest}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
