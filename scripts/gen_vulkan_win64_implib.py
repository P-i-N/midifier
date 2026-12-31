#!/usr/bin/env python3
"""Generate a MinGW-w64 x86_64 import library (libvulkan-1.dll.a) for Windows vulkan-1.dll
directly from third_party/Vulkan-Headers/registry/vk.xml."""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

# Official Khronos Vulkan-Loader Windows vulkan-1.dll exported WSI extensions
EXPORTED_WSI_EXTENSIONS = {
    "VK_KHR_surface",
    "VK_KHR_swapchain",
    "VK_KHR_display",
    "VK_KHR_display_swapchain",
    "VK_KHR_win32_surface",
    "VK_KHR_get_surface_capabilities2",
    "VK_KHR_get_display_properties2",
}


def collect_vulkan_exports(vk_xml: Path) -> list[str]:
    tree = ET.parse(vk_xml)
    root = tree.getroot()

    exports: set[str] = set()

    # Core Vulkan 1.0 - 1.4 symbols exported by vulkan-1.dll
    for feat in root.findall("feature"):
        apis = (feat.attrib.get("api") or "").split(",")
        if "vulkan" not in apis:
            continue
        for req in feat.findall("require"):
            for cmd in req.findall("command"):
                name = cmd.attrib.get("name")
                if name:
                    exports.add(name)

    # Standard WSI extensions exported by the Windows Vulkan loader
    exts = root.find("extensions")
    if exts is not None:
        for ext in exts.findall("extension"):
            if ext.attrib.get("name") not in EXPORTED_WSI_EXTENSIONS:
                continue
            for req in ext.findall("require"):
                for cmd in req.findall("command"):
                    name = cmd.attrib.get("name")
                    if name:
                        exports.add(name)

    return sorted(exports)


def main() -> int:
    ap = argparse.ArgumentParser(description="Generate Win64 MinGW import library for vulkan-1.dll")
    ap.add_argument("--vk-xml", required=True, type=Path, help="Path to Vulkan-Headers/registry/vk.xml")
    ap.add_argument("--out-dir", required=True, type=Path, help="Output directory for vulkan-1.def and libvulkan-1.dll.a")
    ap.add_argument("--dlltool", default="x86_64-w64-mingw32-dlltool", help="Path to MinGW-w64 dlltool")
    args = ap.parse_args()

    if not args.vk_xml.is_file():
        print(f"ERROR: vk.xml not found at {args.vk_xml}", file=sys.stderr)
        return 1

    dlltool = shutil.which(args.dlltool) or args.dlltool
    exports = collect_vulkan_exports(args.vk_xml)
    if not exports:
        print("ERROR: Failed to parse Vulkan exports from vk.xml", file=sys.stderr)
        return 1

    args.out_dir.mkdir(parents=True, exist_ok=True)
    def_path = args.out_dir / "vulkan-1.def"
    lib_path = args.out_dir / "libvulkan-1.dll.a"

    lines = ["LIBRARY vulkan-1.dll", "EXPORTS"]
    lines.extend(f"    {sym}" for sym in exports)
    def_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    cmd = [dlltool, "-m", "i386:x86-64", "-d", str(def_path), "-l", str(lib_path)]
    subprocess.run(cmd, check=True)
    print(f"[vk-implib] Generated {lib_path} ({len(exports)} symbols)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
