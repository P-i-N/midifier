#!/usr/bin/env bash
# Fetch pinned/vendored C/C++ dependencies into third_party/ for offline CMake builds.
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
TP_DIR="${ROOT_DIR}/third_party"
mkdir -p "${TP_DIR}/miniaudio" "${TP_DIR}/pocketfft" "${TP_DIR}/nlohmann"

if [ ! -f "${TP_DIR}/ggml/CMakeLists.txt" ]; then
    echo "[setup_third_party] Cloning ggml-org/ggml..."
    git clone --depth 1 https://github.com/ggml-org/ggml.git "${TP_DIR}/ggml"
fi

GGML_PATCH="${ROOT_DIR}/scripts/patches/ggml_vulkan_fusions.patch"
if [ -f "${GGML_PATCH}" ] && [ -d "${TP_DIR}/ggml/.git" ]; then
    if git -C "${TP_DIR}/ggml" apply --reverse --check "${GGML_PATCH}" >/dev/null 2>&1; then
        echo "[setup_third_party] ggml Vulkan fusion patch already applied."
    elif git -C "${TP_DIR}/ggml" apply --check "${GGML_PATCH}" >/dev/null 2>&1; then
        echo "[setup_third_party] Applying ggml Vulkan fusion patch..."
        git -C "${TP_DIR}/ggml" apply "${GGML_PATCH}"
    else
        echo "[setup_third_party] WARNING: ${GGML_PATCH} could not be applied cleanly to ${TP_DIR}/ggml" >&2
    fi
fi

if [ ! -f "${TP_DIR}/miniaudio/miniaudio.h" ]; then
    echo "[setup_third_party] Downloading miniaudio.h..."
    curl -fsSL https://raw.githubusercontent.com/mackron/miniaudio/master/miniaudio.h \
        -o "${TP_DIR}/miniaudio/miniaudio.h"
fi

if [ ! -f "${TP_DIR}/pocketfft/pocketfft_hdronly.h" ]; then
    echo "[setup_third_party] Downloading pocketfft_hdronly.h..."
    curl -fsSL https://raw.githubusercontent.com/mreineck/pocketfft/cpp/pocketfft_hdronly.h \
        -o "${TP_DIR}/pocketfft/pocketfft_hdronly.h"
fi

if [ ! -f "${TP_DIR}/nlohmann/json.hpp" ]; then
    echo "[setup_third_party] Downloading nlohmann/json.hpp..."
    curl -fsSL https://github.com/nlohmann/json/releases/latest/download/json.hpp \
        -o "${TP_DIR}/nlohmann/json.hpp"
fi

if [ ! -f "${TP_DIR}/signalsmith-stretch/signalsmith-stretch.h" ]; then
    echo "[setup_third_party] Cloning Signalsmith-Audio/signalsmith-stretch..."
    git clone --depth 1 https://github.com/Signalsmith-Audio/signalsmith-stretch.git "${TP_DIR}/signalsmith-stretch"
fi

if [ ! -f "${TP_DIR}/signalsmith-linear/stft.h" ]; then
    echo "[setup_third_party] Cloning Signalsmith-Audio/linear..."
    git clone --depth 1 https://github.com/Signalsmith-Audio/linear.git "${TP_DIR}/signalsmith-linear"
fi

if [ ! -f "${TP_DIR}/imgui/imgui.h" ]; then
    echo "[setup_third_party] Cloning ocornut/imgui (docking branch)..."
    git clone --depth 1 --branch docking https://github.com/ocornut/imgui.git "${TP_DIR}/imgui"
fi

if [ "${1:-}" = "--with-sdl3" ] && [ ! -f "${TP_DIR}/SDL/CMakeLists.txt" ]; then
    echo "[setup_third_party] Cloning libsdl-org/SDL (release-3.2.x)..."
    git clone --depth 1 --branch release-3.2.x https://github.com/libsdl-org/SDL.git "${TP_DIR}/SDL"
fi

if [ ! -f "${TP_DIR}/Vulkan-Headers/include/vulkan/vulkan.h" ]; then
    echo "[setup_third_party] Cloning KhronosGroup/Vulkan-Headers..."
    git clone --depth 1 https://github.com/KhronosGroup/Vulkan-Headers.git "${TP_DIR}/Vulkan-Headers"
fi

if [ ! -f "${TP_DIR}/Vulkan-Headers/include/vulkan/vulkan.hpp" ]; then
    echo "[setup_third_party] Fetching KhronosGroup/Vulkan-Hpp C++ headers..."
    rm -rf "${TP_DIR}/.vk_hpp_tmp"
    git clone --depth 1 --filter=blob:none --sparse https://github.com/KhronosGroup/Vulkan-Hpp.git "${TP_DIR}/.vk_hpp_tmp"
    git -C "${TP_DIR}/.vk_hpp_tmp" sparse-checkout set vulkan
    cp -a "${TP_DIR}/.vk_hpp_tmp/vulkan/"*.hpp "${TP_DIR}/Vulkan-Headers/include/vulkan/"
    rm -rf "${TP_DIR}/.vk_hpp_tmp"
fi

# Populate ggml-vulkan's pinned offline Shaderc + glslang + SPIRV-Tools tree from sources.json
SHADERC_MANIFEST="${TP_DIR}/ggml/src/ggml-vulkan/cmake/shaderc/sources.json"
if [ -f "${SHADERC_MANIFEST}" ] && [ ! -f "${TP_DIR}/shaderc/third_party/spirv-headers/CMakeLists.txt" ]; then
    echo "[setup_third_party] Fetching pinned Shaderc + glslang + SPIRV-Tools tarballs..."
    python3 - "${SHADERC_MANIFEST}" "${TP_DIR}/shaderc" <<'PY'
import json, shutil, sys, tarfile, tempfile, urllib.request
from pathlib import Path

manifest = json.loads(Path(sys.argv[1]).read_text())
dst_root = Path(sys.argv[2])
targets = {
    "shaderc": dst_root,
    "glslang": dst_root / "third_party" / "glslang",
    "spirv-tools": dst_root / "third_party" / "spirv-tools",
    "spirv-headers": dst_root / "third_party" / "spirv-headers",
}
for name, target in targets.items():
    if (target / "CMakeLists.txt").is_file():
        continue
    url = manifest[name]["url"]
    print(f"  -> {name}: {url}")
    with tempfile.TemporaryDirectory() as tmp:
        tgz = Path(tmp) / f"{name}.tar.gz"
        urllib.request.urlretrieve(url, tgz)
        with tarfile.open(tgz, "r:gz") as tf:
            tf.extractall(tmp)
        extracted = next(p for p in Path(tmp).iterdir() if p.is_dir())
        if target.exists():
            shutil.rmtree(target)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(extracted), str(target))
PY
fi

echo "[setup_third_party] All C++ dependencies ready in ${TP_DIR}"
