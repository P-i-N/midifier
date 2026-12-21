#pragma once

#include "core/types.hpp"

#include <array>
#include <filesystem>
#include <vector>

namespace stem {

// Load WAV/MP3/FLAC file into planar float32 stereo at target_sr (default 44100 Hz).
StereoBuffer load_audio_file(const std::filesystem::path& path, int target_sr = 44100);

// Write planar float32 StereoBuffer to a 32-bit float WAV file (convenience helper).
void save_wav_file(const std::filesystem::path& path, const StereoBuffer& buf);

// Write planar float32 StereoBuffer to WAV (16/24/32F) or lossless RFC-9639 FLAC (16/24-bit).
void save_audio_file(const std::filesystem::path& path, const StereoBuffer& buf, ExportFormat fmt = ExportFormat::Wav24);

// High-quality bandlimited resampler for 1D mono signals.
std::vector<float> resample_mono(const std::vector<float>& input, int orig_sr, int target_sr);

// Mix planar stereo buffer down to mono.
std::vector<float> stereo_to_mono(const StereoBuffer& buf);

// Render a studio mixdown from stems with DuckRegions, per-stem Gain/Pan/3-Band EQ/Mute/Solo,
// optional pitch-edited stem overrides, optional Master Speed/Transpose, and soft-clip limiter.
StereoBuffer render_studio_mixdown(
    const std::array<StereoBuffer, kNumStems>&            stems,
    const std::array<std::vector<DuckRegion>, kNumStems>& duck_regions,
    const std::array<StemMixerState, kNumStems>&          mixers,
    const MasterPlaybackState&                            master,
    ExportPreset                                          preset = ExportPreset::CustomMix,
    const std::array<StereoBuffer, kNumStems>*            pitch_edited_stems = nullptr);

} // namespace stem
