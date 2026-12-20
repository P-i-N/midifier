#pragma once

#include "core/types.hpp"

#include <filesystem>
#include <vector>

namespace midifier {

// Load WAV/MP3/FLAC file into planar float32 stereo at target_sr (default 44100 Hz).
StereoBuffer load_audio_file(const std::filesystem::path& path, int target_sr = 44100);

// Write planar float32 StereoBuffer to a 32-bit float WAV file.
void save_wav_file(const std::filesystem::path& path, const StereoBuffer& buf);

// High-quality bandlimited resampler via miniaudio linear/sinc resampler for 1D mono signals.
std::vector<float> resample_mono(const std::vector<float>& input, int orig_sr, int target_sr);

// Mix planar stereo buffer down to mono.
std::vector<float> stereo_to_mono(const StereoBuffer& buf);

} // namespace midifier
