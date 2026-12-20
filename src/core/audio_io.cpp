#define MINIAUDIO_IMPLEMENTATION
#include "miniaudio/miniaudio.h"

#include "core/audio_io.hpp"

#include <stdexcept>
#include <string>

namespace midifier {

StereoBuffer load_audio_file(const std::filesystem::path& path, int target_sr) {
    ma_decoder_config cfg = ma_decoder_config_init(ma_format_f32, 2, static_cast<ma_uint32>(target_sr));
    ma_decoder decoder;
    const std::string p_str = path.string();
    if (ma_decoder_init_file(p_str.c_str(), &cfg, &decoder) != MA_SUCCESS) {
        throw std::runtime_error("Failed to decode audio file: " + p_str);
    }

    std::vector<float> interleaved;
    constexpr ma_uint64 kChunkFrames = 16384;
    std::vector<float> chunk(kChunkFrames * 2);

    while (true) {
        ma_uint64 frames_read = 0;
        const ma_result res = ma_decoder_read_pcm_frames(&decoder, chunk.data(), kChunkFrames, &frames_read);
        if (frames_read > 0) {
            interleaved.insert(interleaved.end(), chunk.begin(), chunk.begin() + static_cast<size_t>(frames_read * 2));
        }
        if (res != MA_SUCCESS || frames_read < kChunkFrames) {
            break;
        }
    }
    ma_decoder_uninit(&decoder);

    const size_t n_frames = interleaved.size() / 2;
    StereoBuffer out;
    out.sample_rate = target_sr;
    out.left.resize(n_frames);
    out.right.resize(n_frames);
    for (size_t i = 0; i < n_frames; ++i) {
        out.left[i]  = interleaved[i * 2];
        out.right[i] = interleaved[i * 2 + 1];
    }
    return out;
}

void save_wav_file(const std::filesystem::path& path, const StereoBuffer& buf) {
    if (path.has_parent_path()) {
        std::filesystem::create_directories(path.parent_path());
    }
    const size_t n_frames = buf.num_frames();
    ma_encoder_config cfg = ma_encoder_config_init(
        ma_encoding_format_wav, ma_format_f32, 2, static_cast<ma_uint32>(buf.sample_rate));
    ma_encoder encoder;
    const std::string p_str = path.string();
    if (ma_encoder_init_file(p_str.c_str(), &cfg, &encoder) != MA_SUCCESS) {
        throw std::runtime_error("Failed to open WAV output file: " + p_str);
    }

    std::vector<float> interleaved(n_frames * 2);
    for (size_t i = 0; i < n_frames; ++i) {
        interleaved[i * 2]     = buf.left[i];
        interleaved[i * 2 + 1] = i < buf.right.size() ? buf.right[i] : buf.left[i];
    }

    ma_uint64 written = 0;
    ma_encoder_write_pcm_frames(&encoder, interleaved.data(), static_cast<ma_uint64>(n_frames), &written);
    ma_encoder_uninit(&encoder);
}

std::vector<float> resample_mono(const std::vector<float>& input, int orig_sr, int target_sr) {
    if (orig_sr == target_sr || input.empty()) {
        return input;
    }

    // Fast exact 2:1 decimation filter for 44100 -> 22050 Hz (31-tap windowed-sinc FIR, matches soxr/scipy closely)
    if (orig_sr == 44100 && target_sr == 22050) {
        constexpr int kHalfTaps = 32;
        constexpr double kCutoff = 0.475; // normalized Nyquist of 22.05 kHz
        std::array<double, 2 * kHalfTaps + 1> kernel{};
        double ksum = 0.0;
        const double pi = 3.14159265358979323846;
        for (int k = -kHalfTaps; k <= kHalfTaps; ++k) {
            const double sinc = (k == 0) ? 1.0 : std::sin(pi * kCutoff * k) / (pi * kCutoff * k);
            const double win = 0.5 + 0.5 * std::cos(pi * static_cast<double>(k) / static_cast<double>(kHalfTaps));
            const double val = kCutoff * sinc * win;
            kernel[static_cast<size_t>(k + kHalfTaps)] = val;
            ksum += val;
        }
        for (double& v : kernel) v /= ksum;

        const size_t n_in = input.size();
        const size_t n_out = (n_in + 1) / 2;
        std::vector<float> out(n_out);
        for (size_t i = 0; i < n_out; ++i) {
            const ptrdiff_t center = static_cast<ptrdiff_t>(i * 2);
            double acc = 0.0;
            for (int k = -kHalfTaps; k <= kHalfTaps; ++k) {
                ptrdiff_t idx = center + k;
                if (idx >= 0 && static_cast<size_t>(idx) < n_in) {
                    acc += static_cast<double>(input[static_cast<size_t>(idx)]) * kernel[static_cast<size_t>(k + kHalfTaps)];
                }
            }
            out[i] = static_cast<float>(acc);
        }
        return out;
    }

    ma_resampler_config cfg = ma_resampler_config_init(
        ma_format_f32, 1, static_cast<ma_uint32>(orig_sr), static_cast<ma_uint32>(target_sr), ma_resample_algorithm_linear);
    cfg.linear.lpfOrder = 4;
    ma_resampler resampler;
    if (ma_resampler_init(&cfg, nullptr, &resampler) != MA_SUCCESS) {
        throw std::runtime_error("Failed to initialize miniaudio resampler");
    }

    ma_uint64 in_frames = static_cast<ma_uint64>(input.size());
    ma_uint64 expected_out = 0;
    ma_resampler_get_expected_output_frame_count(&resampler, in_frames, &expected_out);
    std::vector<float> out(static_cast<size_t>(expected_out + 64), 0.0f);
    ma_uint64 out_frames = static_cast<ma_uint64>(out.size());
    ma_resampler_process_pcm_frames(&resampler, input.data(), &in_frames, out.data(), &out_frames);
    ma_resampler_uninit(&resampler, nullptr);
    out.resize(static_cast<size_t>(out_frames));
    return out;
}

std::vector<float> stereo_to_mono(const StereoBuffer& buf) {
    const size_t n = buf.num_frames();
    std::vector<float> mono(n);
    for (size_t i = 0; i < n; ++i) {
        const float r = i < buf.right.size() ? buf.right[i] : buf.left[i];
        mono[i] = 0.5f * (buf.left[i] + r);
    }
    return mono;
}

} // namespace midifier
