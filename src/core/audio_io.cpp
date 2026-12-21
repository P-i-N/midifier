#define MINIAUDIO_IMPLEMENTATION
#include "miniaudio/miniaudio.h"

#include "core/audio_io.hpp"
#include "core/beat_grid.hpp"
#include "core/dsp.hpp"
#include "core/time_stretch.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <random>
#include <stdexcept>
#include <string>

namespace stem {

namespace {

// ============================================================================
// Pure C++20 RFC-9639 Lossless FLAC Encoder (16-bit & 24-bit Stereo)
// ============================================================================

class FlacBitWriter {
public:
    std::vector<uint8_t> bytes;
    uint64_t             bit_buf   = 0;
    int                  bit_count = 0;

    void write_bits(uint64_t val, int nbits) {
        if (nbits <= 0) return;
        const uint64_t mask = (nbits == 64) ? ~uint64_t{0} : ((uint64_t{1} << nbits) - 1ULL);
        val &= mask;
        bit_buf = (bit_buf << nbits) | val;
        bit_count += nbits;
        while (bit_count >= 8) {
            bit_count -= 8;
            bytes.push_back(static_cast<uint8_t>((bit_buf >> bit_count) & 0xFFu));
        }
    }

    void write_signed(int64_t val, int nbits) {
        write_bits(static_cast<uint64_t>(val), nbits);
    }

    void write_unary_zeros_then_one(uint64_t zeros) {
        while (zeros >= 32) {
            write_bits(0, 32);
            zeros -= 32;
        }
        if (zeros > 0) write_bits(0, static_cast<int>(zeros));
        write_bits(1, 1);
    }

    void write_utf8_u32(uint32_t v) {
        if (v < 0x80u) {
            write_bits(v, 8);
        } else if (v < 0x800u) {
            write_bits(0xC0u | (v >> 6), 8);
            write_bits(0x80u | (v & 0x3Fu), 8);
        } else if (v < 0x10000u) {
            write_bits(0xE0u | (v >> 12), 8);
            write_bits(0x80u | ((v >> 6) & 0x3Fu), 8);
            write_bits(0x80u | (v & 0x3Fu), 8);
        } else if (v < 0x200000u) {
            write_bits(0xF0u | (v >> 18), 8);
            write_bits(0x80u | ((v >> 12) & 0x3Fu), 8);
            write_bits(0x80u | ((v >> 6) & 0x3Fu), 8);
            write_bits(0x80u | (v & 0x3Fu), 8);
        } else {
            write_bits(0xF8u | (v >> 24), 8);
            write_bits(0x80u | ((v >> 18) & 0x3Fu), 8);
            write_bits(0x80u | ((v >> 12) & 0x3Fu), 8);
            write_bits(0x80u | ((v >> 6) & 0x3Fu), 8);
            write_bits(0x80u | (v & 0x3Fu), 8);
        }
    }

    void align_to_byte() {
        if (bit_count > 0) {
            write_bits(0, 8 - bit_count);
        }
    }
};

uint8_t flac_crc8(const uint8_t* data, size_t len) {
    uint8_t crc = 0;
    for (size_t i = 0; i < len; ++i) {
        crc ^= data[i];
        for (int b = 0; b < 8; ++b) {
            crc = (crc & 0x80u) ? static_cast<uint8_t>((crc << 1) ^ 0x07u) : static_cast<uint8_t>(crc << 1);
        }
    }
    return crc;
}

uint16_t flac_crc16(const uint8_t* data, size_t len) {
    uint16_t crc = 0;
    for (size_t i = 0; i < len; ++i) {
        crc ^= static_cast<uint16_t>(data[i]) << 8;
        for (int b = 0; b < 8; ++b) {
            crc = (crc & 0x8000u) ? static_cast<uint16_t>((crc << 1) ^ 0x8005u) : static_cast<uint16_t>(crc << 1);
        }
    }
    return crc;
}

void write_flac_subframe(FlacBitWriter& bw, const int32_t* x, int n, int bps) {
    // Try FIXED predictor orders 0..4 and compare exact bit cost vs VERBATIM
    int best_order = -1;
    int best_k     = 0;
    uint64_t best_bits = static_cast<uint64_t>(n) * static_cast<uint64_t>(bps);
    std::vector<uint64_t> best_folded;

    std::vector<uint64_t> folded(static_cast<size_t>(n));
    for (int p = 0; p <= 4; ++p) {
        if (n <= p + 2) continue;
        const int n_res = n - p;
        uint64_t sum_u = 0;
        uint64_t max_u = 0;
        for (int i = p; i < n; ++i) {
            int64_t r = 0;
            if (p == 0) r = x[i];
            else if (p == 1) r = static_cast<int64_t>(x[i]) - x[i - 1];
            else if (p == 2) r = static_cast<int64_t>(x[i]) - 2LL * x[i - 1] + x[i - 2];
            else if (p == 3) r = static_cast<int64_t>(x[i]) - 3LL * x[i - 1] + 3LL * x[i - 2] - x[i - 3];
            else             r = static_cast<int64_t>(x[i]) - 4LL * x[i - 1] + 6LL * x[i - 2] - 4LL * x[i - 3] + x[i - 4];

            const uint64_t u = (r >= 0) ? (static_cast<uint64_t>(r) << 1)
                                        : ((static_cast<uint64_t>(-r) << 1) - 1ULL);
            folded[static_cast<size_t>(i - p)] = u;
            sum_u += u;
            if (u > max_u) max_u = u;
        }

        double mean_u = static_cast<double>(sum_u) / static_cast<double>(n_res);
        int k = (mean_u > 1.0) ? static_cast<int>(std::floor(std::log2(mean_u * 0.55))) : 0;
        k = std::clamp(k, 0, 30);
        // Ensure worst-case unary quotient stays bounded so encoding is always fast
        while (k < 30 && (max_u >> k) > 256ULL) {
            ++k;
        }
        if ((max_u >> k) > 512ULL) continue; // Fall back to VERBATIM

        const bool use_rice2 = (k > 14);
        uint64_t bits = static_cast<uint64_t>(p * bps) + 2 + 4 + (use_rice2 ? 5 : 4);
        for (int i = 0; i < n_res; ++i) {
            bits += (folded[static_cast<size_t>(i)] >> k) + 1ULL + static_cast<uint64_t>(k);
        }
        if (bits < best_bits) {
            best_bits   = bits;
            best_order  = p;
            best_k      = k;
            best_folded.assign(folded.begin(), folded.begin() + n_res);
        }
    }

    if (best_order >= 0) {
        // Subframe header: 0 pad, 6-bit type (0b001000 | order), 0 wasted-bits flag
        bw.write_bits(0, 1);
        bw.write_bits(static_cast<uint64_t>(8 | best_order), 6);
        bw.write_bits(0, 1);
        for (int i = 0; i < best_order; ++i) {
            bw.write_signed(x[i], bps);
        }
        const bool use_rice2 = (best_k > 14);
        bw.write_bits(use_rice2 ? 1 : 0, 2); // Coding method (0=4-bit Rice, 1=5-bit Rice2)
        bw.write_bits(0, 4);                 // Partition order 0 (single partition)
        bw.write_bits(static_cast<uint64_t>(best_k), use_rice2 ? 5 : 4);
        const uint64_t mask = (best_k > 0) ? ((uint64_t{1} << best_k) - 1ULL) : 0ULL;
        for (uint64_t u : best_folded) {
            bw.write_unary_zeros_then_one(u >> best_k);
            if (best_k > 0) bw.write_bits(u & mask, best_k);
        }
    } else {
        // VERBATIM subframe
        bw.write_bits(0, 1);
        bw.write_bits(1, 6);
        bw.write_bits(0, 1);
        for (int i = 0; i < n; ++i) {
            bw.write_signed(x[i], bps);
        }
    }
}

void save_flac_file(const std::filesystem::path& path, const StereoBuffer& buf, int bps) {
    if (path.has_parent_path()) {
        std::filesystem::create_directories(path.parent_path());
    }
    const size_t n_frames = buf.num_frames();
    const uint32_t sr     = static_cast<uint32_t>(std::clamp(buf.sample_rate, 8000, 192000));
    constexpr int kBlock  = 4096;

    FlacBitWriter bw;
    bw.bytes.reserve(n_frames * static_cast<size_t>(bps / 4) + 4096);

    // "fLaC" magic
    bw.write_bits('f', 8);
    bw.write_bits('L', 8);
    bw.write_bits('a', 8);
    bw.write_bits('C', 8);

    // STREAMINFO metadata block (last=1, type=0, len=34)
    const uint16_t stream_bs = static_cast<uint16_t>(std::min<size_t>(kBlock, std::max<size_t>(16, n_frames)));
    bw.write_bits(1, 1);  // is_last
    bw.write_bits(0, 7);  // STREAMINFO
    bw.write_bits(34, 24);
    bw.write_bits(stream_bs, 16); // min_blocksize
    bw.write_bits(kBlock, 16);    // max_blocksize
    bw.write_bits(0, 24);         // min_framesize (unknown)
    bw.write_bits(0, 24);         // max_framesize (unknown)
    bw.write_bits(sr, 20);
    bw.write_bits(1, 3);          // channels - 1 (stereo = 2 - 1)
    bw.write_bits(static_cast<uint64_t>(bps - 1), 5);
    bw.write_bits(static_cast<uint64_t>(n_frames), 36);
    for (int i = 0; i < 16; ++i) bw.write_bits(0, 8); // MD5 unset (valid per RFC 9639)

    // Quantization scale + lightweight deterministic TPDF dither for 16-bit
    const double max_pos = (bps == 16) ? 32767.0 : 8388607.0;
    const double min_neg = (bps == 16) ? -32768.0 : -8388608.0;
    std::mt19937 rng(1337u);
    std::uniform_real_distribution<double> udist(-0.5, 0.5);

    std::vector<int32_t> ch_l(kBlock);
    std::vector<int32_t> ch_r(kBlock);

    uint32_t frame_idx = 0;
    size_t   pos       = 0;
    while (pos < n_frames) {
        const int blk = static_cast<int>(std::min<size_t>(kBlock, n_frames - pos));
        for (int i = 0; i < blk; ++i) {
            const double dither = (bps == 16) ? (udist(rng) + udist(rng)) : 0.0;
            const double sl = static_cast<double>(buf.left[pos + static_cast<size_t>(i)]) * max_pos + dither;
            const double sr_v = static_cast<double>(
                (pos + static_cast<size_t>(i) < buf.right.size()) ? buf.right[pos + static_cast<size_t>(i)] : buf.left[pos + static_cast<size_t>(i)]) * max_pos + dither;
            ch_l[static_cast<size_t>(i)] = static_cast<int32_t>(std::clamp(std::llround(sl), static_cast<long long>(min_neg), static_cast<long long>(max_pos)));
            ch_r[static_cast<size_t>(i)] = static_cast<int32_t>(std::clamp(std::llround(sr_v), static_cast<long long>(min_neg), static_cast<long long>(max_pos)));
        }

        const size_t frame_start = bw.bytes.size();
        bw.write_bits(0x3FFEu, 14); // Frame sync
        bw.write_bits(0, 1);        // Reserved
        bw.write_bits(0, 1);        // Fixed blocksize

        const uint64_t bs_code = (blk == 4096) ? 0xCu : 0x7u;
        uint64_t sr_code = 0x0u; // 0x0 = get from STREAMINFO
        if (sr == 44100u) sr_code = 0x9u;
        else if (sr == 48000u) sr_code = 0xAu;
        bw.write_bits(bs_code, 4);
        bw.write_bits(sr_code, 4);

        const uint64_t ss_code = (bps == 16) ? 0x4u : 0x6u;
        bw.write_bits(0x1u, 4);     // 2 independent channels (L, R)
        bw.write_bits(ss_code, 3);
        bw.write_bits(0, 1);        // Reserved

        bw.write_utf8_u32(frame_idx);
        if (bs_code == 0x7u) {
            bw.write_bits(static_cast<uint64_t>(blk - 1), 16);
        }

        const uint8_t crc8 = flac_crc8(bw.bytes.data() + frame_start, bw.bytes.size() - frame_start);
        bw.write_bits(crc8, 8);

        write_flac_subframe(bw, ch_l.data(), blk, bps);
        write_flac_subframe(bw, ch_r.data(), blk, bps);
        bw.align_to_byte();

        const uint16_t crc16 = flac_crc16(bw.bytes.data() + frame_start, bw.bytes.size() - frame_start);
        bw.write_bits(crc16, 16);

        pos += static_cast<size_t>(blk);
        ++frame_idx;
    }

    std::ofstream ofs(path, std::ios::binary | std::ios::trunc);
    if (!ofs) throw std::runtime_error("Failed to open FLAC output file: " + path.string());
    ofs.write(reinterpret_cast<const char*>(bw.bytes.data()), static_cast<std::streamsize>(bw.bytes.size()));
}

} // namespace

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
    save_audio_file(path, buf, ExportFormat::Wav32F);
}

void save_audio_file(const std::filesystem::path& path, const StereoBuffer& buf, ExportFormat fmt) {
    if (fmt == ExportFormat::Flac16) {
        save_flac_file(path, buf, 16);
        return;
    }
    if (fmt == ExportFormat::Flac24) {
        save_flac_file(path, buf, 24);
        return;
    }

    if (path.has_parent_path()) {
        std::filesystem::create_directories(path.parent_path());
    }
    const size_t n_frames = buf.num_frames();
    const ma_format ma_fmt = (fmt == ExportFormat::Wav16) ? ma_format_s16
                           : (fmt == ExportFormat::Wav24) ? ma_format_s24
                                                          : ma_format_f32;

    ma_encoder_config cfg = ma_encoder_config_init(
        ma_encoding_format_wav, ma_fmt, 2, static_cast<ma_uint32>(buf.sample_rate));
    ma_encoder encoder;
    const std::string p_str = path.string();
    if (ma_encoder_init_file(p_str.c_str(), &cfg, &encoder) != MA_SUCCESS) {
        throw std::runtime_error("Failed to open WAV output file: " + p_str);
    }

    ma_uint64 written = 0;
    if (fmt == ExportFormat::Wav32F) {
        std::vector<float> interleaved(n_frames * 2);
        for (size_t i = 0; i < n_frames; ++i) {
            interleaved[i * 2]     = buf.left[i];
            interleaved[i * 2 + 1] = i < buf.right.size() ? buf.right[i] : buf.left[i];
        }
        ma_encoder_write_pcm_frames(&encoder, interleaved.data(), static_cast<ma_uint64>(n_frames), &written);
    } else if (fmt == ExportFormat::Wav16) {
        std::mt19937 rng(1337u);
        std::uniform_real_distribution<float> udist(-0.5f, 0.5f);
        std::vector<int16_t> interleaved(n_frames * 2);
        for (size_t i = 0; i < n_frames; ++i) {
            const float l = buf.left[i];
            const float r = i < buf.right.size() ? buf.right[i] : l;
            const float dl = udist(rng) + udist(rng);
            const float dr = udist(rng) + udist(rng);
            interleaved[i * 2]     = static_cast<int16_t>(std::clamp(std::lround(l * 32767.0f + dl), -32768L, 32767L));
            interleaved[i * 2 + 1] = static_cast<int16_t>(std::clamp(std::lround(r * 32767.0f + dr), -32768L, 32767L));
        }
        ma_encoder_write_pcm_frames(&encoder, interleaved.data(), static_cast<ma_uint64>(n_frames), &written);
    } else {
        // 24-bit signed little-endian packed PCM (3 bytes per sample)
        std::vector<uint8_t> packed(n_frames * 2 * 3);
        for (size_t i = 0; i < n_frames; ++i) {
            const float vals[2] = {buf.left[i], i < buf.right.size() ? buf.right[i] : buf.left[i]};
            for (int c = 0; c < 2; ++c) {
                const int32_t s = static_cast<int32_t>(std::clamp(std::llround(static_cast<double>(vals[c]) * 8388607.0), -8388608LL, 8388607LL));
                const size_t o = (i * 2 + static_cast<size_t>(c)) * 3;
                packed[o + 0] = static_cast<uint8_t>(s & 0xFF);
                packed[o + 1] = static_cast<uint8_t>((s >> 8) & 0xFF);
                packed[o + 2] = static_cast<uint8_t>((s >> 16) & 0xFF);
            }
        }
        ma_encoder_write_pcm_frames(&encoder, packed.data(), static_cast<ma_uint64>(n_frames), &written);
    }
    ma_encoder_uninit(&encoder);
}

std::vector<float> resample_mono(const std::vector<float>& input, int orig_sr, int target_sr) {
    if (orig_sr == target_sr || input.empty()) {
        return input;
    }

    if (orig_sr == 44100 && target_sr == 22050) {
        constexpr int kHalfTaps = 32;
        constexpr double kCutoff = 0.475;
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

StereoBuffer render_studio_mixdown(
    const std::array<StereoBuffer, kNumStems>&            stems,
    const std::array<std::vector<DuckRegion>, kNumStems>& duck_regions,
    const std::array<StemMixerState, kNumStems>&          mixers,
    const MasterPlaybackState&                            master,
    ExportPreset                                          preset,
    const std::array<StereoBuffer, kNumStems>*            pitch_edited_stems) {
    // Determine output length and sample rate
    size_t max_frames = 0;
    int    sr         = 44100;
    for (int i = 0; i < kNumStems; ++i) {
        const auto& sb = (pitch_edited_stems && !(*pitch_edited_stems)[static_cast<size_t>(i)].empty())
                             ? (*pitch_edited_stems)[static_cast<size_t>(i)]
                             : stems[static_cast<size_t>(i)];
        if (sb.num_frames() > max_frames) {
            max_frames = sb.num_frames();
            sr         = sb.sample_rate;
        }
    }
    if (max_frames == 0) return {};

    // Apply preset overrides on top of mixer copy
    auto eff_mixers = mixers;
    if (preset != ExportPreset::CustomMix && preset != ExportPreset::BatchStems) {
        for (auto& m : eff_mixers) {
            m.mute = false;
            m.solo = false;
        }
        switch (preset) {
            case ExportPreset::Karaoke:
                eff_mixers[static_cast<size_t>(StemKind::Vocals)].mute = true;
                break;
            case ExportPreset::Acapella:
                eff_mixers[static_cast<size_t>(StemKind::Vocals)].solo = true;
                break;
            case ExportPreset::NoGuitar:
                eff_mixers[static_cast<size_t>(StemKind::AcGuitar)].mute = true;
                eff_mixers[static_cast<size_t>(StemKind::EGuitar)].mute  = true;
                break;
            case ExportPreset::NoDrums:
                eff_mixers[static_cast<size_t>(StemKind::Drums)].mute = true;
                break;
            case ExportPreset::NoBass:
                eff_mixers[static_cast<size_t>(StemKind::Bass)].mute = true;
                break;
            case ExportPreset::NoPiano:
                eff_mixers[static_cast<size_t>(StemKind::Piano)].mute = true;
                eff_mixers[static_cast<size_t>(StemKind::Keys)].mute  = true;
                break;
            default: break;
        }
    }

    bool any_solo = false;
    for (int i = 0; i < kNumStems; ++i) {
        if (eff_mixers[static_cast<size_t>(i)].solo) {
            any_solo = true;
            break;
        }
    }

    StereoBuffer mix;
    mix.sample_rate = sr;
    mix.left.assign(max_frames, 0.0f);
    mix.right.assign(max_frames, 0.0f);

    const double inv_sr = 1.0 / static_cast<double>(sr);
    constexpr float kHalfPi = 1.5707963267948966f;

    for (int s = 0; s < kNumStems; ++s) {
        const auto& mx = eff_mixers[static_cast<size_t>(s)];
        if (mx.mute || (any_solo && !mx.solo)) continue;
        const auto& src = (pitch_edited_stems && !(*pitch_edited_stems)[static_cast<size_t>(s)].empty())
                              ? (*pitch_edited_stems)[static_cast<size_t>(s)]
                              : stems[static_cast<size_t>(s)];
        if (src.empty()) continue;

        const size_t n = std::min(max_frames, src.num_frames());
        const bool has_r = (src.right.size() >= n);
        const auto& ducks = duck_regions[static_cast<size_t>(s)];

        StereoEq3Band eq;
        eq.configure(static_cast<float>(sr), mx.eq);

        // Equal-power stereo balance/pan law (pan = 0 -> gain_l = 1.0, gain_r = 1.0)
        const float p = std::clamp(mx.pan, -1.0f, 1.0f);
        const float pan_l = (p <= 0.0f) ? 1.0f : std::cos(p * kHalfPi);
        const float pan_r = (p >= 0.0f) ? 1.0f : std::cos((-p) * kHalfPi);
        const float gain  = std::clamp(mx.gain, 0.0f, 2.5f);

        for (size_t i = 0; i < n; ++i) {
            float l = src.left[i];
            float r = has_r ? src.right[i] : l;
            if (!ducks.empty()) {
                const float dg = evaluate_duck_gain_at(ducks, static_cast<double>(i) * inv_sr);
                l *= dg;
                r *= dg;
            }
            if (mx.eq.enabled) {
                eq.process_sample(l, r);
            }
            mix.left[i]  += l * gain * pan_l;
            mix.right[i] += r * gain * pan_r;
        }
    }

    // Apply master pitch/speed if non-identity
    const float total_semi = master.transpose_semitones + master.fine_cents * 0.01f;
    if (std::abs(master.speed - 1.0f) > 1e-4f || std::abs(total_semi) > 1e-4f) {
        mix = pitch_time_process_stereo(mix, master.speed, total_semi, master.preserve_formants, 0.0f, 0.0f);
    }

    // Master gain + soft-clip brickwall limiter
    const float mg = std::clamp(master.master_gain, 0.0f, 2.0f);
    for (size_t i = 0; i < mix.num_frames(); ++i) {
        float l = mix.left[i] * mg;
        float r = mix.right[i] * mg;
        if (master.limiter_enabled) {
            l = soft_limit_sample(l);
            r = soft_limit_sample(r);
        } else {
            l = std::clamp(l, -1.0f, 1.0f);
            r = std::clamp(r, -1.0f, 1.0f);
        }
        mix.left[i]  = l;
        mix.right[i] = r;
    }

    return mix;
}

} // namespace stem
