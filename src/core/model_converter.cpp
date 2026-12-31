#include "core/model_converter.hpp"
#include "core/model_setup.hpp"
#include "core/models.hpp"
#include "gguf.h"

#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <cstring>
#include <fstream>
#include <limits>
#include <sstream>
#include <stdexcept>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace stem {

namespace {

constexpr double kPi = 3.14159265358979323846;
constexpr int    kQk = 32;

inline void check_cancel(const std::atomic<bool>* cancel_flag) {
    if (cancel_flag && cancel_flag->load(std::memory_order_acquire)) {
        throw PipelineCancelledException();
    }
}

std::string to_lower_copy(std::string s) {
    for (char& c : s) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    return s;
}

std::string to_upper_copy(std::string s) {
    for (char& c : s) c = static_cast<char>(std::toupper(static_cast<unsigned char>(c)));
    return s;
}

std::string strip_model_prefix(const std::string& key) {
    std::string k = key;
    if (k.rfind("model.", 0) == 0) k.erase(0, 6);
    if (k.rfind("module.", 0) == 0) k.erase(0, 7);
    return k;
}

uint64_t align_up_u64(uint64_t offset, uint64_t alignment) {
    if (alignment <= 1) return offset;
    const uint64_t rem = offset % alignment;
    return rem == 0 ? offset : offset + (alignment - rem);
}

void append_u32(std::vector<uint8_t>& out, uint32_t v) {
    const size_t pos = out.size();
    out.resize(pos + 4);
    std::memcpy(out.data() + pos, &v, 4);
}

void append_i32(std::vector<uint8_t>& out, int32_t v) {
    const size_t pos = out.size();
    out.resize(pos + 4);
    std::memcpy(out.data() + pos, &v, 4);
}

void append_u64(std::vector<uint8_t>& out, uint64_t v) {
    const size_t pos = out.size();
    out.resize(pos + 8);
    std::memcpy(out.data() + pos, &v, 8);
}

void append_f32(std::vector<uint8_t>& out, float v) {
    const size_t pos = out.size();
    out.resize(pos + 4);
    std::memcpy(out.data() + pos, &v, 4);
}

void append_str(std::vector<uint8_t>& out, const std::string& s) {
    append_u64(out, static_cast<uint64_t>(s.size()));
    out.insert(out.end(), s.begin(), s.end());
}

// ============================================================================
// Pure C++ FIPS 180-4 SHA-256 (zero external dependencies)
// ============================================================================

class Sha256 {
public:
    Sha256() { reset(); }

    void reset() {
        h_ = {0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au,
              0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u};
        buf_len_   = 0;
        total_len_ = 0;
    }

    void update(const uint8_t* data, size_t len) {
        total_len_ += len;
        size_t off = 0;
        if (buf_len_ > 0) {
            const size_t take = std::min(len, 64 - buf_len_);
            std::memcpy(buf_.data() + buf_len_, data, take);
            buf_len_ += take;
            off += take;
            if (buf_len_ == 64) {
                compress(buf_.data());
                buf_len_ = 0;
            }
        }
        while (off + 64 <= len) {
            compress(data + off);
            off += 64;
        }
        if (off < len) {
            buf_len_ = len - off;
            std::memcpy(buf_.data(), data + off, buf_len_);
        }
    }

    std::string final_hex() {
        const uint64_t bit_len = total_len_ * 8u;
        uint8_t pad[72]{};
        pad[0] = 0x80u;
        const size_t pad_len = (buf_len_ < 56) ? (56 - buf_len_) : (120 - buf_len_);
        update(pad, pad_len);
        uint8_t len_be[8]{};
        for (int i = 0; i < 8; ++i) {
            len_be[i] = static_cast<uint8_t>((bit_len >> (56 - 8 * i)) & 0xFFu);
        }
        update(len_be, 8);

        static constexpr char kHex[] = "0123456789abcdef";
        std::string hex;
        hex.reserve(64);
        for (uint32_t w : h_) {
            for (int shift = 28; shift >= 0; shift -= 4) {
                hex.push_back(kHex[(w >> shift) & 0xFu]);
            }
        }
        return hex;
    }

private:
    static inline uint32_t rotr(uint32_t x, uint32_t n) { return (x >> n) | (x << (32u - n)); }

    void compress(const uint8_t block[64]) {
        static constexpr uint32_t kK[64] = {
            0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u, 0x3956c25bu, 0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u,
            0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u, 0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u,
            0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu, 0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau,
            0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u, 0xc6e00bf3u, 0xd5a79147u, 0x06ca6351u, 0x14292967u,
            0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u, 0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u,
            0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u, 0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u,
            0x19a4c116u, 0x1e376c08u, 0x2748774cu, 0x34b0bcb5u, 0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu, 0x682e6ff3u,
            0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u, 0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u};

        uint32_t w[64];
        for (int i = 0; i < 16; ++i) {
            w[i] = (static_cast<uint32_t>(block[4 * i]) << 24) |
                   (static_cast<uint32_t>(block[4 * i + 1]) << 16) |
                   (static_cast<uint32_t>(block[4 * i + 2]) << 8) |
                   static_cast<uint32_t>(block[4 * i + 3]);
        }
        for (int i = 16; i < 64; ++i) {
            const uint32_t s0 = rotr(w[i - 15], 7) ^ rotr(w[i - 15], 18) ^ (w[i - 15] >> 3);
            const uint32_t s1 = rotr(w[i - 2], 17) ^ rotr(w[i - 2], 19) ^ (w[i - 2] >> 10);
            w[i]              = w[i - 16] + s0 + w[i - 7] + s1;
        }

        uint32_t a = h_[0], b = h_[1], c = h_[2], d = h_[3];
        uint32_t e = h_[4], f = h_[5], g = h_[6], h = h_[7];
        for (int i = 0; i < 64; ++i) {
            const uint32_t S1    = rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25);
            const uint32_t ch    = (e & f) ^ ((~e) & g);
            const uint32_t temp1 = h + S1 + ch + kK[i] + w[i];
            const uint32_t S0    = rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22);
            const uint32_t maj   = (a & b) ^ (a & c) ^ (b & c);
            const uint32_t temp2 = S0 + maj;

            h = g;
            g = f;
            f = e;
            e = d + temp1;
            d = c;
            c = b;
            b = a;
            a = temp1 + temp2;
        }
        h_[0] += a;
        h_[1] += b;
        h_[2] += c;
        h_[3] += d;
        h_[4] += e;
        h_[5] += f;
        h_[6] += g;
        h_[7] += h;
    }

    std::array<uint32_t, 8> h_{};
    std::array<uint8_t, 64> buf_{};
    size_t                  buf_len_   = 0;
    uint64_t                total_len_ = 0;
};

// ============================================================================
// Multi-Threaded Native C++ Tensor Quantizers (F16 / Q8_0 / Q4_0)
// ============================================================================

std::vector<uint8_t> quantize_f16_bytes(const float* src, size_t n) {
    std::vector<uint8_t> out(n * 2);
    auto* dst = reinterpret_cast<ggml_fp16_t*>(out.data());
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (n >= 16384)
#endif
    for (int64_t i = 0; i < static_cast<int64_t>(n); ++i) {
        dst[i] = ggml_fp32_to_fp16(src[i]);
    }
    return out;
}

std::vector<uint8_t> quantize_q8_0_bytes(const float* src, size_t n) {
    if (n % kQk != 0) {
        throw std::runtime_error("Q8_0 quantization requires element count divisible by 32");
    }
    const int64_t n_blocks = static_cast<int64_t>(n / kQk);
    std::vector<uint8_t> out(static_cast<size_t>(n_blocks) * 34);

#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (n_blocks >= 256)
#endif
    for (int64_t b = 0; b < n_blocks; ++b) {
        const float* x = src + b * kQk;
        float amax     = 0.0f;
        for (int j = 0; j < kQk; ++j) {
            const float ax = std::abs(x[j]);
            if (ax > amax) amax = ax;
        }
        const ggml_fp16_t d_h  = ggml_fp32_to_fp16(amax / 127.0f);
        const float       d    = ggml_fp16_to_fp32(d_h);
        const float       invd = (d > 0.0f) ? (1.0f / d) : 0.0f;

        uint8_t* dst = out.data() + static_cast<size_t>(b) * 34;
        std::memcpy(dst, &d_h, 2);
        auto* qs = reinterpret_cast<int8_t*>(dst + 2);
        for (int j = 0; j < kQk; ++j) {
            const long q = std::lround(x[j] * invd);
            qs[j]        = static_cast<int8_t>(std::clamp<long>(q, -128L, 127L));
        }
    }
    return out;
}

std::vector<uint8_t> quantize_q4_0_bytes(const float* src, size_t n) {
    if (n % kQk != 0) {
        throw std::runtime_error("Q4_0 quantization requires element count divisible by 32");
    }
    const int64_t n_blocks = static_cast<int64_t>(n / kQk);
    std::vector<uint8_t> out(static_cast<size_t>(n_blocks) * 18);

#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (n_blocks >= 256)
#endif
    for (int64_t b = 0; b < n_blocks; ++b) {
        const float* x   = src + b * kQk;
        float        max = 0.0f;
        float        absmax = 0.0f;
        for (int j = 0; j < kQk; ++j) {
            const float ax = std::abs(x[j]);
            if (ax > absmax) {
                absmax = ax;
                max    = x[j];
            }
        }
        const ggml_fp16_t d_h  = ggml_fp32_to_fp16(max / -8.0f);
        const float       d    = ggml_fp16_to_fp32(d_h);
        const float       invd = (d != 0.0f) ? (1.0f / d) : 0.0f;

        uint8_t* dst = out.data() + static_cast<size_t>(b) * 18;
        std::memcpy(dst, &d_h, 2);
        for (int j = 0; j < 16; ++j) {
            const int q0 = std::clamp(static_cast<int>(std::trunc(x[j] * invd + 8.5f)), 0, 15);
            const int q1 = std::clamp(static_cast<int>(std::trunc(x[j + 16] * invd + 8.5f)), 0, 15);
            dst[2 + j]   = static_cast<uint8_t>(q0 | (q1 << 4));
        }
    }
    return out;
}

// ============================================================================
// DSP Tables & RoPE Helpers (Bit-Accurate Parity with Vulkan Loaders)
// ============================================================================

std::vector<float> make_periodic_hann(int length) {
    std::vector<float> w(static_cast<size_t>(length), 0.0f);
    for (int n = 0; n < length; ++n) {
        w[static_cast<size_t>(n)] =
            static_cast<float>(0.5 - 0.5 * std::cos(2.0 * kPi * static_cast<double>(n) / static_cast<double>(length)));
    }
    return w;
}

double slaney_hz_to_mel(double f) {
    constexpr double f_sp        = 200.0 / 3.0;
    constexpr double min_log_hz  = 1000.0;
    constexpr double min_log_mel = min_log_hz / f_sp;
    const double     logstep     = std::log(6.4) / 27.0;
    return (f >= min_log_hz) ? (min_log_mel + std::log(std::max(f, 1e-12) / min_log_hz) / logstep) : (f / f_sp);
}

double slaney_mel_to_hz(double m) {
    constexpr double f_sp        = 200.0 / 3.0;
    constexpr double min_log_hz  = 1000.0;
    constexpr double min_log_mel = min_log_hz / f_sp;
    const double     logstep     = std::log(6.4) / 27.0;
    return (m >= min_log_mel) ? (min_log_hz * std::exp(logstep * (m - min_log_mel))) : (f_sp * m);
}

// Row-major [n_mels, n_fft/2 + 1]
std::vector<float> make_slaney_mel_fb(int sr, int n_fft, int n_mels, double fmin, double fmax) {
    const int n_freqs = n_fft / 2 + 1;
    const double mel_lo = slaney_hz_to_mel(fmin);
    const double mel_hi = slaney_hz_to_mel(fmax);

    std::vector<double> hz_pts(static_cast<size_t>(n_mels + 2), 0.0);
    for (int i = 0; i < n_mels + 2; ++i) {
        const double t = static_cast<double>(i) / static_cast<double>(n_mels + 1);
        hz_pts[static_cast<size_t>(i)] = slaney_mel_to_hz(mel_lo + t * (mel_hi - mel_lo));
    }

    std::vector<double> fft_freqs(static_cast<size_t>(n_freqs), 0.0);
    for (int j = 0; j < n_freqs; ++j) {
        fft_freqs[static_cast<size_t>(j)] = (static_cast<double>(sr) * 0.5) * static_cast<double>(j) / static_cast<double>(n_freqs - 1);
    }

    std::vector<float> w(static_cast<size_t>(n_mels) * static_cast<size_t>(n_freqs), 0.0f);
    for (int i = 0; i < n_mels; ++i) {
        const double f0    = hz_pts[static_cast<size_t>(i)];
        const double f1    = hz_pts[static_cast<size_t>(i + 1)];
        const double f2    = hz_pts[static_cast<size_t>(i + 2)];
        const double enorm = 2.0 / (f2 - f0);
        const double d0    = f1 - f0;
        const double d1    = f2 - f1;
        for (int j = 0; j < n_freqs; ++j) {
            const double ff = fft_freqs[static_cast<size_t>(j)];
            const double lo = (ff - f0) / d0;
            const double hi = (f2 - ff) / d1;
            const double v  = std::max(0.0, std::min(lo, hi)) * enorm;
            w[static_cast<size_t>(i) * static_cast<size_t>(n_freqs) + static_cast<size_t>(j)] = static_cast<float>(v);
        }
    }
    return w;
}

ggml_type choose_weight_type(const std::string& name, const std::vector<int64_t>& shape, ggml_type default_type) {
    int64_t numel = 1;
    for (int64_t d : shape) numel *= d;
    if (shape.size() <= 1 || numel < 256) return GGML_TYPE_F32;

    const std::string lower = to_lower_copy(name);
    static constexpr const char* kKeepF32Tokens[] = {
        "norm", "ln", "gn", "bn", "bias", "slot_scale", "slot_bias", "rope", "mel_fb", "window"};
    for (const char* tok : kKeepF32Tokens) {
        if (lower.find(tok) != std::string::npos) return GGML_TYPE_F32;
    }
    return default_type;
}

int deformer_pick_head_dim(int dim, int target_head_dim = 64) {
    int best_h    = 1;
    int best_diff = std::numeric_limits<int>::max();
    for (int h = 1; h <= dim; ++h) {
        if (dim % h != 0) continue;
        const int hd = dim / h;
        if (hd % 4 != 0) continue;
        const int diff = std::abs(hd - target_head_dim);
        if (diff < best_diff || (diff == best_diff && h > best_h)) {
            best_diff = diff;
            best_h    = h;
        }
    }
    return dim / best_h;
}

void make_deformer_fis_rope(
    int                 n_streams,
    int                 n_tokens,
    int                 head_dim,
    std::vector<float>& out_cos,
    std::vector<float>& out_sin) {
    const int axis_dim = head_dim / 2;
    const int half_ax  = axis_dim / 2;
    std::vector<double> inv_freq(static_cast<size_t>(half_ax), 0.0);
    for (int k = 0; k < half_ax; ++k) {
        inv_freq[static_cast<size_t>(k)] =
            1.0 / std::pow(10000.0, static_cast<double>(2 * k) / static_cast<double>(axis_dim));
    }

    const int n_rows = n_streams * n_tokens;
    out_cos.assign(static_cast<size_t>(n_rows) * static_cast<size_t>(head_dim), 0.0f);
    out_sin.assign(static_cast<size_t>(n_rows) * static_cast<size_t>(head_dim), 0.0f);

    for (int s = 0; s < n_streams; ++s) {
        for (int t = 0; t < n_tokens; ++t) {
            const int    row = s * n_tokens + t;
            const size_t off = static_cast<size_t>(row) * static_cast<size_t>(head_dim);
            for (int k = 0; k < half_ax; ++k) {
                const double a0 = static_cast<double>(row) * inv_freq[static_cast<size_t>(k)];
                const float  c0 = static_cast<float>(std::cos(a0));
                const float  s0 = static_cast<float>(std::sin(a0));
                out_cos[off + static_cast<size_t>(2 * k)]     = c0;
                out_cos[off + static_cast<size_t>(2 * k + 1)] = c0;
                out_sin[off + static_cast<size_t>(2 * k)]     = s0;
                out_sin[off + static_cast<size_t>(2 * k + 1)] = s0;

                const double a1 = static_cast<double>(t) * inv_freq[static_cast<size_t>(k)];
                const float  c1 = static_cast<float>(std::cos(a1));
                const float  s1 = static_cast<float>(std::sin(a1));
                out_cos[off + static_cast<size_t>(axis_dim + 2 * k)]     = c1;
                out_cos[off + static_cast<size_t>(axis_dim + 2 * k + 1)] = c1;
                out_sin[off + static_cast<size_t>(axis_dim + 2 * k)]     = s1;
                out_sin[off + static_cast<size_t>(axis_dim + 2 * k + 1)] = s1;
            }
        }
    }
}

struct RoformerBandTables {
    std::vector<int32_t> band_widths;
    std::vector<int32_t> freq_indices;
    std::vector<float>   inv_num_bands;
};

RoformerBandTables make_roformer_mel_band_tables(int sr = 44100, int n_fft = 2048, int n_bands = 60) {
    const int n_freqs = n_fft / 2 + 1;
    std::vector<float> w = make_slaney_mel_fb(sr, n_fft, n_bands, 0.0, static_cast<double>(sr) * 0.5);
    w[0] = 1.0f;
    w[static_cast<size_t>(n_bands - 1) * static_cast<size_t>(n_freqs) + static_cast<size_t>(n_freqs - 1)] = 1.0f;

    RoformerBandTables tbl;
    tbl.band_widths.assign(static_cast<size_t>(n_bands), 0);
    std::vector<int32_t> freq_count(static_cast<size_t>(n_freqs), 0);
    for (int b = 0; b < n_bands; ++b) {
        int cnt = 0;
        for (int j = 0; j < n_freqs; ++j) {
            if (w[static_cast<size_t>(b) * static_cast<size_t>(n_freqs) + static_cast<size_t>(j)] > 0.0f) {
                ++cnt;
                freq_count[static_cast<size_t>(j)] += 1;
                tbl.freq_indices.push_back(j);
            }
        }
        tbl.band_widths[static_cast<size_t>(b)] = cnt;
    }
    tbl.inv_num_bands.resize(static_cast<size_t>(n_freqs));
    for (int j = 0; j < n_freqs; ++j) {
        tbl.inv_num_bands[static_cast<size_t>(j)] = 1.0f / static_cast<float>(std::max(1, freq_count[static_cast<size_t>(j)]));
    }
    return tbl;
}

size_t dtype_elem_bytes(const std::string& dt) {
    if (dt == "f32" || dt == "i32") return 4;
    if (dt == "f16" || dt == "bf16" || dt == "i16") return 2;
    if (dt == "f64" || dt == "i64") return 8;
    if (dt == "i8" || dt == "u8" || dt == "bool") return 1;
    throw std::runtime_error("Unsupported unpacked tensor dtype: " + dt);
}

float decode_elem_to_f32(const uint8_t* p, const std::string& dt) {
    if (dt == "f32") {
        float v = 0.0f;
        std::memcpy(&v, p, 4);
        return v;
    }
    if (dt == "f16") {
        ggml_fp16_t h = 0;
        std::memcpy(&h, p, 2);
        return ggml_fp16_to_fp32(h);
    }
    if (dt == "bf16") {
        uint16_t h = 0;
        std::memcpy(&h, p, 2);
        const uint32_t bits = static_cast<uint32_t>(h) << 16;
        float v = 0.0f;
        std::memcpy(&v, &bits, 4);
        return v;
    }
    if (dt == "f64") {
        double v = 0.0;
        std::memcpy(&v, p, 8);
        return static_cast<float>(v);
    }
    if (dt == "i64") {
        int64_t v = 0;
        std::memcpy(&v, p, 8);
        return static_cast<float>(v);
    }
    if (dt == "i32") {
        int32_t v = 0;
        std::memcpy(&v, p, 4);
        return static_cast<float>(v);
    }
    if (dt == "i16") {
        int16_t v = 0;
        std::memcpy(&v, p, 2);
        return static_cast<float>(v);
    }
    if (dt == "i8") {
        return static_cast<float>(static_cast<int8_t>(p[0]));
    }
    if (dt == "u8") {
        return static_cast<float>(p[0]);
    }
    if (dt == "bool") {
        return p[0] != 0 ? 1.0f : 0.0f;
    }
    throw std::runtime_error("Unsupported unpacked tensor dtype: " + dt);
}

int json_int_or(const nlohmann::json& j, const char* key, int fallback) {
    if (!j.is_object() || !j.contains(key) || j[key].is_null()) return fallback;
    const auto& v = j[key];
    if (v.is_number_integer()) return v.get<int>();
    if (v.is_number_float()) return static_cast<int>(std::lround(v.get<double>()));
    if (v.is_boolean()) return v.get<bool>() ? 1 : 0;
    return fallback;
}

double json_double_or(const nlohmann::json& j, const char* key, double fallback) {
    if (!j.is_object() || !j.contains(key) || j[key].is_null()) return fallback;
    const auto& v = j[key];
    if (v.is_number()) return v.get<double>();
    return fallback;
}

std::vector<int> parse_csv_ints(const std::string& csv) {
    std::vector<int> out;
    std::stringstream ss(csv);
    std::string tok;
    while (std::getline(ss, tok, ',')) {
        if (!tok.empty()) out.push_back(std::stoi(tok));
    }
    return out;
}

void write_json_atomic(const std::filesystem::path& path, const nlohmann::json& j) {
    std::error_code ec;
    std::filesystem::create_directories(path.parent_path(), ec);
    const auto tmp = std::filesystem::path(path.string() + ".tmp");
    {
        std::ofstream ofs(tmp, std::ios::binary | std::ios::trunc);
        if (!ofs) throw std::runtime_error("Failed to open for writing: " + tmp.string());
        const std::string text = j.dump(2) + "\n";
        ofs.write(text.data(), static_cast<std::streamsize>(text.size()));
        if (!ofs.good()) throw std::runtime_error("Failed writing JSON file: " + tmp.string());
    }
    std::filesystem::rename(tmp, path, ec);
    if (ec) {
        std::filesystem::remove(path, ec);
        ec.clear();
        std::filesystem::rename(tmp, path, ec);
        if (ec) {
            std::filesystem::remove(tmp, ec);
            throw std::runtime_error("Failed replacing JSON file: " + path.string());
        }
    }
}

// Embedded canonical models catalog (mirrors root models_catalog.json)
constexpr const char* kDefaultModelsCatalogJson = R"STEM_CAT({
  "schema_version": 1,
  "models": [
    {
      "id": "beat_this",
      "manifest_role": "beat_tracker",
      "name": "CPJKU BeatThis!",
      "description": "Neural beat, downbeat & dynamic BPM tracker (required for tempo grid).",
      "license": "MIT (CPJKU BeatThis!)",
      "converter": "beat_this",
      "required": true,
      "default_quant": "f16",
      "supported_quants": ["f16"],
      "gguf_template": "beat-this-final0-{quant}.gguf",
      "approx_download_mib": 77,
      "approx_gguf_mib": { "f16": 39 },
      "files": [
        {
          "role": "checkpoint",
          "filename": "beat_this_final0.ckpt",
          "url": "https://cloud.cp.jku.at/index.php/s/7ik4RrBKTS273gp/download?path=%2F&files=final0.ckpt"
        }
      ]
    },
    {
      "id": "htdemucs",
      "manifest_role": "fast_separator",
      "name": "Meta HTDemucs 6-Stem",
      "description": "Fast 6-stem separator (Drums, Bass, Vocals, Guitar, Piano, Other).",
      "license": "MIT (Meta Research HTDemucs 6-Stem)",
      "converter": "htdemucs",
      "required": true,
      "default_quant": "f16",
      "supported_quants": ["f16"],
      "gguf_template": "htdemucs-6s-{quant}.gguf",
      "approx_download_mib": 52,
      "approx_gguf_mib": { "f16": 59 },
      "files": [
        {
          "role": "checkpoint",
          "filename": "htdemucs_6s.th",
          "url": "https://dl.fbaipublicfiles.com/demucs/hybrid_transformer/5c90dfd2-34c22ccb.th"
        }
      ]
    },
    {
      "id": "fission_small",
      "manifest_role": "fission_small",
      "name": "Meta Stem Fission v1-Small",
      "description": "Fast state-of-the-art 4-stem separator (Drums, Bass, Vocals, Other).",
      "license": "MIT (Meta FAIR Stem Fission + PupuM2D)",
      "converter": "stem_fission",
      "required": false,
      "default_quant": "q8_0",
      "supported_quants": ["q8_0", "q4_0"],
      "gguf_template": "stem-fission-v1-small-{quant}.gguf",
      "approx_download_mib": 1750,
      "approx_gguf_mib": { "q8_0": 454, "q4_0": 290 },
      "files": [
        {
          "role": "encoder",
          "filename": "stem-fission-v1-Small-encoder-da2aaa09.pt",
          "url": "https://huggingface.co/facebook/stem-fission/resolve/main/stem-fission-v1-Small-encoder-da2aaa09.pt"
        },
        {
          "role": "separator",
          "stems": "drums,bass,other,vocals",
          "filename": "stem-fission-v1-Small-separator-967e9642.pt",
          "url": "https://huggingface.co/facebook/stem-fission/resolve/main/stem-fission-v1-Small-separator-967e9642.pt"
        }
      ],
      "fission": {
        "variant": "v1-small",
        "residual": "",
        "extend_edges": 1,
        "enc": { "dim": 1024, "depth": 24, "heads": 16, "loudest_channel": 0 },
        "sep": {
          "stems": 4, "dim": 384, "heads": 6, "bands": 128,
          "spectral_dim": 128, "spectral_heads": 4, "feature_layers": 25,
          "refinement_passes": 0, "strides": "1,2,4,8,8,4,2,1",
          "conv_kernel": 9, "value_gain": 1, "band_bias": 0
        }
      }
    },
    {
      "id": "fission_dereverb",
      "manifest_role": "fission_dereverb",
      "name": "Meta Stem Fission De-Reverb",
      "description": "Removes room reverb from extracted vocals for a dry studio booth sound.",
      "license": "MIT (Meta FAIR Stem Fission + PupuM2D)",
      "converter": "stem_fission",
      "required": false,
      "default_quant": "q8_0",
      "supported_quants": ["q8_0", "q4_0"],
      "gguf_template": "stem-fission-dereverb-v1-large-{quant}.gguf",
      "approx_download_mib": 3480,
      "approx_gguf_mib": { "q8_0": 934, "q4_0": 570 },
      "files": [
        {
          "role": "encoder",
          "filename": "stem-fission-dereverb-v1-Large-encoder-1b0c2502.pt",
          "url": "https://huggingface.co/facebook/stem-fission/resolve/main/stem-fission-dereverb-v1-Large-encoder-1b0c2502.pt"
        },
        {
          "role": "separator",
          "stems": "vocals",
          "filename": "stem-fission-dereverb-v1-Large-separator-c089cc9b.pt",
          "url": "https://huggingface.co/facebook/stem-fission/resolve/main/stem-fission-dereverb-v1-Large-separator-c089cc9b.pt"
        }
      ],
      "fission": {
        "variant": "dereverb-v1-large",
        "residual": "reverb",
        "extend_edges": 0,
        "enc": { "dim": 1280, "depth": 32, "heads": 16, "loudest_channel": 1 },
        "sep": {
          "stems": 1, "dim": 512, "heads": 8, "bands": 256,
          "spectral_dim": 192, "spectral_heads": 8, "feature_layers": 33,
          "refinement_passes": 0, "strides": "1,1,1,1,1,1,1,1",
          "conv_kernel": 0, "value_gain": 1, "band_bias": 1
        }
      }
    },
    {
      "id": "roformer",
      "manifest_role": "karaoke_separator",
      "name": "Mel-Band RoFormer Vocals",
      "description": "Ultra-clean vocal & karaoke separator (2-stem or Hybrid + HTDemucs).",
      "license": "MIT (KimberleyJSN Mel-Band RoFormer)",
      "converter": "roformer",
      "required": false,
      "default_quant": "f16",
      "supported_quants": ["f16", "q8_0"],
      "gguf_template": "mel-band-roformer-vocal-{quant}.gguf",
      "approx_download_mib": 871,
      "approx_gguf_mib": { "f16": 436, "q8_0": 232 },
      "files": [
        {
          "role": "checkpoint",
          "filename": "MelBandRoformer.ckpt",
          "url": "https://huggingface.co/KimberleyJSN/melbandroformer/resolve/main/MelBandRoformer.ckpt"
        }
      ]
    },
    {
      "id": "deformer",
      "manifest_role": "separator",
      "name": "Meta/Sony DeFormer-S 12-Stem",
      "description": "Detailed 12-stem instrument splitter (Acoustic/Electric Guitar, Strings, Wind, etc.).",
      "license": "CC-BY-NC 4.0 (Meta/Sony DeFormer 12-Stem)",
      "converter": "deformer",
      "required": false,
      "default_quant": "f16",
      "supported_quants": ["f16"],
      "gguf_template": "deformer-s-{quant}.gguf",
      "approx_download_mib": 176,
      "approx_gguf_mib": { "f16": 91 },
      "files": [
        {
          "role": "checkpoint",
          "filename": "deformer_s.pt",
          "url": "https://huggingface.co/facebook/DeFormer/resolve/main/deformer_s.pt"
        }
      ]
    },
    {
      "id": "fission_large",
      "manifest_role": "fission_large",
      "name": "Meta Stem Fission v1-Large",
      "description": "Highest-quality 1B-param 4-stem separator (slow; best on discrete desktop GPUs).",
      "license": "MIT (Meta FAIR Stem Fission + PupuM2D)",
      "converter": "stem_fission",
      "required": false,
      "default_quant": "q8_0",
      "supported_quants": ["q8_0", "q4_0"],
      "gguf_template": "stem-fission-v1-large-{quant}.gguf",
      "approx_download_mib": 3950,
      "approx_gguf_mib": { "q8_0": 1072, "q4_0": 660 },
      "files": [
        {
          "role": "encoder",
          "filename": "stem-fission-v1-Large-encoder-8045edcd.pt",
          "url": "https://huggingface.co/facebook/stem-fission/resolve/main/stem-fission-v1-Large-encoder-8045edcd.pt"
        },
        {
          "role": "separator",
          "stems": "vocals",
          "filename": "stem-fission-v1-Large-vocals-9b7b98a7.pt",
          "url": "https://huggingface.co/facebook/stem-fission/resolve/main/stem-fission-v1-Large-vocals-9b7b98a7.pt"
        },
        {
          "role": "separator",
          "stems": "drums",
          "filename": "stem-fission-v1-Large-drums-d6cba0a7.pt",
          "url": "https://huggingface.co/facebook/stem-fission/resolve/main/stem-fission-v1-Large-drums-d6cba0a7.pt"
        },
        {
          "role": "separator",
          "stems": "bass",
          "filename": "stem-fission-v1-Large-bass-ebeedc44.pt",
          "url": "https://huggingface.co/facebook/stem-fission/resolve/main/stem-fission-v1-Large-bass-ebeedc44.pt"
        }
      ],
      "fission": {
        "variant": "v1-large",
        "residual": "other",
        "extend_edges": 1,
        "enc": { "dim": 1280, "depth": 32, "heads": 16, "loudest_channel": 0 },
        "sep": {
          "stems": 1, "dim": 512, "heads": 8, "bands": 256,
          "spectral_dim": 192, "spectral_heads": 8, "feature_layers": 33,
          "refinement_passes": 3, "strides": "1,1,1,1,1,1,1,1",
          "conv_kernel": 0, "value_gain": 0, "band_bias": 0
        }
      }
    }
  ]
})STEM_CAT";

} // namespace

// ============================================================================
// Model Catalog Helpers
// ============================================================================

std::string ModelCatalogEntry::gguf_filename_for_quant(const std::string& quant) const {
    const std::string q = to_lower_copy(quant.empty() ? default_quant : quant);
    std::string out     = gguf_template;
    const size_t pos    = out.find("{quant}");
    if (pos != std::string::npos) {
        out.replace(pos, 7, q);
    }
    return out;
}

int ModelCatalogEntry::approx_gguf_mib_for_quant(const std::string& quant) const {
    const std::string q = to_lower_copy(quant.empty() ? default_quant : quant);
    auto it             = approx_gguf_mib.find(q);
    if (it != approx_gguf_mib.end()) return it->second;
    if (!approx_gguf_mib.empty()) return approx_gguf_mib.begin()->second;
    return approx_download_mib;
}

bool ModelCatalogEntry::supports_quant(const std::string& quant) const {
    const std::string q = to_lower_copy(quant);
    for (const auto& sq : supported_quants) {
        if (to_lower_copy(sq) == q) return true;
    }
    return false;
}

const char* default_models_catalog_json() {
    return kDefaultModelsCatalogJson;
}

std::filesystem::path find_models_catalog_file(
    const std::filesystem::path& explicit_catalog,
    const std::filesystem::path& models_dir) {
    std::error_code ec;
    auto check = [&](const std::filesystem::path& p) -> std::filesystem::path {
        if (p.empty()) return {};
        if (std::filesystem::is_regular_file(p, ec) && !ec) {
            auto c = std::filesystem::weakly_canonical(p, ec);
            return !ec ? c : p;
        }
        return {};
    };

    if (!explicit_catalog.empty()) {
        return check(explicit_catalog);
    }
    if (!models_dir.empty()) {
        if (auto p = check(models_dir / "models_catalog.json"); !p.empty()) return p;
    }
    const auto exe_dir = current_executable_dir();
    if (!exe_dir.empty()) {
        if (auto p = check(exe_dir / "models_catalog.json"); !p.empty()) return p;
        if (exe_dir.has_parent_path()) {
            if (auto p = check(exe_dir.parent_path() / "models_catalog.json"); !p.empty()) return p;
        }
    }
    const auto cwd = std::filesystem::current_path(ec);
    if (!ec && !cwd.empty()) {
        if (auto p = check(cwd / "models_catalog.json"); !p.empty()) return p;
    }
    return {};
}

std::vector<ModelCatalogEntry> parse_model_catalog_json(const std::string& json_text) {
    const auto root = nlohmann::json::parse(json_text);
    if (!root.is_object() || !root.contains("models") || !root["models"].is_array()) {
        throw std::runtime_error("Invalid models_catalog.json: missing 'models' array");
    }

    std::vector<ModelCatalogEntry> out;
    for (const auto& jm : root["models"]) {
        ModelCatalogEntry e;
        e.id                  = jm.at("id").get<std::string>();
        e.manifest_role       = jm.value("manifest_role", e.id);
        e.name                = jm.value("name", e.id);
        e.description         = jm.value("description", "");
        e.license             = jm.value("license", "");
        e.converter           = jm.value("converter", "direct_gguf");
        e.required            = jm.value("required", false);
        e.default_quant       = to_lower_copy(jm.value("default_quant", std::string("f16")));
        e.gguf_template       = jm.value("gguf_template", e.id + "-{quant}.gguf");
        e.approx_download_mib = jm.value("approx_download_mib", 0);

        if (jm.contains("supported_quants") && jm["supported_quants"].is_array()) {
            for (const auto& q : jm["supported_quants"]) {
                e.supported_quants.push_back(to_lower_copy(q.get<std::string>()));
            }
        }
        if (e.supported_quants.empty()) {
            e.supported_quants.push_back(e.default_quant);
        }

        if (jm.contains("approx_gguf_mib") && jm["approx_gguf_mib"].is_object()) {
            for (auto it = jm["approx_gguf_mib"].begin(); it != jm["approx_gguf_mib"].end(); ++it) {
                e.approx_gguf_mib[to_lower_copy(it.key())] = it.value().get<int>();
            }
        }

        if (jm.contains("files") && jm["files"].is_array()) {
            for (const auto& jf : jm["files"]) {
                ModelFileSpec f;
                f.role     = jf.value("role", "checkpoint");
                f.stems    = jf.value("stems", "");
                f.filename = jf.at("filename").get<std::string>();
                f.url      = jf.at("url").get<std::string>();
                e.files.push_back(std::move(f));
            }
        }

        if (jm.contains("fission") && jm["fission"].is_object()) {
            const auto& jf          = jm["fission"];
            e.fission.variant       = jf.value("variant", "");
            e.fission.residual      = jf.value("residual", "");
            e.fission.extend_edges  = jf.value("extend_edges", 1);
            if (jf.contains("enc") && jf["enc"].is_object()) {
                const auto& je              = jf["enc"];
                e.fission.enc.dim             = je.value("dim", 1024);
                e.fission.enc.depth           = je.value("depth", 24);
                e.fission.enc.heads           = je.value("heads", 16);
                e.fission.enc.loudest_channel = je.value("loudest_channel", 0);
            }
            if (jf.contains("sep") && jf["sep"].is_object()) {
                const auto& js                  = jf["sep"];
                e.fission.sep.stems             = js.value("stems", 4);
                e.fission.sep.dim               = js.value("dim", 384);
                e.fission.sep.heads             = js.value("heads", 6);
                e.fission.sep.bands             = js.value("bands", 128);
                e.fission.sep.spectral_dim      = js.value("spectral_dim", 128);
                e.fission.sep.spectral_heads    = js.value("spectral_heads", 4);
                e.fission.sep.feature_layers    = js.value("feature_layers", 25);
                e.fission.sep.refinement_passes = js.value("refinement_passes", 0);
                e.fission.sep.strides           = js.value("strides", std::string("1,2,4,8,8,4,2,1"));
                e.fission.sep.conv_kernel       = js.value("conv_kernel", 9);
                e.fission.sep.value_gain        = js.value("value_gain", 1);
                e.fission.sep.band_bias         = js.value("band_bias", 0);
            }
        }
        out.push_back(std::move(e));
    }
    return out;
}

std::vector<ModelCatalogEntry> load_model_catalog(
    const std::filesystem::path& explicit_catalog,
    const std::filesystem::path& models_dir,
    std::filesystem::path*       loaded_from_out) {
    const auto found = find_models_catalog_file(explicit_catalog, models_dir);
    if (!found.empty()) {
        try {
            std::ifstream ifs(found, std::ios::binary);
            if (ifs) {
                std::ostringstream ss;
                ss << ifs.rdbuf();
                auto parsed = parse_model_catalog_json(ss.str());
                if (loaded_from_out) *loaded_from_out = found;
                return parsed;
            }
        } catch (...) {
            if (!explicit_catalog.empty()) throw;
        }
    }
    if (loaded_from_out) loaded_from_out->clear();
    return parse_model_catalog_json(kDefaultModelsCatalogJson);
}

ggml_type parse_quant_ggml_type(const std::string& quant) {
    const std::string q = to_lower_copy(quant);
    if (q == "f32" || q == "fp32") return GGML_TYPE_F32;
    if (q == "f16" || q == "fp16") return GGML_TYPE_F16;
    if (q == "q8_0" || q == "q8") return GGML_TYPE_Q8_0;
    if (q == "q4_0" || q == "q4") return GGML_TYPE_Q4_0;
    throw std::runtime_error("Unsupported quantization type: " + quant);
}

std::string quant_label_upper(const std::string& quant) {
    return to_upper_copy(quant);
}

std::string inspect_gguf_quant_label(const std::filesystem::path& gguf_path) {
    std::error_code ec;
    if (gguf_path.empty() || !std::filesystem::is_regular_file(gguf_path, ec) || ec) {
        return {};
    }

    gguf_init_params params{};
    params.no_alloc = true;
    params.ctx      = nullptr;
    gguf_context* ctx = gguf_init_from_file(gguf_path.string().c_str(), params);
    if (ctx) {
        bool has_q4 = false, has_q8 = false, has_f16 = false;
        const int64_t n = gguf_get_n_tensors(ctx);
        for (int64_t i = 0; i < n; ++i) {
            const ggml_type tp = gguf_get_tensor_type(ctx, i);
            if (tp == GGML_TYPE_Q4_0) has_q4 = true;
            else if (tp == GGML_TYPE_Q8_0) has_q8 = true;
            else if (tp == GGML_TYPE_F16) has_f16 = true;
        }
        gguf_free(ctx);
        if (has_q4) return "q4_0";
        if (has_q8) return "q8_0";
        if (has_f16) return "f16";
        return "f32";
    }

    // Fallback to filename suffix if header could not be parsed
    const std::string fn = to_lower_copy(gguf_path.filename().string());
    if (fn.find("-q4_0.") != std::string::npos) return "q4_0";
    if (fn.find("-q8_0.") != std::string::npos) return "q8_0";
    if (fn.find("-f16.") != std::string::npos) return "f16";
    return "f32";
}

std::string sha256_file_hex(const std::filesystem::path& path) {
    std::ifstream ifs(path, std::ios::binary);
    if (!ifs) {
        throw std::runtime_error("Failed opening file for SHA-256: " + path.string());
    }
    Sha256 sha;
    std::vector<uint8_t> buf(1024 * 1024);
    while (ifs) {
        ifs.read(reinterpret_cast<char*>(buf.data()), static_cast<std::streamsize>(buf.size()));
        const auto got = static_cast<size_t>(ifs.gcount());
        if (got > 0) sha.update(buf.data(), got);
    }
    return sha.final_hex();
}

// ============================================================================
// GgufFileWriter Implementation
// ============================================================================

GgufFileWriter::GgufFileWriter(const std::string& architecture, uint32_t alignment)
    : alignment_(alignment) {
    add_string("general.architecture", architecture);
    if (alignment_ != GGUF_DEFAULT_ALIGNMENT) {
        add_uint32("general.alignment", alignment_);
    }
}

void GgufFileWriter::add_string(const std::string& key, const std::string& value) {
    KvEntry e;
    e.key   = key;
    e.vtype = GGUF_TYPE_STRING;
    e.str   = value;
    kv_.push_back(std::move(e));
}

void GgufFileWriter::add_uint32(const std::string& key, uint32_t value) {
    KvEntry e;
    e.key   = key;
    e.vtype = GGUF_TYPE_UINT32;
    e.u32   = value;
    kv_.push_back(std::move(e));
}

void GgufFileWriter::add_int32(const std::string& key, int32_t value) {
    KvEntry e;
    e.key   = key;
    e.vtype = GGUF_TYPE_INT32;
    e.i32   = value;
    kv_.push_back(std::move(e));
}

void GgufFileWriter::add_float32(const std::string& key, float value) {
    KvEntry e;
    e.key   = key;
    e.vtype = GGUF_TYPE_FLOAT32;
    e.f32   = value;
    kv_.push_back(std::move(e));
}

void GgufFileWriter::add_bool(const std::string& key, bool value) {
    KvEntry e;
    e.key   = key;
    e.vtype = GGUF_TYPE_BOOL;
    e.b     = value;
    kv_.push_back(std::move(e));
}

void GgufFileWriter::add_string_array(const std::string& key, const std::vector<std::string>& values) {
    KvEntry e;
    e.key     = key;
    e.vtype   = GGUF_TYPE_ARRAY;
    e.str_arr = values;
    kv_.push_back(std::move(e));
}

void GgufFileWriter::add_tensor_f32(
    const std::string&          name,
    const std::vector<int64_t>& shape_row_major,
    const float*                data,
    ggml_type                   target_type) {
    if (name.size() >= 64) {
        throw std::runtime_error("GGUF tensor name exceeds 63 bytes: " + name);
    }
    if (shape_row_major.empty() || shape_row_major.size() > 4) {
        throw std::runtime_error("GGUF supports 1D..4D tensors, got rank " +
                                 std::to_string(shape_row_major.size()) + " for '" + name + "'");
    }

    size_t numel = 1;
    for (int64_t d : shape_row_major) {
        if (d < 0) throw std::runtime_error("Negative dimension in tensor: " + name);
        numel *= static_cast<size_t>(d);
    }

    ggml_type eff = target_type;
    if ((eff == GGML_TYPE_Q8_0 || eff == GGML_TYPE_Q4_0) &&
        (shape_row_major.size() < 2 || (shape_row_major.back() % kQk) != 0)) {
        eff = (shape_row_major.size() == 1) ? GGML_TYPE_F32 : GGML_TYPE_F16;
    }

    PendingTensor pt;
    pt.name            = name;
    pt.shape_row_major = shape_row_major;
    pt.type            = eff;

    if (eff == GGML_TYPE_F32) {
        pt.payload.resize(numel * sizeof(float));
        if (numel > 0) std::memcpy(pt.payload.data(), data, numel * sizeof(float));
    } else if (eff == GGML_TYPE_F16) {
        pt.payload = quantize_f16_bytes(data, numel);
    } else if (eff == GGML_TYPE_Q8_0) {
        pt.payload = quantize_q8_0_bytes(data, numel);
    } else if (eff == GGML_TYPE_Q4_0) {
        pt.payload = quantize_q4_0_bytes(data, numel);
    } else {
        throw std::runtime_error("Unsupported GgufFileWriter target type: " + std::to_string(static_cast<int>(eff)));
    }

    tensors_.push_back(std::move(pt));
}

void GgufFileWriter::write_file(const std::filesystem::path& output_path) const {
    std::error_code ec;
    if (output_path.has_parent_path()) {
        std::filesystem::create_directories(output_path.parent_path(), ec);
    }

    std::vector<uint8_t> header;
    header.reserve(64 * 1024);

    // Magic + Version + Tensor count + KV count
    header.insert(header.end(), {'G', 'G', 'U', 'F'});
    append_u32(header, GGUF_VERSION);
    append_u64(header, static_cast<uint64_t>(tensors_.size()));
    append_u64(header, static_cast<uint64_t>(kv_.size()));

    for (const auto& kv : kv_) {
        append_str(header, kv.key);
        append_u32(header, kv.vtype);
        switch (kv.vtype) {
            case GGUF_TYPE_UINT32: append_u32(header, kv.u32); break;
            case GGUF_TYPE_INT32: append_i32(header, kv.i32); break;
            case GGUF_TYPE_FLOAT32: append_f32(header, kv.f32); break;
            case GGUF_TYPE_BOOL: header.push_back(kv.b ? 1 : 0); break;
            case GGUF_TYPE_STRING: append_str(header, kv.str); break;
            case GGUF_TYPE_ARRAY:
                append_u32(header, GGUF_TYPE_STRING);
                append_u64(header, static_cast<uint64_t>(kv.str_arr.size()));
                for (const auto& item : kv.str_arr) append_str(header, item);
                break;
            default:
                throw std::runtime_error("Unsupported KV type in GgufFileWriter");
        }
    }

    uint64_t data_off = 0;
    std::vector<uint64_t> offsets;
    offsets.reserve(tensors_.size());
    for (const auto& t : tensors_) {
        data_off = align_up_u64(data_off, alignment_);
        offsets.push_back(data_off);
        data_off += static_cast<uint64_t>(t.payload.size());
    }

    for (size_t i = 0; i < tensors_.size(); ++i) {
        const auto& t = tensors_[i];
        append_str(header, t.name);
        append_u32(header, static_cast<uint32_t>(t.shape_row_major.size()));
        for (auto it = t.shape_row_major.rbegin(); it != t.shape_row_major.rend(); ++it) {
            append_u64(header, static_cast<uint64_t>(*it));
        }
        append_u32(header, static_cast<uint32_t>(t.type));
        append_u64(header, offsets[i]);
    }

    const uint64_t aligned_hdr = align_up_u64(static_cast<uint64_t>(header.size()), alignment_);
    header.resize(static_cast<size_t>(aligned_hdr), 0);

    const auto tmp_path = std::filesystem::path(output_path.string() + ".tmp");
    try {
        std::ofstream ofs(tmp_path, std::ios::binary | std::ios::trunc);
        if (!ofs) {
            throw std::runtime_error("Failed creating GGUF temp file: " + tmp_path.string());
        }
        ofs.write(reinterpret_cast<const char*>(header.data()), static_cast<std::streamsize>(header.size()));

        uint64_t pos = 0;
        std::vector<uint8_t> zeros(alignment_, 0);
        for (size_t i = 0; i < tensors_.size(); ++i) {
            const uint64_t target_off = offsets[i];
            if (target_off > pos) {
                const size_t pad = static_cast<size_t>(target_off - pos);
                if (pad > zeros.size()) zeros.assign(pad, 0);
                ofs.write(reinterpret_cast<const char*>(zeros.data()), static_cast<std::streamsize>(pad));
                pos = target_off;
            }
            const auto& pl = tensors_[i].payload;
            if (!pl.empty()) {
                ofs.write(reinterpret_cast<const char*>(pl.data()), static_cast<std::streamsize>(pl.size()));
                pos += static_cast<uint64_t>(pl.size());
            }
        }
        ofs.flush();
        if (!ofs.good()) {
            throw std::runtime_error("I/O error writing GGUF file: " + tmp_path.string());
        }
        ofs.close();

        std::filesystem::rename(tmp_path, output_path, ec);
        if (ec) {
            std::filesystem::remove(output_path, ec);
            ec.clear();
            std::filesystem::rename(tmp_path, output_path, ec);
            if (ec) {
                throw std::runtime_error("Failed finalizing GGUF file: " + output_path.string());
            }
        }
    } catch (...) {
        std::filesystem::remove(tmp_path, ec);
        throw;
    }
}

// ============================================================================
// UnpackedCheckpoint Implementation
// ============================================================================

UnpackedCheckpoint::UnpackedCheckpoint(const std::filesystem::path& unpack_dir)
    : dir_(unpack_dir) {
    const auto index_path = dir_ / "index.json";
    std::ifstream ifs(index_path, std::ios::binary);
    if (!ifs) {
        throw std::runtime_error("Missing unpacked checkpoint index: " + index_path.string());
    }
    const auto root = nlohmann::json::parse(ifs);
    if (root.contains("config") && root["config"].is_object()) config_ = root["config"];
    if (root.contains("kwargs") && root["kwargs"].is_object()) kwargs_ = root["kwargs"];

    if (!root.contains("tensors") || !root["tensors"].is_object()) {
        throw std::runtime_error("Invalid unpacked checkpoint index (missing 'tensors'): " + index_path.string());
    }
    for (auto it = root["tensors"].begin(); it != root["tensors"].end(); ++it) {
        const auto& jt = it.value();
        UnpackedTensorDesc desc;
        desc.storage_key = jt.at("storage").get<std::string>();
        desc.dtype       = jt.at("dtype").get<std::string>();
        desc.offset      = jt.value("offset", int64_t{0});
        if (jt.contains("shape") && jt["shape"].is_array()) {
            for (const auto& d : jt["shape"]) desc.shape.push_back(d.get<int64_t>());
        }
        if (jt.contains("stride") && jt["stride"].is_array()) {
            for (const auto& s : jt["stride"]) desc.stride.push_back(s.get<int64_t>());
        }
        tensors_.emplace(it.key(), std::move(desc));
    }
}

bool UnpackedCheckpoint::has_tensor(const std::string& key) const {
    return tensors_.find(key) != tensors_.end();
}

std::vector<std::string> UnpackedCheckpoint::sorted_keys() const {
    std::vector<std::string> keys;
    keys.reserve(tensors_.size());
    for (const auto& kv : tensors_) keys.push_back(kv.first);
    std::sort(keys.begin(), keys.end());
    return keys;
}

LoadedFloatTensor UnpackedCheckpoint::read_tensor_f32(const std::string& key) const {
    const auto it = tensors_.find(key);
    if (it == tensors_.end()) {
        throw std::runtime_error("Unpacked checkpoint missing tensor: '" + key + "'");
    }
    const auto& desc     = it->second;
    const size_t elem_sz = dtype_elem_bytes(desc.dtype);

    LoadedFloatTensor out;
    if (desc.shape.empty()) {
        out.shape = {1};
    } else {
        out.shape = desc.shape;
    }

    if (desc.offset < 0) {
        throw std::runtime_error("Negative storage offset for tensor: " + key);
    }
    size_t numel  = 1;
    bool has_zero = false;
    for (int64_t d : out.shape) {
        if (d < 0) throw std::runtime_error("Negative dimension in unpacked tensor: " + key);
        if (d == 0) has_zero = true;
        numel *= static_cast<size_t>(d);
    }
    if (has_zero) {
        return out;
    }

    const auto storage_path = dir_ / "data" / desc.storage_key;
    std::ifstream ifs(storage_path, std::ios::binary);
    if (!ifs) {
        throw std::runtime_error("Missing unpacked storage blob: " + storage_path.string());
    }

    // Check if standard row-major contiguous layout
    bool contiguous = true;
    if (!desc.shape.empty() && desc.stride.size() == desc.shape.size()) {
        int64_t expected = 1;
        for (int i = static_cast<int>(desc.shape.size()) - 1; i >= 0; --i) {
            if (desc.shape[static_cast<size_t>(i)] > 1 && desc.stride[static_cast<size_t>(i)] != expected) {
                contiguous = false;
                break;
            }
            expected *= desc.shape[static_cast<size_t>(i)];
        }
    }

    out.data.resize(numel);
    if (contiguous || desc.shape.empty()) {
        const size_t byte_off = static_cast<size_t>(desc.offset) * elem_sz;
        const size_t byte_len = numel * elem_sz;
        ifs.seekg(static_cast<std::streamoff>(byte_off), std::ios::beg);
        if (desc.dtype == "f32") {
            ifs.read(reinterpret_cast<char*>(out.data.data()), static_cast<std::streamsize>(byte_len));
            if (!ifs) throw std::runtime_error("Truncated storage read for tensor: " + key);
        } else {
            std::vector<uint8_t> raw(byte_len);
            ifs.read(reinterpret_cast<char*>(raw.data()), static_cast<std::streamsize>(byte_len));
            if (!ifs) throw std::runtime_error("Truncated storage read for tensor: " + key);
            for (size_t i = 0; i < numel; ++i) {
                out.data[i] = decode_elem_to_f32(raw.data() + i * elem_sz, desc.dtype);
            }
        }
    } else {
        // General strided read: compute element span [min_idx, max_idx]
        int64_t min_idx = desc.offset;
        int64_t max_idx = desc.offset;
        for (size_t d = 0; d < desc.shape.size(); ++d) {
            const int64_t span = (desc.shape[d] - 1) * desc.stride[d];
            if (span < 0) min_idx += span;
            else max_idx += span;
        }
        if (min_idx < 0 || max_idx < min_idx) {
            throw std::runtime_error("Invalid strided storage bounds for tensor: " + key);
        }
        const size_t span_elems = static_cast<size_t>(max_idx - min_idx + 1);
        std::vector<uint8_t> raw(span_elems * elem_sz);
        ifs.seekg(static_cast<std::streamoff>(static_cast<size_t>(min_idx) * elem_sz), std::ios::beg);
        ifs.read(reinterpret_cast<char*>(raw.data()), static_cast<std::streamsize>(raw.size()));
        if (!ifs) throw std::runtime_error("Truncated strided storage read for tensor: " + key);

        std::vector<int64_t> coord(desc.shape.size(), 0);
        for (size_t i = 0; i < numel; ++i) {
            int64_t elem_pos = desc.offset;
            for (size_t d = 0; d < desc.shape.size(); ++d) {
                elem_pos += coord[d] * desc.stride[d];
            }
            const size_t rel = static_cast<size_t>(elem_pos - min_idx);
            out.data[i]      = decode_elem_to_f32(raw.data() + rel * elem_sz, desc.dtype);

            for (int d = static_cast<int>(desc.shape.size()) - 1; d >= 0; --d) {
                coord[static_cast<size_t>(d)] += 1;
                if (coord[static_cast<size_t>(d)] < desc.shape[static_cast<size_t>(d)]) break;
                coord[static_cast<size_t>(d)] = 0;
            }
        }
    }

    // Collapse >4D tensors identically to _sanitize_state_dict
    if (out.shape.size() > 4) {
        int64_t lead = 1;
        for (size_t i = 0; i + 3 < out.shape.size(); ++i) lead *= out.shape[i];
        out.shape = {lead, out.shape[out.shape.size() - 3], out.shape[out.shape.size() - 2], out.shape[out.shape.size() - 1]};
    }
    return out;
}

// ============================================================================
// 1. BeatThis! Native C++ GGUF Converter
// ============================================================================

void convert_beat_this_unpacked(
    const std::filesystem::path&   unpack_dir,
    const std::filesystem::path&   output_gguf,
    ggml_type                      quant_type,
    const std::atomic<bool>*       cancel_flag,
    const ConvertProgressCallback& progress_cb) {
    check_cancel(cancel_flag);
    UnpackedCheckpoint ckpt(unpack_dir);
    if (ckpt.tensors().empty()) {
        throw std::runtime_error("BeatThis! checkpoint contains no tensors");
    }
    const auto& cfg = ckpt.config();

    GgufFileWriter writer("stem.beat_this");
    writer.add_string("general.name", "beat_this");
    writer.add_uint32("beat_this.sample_rate", 22050);
    writer.add_uint32("beat_this.n_fft", 1024);
    writer.add_uint32("beat_this.hop_length", 441);
    writer.add_uint32("beat_this.fps", 50);
    writer.add_uint32("beat_this.mel_bins", 128);

    const int transformer_dim = json_int_or(cfg, "transformer_dim", 512);
    const int n_heads         = json_int_or(cfg, "n_heads", 16);
    const int head_dim        = std::max(2, transformer_dim / std::max(1, n_heads));
    writer.add_uint32("beat_this.transformer_dim", static_cast<uint32_t>(transformer_dim));
    writer.add_uint32("beat_this.n_heads", static_cast<uint32_t>(n_heads));
    if (cfg.is_object() && !cfg.empty()) {
        writer.add_string("beat_this.config_json", cfg.dump());
    }

    const auto hann = make_periodic_hann(1024);
    writer.add_tensor_f32("dsp.hann_window", {1024}, hann.data(), GGML_TYPE_F32);
    const auto mel_fb = make_slaney_mel_fb(22050, 1024, 128, 30.0, 11000.0);
    writer.add_tensor_f32("dsp.slaney_mel_fb", {128, 513}, mel_fb.data(), GGML_TYPE_F32);

    constexpr int kMaxFrames = 30 * 50 + 16;
    const int half_hd        = head_dim / 2;
    std::vector<double> inv_freq(static_cast<size_t>(half_hd), 0.0);
    for (int k = 0; k < half_hd; ++k) {
        inv_freq[static_cast<size_t>(k)] =
            1.0 / std::pow(10000.0, static_cast<double>(2 * k) / static_cast<double>(head_dim));
    }
    std::vector<float> rope_cos(static_cast<size_t>(kMaxFrames) * static_cast<size_t>(half_hd));
    std::vector<float> rope_sin(static_cast<size_t>(kMaxFrames) * static_cast<size_t>(half_hd));
    for (int f = 0; f < kMaxFrames; ++f) {
        for (int k = 0; k < half_hd; ++k) {
            const double ang = static_cast<double>(f) * inv_freq[static_cast<size_t>(k)];
            rope_cos[static_cast<size_t>(f) * static_cast<size_t>(half_hd) + static_cast<size_t>(k)] = static_cast<float>(std::cos(ang));
            rope_sin[static_cast<size_t>(f) * static_cast<size_t>(half_hd) + static_cast<size_t>(k)] = static_cast<float>(std::sin(ang));
        }
    }
    writer.add_tensor_f32("rope.time_cos", {kMaxFrames, half_hd}, rope_cos.data(), GGML_TYPE_F32);
    writer.add_tensor_f32("rope.time_sin", {kMaxFrames, half_hd}, rope_sin.data(), GGML_TYPE_F32);

    // Sort by cleaned name for deterministic GGUF layout
    std::vector<std::pair<std::string, std::string>> entries;
    entries.reserve(ckpt.tensors().size());
    for (const auto& kv : ckpt.tensors()) {
        entries.emplace_back(strip_model_prefix(kv.first), kv.first);
    }
    std::sort(entries.begin(), entries.end());

    for (size_t i = 0; i < entries.size(); ++i) {
        check_cancel(cancel_flag);
        const auto& [clean_k, raw_k] = entries[i];
        auto t = ckpt.read_tensor_f32(raw_k);
        writer.add_tensor_f32(clean_k, t.shape, t.data.data(), choose_weight_type(clean_k, t.shape, quant_type));
        if (progress_cb && ((i + 1) % 32 == 0 || i + 1 == entries.size())) {
            progress_cb(0.85f * static_cast<float>(i + 1) / static_cast<float>(std::max<size_t>(1, entries.size())),
                        "Quantizing BeatThis! tensors (" + std::to_string(i + 1) + "/" + std::to_string(entries.size()) + ")");
        }
    }

    check_cancel(cancel_flag);
    if (progress_cb) progress_cb(0.92f, "Writing " + output_gguf.filename().string() + "...");
    writer.write_file(output_gguf);
    if (progress_cb) progress_cb(1.0f, "Wrote " + output_gguf.filename().string());
}

// ============================================================================
// 2. HTDemucs 6-Stem Native C++ GGUF Converter
// ============================================================================

void convert_htdemucs_unpacked(
    const std::filesystem::path&   unpack_dir,
    const std::filesystem::path&   output_gguf,
    ggml_type                      quant_type,
    const std::atomic<bool>*       cancel_flag,
    const ConvertProgressCallback& progress_cb) {
    check_cancel(cancel_flag);
    UnpackedCheckpoint ckpt(unpack_dir);
    if (ckpt.tensors().empty()) {
        throw std::runtime_error("HTDemucs checkpoint contains no tensors");
    }
    const auto& kw = ckpt.kwargs();

    const int    sr             = json_int_or(kw, "samplerate", 44100);
    const int    n_fft          = json_int_or(kw, "nfft", 4096);
    const int    hop            = n_fft / 4;
    const double segment_sec    = json_double_or(kw, "segment", 7.8);
    const int    seg_samples    = static_cast<int>(std::llround(segment_sec * static_cast<double>(sr)));
    const int    depth          = json_int_or(kw, "depth", 4);
    const int    channels       = json_int_or(kw, "channels", 48);
    const int    t_layers       = json_int_or(kw, "t_layers", 5);
    const int    t_heads        = json_int_or(kw, "t_heads", 8);
    const double t_max_period   = json_double_or(kw, "t_max_period", 10000.0);
    const double freq_emb_scale = json_double_or(kw, "freq_emb", 0.2);
    const double emb_scale      = json_double_or(kw, "emb_scale", 10.0);

    std::vector<std::string> sources = {"drums", "bass", "other", "vocals", "guitar", "piano"};
    if (kw.is_object() && kw.contains("sources") && kw["sources"].is_array()) {
        sources.clear();
        for (const auto& s : kw["sources"]) sources.push_back(s.get<std::string>());
    }

    GgufFileWriter writer("stem.htdemucs");
    writer.add_string("general.name", "HTDemucs-6Stem");
    writer.add_uint32("htdemucs.sample_rate", static_cast<uint32_t>(sr));
    writer.add_uint32("htdemucs.n_fft", static_cast<uint32_t>(n_fft));
    writer.add_uint32("htdemucs.hop_length", static_cast<uint32_t>(hop));
    writer.add_uint32("htdemucs.segment_samples", static_cast<uint32_t>(seg_samples));
    writer.add_uint32("htdemucs.depth", static_cast<uint32_t>(depth));
    writer.add_uint32("htdemucs.channels", static_cast<uint32_t>(channels));
    writer.add_uint32("htdemucs.t_layers", static_cast<uint32_t>(t_layers));
    writer.add_uint32("htdemucs.t_heads", static_cast<uint32_t>(t_heads));
    writer.add_uint32("htdemucs.n_sources", static_cast<uint32_t>(sources.size()));
    writer.add_float32("htdemucs.freq_emb_scale", static_cast<float>(freq_emb_scale));
    writer.add_string("htdemucs.sources_json", nlohmann::json(sources).dump());

    const auto hann = make_periodic_hann(n_fft);
    writer.add_tensor_f32("dsp.hann_window", {n_fft}, hann.data(), GGML_TYPE_F32);

    const int le_spec = (seg_samples + hop - 1) / hop;
    int fr_lat        = n_fft / 2;
    for (int d = 0; d < depth; ++d) fr_lat /= 4;
    const int d_model = channels * (1 << (depth - 1));
    int t_lat         = seg_samples;
    for (int d = 0; d < depth; ++d) t_lat = (t_lat + 3) / 4;

    // 2D sinusoidal positional embedding [le_spec * fr_lat, d_model]
    const int half_d = d_model / 2;
    std::vector<double> div_term(static_cast<size_t>(half_d / 2), 0.0);
    for (int k = 0; k < half_d / 2; ++k) {
        div_term[static_cast<size_t>(k)] =
            std::exp(static_cast<double>(2 * k) * -(std::log(t_max_period) / static_cast<double>(half_d)));
    }
    std::vector<float> pos_2d(static_cast<size_t>(le_spec) * static_cast<size_t>(fr_lat) * static_cast<size_t>(d_model), 0.0f);
    for (int t = 0; t < le_spec; ++t) {
        for (int f = 0; f < fr_lat; ++f) {
            float* row = pos_2d.data() + (static_cast<size_t>(t) * static_cast<size_t>(fr_lat) + static_cast<size_t>(f)) *
                                             static_cast<size_t>(d_model);
            for (int k = 0; k < half_d / 2; ++k) {
                const double aw            = static_cast<double>(t) * div_term[static_cast<size_t>(k)];
                row[2 * k]                 = static_cast<float>(std::sin(aw));
                row[2 * k + 1]             = static_cast<float>(std::cos(aw));
                const double ah            = static_cast<double>(f) * div_term[static_cast<size_t>(k)];
                row[half_d + 2 * k]        = static_cast<float>(std::sin(ah));
                row[half_d + 2 * k + 1]    = static_cast<float>(std::cos(ah));
            }
        }
    }
    writer.add_tensor_f32("pos_emb_2d", {static_cast<int64_t>(le_spec) * fr_lat, d_model}, pos_2d.data(), GGML_TYPE_F32);

    // 1D sinusoidal positional embedding [t_lat, d_model]
    std::vector<float> pos_1d(static_cast<size_t>(t_lat) * static_cast<size_t>(d_model), 0.0f);
    const double half_denom = static_cast<double>(std::max(1, half_d - 1));
    for (int t = 0; t < t_lat; ++t) {
        float* row = pos_1d.data() + static_cast<size_t>(t) * static_cast<size_t>(d_model);
        for (int k = 0; k < half_d; ++k) {
            const double phase = static_cast<double>(t) / std::pow(t_max_period, static_cast<double>(k) / half_denom);
            row[k]             = static_cast<float>(std::cos(phase));
            row[half_d + k]    = static_cast<float>(std::sin(phase));
        }
    }
    writer.add_tensor_f32("pos_emb_1d", {t_lat, d_model}, pos_1d.data(), GGML_TYPE_F32);

    auto ends_with = [](const std::string& s, const char* suf) {
        const size_t sl = std::strlen(suf);
        return s.size() >= sl && s.compare(s.size() - sl, sl, suf) == 0;
    };

    const auto keys = ckpt.sorted_keys();
    for (size_t i = 0; i < keys.size(); ++i) {
        check_cancel(cancel_flag);
        const std::string& k = keys[i];
        auto t = ckpt.read_tensor_f32(k);

        if (k == "freq_emb.embedding.weight") {
            if (t.shape.size() < 2) throw std::runtime_error("Invalid HTDemucs freq_emb shape");
            const int64_t n_rows = t.shape[0];
            const int64_t n_cols = t.shape[1];
            const float   scale  = static_cast<float>(emb_scale * freq_emb_scale);
            std::vector<float> scaled(static_cast<size_t>(n_cols) * static_cast<size_t>(n_rows));
            for (int64_t r = 0; r < n_rows; ++r) {
                for (int64_t c = 0; c < n_cols; ++c) {
                    scaled[static_cast<size_t>(c * n_rows + r)] = t.data[static_cast<size_t>(r * n_cols + c)] * scale;
                }
            }
            writer.add_tensor_f32("freq_emb.scaled", {n_cols, n_rows}, scaled.data(), GGML_TYPE_F32);
        } else if (ends_with(k, ".cross_attn.in_proj_weight")) {
            if (t.shape.size() < 2 || t.shape[0] <= d_model) {
                throw std::runtime_error("Invalid HTDemucs cross_attn weight shape for " + k);
            }
            const std::string base = k.substr(0, k.size() - std::strlen("in_proj_weight"));
            const int64_t cols     = t.shape[1];
            const size_t  q_elems  = static_cast<size_t>(d_model) * static_cast<size_t>(cols);
            writer.add_tensor_f32(base + "q_weight", {d_model, cols}, t.data.data(), quant_type);
            writer.add_tensor_f32(base + "kv_weight", {t.shape[0] - d_model, cols}, t.data.data() + q_elems, quant_type);
        } else if (ends_with(k, ".cross_attn.in_proj_bias")) {
            if (t.shape.empty() || t.shape[0] <= d_model) {
                throw std::runtime_error("Invalid HTDemucs cross_attn bias shape for " + k);
            }
            const std::string base = k.substr(0, k.size() - std::strlen("in_proj_bias"));
            writer.add_tensor_f32(base + "q_bias", {d_model}, t.data.data(), GGML_TYPE_F32);
            writer.add_tensor_f32(base + "kv_bias", {t.shape[0] - d_model}, t.data.data() + d_model, GGML_TYPE_F32);
        } else if (ends_with(k, ".conv_tr.weight")) {
            if (t.shape.size() == 4) t.shape.pop_back();
            if (t.shape.size() < 3) throw std::runtime_error("Invalid HTDemucs conv_tr shape for " + k);
            const int64_t cin  = t.shape[0];
            const int64_t cout = t.shape[1];
            const int64_t ks   = t.shape[2];
            if (ks != 8) {
                throw std::runtime_error("Unexpected HTDemucs conv_tr kernel size " + std::to_string(ks) + " for " + k);
            }
            std::vector<float> patch(static_cast<size_t>(ks * cout * cin));
            for (int64_t ci = 0; ci < cin; ++ci) {
                for (int64_t co = 0; co < cout; ++co) {
                    for (int64_t kk = 0; kk < ks; ++kk) {
                        patch[static_cast<size_t>((kk * cout + co) * cin + ci)] =
                            t.data[static_cast<size_t>((ci * cout + co) * ks + kk)];
                    }
                }
            }
            writer.add_tensor_f32(k + ".patch_mat", {ks * cout, cin}, patch.data(), quant_type);
        } else {
            ggml_type dt = GGML_TYPE_F32;
            if (t.shape.size() == 2 && (k.find("self_attn") != std::string::npos ||
                                        k.find("cross_attn") != std::string::npos ||
                                        k.find("linear1") != std::string::npos ||
                                        k.find("linear2") != std::string::npos)) {
                dt = quant_type;
            } else if (t.shape.size() >= 3) {
                dt = quant_type;
            }
            writer.add_tensor_f32(k, t.shape, t.data.data(), dt);
        }

        if (progress_cb && ((i + 1) % 32 == 0 || i + 1 == keys.size())) {
            progress_cb(0.85f * static_cast<float>(i + 1) / static_cast<float>(std::max<size_t>(1, keys.size())),
                        "Quantizing HTDemucs tensors (" + std::to_string(i + 1) + "/" + std::to_string(keys.size()) + ")");
        }
    }

    check_cancel(cancel_flag);
    if (progress_cb) progress_cb(0.92f, "Writing " + output_gguf.filename().string() + "...");
    writer.write_file(output_gguf);
    if (progress_cb) progress_cb(1.0f, "Wrote " + output_gguf.filename().string());
}

// ============================================================================
// 3. DeFormer 12-Stem Native C++ GGUF Converter
// ============================================================================

void convert_deformer_unpacked(
    const std::filesystem::path&   unpack_dir,
    const std::filesystem::path&   output_gguf,
    ggml_type                      quant_type,
    const std::atomic<bool>*       cancel_flag,
    const ConvertProgressCallback& progress_cb) {
    check_cancel(cancel_flag);
    UnpackedCheckpoint ckpt(unpack_dir);
    if (ckpt.tensors().empty()) {
        throw std::runtime_error("DeFormer checkpoint contains no tensors");
    }
    const auto& cfg = ckpt.config();

    const int sr          = json_int_or(cfg, "sample_rate", 44100);
    const int seg_samples = json_int_or(cfg, "segment_samples", 4 * sr);
    const int n_fft       = json_int_or(cfg, "nfft", 4096);
    const int hop_length  = json_int_or(cfg, "hop_size", 1024);

    static const std::vector<std::string> kStemSlugs = {
        "drums", "bass", "vocals", "piano", "ac_guitar", "e_guitar",
        "wind", "pitched_perc", "keys", "sitar", "sfx", "strings"};

    GgufFileWriter writer("stem.deformer");
    writer.add_string("general.name", "DeFormer-12Stem");
    writer.add_uint32("deformer.sample_rate", static_cast<uint32_t>(sr));
    writer.add_uint32("deformer.n_fft", static_cast<uint32_t>(n_fft));
    writer.add_uint32("deformer.hop_length", static_cast<uint32_t>(hop_length));
    writer.add_uint32("deformer.window_samples", static_cast<uint32_t>(seg_samples));
    writer.add_uint32("deformer.num_stems", 12);
    writer.add_string_array("deformer.stems", kStemSlugs);
    if (cfg.is_object() && !cfg.empty()) {
        writer.add_string("deformer.config_json", cfg.dump());
    }

    std::vector<float> rect(static_cast<size_t>(n_fft), 1.0f);
    writer.add_tensor_f32("dsp.rect_window", {n_fft}, rect.data(), GGML_TYPE_F32);
    auto ola = make_periodic_hann(seg_samples);
    for (float& v : ola) v = std::max(v, 1e-2f);
    writer.add_tensor_f32("dsp.ola_hann_window", {seg_samples}, ola.data(), GGML_TYPE_F32);

    int stft_pad = hop_length - (seg_samples % hop_length);
    if (((seg_samples + stft_pad) / hop_length) % 2 == 0) {
        stft_pad += hop_length;
    }
    const int n_time = (seg_samples + stft_pad) / hop_length + 1;
    int       n_freq = n_fft / 2 + 1;

    std::vector<int>    dims    = {4, 128, 256, 512};
    std::vector<double> ratios  = {0.175, 0.392, 0.433};
    std::vector<int>    strides = {1, 4, 16};
    std::vector<int>    kernels = {3, 4, 16};
    if (cfg.is_object()) {
        if (cfg.contains("dims") && cfg["dims"].is_array()) {
            dims.clear();
            for (const auto& v : cfg["dims"]) dims.push_back(v.get<int>());
        }
        if (cfg.contains("band_ratios") && cfg["band_ratios"].is_array()) {
            ratios.clear();
            for (const auto& v : cfg["band_ratios"]) ratios.push_back(v.get<double>());
        }
        if (cfg.contains("band_strides") && cfg["band_strides"].is_array()) {
            strides.clear();
            for (const auto& v : cfg["band_strides"]) strides.push_back(v.get<int>());
        }
        if (cfg.contains("band_kernels") && cfg["band_kernels"].is_array()) {
            kernels.clear();
            for (const auto& v : cfg["band_kernels"]) kernels.push_back(v.get<int>());
        }
    }

    if (ratios.size() < 2 || strides.size() < 3 || kernels.size() < 3) {
        throw std::runtime_error("Invalid DeFormer band configuration arrays");
    }
    for (size_t lvl = 0; lvl + 1 < dims.size(); ++lvl) {
        const int low_end   = static_cast<int>(std::ceil(static_cast<double>(n_freq) * ratios[0]));
        const int mid_end   = static_cast<int>(std::ceil(static_cast<double>(n_freq) * (ratios[0] + ratios[1])));
        const int bsizes[3] = {low_end, mid_end - low_end, n_freq - mid_end};
        int       next_f    = 0;
        for (int b = 0; b < 3; ++b) {
            const int nb  = bsizes[b];
            const int st  = std::max(1, strides[static_cast<size_t>(b)]);
            const int kr  = kernels[static_cast<size_t>(b)];
            const int tot = (st == 1) ? (kr - 1) : ((st - (nb % st)) % st);
            next_f += (nb + tot - kr) / st + 1;
        }
        n_freq = next_f;
    }

    const int slot_width = json_int_or(cfg, "slot_width", 512);
    const int demix_hd   = deformer_pick_head_dim(slot_width);

    std::vector<float> t_cos, t_sin, f_cos, f_sin;
    make_deformer_fis_rope(12, n_time, demix_hd, t_cos, t_sin);
    make_deformer_fis_rope(12, n_freq, demix_hd, f_cos, f_sin);

    writer.add_uint32("deformer.latent_freq", static_cast<uint32_t>(n_freq));
    writer.add_uint32("deformer.latent_time", static_cast<uint32_t>(n_time));
    writer.add_uint32("deformer.stft_padding", static_cast<uint32_t>(stft_pad));
    writer.add_tensor_f32("rope.demix_time_cos", {12 * n_time, demix_hd}, t_cos.data(), GGML_TYPE_F32);
    writer.add_tensor_f32("rope.demix_time_sin", {12 * n_time, demix_hd}, t_sin.data(), GGML_TYPE_F32);
    writer.add_tensor_f32("rope.demix_freq_cos", {12 * n_freq, demix_hd}, f_cos.data(), GGML_TYPE_F32);
    writer.add_tensor_f32("rope.demix_freq_sin", {12 * n_freq, demix_hd}, f_sin.data(), GGML_TYPE_F32);

    int lvl_idx = 0;
    for (int di = static_cast<int>(dims.size()) - 1; di >= 1; --di, ++lvl_idx) {
        const int fus_hd = deformer_pick_head_dim(dims[static_cast<size_t>(di)]);
        std::vector<float> fc, fs;
        make_deformer_fis_rope(2, n_time, fus_hd, fc, fs);
        writer.add_tensor_f32("rope.fusion." + std::to_string(lvl_idx) + ".cos", {2 * n_time, fus_hd}, fc.data(), GGML_TYPE_F32);
        writer.add_tensor_f32("rope.fusion." + std::to_string(lvl_idx) + ".sin", {2 * n_time, fus_hd}, fs.data(), GGML_TYPE_F32);
    }

    std::vector<std::pair<std::string, std::string>> entries;
    entries.reserve(ckpt.tensors().size());
    for (const auto& kv : ckpt.tensors()) {
        entries.emplace_back(strip_model_prefix(kv.first), kv.first);
    }
    std::sort(entries.begin(), entries.end());

    for (size_t i = 0; i < entries.size(); ++i) {
        check_cancel(cancel_flag);
        const auto& [clean_k, raw_k] = entries[i];
        auto t = ckpt.read_tensor_f32(raw_k);
        writer.add_tensor_f32(clean_k, t.shape, t.data.data(), choose_weight_type(clean_k, t.shape, quant_type));
        if (progress_cb && ((i + 1) % 32 == 0 || i + 1 == entries.size())) {
            progress_cb(0.85f * static_cast<float>(i + 1) / static_cast<float>(std::max<size_t>(1, entries.size())),
                        "Quantizing DeFormer tensors (" + std::to_string(i + 1) + "/" + std::to_string(entries.size()) + ")");
        }
    }

    check_cancel(cancel_flag);
    if (progress_cb) progress_cb(0.92f, "Writing " + output_gguf.filename().string() + "...");
    writer.write_file(output_gguf);
    if (progress_cb) progress_cb(1.0f, "Wrote " + output_gguf.filename().string());
}

// ============================================================================
// 4. Mel-Band RoFormer Vocals Native C++ GGUF Converter
// ============================================================================

void convert_roformer_unpacked(
    const std::filesystem::path&   unpack_dir,
    const std::filesystem::path&   output_gguf,
    ggml_type                      quant_type,
    const std::atomic<bool>*       cancel_flag,
    const ConvertProgressCallback& progress_cb) {
    check_cancel(cancel_flag);
    UnpackedCheckpoint ckpt(unpack_dir);

    auto read_rf = [&](const std::string& key) -> LoadedFloatTensor {
        if (ckpt.has_tensor(key)) return ckpt.read_tensor_f32(key);
        if (ckpt.has_tensor("module." + key)) return ckpt.read_tensor_f32("module." + key);
        if (ckpt.has_tensor("model." + key)) return ckpt.read_tensor_f32("model." + key);
        if (ckpt.has_tensor("model.module." + key)) return ckpt.read_tensor_f32("model.module." + key);
        throw std::runtime_error("RoFormer checkpoint missing expected tensor: " + key);
    };

    constexpr int sr = 44100, n_fft = 2048, hop = 441, chunk_samples = 352800;
    constexpr int dim = 384, depth = 6, n_bands = 60, heads = 8, dim_head = 64;

    const auto tbl = make_roformer_mel_band_tables(sr, n_fft, n_bands);
    for (int b = 0; b < n_bands; ++b) {
        const auto g   = read_rf("band_split.to_features." + std::to_string(b) + ".0.gamma");
        const int  exp = 4 * tbl.band_widths[static_cast<size_t>(b)];
        if (g.shape.empty() || g.shape[0] != exp) {
            throw std::runtime_error("RoFormer band " + std::to_string(b) + " dim mismatch");
        }
    }

    GgufFileWriter writer("stem.roformer");
    writer.add_string("general.name", "MelBandRoFormer-Vocals-KJ");
    writer.add_uint32("roformer.sample_rate", sr);
    writer.add_uint32("roformer.n_fft", n_fft);
    writer.add_uint32("roformer.hop_length", hop);
    writer.add_uint32("roformer.win_length", n_fft);
    writer.add_uint32("roformer.chunk_samples", chunk_samples);
    writer.add_uint32("roformer.dim", dim);
    writer.add_uint32("roformer.depth", depth);
    writer.add_uint32("roformer.num_bands", n_bands);
    writer.add_uint32("roformer.heads", heads);
    writer.add_uint32("roformer.dim_head", dim_head);
    writer.add_uint32("roformer.zero_dc", 1);

    const auto hann = make_periodic_hann(n_fft);
    writer.add_tensor_f32("dsp.hann_window", {n_fft}, hann.data(), GGML_TYPE_F32);
    std::vector<float> bw_f(tbl.band_widths.begin(), tbl.band_widths.end());
    std::vector<float> fi_f(tbl.freq_indices.begin(), tbl.freq_indices.end());
    writer.add_tensor_f32("roformer.band_widths", {static_cast<int64_t>(bw_f.size())}, bw_f.data(), GGML_TYPE_F32);
    writer.add_tensor_f32("roformer.freq_indices", {static_cast<int64_t>(fi_f.size())}, fi_f.data(), GGML_TYPE_F32);
    writer.add_tensor_f32("roformer.inv_num_bands", {static_cast<int64_t>(tbl.inv_num_bands.size())}, tbl.inv_num_bands.data(), GGML_TYPE_F32);

    const ggml_type bs_w_type = (quant_type == GGML_TYPE_F16) ? GGML_TYPE_F16 : GGML_TYPE_F32;
    for (int b = 0; b < n_bands; ++b) {
        check_cancel(cancel_flag);
        const std::string bs = std::to_string(b);
        auto norm            = read_rf("band_split.to_features." + bs + ".0.gamma");
        auto w               = read_rf("band_split.to_features." + bs + ".1.weight");
        auto bias            = read_rf("band_split.to_features." + bs + ".1.bias");
        writer.add_tensor_f32("bs." + bs + ".norm", norm.shape, norm.data.data(), GGML_TYPE_F32);
        writer.add_tensor_f32("bs." + bs + ".w", w.shape, w.data.data(), bs_w_type);
        writer.add_tensor_f32("bs." + bs + ".b", bias.shape, bias.data.data(), GGML_TYPE_F32);
    }
    if (progress_cb) progress_cb(0.15f, "Quantizing RoFormer transformer blocks...");

    for (int i = 0; i < depth; ++i) {
        for (int ax = 0; ax < 2; ++ax) {
            check_cancel(cancel_flag);
            const std::string sp = "layers." + std::to_string(i) + "." + std::to_string(ax);
            const std::string dp = "blk." + std::to_string(i) + (ax == 0 ? ".t" : ".f");
            auto add             = [&](const std::string& dst, const std::string& src, ggml_type tp) {
                auto t = read_rf(src);
                writer.add_tensor_f32(dst, t.shape, t.data.data(), tp);
            };
            add(dp + ".attn_norm", sp + ".layers.0.0.norm.gamma", GGML_TYPE_F32);
            add(dp + ".qkv.w", sp + ".layers.0.0.to_qkv.weight", quant_type);
            add(dp + ".gates.w", sp + ".layers.0.0.to_gates.weight", GGML_TYPE_F32);
            add(dp + ".gates.b", sp + ".layers.0.0.to_gates.bias", GGML_TYPE_F32);
            add(dp + ".out.w", sp + ".layers.0.0.to_out.0.weight", quant_type);
            add(dp + ".ff_norm", sp + ".layers.0.1.net.0.gamma", GGML_TYPE_F32);
            add(dp + ".ff_up.w", sp + ".layers.0.1.net.1.weight", quant_type);
            add(dp + ".ff_up.b", sp + ".layers.0.1.net.1.bias", GGML_TYPE_F32);
            add(dp + ".ff_dn.w", sp + ".layers.0.1.net.4.weight", quant_type);
            add(dp + ".ff_dn.b", sp + ".layers.0.1.net.4.bias", GGML_TYPE_F32);
            add(dp + ".out_norm", sp + ".norm.gamma", GGML_TYPE_F32);
        }
        if (progress_cb) {
            progress_cb(0.15f + 0.50f * static_cast<float>(i + 1) / static_cast<float>(depth),
                        "Quantizing RoFormer layer " + std::to_string(i + 1) + "/" + std::to_string(depth));
        }
    }

    // Stack mask.fc1 & mask.fc2 across 60 bands
    std::vector<float> fc1_w, fc1_b, fc2_w, fc2_b;
    std::vector<int64_t> fc1_w_s, fc1_b_s, fc2_w_s, fc2_b_s;
    for (int b = 0; b < n_bands; ++b) {
        check_cancel(cancel_flag);
        const std::string p = "mask_estimators.0.to_freqs." + std::to_string(b) + ".0.";
        auto w1 = read_rf(p + "0.weight");
        auto b1 = read_rf(p + "0.bias");
        auto w2 = read_rf(p + "2.weight");
        auto b2 = read_rf(p + "2.bias");
        if (w1.shape.size() < 2 || b1.shape.empty() || w2.shape.size() < 2 || b2.shape.empty()) {
            throw std::runtime_error("Invalid RoFormer mask MLP tensor shape for band " + std::to_string(b));
        }
        if (b == 0) {
            fc1_w_s = {n_bands, w1.shape[0], w1.shape[1]};
            fc1_b_s = {n_bands, 1, b1.shape[0]};
            fc2_w_s = {n_bands, w2.shape[0], w2.shape[1]};
            fc2_b_s = {n_bands, 1, b2.shape[0]};
            fc1_w.reserve(static_cast<size_t>(n_bands) * w1.data.size());
            fc1_b.reserve(static_cast<size_t>(n_bands) * b1.data.size());
            fc2_w.reserve(static_cast<size_t>(n_bands) * w2.data.size());
            fc2_b.reserve(static_cast<size_t>(n_bands) * b2.data.size());
        } else if (w1.shape[0] != fc1_w_s[1] || w1.shape[1] != fc1_w_s[2] ||
                   b1.shape[0] != fc1_b_s[2] || w2.shape[0] != fc2_w_s[1] ||
                   w2.shape[1] != fc2_w_s[2] || b2.shape[0] != fc2_b_s[2]) {
            throw std::runtime_error("Inconsistent RoFormer mask MLP shape across bands");
        }
        fc1_w.insert(fc1_w.end(), w1.data.begin(), w1.data.end());
        fc1_b.insert(fc1_b.end(), b1.data.begin(), b1.data.end());
        fc2_w.insert(fc2_w.end(), w2.data.begin(), w2.data.end());
        fc2_b.insert(fc2_b.end(), b2.data.begin(), b2.data.end());
    }
    writer.add_tensor_f32("mask.fc1.w", fc1_w_s, fc1_w.data(), quant_type);
    writer.add_tensor_f32("mask.fc1.b", fc1_b_s, fc1_b.data(), GGML_TYPE_F32);
    writer.add_tensor_f32("mask.fc2.w", fc2_w_s, fc2_w.data(), quant_type);
    writer.add_tensor_f32("mask.fc2.b", fc2_b_s, fc2_b.data(), GGML_TYPE_F32);
    fc1_w.clear(); fc1_w.shrink_to_fit();
    fc2_w.clear(); fc2_w.shrink_to_fit();

    for (int b = 0; b < n_bands; ++b) {
        check_cancel(cancel_flag);
        const std::string bs = std::to_string(b);
        auto w = read_rf("mask_estimators.0.to_freqs." + bs + ".0.4.weight");
        auto bi = read_rf("mask_estimators.0.to_freqs." + bs + ".0.4.bias");
        writer.add_tensor_f32("mask.out." + bs + ".w", w.shape, w.data.data(), quant_type);
        writer.add_tensor_f32("mask.out." + bs + ".b", bi.shape, bi.data.data(), GGML_TYPE_F32);
    }

    check_cancel(cancel_flag);
    if (progress_cb) progress_cb(0.92f, "Writing " + output_gguf.filename().string() + "...");
    writer.write_file(output_gguf);
    if (progress_cb) progress_cb(1.0f, "Wrote " + output_gguf.filename().string());
}

// ============================================================================
// 5. Meta Stem Fission Native C++ GGUF Converter (Small / Large / De-Reverb)
// ============================================================================

void convert_stem_fission_unpacked(
    const ModelCatalogEntry&                                     entry,
    const std::function<std::filesystem::path(size_t file_idx)>& acquire_unpack_dir,
    const std::function<void(size_t file_idx)>&                  release_unpack_dir,
    const std::filesystem::path&                                 output_gguf,
    ggml_type                                                    quant_type,
    const std::atomic<bool>*                                     cancel_flag,
    const ConvertProgressCallback&                               progress_cb) {
    check_cancel(cancel_flag);
    const auto& fm  = entry.fission;
    const auto& enc = fm.enc;
    const auto& sep = fm.sep;

    std::vector<size_t>      sep_file_indices;
    std::vector<std::string> sep_stems_list;
    size_t                   enc_file_idx = 0;
    bool                     found_enc    = false;
    for (size_t i = 0; i < entry.files.size(); ++i) {
        if (entry.files[i].role == "encoder") {
            enc_file_idx = i;
            found_enc    = true;
        } else if (entry.files[i].role == "separator") {
            sep_file_indices.push_back(i);
            sep_stems_list.push_back(entry.files[i].stems);
        }
    }
    if (!found_enc || sep_file_indices.empty()) {
        throw std::runtime_error("Invalid Stem Fission catalog entry: missing encoder or separator files");
    }

    const auto strides   = parse_csv_ints(sep.strides);
    const int  n_layers  = static_cast<int>(strides.size());
    int        max_st    = 1;
    for (int s : strides) max_st = std::max(max_st, s);
    const int  n_levels  = (max_st > 1) ? static_cast<int>(std::lround(std::log2(static_cast<double>(max_st)))) : 0;
    const bool has_conv  = sep.conv_kernel > 0;
    const bool has_vgain = sep.value_gain != 0;
    const bool has_bbias = sep.band_bias != 0;
    const int  n_passes  = sep.refinement_passes;

    GgufFileWriter writer("stem_fission");
    writer.add_string("general.name", "Meta Stem Fission " + fm.variant);
    writer.add_string("general.license", "MIT");
    writer.add_string("fission.variant", fm.variant);
    writer.add_uint32("fission.sample_rate", 44100);
    writer.add_uint32("fission.n_fft", 2048);
    writer.add_uint32("fission.hop_length", 441);
    writer.add_uint32("fission.chunk_samples", 8 * 44100);

    writer.add_uint32("fission.enc.sample_rate", 24000);
    writer.add_uint32("fission.enc.n_fft", 1024);
    writer.add_uint32("fission.enc.hop_length", 240);
    writer.add_uint32("fission.enc.n_mels", 128);
    writer.add_uint32("fission.enc.dim", static_cast<uint32_t>(enc.dim));
    writer.add_uint32("fission.enc.depth", static_cast<uint32_t>(enc.depth));
    writer.add_uint32("fission.enc.heads", static_cast<uint32_t>(enc.heads));
    writer.add_uint32("fission.enc.loudest_channel", static_cast<uint32_t>(enc.loudest_channel));

    writer.add_uint32("fission.sep.stems", static_cast<uint32_t>(sep.stems));
    writer.add_uint32("fission.sep.dim", static_cast<uint32_t>(sep.dim));
    writer.add_uint32("fission.sep.heads", static_cast<uint32_t>(sep.heads));
    writer.add_uint32("fission.sep.bands", static_cast<uint32_t>(sep.bands));
    writer.add_uint32("fission.sep.spectral_dim", static_cast<uint32_t>(sep.spectral_dim));
    writer.add_uint32("fission.sep.spectral_heads", static_cast<uint32_t>(sep.spectral_heads));
    writer.add_uint32("fission.sep.feature_layers", static_cast<uint32_t>(sep.feature_layers));
    writer.add_uint32("fission.sep.refinement_passes", static_cast<uint32_t>(n_passes));
    writer.add_uint32("fission.sep.conv_kernel", static_cast<uint32_t>(sep.conv_kernel));
    writer.add_uint32("fission.sep.value_gain", static_cast<uint32_t>(sep.value_gain));
    writer.add_uint32("fission.sep.band_bias", static_cast<uint32_t>(sep.band_bias));
    writer.add_uint32("fission.sep.extend_edges", static_cast<uint32_t>(fm.extend_edges));
    writer.add_string("fission.sep.strides", sep.strides);
    writer.add_uint32("fission.sep.num_submodels", static_cast<uint32_t>(sep_file_indices.size()));
    writer.add_string_array("fission.sep.submodel_stems", sep_stems_list);
    writer.add_string("fission.sep.residual", fm.residual);

    const auto h1024  = make_periodic_hann(1024);
    const auto h2048  = make_periodic_hann(2048);
    const auto mel_fb = make_slaney_mel_fb(24000, 1024, 128, 0.0, 12000.0);
    writer.add_tensor_f32("dsp.hann_1024", {1024}, h1024.data(), GGML_TYPE_F32);
    writer.add_tensor_f32("dsp.hann_2048", {2048}, h2048.data(), GGML_TYPE_F32);
    writer.add_tensor_f32("dsp.mel_fb", {128, 513}, mel_fb.data(), GGML_TYPE_F32);

    const size_t total_parts = 1 + sep_file_indices.size();

    auto read_fission_tensor = [](const UnpackedCheckpoint& ck, const std::string& key) -> LoadedFloatTensor {
        if (ck.has_tensor(key)) return ck.read_tensor_f32(key);
        if (ck.has_tensor("model." + key)) return ck.read_tensor_f32("model." + key);
        if (ck.has_tensor("module." + key)) return ck.read_tensor_f32("module." + key);
        if (ck.has_tensor("model.module." + key)) return ck.read_tensor_f32("model.module." + key);
        throw std::runtime_error("Missing expected Stem Fission tensor '" + key + "'");
    };

    // 1. AudioEncoder
    {
        if (progress_cb) progress_cb(0.02f, "Unpacking & quantizing AudioEncoder...");
        const auto enc_dir = acquire_unpack_dir(enc_file_idx);
        try {
            UnpackedCheckpoint ck(enc_dir);
            auto add = [&](const std::string& dst, const std::string& src, ggml_type tp) {
                auto t = read_fission_tensor(ck, src);
                writer.add_tensor_f32(dst, t.shape, t.data.data(), tp);
            };

            {
                auto pw = read_fission_tensor(ck, "patch_embedding.weight"); // [dim, 1, 4, 16] -> [dim, 64]
                const int64_t cols = static_cast<int64_t>(pw.data.size()) / std::max<int64_t>(1, pw.shape[0]);
                writer.add_tensor_f32("enc.patch.w", {pw.shape[0], cols}, pw.data.data(), GGML_TYPE_F16);
            }
            add("enc.patch.b", "patch_embedding.bias", GGML_TYPE_F32);
            add("enc.patch.nw", "patch_norm.weight", GGML_TYPE_F32);
            add("enc.patch.nb", "patch_norm.bias", GGML_TYPE_F32);

            for (int i = 0; i < enc.depth; ++i) {
                check_cancel(cancel_flag);
                const std::string sp = "blocks." + std::to_string(i);
                const std::string dp = "enc.b." + std::to_string(i);
                add(dp + ".an.w", sp + ".attention_norm.weight", GGML_TYPE_F32);
                add(dp + ".an.b", sp + ".attention_norm.bias", GGML_TYPE_F32);
                add(dp + ".qkv.w", sp + ".qkv.weight", quant_type);
                add(dp + ".qkv.b", sp + ".qkv.bias", GGML_TYPE_F32);
                add(dp + ".ao.w", sp + ".attention_out.weight", quant_type);
                add(dp + ".ao.b", sp + ".attention_out.bias", GGML_TYPE_F32);
                add(dp + ".fn.w", sp + ".feed_forward_norm.weight", GGML_TYPE_F32);
                add(dp + ".fn.b", sp + ".feed_forward_norm.bias", GGML_TYPE_F32);
                add(dp + ".fi.w", sp + ".feed_forward_in.weight", quant_type);
                add(dp + ".fi.b", sp + ".feed_forward_in.bias", GGML_TYPE_F32);
                add(dp + ".fo.w", sp + ".feed_forward_out.weight", quant_type);
                add(dp + ".fo.b", sp + ".feed_forward_out.bias", GGML_TYPE_F32);
                if (progress_cb && ((i + 1) % 4 == 0 || i + 1 == enc.depth)) {
                    const float p = (0.85f / static_cast<float>(total_parts)) *
                                    static_cast<float>(i + 1) / static_cast<float>(enc.depth);
                    progress_cb(p, "Quantizing AudioEncoder block " + std::to_string(i + 1) + "/" + std::to_string(enc.depth));
                }
            }
            add("enc.norm.w", "norm.weight", GGML_TYPE_F32);
            add("enc.norm.b", "norm.bias", GGML_TYPE_F32);
        } catch (...) {
            if (release_unpack_dir) release_unpack_dir(enc_file_idx);
            throw;
        }
        if (release_unpack_dir) release_unpack_dir(enc_file_idx);
    }

    // 2. Separator submodels
    for (size_t m_idx = 0; m_idx < sep_file_indices.size(); ++m_idx) {
        check_cancel(cancel_flag);
        const size_t fidx      = sep_file_indices[m_idx];
        const std::string& csv = sep_stems_list[m_idx];
        const float part_base  = 0.85f * static_cast<float>(1 + m_idx) / static_cast<float>(total_parts);
        const float part_span  = 0.85f / static_cast<float>(total_parts);
        if (progress_cb) {
            progress_cb(part_base, "Unpacking & quantizing Separator [" + csv + "]...");
        }

        const auto sep_dir = acquire_unpack_dir(fidx);
        try {
            UnpackedCheckpoint ck(sep_dir);
            auto add = [&](const std::string& dst, const std::string& src, ggml_type tp) {
                auto t = read_fission_tensor(ck, src);
                writer.add_tensor_f32(dst, t.shape, t.data.data(), tp);
            };
            auto add_spectral_attn = [&](const std::string& src_p, const std::string& dst_p) {
                auto q = read_fission_tensor(ck, src_p + ".queries"); // [sheads, Q, shead_dim] -> [1, sheads, Q, shead_dim]
                auto b = read_fission_tensor(ck, src_p + ".bias");    // [sheads, Q, K] -> [1, sheads, Q, K]
                std::vector<int64_t> q4 = {1};
                q4.insert(q4.end(), q.shape.begin(), q.shape.end());
                std::vector<int64_t> b4 = {1};
                b4.insert(b4.end(), b.shape.begin(), b.shape.end());
                writer.add_tensor_f32(dst_p + ".q", q4, q.data.data(), GGML_TYPE_F32);
                writer.add_tensor_f32(dst_p + ".bias", b4, b.data.data(), GGML_TYPE_F16);
                add(dst_p + ".n", src_p + ".norm.weight", GGML_TYPE_F32);
                add(dst_p + ".kv.w", src_p + ".key_value.weight", quant_type);
                add(dst_p + ".o.w", src_p + ".out.weight", quant_type);
                add(dst_p + ".fn", src_p + ".feed_forward_norm.weight", GGML_TYPE_F32);
                add(dst_p + ".fi.w", src_p + ".feed_forward_in.weight", quant_type);
                add(dst_p + ".fi.b", src_p + ".feed_forward_in.bias", GGML_TYPE_F32);
                add(dst_p + ".fo.w", src_p + ".feed_forward_out.weight", quant_type);
                add(dst_p + ".fo.b", src_p + ".feed_forward_out.bias", GGML_TYPE_F32);
            };

            const std::string sp = "s" + std::to_string(m_idx);
            if (n_passes > 0) {
                add(sp + ".pass_emb", "pass_embedding", GGML_TYPE_F32);
            }

            // SpectralEncoder
            add(sp + ".se.ci.w", "encoder.conv_in.weight", GGML_TYPE_F16);
            add(sp + ".se.ci.b", "encoder.conv_in.bias", GGML_TYPE_F32);
            add(sp + ".se.ni", "encoder.norm_in.weight", GGML_TYPE_F32);
            add_spectral_attn("encoder.attention", sp + ".se.a");
            add(sp + ".se.co.w", "encoder.conv_out.weight", GGML_TYPE_F16);
            add(sp + ".se.co.b", "encoder.conv_out.bias", GGML_TYPE_F32);
            add(sp + ".se.no", "encoder.norm_out.weight", GGML_TYPE_F32);

            // SpectralDecoder
            add(sp + ".sd.ci.w", "decoder.conv_in.weight", GGML_TYPE_F16);
            add(sp + ".sd.ci.b", "decoder.conv_in.bias", GGML_TYPE_F32);
            add_spectral_attn("decoder.attention", sp + ".sd.a");
            add(sp + ".sd.co.w", "decoder.conv_out.weight", GGML_TYPE_F16);
            add(sp + ".sd.co.b", "decoder.conv_out.bias", GGML_TYPE_F32);

            // Adapters (0..n_layers)
            for (int a = 0; a <= n_layers; ++a) {
                check_cancel(cancel_flag);
                const std::string as = std::to_string(a);
                const std::string ap = sp + ".ad." + as;
                add(ap + ".lw", "adapters." + as + ".layer_weight", GGML_TYPE_F32);
                add(ap + ".lb", "adapters." + as + ".layer_bias", GGML_TYPE_F32);
                add(ap + ".pi.w", "adapters." + as + ".proj_in.weight", quant_type);
                add(ap + ".pi.b", "adapters." + as + ".proj_in.bias", GGML_TYPE_F32);
                add(ap + ".po.w", "adapters." + as + ".proj_out.weight", quant_type);
                add(ap + ".po.b", "adapters." + as + ".proj_out.bias", GGML_TYPE_F32);
                auto cw = read_fission_tensor(ck, "adapters." + as + ".conv.weight"); // [dim, 1, 3] -> [dim, 1, 1, 3]
                writer.add_tensor_f32(ap + ".cw", {cw.shape[0], 1, 1, cw.shape.back()}, cw.data.data(), GGML_TYPE_F16);
                add(ap + ".cb", "adapters." + as + ".conv.bias", GGML_TYPE_F32);
            }

            // Axial Layers (time + band)
            for (int l = 0; l < n_layers; ++l) {
                for (int ax = 0; ax < 2; ++ax) {
                    check_cancel(cancel_flag);
                    const bool        is_time = (ax == 0);
                    const std::string src_b   = "layers." + std::to_string(l) + (is_time ? ".time" : ".band");
                    const std::string dst_b   = sp + ".l." + std::to_string(l) + (is_time ? ".t" : ".b");
                    add(dst_b + ".an", src_b + ".attention.norm.weight", GGML_TYPE_F32);
                    add(dst_b + ".qkv.w", src_b + ".attention.qkv.weight", quant_type);
                    add(dst_b + ".g.w", src_b + ".attention.gate.weight", GGML_TYPE_F16);
                    add(dst_b + ".g.b", src_b + ".attention.gate.bias", GGML_TYPE_F32);
                    add(dst_b + ".ao.w", src_b + ".attention.out.weight", quant_type);
                    if (has_vgain) {
                        auto vg = read_fission_tensor(ck, src_b + ".attention.value_gain");
                        writer.add_tensor_f32(dst_b + ".vg", {1, static_cast<int64_t>(vg.data.size()), 1}, vg.data.data(), GGML_TYPE_F32);
                    }
                    if (!is_time && has_bbias) {
                        auto bb = read_fission_tensor(ck, src_b + ".attention.bias");
                        std::vector<int64_t> bb4 = {1};
                        bb4.insert(bb4.end(), bb.shape.begin(), bb.shape.end());
                        writer.add_tensor_f32(dst_b + ".ab", bb4, bb.data.data(), GGML_TYPE_F16);
                    }
                    if (is_time && has_conv) {
                        add(dst_b + ".c.ni", src_b + ".conv.norm_in.weight", GGML_TYPE_F32);
                        add(dst_b + ".c.pi.w", src_b + ".conv.proj_in.weight", quant_type);
                        add(dst_b + ".c.pi.b", src_b + ".conv.proj_in.bias", GGML_TYPE_F32);
                        auto gcw = read_fission_tensor(ck, src_b + ".conv.conv.weight");
                        writer.add_tensor_f32(dst_b + ".c.w", {gcw.shape[0], 1, 1, gcw.shape.back()}, gcw.data.data(), GGML_TYPE_F16);
                        add(dst_b + ".c.b", src_b + ".conv.conv.bias", GGML_TYPE_F32);
                        add(dst_b + ".c.no", src_b + ".conv.norm_out.weight", GGML_TYPE_F32);
                        add(dst_b + ".c.po.w", src_b + ".conv.proj_out.weight", quant_type);
                        add(dst_b + ".c.po.b", src_b + ".conv.proj_out.bias", GGML_TYPE_F32);
                    }
                    add(dst_b + ".fn", src_b + ".feed_forward.0.weight", GGML_TYPE_F32);
                    add(dst_b + ".fi.w", src_b + ".feed_forward.1.weight", quant_type);
                    add(dst_b + ".fi.b", src_b + ".feed_forward.1.bias", GGML_TYPE_F32);
                    add(dst_b + ".fo.w", src_b + ".feed_forward.3.weight", quant_type);
                    add(dst_b + ".fo.b", src_b + ".feed_forward.3.bias", GGML_TYPE_F32);
                    add(dst_b + ".on", src_b + ".norm.weight", GGML_TYPE_F32);
                }
                if (progress_cb) {
                    const float frac = part_base + part_span * static_cast<float>(l + 1) / static_cast<float>(std::max(1, n_layers));
                    progress_cb(frac, "Quantizing Separator [" + csv + "] layer " + std::to_string(l + 1) + "/" + std::to_string(n_layers));
                }
            }

            // U-Net Downsample / Upsample (v1-Small)
            for (int d = 0; d < n_levels; ++d) {
                check_cancel(cancel_flag);
                const std::string ds = std::to_string(d);
                auto dcw = read_fission_tensor(ck, "downsample." + ds + ".conv.weight");
                writer.add_tensor_f32(sp + ".dn." + ds + ".cw", {dcw.shape[0], 1, 1, dcw.shape.back()}, dcw.data.data(), GGML_TYPE_F16);
                add(sp + ".dn." + ds + ".cb", "downsample." + ds + ".conv.bias", GGML_TYPE_F32);
                add(sp + ".dn." + ds + ".pw", "downsample." + ds + ".proj.weight", quant_type);
                add(sp + ".dn." + ds + ".pb", "downsample." + ds + ".proj.bias", GGML_TYPE_F32);
                add(sp + ".dn." + ds + ".n", "downsample." + ds + ".norm.weight", GGML_TYPE_F32);
                add(sp + ".up." + ds + ".pw", "upsample." + ds + ".proj.weight", quant_type);
                add(sp + ".up." + ds + ".pb", "upsample." + ds + ".proj.bias", GGML_TYPE_F32);
            }
        } catch (...) {
            if (release_unpack_dir) release_unpack_dir(fidx);
            throw;
        }
        if (release_unpack_dir) release_unpack_dir(fidx);
    }

    check_cancel(cancel_flag);
    if (progress_cb) progress_cb(0.92f, "Writing " + output_gguf.filename().string() + "...");
    writer.write_file(output_gguf);
    if (progress_cb) progress_cb(1.0f, "Wrote " + output_gguf.filename().string());
}

// ============================================================================
// Atomic manifest.json Upsert & Removal
// ============================================================================

void upsert_manifest_model_entry(
    const std::filesystem::path& models_dir,
    const ModelCatalogEntry&     entry,
    const std::filesystem::path& installed_gguf_path) {
    const auto manifest_path = models_dir / "manifest.json";
    nlohmann::json manifest;
    if (std::filesystem::is_regular_file(manifest_path)) {
        try {
            std::ifstream ifs(manifest_path, std::ios::binary);
            if (ifs) manifest = nlohmann::json::parse(ifs);
        } catch (...) {
            manifest = nlohmann::json::object();
        }
    }
    if (!manifest.is_object()) manifest = nlohmann::json::object();
    manifest["schema_version"] = 2;
    if (!manifest.contains("generator") || !manifest["generator"].is_string()) {
        manifest["generator"] = "stem-native-model-manager";
    }
    if (!manifest.contains("files") || !manifest["files"].is_object()) {
        manifest["files"] = nlohmann::json::object();
    }

    std::error_code ec;
    const uint64_t sz  = std::filesystem::file_size(installed_gguf_path, ec);
    const auto     rel = installed_gguf_path.filename().string();
    manifest["files"][entry.manifest_role] = {
        {"path", rel},
        {"size_bytes", ec ? uint64_t{0} : sz},
        {"sha256", sha256_file_hex(installed_gguf_path)},
        {"license", entry.license},
    };
    write_json_atomic(manifest_path, manifest);
}

void remove_manifest_model_entry(
    const std::filesystem::path& models_dir,
    const std::string&           manifest_role) {
    const auto manifest_path = models_dir / "manifest.json";
    if (!std::filesystem::is_regular_file(manifest_path)) return;
    try {
        nlohmann::json manifest;
        {
            std::ifstream ifs(manifest_path, std::ios::binary);
            if (!ifs) return;
            manifest = nlohmann::json::parse(ifs);
        }
        if (manifest.is_object() && manifest.contains("files") && manifest["files"].is_object()) {
            manifest["files"].erase(manifest_role);
            write_json_atomic(manifest_path, manifest);
        }
    } catch (...) {
    }
}

} // namespace stem
