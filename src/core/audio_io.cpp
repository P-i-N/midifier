#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#endif

#define MINIAUDIO_IMPLEMENTATION
#include "miniaudio/miniaudio.h"

#include "core/audio_io.hpp"
#include "core/beat_grid.hpp"
#include "core/dsp.hpp"
#include "core/time_stretch.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <random>
#include <stdexcept>
#include <string>

#ifndef _WIN32
#include <dlfcn.h>
#include <sys/wait.h>
#include <unistd.h>
#endif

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
    static const auto kLut = []() {
        std::array<uint8_t, 256> t{};
        for (int i = 0; i < 256; ++i) {
            uint8_t c = static_cast<uint8_t>(i);
            for (int b = 0; b < 8; ++b) {
                c = (c & 0x80u) ? static_cast<uint8_t>((c << 1) ^ 0x07u) : static_cast<uint8_t>(c << 1);
            }
            t[static_cast<size_t>(i)] = c;
        }
        return t;
    }();
    uint8_t crc = 0;
    for (size_t i = 0; i < len; ++i) {
        crc = kLut[static_cast<size_t>(crc ^ data[i])];
    }
    return crc;
}

uint16_t flac_crc16(const uint8_t* data, size_t len) {
    static const auto kLut = []() {
        std::array<uint16_t, 256> t{};
        for (int i = 0; i < 256; ++i) {
            uint16_t c = static_cast<uint16_t>(i) << 8;
            for (int b = 0; b < 8; ++b) {
                c = (c & 0x8000u) ? static_cast<uint16_t>((c << 1) ^ 0x8005u) : static_cast<uint16_t>(c << 1);
            }
            t[static_cast<size_t>(i)] = c;
        }
        return t;
    }();
    uint16_t crc = 0;
    for (size_t i = 0; i < len; ++i) {
        crc = static_cast<uint16_t>((crc << 8) ^ kLut[static_cast<size_t>((crc >> 8) ^ data[i])]);
    }
    return crc;
}

void write_flac_subframe(
    FlacBitWriter&        bw,
    const int32_t*        x,
    int                   n,
    int                   bps,
    std::vector<uint64_t>& folded,
    std::vector<uint64_t>& best_folded) {
    int best_order     = -1;
    int best_k         = 0;
    uint64_t best_bits = static_cast<uint64_t>(n) * static_cast<uint64_t>(bps);
    folded.resize(static_cast<size_t>(n));
    best_folded.clear();

    auto eval_order = [&](int p) {
        if (n <= p + 2) return;
        const int n_res = n - p;
        uint64_t sum_u = 0;
        uint64_t max_u = 0;
        auto push_r = [&](int idx, int64_t r) {
            const uint64_t u = (r >= 0) ? (static_cast<uint64_t>(r) << 1)
                                        : ((static_cast<uint64_t>(-r) << 1) - 1ULL);
            folded[static_cast<size_t>(idx)] = u;
            sum_u += u;
            if (u > max_u) max_u = u;
        };
        if (p == 0) {
            for (int i = 0; i < n; ++i) push_r(i, x[i]);
        } else if (p == 1) {
            for (int i = 1; i < n; ++i) push_r(i - 1, static_cast<int64_t>(x[i]) - x[i - 1]);
        } else if (p == 2) {
            for (int i = 2; i < n; ++i) push_r(i - 2, static_cast<int64_t>(x[i]) - 2LL * x[i - 1] + x[i - 2]);
        } else if (p == 3) {
            for (int i = 3; i < n; ++i) push_r(i - 3, static_cast<int64_t>(x[i]) - 3LL * x[i - 1] + 3LL * x[i - 2] - x[i - 3]);
        } else {
            for (int i = 4; i < n; ++i) push_r(i - 4, static_cast<int64_t>(x[i]) - 4LL * x[i - 1] + 6LL * x[i - 2] - 4LL * x[i - 3] + x[i - 4]);
        }

        const double mean_u = static_cast<double>(sum_u) / static_cast<double>(n_res);
        int k = (mean_u > 1.0) ? static_cast<int>(std::floor(std::log2(mean_u * 0.55))) : 0;
        k = std::clamp(k, 0, 30);
        while (k < 30 && (max_u >> k) > 256ULL) ++k;
        if ((max_u >> k) > 512ULL) return;

        const bool use_rice2 = (k > 14);
        uint64_t bits = static_cast<uint64_t>(p * bps) + 2 + 4 + (use_rice2 ? 5 : 4) +
                        static_cast<uint64_t>(n_res) * (1ULL + static_cast<uint64_t>(k));
        for (int i = 0; i < n_res; ++i) {
            bits += (folded[static_cast<size_t>(i)] >> k);
        }
        if (bits < best_bits) {
            best_bits  = bits;
            best_order = p;
            best_k     = k;
            best_folded.assign(folded.begin(), folded.begin() + n_res);
        }
    };
    for (int p = 0; p <= 4; ++p) eval_order(p);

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

    std::vector<int32_t>  ch_l(kBlock);
    std::vector<int32_t>  ch_r(kBlock);
    std::vector<uint64_t> scratch_folded(kBlock);
    std::vector<uint64_t> scratch_best;
    scratch_best.reserve(kBlock);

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

        write_flac_subframe(bw, ch_l.data(), blk, bps, scratch_folded, scratch_best);
        write_flac_subframe(bw, ch_r.data(), blk, bps, scratch_folded, scratch_best);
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

// ============================================================================
// Portable MP3 Encoder: Runtime libmp3lame (dlopen / LoadLibrary) + CLI Fallback
// (Zero extra link dependency -> preserves SteamOS GLIBC <= 2.38 & standalone Win64!)
// ============================================================================
struct LameRuntimeApi {
    using LamePtr = void*;
#ifdef _WIN32
    HMODULE handle = nullptr;
#else
    void* handle = nullptr;
#endif
    LamePtr (*init)() = nullptr;
    int (*set_num_channels)(LamePtr, int) = nullptr;
    int (*set_in_samplerate)(LamePtr, int) = nullptr;
    int (*set_brate)(LamePtr, int) = nullptr;
    int (*set_quality)(LamePtr, int) = nullptr;
    int (*init_params)(LamePtr) = nullptr;
    int (*encode_ieee_float)(LamePtr, const float*, const float*, int, unsigned char*, int) = nullptr;
    int (*encode_flush)(LamePtr, unsigned char*, int) = nullptr;
    size_t (*get_lametag_frame)(const void*, unsigned char*, size_t) = nullptr;
    int (*close_fn)(LamePtr) = nullptr;
    bool loaded = false;
};

const LameRuntimeApi& load_lame_runtime() {
    static LameRuntimeApi api = []() {
        LameRuntimeApi out;
#ifdef _WIN32
        static constexpr const char* kCandidates[] = {
            "libmp3lame.dll",
            "mp3lame.dll",
            "lame_enc.dll",
        };
        for (const char* lib : kCandidates) {
            out.handle = LoadLibraryA(lib);
            if (out.handle) break;
        }
        if (!out.handle) return out;
        auto load_sym = [&](auto& dst, const char* name) -> bool {
            FARPROC sym = GetProcAddress(out.handle, name);
            if (!sym) return false;
            std::memcpy(&dst, &sym, sizeof(dst));
            return true;
        };
#else
        static constexpr const char* kCandidates[] = {
            "libmp3lame.so.0",
            "libmp3lame.so",
            "/usr/lib/libmp3lame.so.0",
            "/usr/lib/x86_64-linux-gnu/libmp3lame.so.0",
            "/usr/lib64/libmp3lame.so.0",
        };
        for (const char* lib : kCandidates) {
            out.handle = ::dlopen(lib, RTLD_LAZY | RTLD_LOCAL);
            if (out.handle) break;
        }
        if (!out.handle) return out;
        auto load_sym = [&](auto& dst, const char* name) -> bool {
            void* sym = ::dlsym(out.handle, name);
            if (!sym) return false;
            dst = reinterpret_cast<std::remove_reference_t<decltype(dst)>>(sym);
            return true;
        };
#endif
        const bool ok =
            load_sym(out.init, "lame_init") &&
            load_sym(out.set_num_channels, "lame_set_num_channels") &&
            load_sym(out.set_in_samplerate, "lame_set_in_samplerate") &&
            load_sym(out.set_brate, "lame_set_brate") &&
            load_sym(out.set_quality, "lame_set_quality") &&
            load_sym(out.init_params, "lame_init_params") &&
            load_sym(out.encode_ieee_float, "lame_encode_buffer_ieee_float") &&
            load_sym(out.encode_flush, "lame_encode_flush") &&
            load_sym(out.close_fn, "lame_close");
        (void)load_sym(out.get_lametag_frame, "lame_get_lametag_frame");
        out.loaded = ok;
        return out;
    }();
    return api;
}

std::string find_executable_in_path(const char* name) {
    const char* path_env = std::getenv("PATH");
    if (!path_env) return {};
#ifdef _WIN32
    constexpr char kSep = ';';
#else
    constexpr char kSep = ':';
#endif
    std::string dirs(path_env);
    size_t start = 0;
    while (start <= dirs.size()) {
        size_t end = dirs.find(kSep, start);
        if (end == std::string::npos) end = dirs.size();
        const std::string dir = dirs.substr(start, end - start);
        if (!dir.empty()) {
            std::error_code ec;
#ifdef _WIN32
            const auto cand_exe = std::filesystem::path(dir) / (std::string(name) + ".exe");
            if (std::filesystem::is_regular_file(cand_exe, ec) && !ec) return cand_exe.string();
            const auto cand = std::filesystem::path(dir) / name;
            if (std::filesystem::is_regular_file(cand, ec) && !ec) return cand.string();
#else
            const auto cand = std::filesystem::path(dir) / name;
            if (std::filesystem::is_regular_file(cand, ec) && ::access(cand.c_str(), X_OK) == 0) {
                return cand.string();
            }
#endif
        }
        if (end == dirs.size()) break;
        start = end + 1;
    }
    return {};
}

#ifdef _WIN32
std::string quote_win_cli_arg(const std::string& arg) {
    if (arg.empty()) return "\"\"";
    if (arg.find_first_of(" \t\n\v\"") == std::string::npos) return arg;
    std::string out = "\"";
    size_t backslashes = 0;
    for (char c : arg) {
        if (c == '\\') {
            ++backslashes;
        } else if (c == '"') {
            out.append(backslashes * 2 + 1, '\\');
            out.push_back('"');
            backslashes = 0;
        } else {
            out.append(backslashes, '\\');
            out.push_back(c);
            backslashes = 0;
        }
    }
    out.append(backslashes * 2, '\\');
    out.push_back('"');
    return out;
}

int run_subprocess_sync(const std::vector<std::string>& argv) {
    if (argv.empty()) return -1;
    std::string cmdline;
    for (size_t i = 0; i < argv.size(); ++i) {
        if (i > 0) cmdline.push_back(' ');
        cmdline += quote_win_cli_arg(argv[i]);
    }
    std::vector<char> cmd_buf(cmdline.begin(), cmdline.end());
    cmd_buf.push_back('\0');

    STARTUPINFOA si{};
    si.cb = sizeof(si);
    PROCESS_INFORMATION pi{};
    if (!CreateProcessA(
            argv[0].c_str(), cmd_buf.data(), nullptr, nullptr, FALSE,
            CREATE_NO_WINDOW, nullptr, nullptr, &si, &pi)) {
        return -1;
    }
    WaitForSingleObject(pi.hProcess, INFINITE);
    DWORD exit_code = 1;
    GetExitCodeProcess(pi.hProcess, &exit_code);
    CloseHandle(pi.hThread);
    CloseHandle(pi.hProcess);
    return static_cast<int>(exit_code);
}
#else
int run_subprocess_sync(const std::vector<std::string>& argv) {
    if (argv.empty()) return -1;
    const pid_t pid = ::fork();
    if (pid < 0) return -1;
    if (pid == 0) {
        std::vector<char*> c_argv;
        c_argv.reserve(argv.size() + 1);
        for (const auto& s : argv) c_argv.push_back(const_cast<char*>(s.c_str()));
        c_argv.push_back(nullptr);
        ::execv(argv[0].c_str(), c_argv.data());
        ::_exit(127);
    }
    int status = 0;
    while (::waitpid(pid, &status, 0) < 0) {
        if (errno != EINTR) return -1;
    }
    return WIFEXITED(status) ? WEXITSTATUS(status) : -1;
}
#endif

void save_mp3_file(const std::filesystem::path& path, const StereoBuffer& buf, int bitrate_kbps) {
    if (path.has_parent_path()) {
        std::filesystem::create_directories(path.parent_path());
    }
    const size_t n_frames = buf.num_frames();
    if (n_frames == 0) {
        throw std::runtime_error("Cannot export MP3: audio buffer is empty.");
    }

    // MPEG-1 Layer III supports 32000, 44100, and 48000 Hz cleanly; resample any exotic rate to 44100 Hz.
    int sr = buf.sample_rate > 0 ? buf.sample_rate : 44100;
    StereoBuffer work;
    const StereoBuffer* src = &buf;
    if (sr != 32000 && sr != 44100 && sr != 48000) {
        work.sample_rate = 44100;
        work.left        = resample_mono(buf.left, sr, 44100);
        work.right       = resample_mono(buf.right.size() == buf.left.size() ? buf.right : buf.left, sr, 44100);
        sr               = 44100;
        src              = &work;
    }

    const auto& lame = load_lame_runtime();
    if (lame.loaded) {
        void* gfp = lame.init();
        if (!gfp) throw std::runtime_error("MP3 encoder (libmp3lame) failed to initialize.");
        lame.set_num_channels(gfp, 2);
        lame.set_in_samplerate(gfp, sr);
        lame.set_brate(gfp, bitrate_kbps);
        lame.set_quality(gfp, 2); // High quality psychoacoustic model
        if (lame.init_params(gfp) < 0) {
            lame.close_fn(gfp);
            throw std::runtime_error("MP3 encoder (libmp3lame) rejected encoding parameters.");
        }

        const size_t total = src->num_frames();
        const bool   has_r = (src->right.size() >= total);
        constexpr size_t kChunk = 8192;
        std::vector<unsigned char> mp3_chunk(kChunk * 5 / 4 + 16384);
        std::vector<uint8_t> mp3_out;
        mp3_out.reserve(total / 2 + 16384);

        size_t pos = 0;
        while (pos < total) {
            const int blk = static_cast<int>(std::min(kChunk, total - pos));
            const float* pl = src->left.data() + pos;
            const float* pr = has_r ? (src->right.data() + pos) : pl;
            const int n_bytes = lame.encode_ieee_float(
                gfp, pl, pr, blk, mp3_chunk.data(), static_cast<int>(mp3_chunk.size()));
            if (n_bytes < 0) {
                lame.close_fn(gfp);
                throw std::runtime_error("MP3 encoding failed (libmp3lame error " + std::to_string(n_bytes) + ").");
            }
            if (n_bytes > 0) {
                mp3_out.insert(mp3_out.end(), mp3_chunk.begin(), mp3_chunk.begin() + n_bytes);
            }
            pos += static_cast<size_t>(blk);
        }

        const int flush_bytes = lame.encode_flush(gfp, mp3_chunk.data(), static_cast<int>(mp3_chunk.size()));
        if (flush_bytes > 0) {
            mp3_out.insert(mp3_out.end(), mp3_chunk.begin(), mp3_chunk.begin() + flush_bytes);
        }

        // Patch final LAME Xing/Info tag header at byte 0 so players report exact sample duration & gapless metadata
        if (lame.get_lametag_frame && !mp3_out.empty()) {
            std::vector<unsigned char> tag_buf(4096);
            const size_t tag_n = lame.get_lametag_frame(gfp, tag_buf.data(), tag_buf.size());
            if (tag_n > 0 && tag_n <= tag_buf.size() && tag_n <= mp3_out.size()) {
                std::copy_n(tag_buf.begin(), tag_n, mp3_out.begin());
            }
        }

        lame.close_fn(gfp);

        std::ofstream ofs(path, std::ios::binary | std::ios::trunc);
        if (!ofs) throw std::runtime_error("Failed to open MP3 output file: " + path.string());
        ofs.write(reinterpret_cast<const char*>(mp3_out.data()), static_cast<std::streamsize>(mp3_out.size()));
        if (!ofs) throw std::runtime_error("Failed to write MP3 output file: " + path.string());
        return;
    }

    // Fallback: invoke system `ffmpeg` or `lame` CLI safely (no shell)
    const std::string ffmpeg_bin = find_executable_in_path("ffmpeg");
    const std::string lame_bin   = ffmpeg_bin.empty() ? find_executable_in_path("lame") : std::string{};
    if (!ffmpeg_bin.empty() || !lame_bin.empty()) {
        const auto stamp = std::chrono::steady_clock::now().time_since_epoch().count();
#ifdef _WIN32
        const long long pid_num = static_cast<long long>(GetCurrentProcessId());
#else
        const long long pid_num = static_cast<long long>(::getpid());
#endif
        const auto tmp_wav = std::filesystem::temp_directory_path() /
                             ("stem_mp3_tmp_" + std::to_string(pid_num) + "_" + std::to_string(stamp) + ".wav");
        save_audio_file(tmp_wav, *src, ExportFormat::Wav24);
        int rc = -1;
        if (!ffmpeg_bin.empty()) {
            rc = run_subprocess_sync({
                ffmpeg_bin, "-y", "-loglevel", "error",
                "-i", tmp_wav.string(),
                "-codec:a", "libmp3lame",
                "-b:a", std::to_string(bitrate_kbps) + "k",
                path.string(),
            });
        } else {
            rc = run_subprocess_sync({
                lame_bin, "--silent",
                "-b", std::to_string(bitrate_kbps),
                "-q", "2",
                tmp_wav.string(),
                path.string(),
            });
        }
        std::error_code rm_ec;
        std::filesystem::remove(tmp_wav, rm_ec);
        if (rc != 0 || !std::filesystem::is_regular_file(path, rm_ec)) {
            throw std::runtime_error("External MP3 encoder exited with code " + std::to_string(rc));
        }
        return;
    }
    throw std::runtime_error("MP3 export requires libmp3lame, lame, or ffmpeg on this system (WAV and FLAC work with zero dependencies).");
}

} // namespace

bool mp3_encoder_available() {
    if (load_lame_runtime().loaded) return true;
    if (!find_executable_in_path("ffmpeg").empty()) return true;
    if (!find_executable_in_path("lame").empty()) return true;
    return false;
}

StereoBuffer load_audio_file(const std::filesystem::path& path, int target_sr) {
    ma_decoder_config cfg = ma_decoder_config_init(ma_format_f32, 2, static_cast<ma_uint32>(target_sr));
    ma_decoder decoder;
    const std::string p_str = path.string();
    if (ma_decoder_init_file(p_str.c_str(), &cfg, &decoder) != MA_SUCCESS) {
        throw std::runtime_error("Failed to decode audio file: " + p_str);
    }

    StereoBuffer out;
    out.sample_rate = target_sr;
    ma_uint64 est_frames = 0;
    if (ma_decoder_get_length_in_pcm_frames(&decoder, &est_frames) == MA_SUCCESS && est_frames > 0) {
        out.left.reserve(static_cast<size_t>(est_frames));
        out.right.reserve(static_cast<size_t>(est_frames));
    }

    constexpr ma_uint64 kChunkFrames = 16384;
    std::vector<float> chunk(kChunkFrames * 2);

    while (true) {
        ma_uint64 frames_read = 0;
        const ma_result res = ma_decoder_read_pcm_frames(&decoder, chunk.data(), kChunkFrames, &frames_read);
        if (frames_read > 0) {
            const size_t base = out.left.size();
            const size_t add  = static_cast<size_t>(frames_read);
            out.left.resize(base + add);
            out.right.resize(base + add);
            float* dl = out.left.data() + base;
            float* dr = out.right.data() + base;
            const float* sp = chunk.data();
            for (size_t i = 0; i < add; ++i) {
                dl[i] = sp[i * 2];
                dr[i] = sp[i * 2 + 1];
            }
        }
        if (res != MA_SUCCESS || frames_read < kChunkFrames) {
            break;
        }
    }
    ma_decoder_uninit(&decoder);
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
    if (fmt == ExportFormat::Mp3_320) {
        save_mp3_file(path, buf, 320);
        return;
    }
    if (fmt == ExportFormat::Mp3_192) {
        save_mp3_file(path, buf, 192);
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

    // Stream WAV frames in 65536-frame chunks to avoid 40-85 MB peak interleaved allocations!
    constexpr size_t kWriteChunk = 65536;
    const bool has_r = (buf.right.size() == n_frames);
    ma_uint64 written = 0;
    if (fmt == ExportFormat::Wav32F) {
        std::vector<float> interleaved(std::min(n_frames, kWriteChunk) * 2);
        for (size_t pos = 0; pos < n_frames; pos += kWriteChunk) {
            const size_t blk = std::min(kWriteChunk, n_frames - pos);
            const float* lp = buf.left.data() + pos;
            const float* rp = has_r ? (buf.right.data() + pos) : lp;
            for (size_t i = 0; i < blk; ++i) {
                interleaved[i * 2]     = lp[i];
                interleaved[i * 2 + 1] = rp[i];
            }
            ma_encoder_write_pcm_frames(&encoder, interleaved.data(), static_cast<ma_uint64>(blk), &written);
        }
    } else if (fmt == ExportFormat::Wav16) {
        std::mt19937 rng(1337u);
        std::uniform_real_distribution<float> udist(-0.5f, 0.5f);
        std::vector<int16_t> interleaved(std::min(n_frames, kWriteChunk) * 2);
        for (size_t pos = 0; pos < n_frames; pos += kWriteChunk) {
            const size_t blk = std::min(kWriteChunk, n_frames - pos);
            const float* lp = buf.left.data() + pos;
            const float* rp = has_r ? (buf.right.data() + pos) : lp;
            for (size_t i = 0; i < blk; ++i) {
                const float dl = udist(rng) + udist(rng);
                const float dr = udist(rng) + udist(rng);
                interleaved[i * 2]     = static_cast<int16_t>(std::clamp(std::lround(lp[i] * 32767.0f + dl), -32768L, 32767L));
                interleaved[i * 2 + 1] = static_cast<int16_t>(std::clamp(std::lround(rp[i] * 32767.0f + dr), -32768L, 32767L));
            }
            ma_encoder_write_pcm_frames(&encoder, interleaved.data(), static_cast<ma_uint64>(blk), &written);
        }
    } else {
        std::vector<uint8_t> packed(std::min(n_frames, kWriteChunk) * 2 * 3);
        for (size_t pos = 0; pos < n_frames; pos += kWriteChunk) {
            const size_t blk = std::min(kWriteChunk, n_frames - pos);
            const float* lp = buf.left.data() + pos;
            const float* rp = has_r ? (buf.right.data() + pos) : lp;
            for (size_t i = 0; i < blk; ++i) {
                const int32_t sl = static_cast<int32_t>(std::clamp(std::llround(static_cast<double>(lp[i]) * 8388607.0), -8388608LL, 8388607LL));
                const int32_t sr = static_cast<int32_t>(std::clamp(std::llround(static_cast<double>(rp[i]) * 8388607.0), -8388608LL, 8388607LL));
                const size_t o = i * 6;
                packed[o + 0] = static_cast<uint8_t>(sl & 0xFF);
                packed[o + 1] = static_cast<uint8_t>((sl >> 8) & 0xFF);
                packed[o + 2] = static_cast<uint8_t>((sl >> 16) & 0xFF);
                packed[o + 3] = static_cast<uint8_t>(sr & 0xFF);
                packed[o + 4] = static_cast<uint8_t>((sr >> 8) & 0xFF);
                packed[o + 5] = static_cast<uint8_t>((sr >> 16) & 0xFF);
            }
            ma_encoder_write_pcm_frames(&encoder, packed.data(), static_cast<ma_uint64>(blk), &written);
        }
    }
    ma_encoder_uninit(&encoder);
}

std::vector<float> resample_mono(const std::vector<float>& input, int orig_sr, int target_sr) {
    if (orig_sr == target_sr || input.empty()) {
        return input;
    }

    if (orig_sr == 44100 && target_sr == 22050) {
        constexpr int kHalfTaps = 32;
        static const auto kKernel = []() {
            constexpr double kCutoff = 0.475;
            constexpr double pi      = 3.14159265358979323846;
            std::array<float, 2 * kHalfTaps + 1> k{};
            double ksum = 0.0;
            for (int t = -kHalfTaps; t <= kHalfTaps; ++t) {
                const double sinc = (t == 0) ? 1.0 : std::sin(pi * kCutoff * t) / (pi * kCutoff * t);
                const double win  = 0.5 + 0.5 * std::cos(pi * static_cast<double>(t) / static_cast<double>(kHalfTaps));
                const double val  = kCutoff * sinc * win;
                k[static_cast<size_t>(t + kHalfTaps)] = static_cast<float>(val);
                ksum += val;
            }
            for (float& v : k) v = static_cast<float>(v / ksum);
            return k;
        }();

        const size_t n_in  = input.size();
        const size_t n_out = (n_in + 1) / 2;
        std::vector<float> out(n_out);
        const size_t i_lo = std::min(n_out, static_cast<size_t>((kHalfTaps + 1) / 2));
        const size_t i_hi = (n_in > static_cast<size_t>(kHalfTaps))
                                ? std::min(n_out, (n_in - static_cast<size_t>(kHalfTaps) + 1) / 2)
                                : i_lo;
        auto eval_edge = [&](size_t i) {
            const ptrdiff_t center = static_cast<ptrdiff_t>(i * 2);
            float acc = 0.0f;
            for (int k = -kHalfTaps; k <= kHalfTaps; ++k) {
                const ptrdiff_t idx = center + k;
                if (idx >= 0 && static_cast<size_t>(idx) < n_in) {
                    acc += input[static_cast<size_t>(idx)] * kKernel[static_cast<size_t>(k + kHalfTaps)];
                }
            }
            out[i] = acc;
        };
        for (size_t i = 0; i < i_lo; ++i) eval_edge(i);
        const float* inp = input.data();
        const float* kp  = kKernel.data();
        for (size_t i = i_lo; i < i_hi; ++i) {
            const float* base = inp + i * 2 - kHalfTaps;
            float acc = 0.0f;
            for (int tap = 0; tap <= 2 * kHalfTaps; ++tap) acc += base[tap] * kp[tap];
            out[i] = acc;
        }
        for (size_t i = i_hi; i < n_out; ++i) eval_edge(i);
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
    double                                                range_start_sec,
    double                                                range_end_sec,
    bool                                                  bake_fx_and_key,
    const StereoBuffer*                                   chords_synth,
    const ChordTrackMixerState*                           chords_mixer) {
    // Determine output length and sample rate
    size_t max_frames = 0;
    int    sr         = 44100;
    for (int i = 0; i < kNumStems; ++i) {
        const auto& sb = stems[static_cast<size_t>(i)];
        if (sb.num_frames() > max_frames) {
            max_frames = sb.num_frames();
            sr         = sb.sample_rate;
        }
    }
    const bool allow_chords_track =
        (preset == ExportPreset::CustomMix) && chords_synth && chords_mixer && !chords_synth->empty();
    if (allow_chords_track && chords_synth->num_frames() > max_frames) {
        max_frames = chords_synth->num_frames();
        if (chords_synth->sample_rate > 0) sr = chords_synth->sample_rate;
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
    if (allow_chords_track && chords_mixer->solo) {
        any_solo = true;
    }

    const float total_semi = master.transpose_semitones + master.fine_cents * 0.01f;
    const bool  need_dsp   = bake_fx_and_key &&
                             (std::abs(master.speed - 1.0f) > 1e-4f || std::abs(total_semi) > 1e-4f);

    // Stem-aware 3-bus accumulation when speed/pitch DSP is baked:
    // - Drums bus: NEVER pitch-shifted (bit-exact bypass at 1.0x speed, crisp transient stretch otherwise)
    // - Vocals bus: dedicated 5x-overlap vocal shifter with steady 300Hz formant preservation
    // - Harmonic bus: Bass/Guitars/Keys/Strings/Chords with 140ms 5x-overlap and NO vocal formant warp
    StereoBuffer mix;
    StereoBuffer drums_bus, vocals_bus, harm_bus;
    auto ensure_bus = [&](StereoBuffer& b) -> StereoBuffer& {
        if (b.empty()) {
            b.sample_rate = sr;
            b.left.assign(max_frames, 0.0f);
            b.right.assign(max_frames, 0.0f);
        }
        return b;
    };
    if (!need_dsp) {
        ensure_bus(mix);
    }

    const double inv_sr = 1.0 / static_cast<double>(sr);
    constexpr float kHalfPi = 1.5707963267948966f;

    for (int s = 0; s < kNumStems; ++s) {
        const auto& mx = eff_mixers[static_cast<size_t>(s)];
        if (mx.mute || (any_solo && !mx.solo)) continue;
        const auto& src = stems[static_cast<size_t>(s)];
        if (src.empty()) continue;

        StereoBuffer& target = !need_dsp
                                   ? mix
                                   : (s == static_cast<int>(StemKind::Drums)
                                          ? ensure_bus(drums_bus)
                                          : (s == static_cast<int>(StemKind::Vocals)
                                                 ? ensure_bus(vocals_bus)
                                                 : ensure_bus(harm_bus)));

        const size_t n = std::min(max_frames, src.num_frames());
        const bool has_r = (src.right.size() >= n);
        const auto& ducks = duck_regions[static_cast<size_t>(s)];

        StereoEq3Band eq;
        const bool use_eq = bake_fx_and_key && mx.eq.enabled;
        if (use_eq) {
            eq.configure(static_cast<float>(sr), mx.eq);
        }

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
            if (use_eq) {
                eq.process_sample(l, r);
            }
            target.left[i]  += l * gain * pan_l;
            target.right[i] += r * gain * pan_r;
        }
    }

    // Mix Chords synth audio track if unmuted (and passes solo gate!) in CustomMix
    if (allow_chords_track && !chords_mixer->mute && (!any_solo || chords_mixer->solo)) {
        StereoBuffer& target = need_dsp ? ensure_bus(harm_bus) : mix;
        const size_t n   = std::min(max_frames, chords_synth->num_frames());
        const bool has_r = (chords_synth->right.size() >= n);
        const float g    = std::clamp(chords_mixer->gain, 0.0f, 2.0f);
        for (size_t i = 0; i < n; ++i) {
            target.left[i]  += chords_synth->left[i] * g;
            target.right[i] += (has_r ? chords_synth->right[i] : chords_synth->left[i]) * g;
        }
    }

    const bool do_slice = (range_end_sec > range_start_sec + 0.05);
    const double total_dur = static_cast<double>(max_frames) / static_cast<double>(sr);
    const double slice_s0  = do_slice ? std::clamp(range_start_sec, 0.0, std::max(0.0, total_dur - 0.05)) : 0.0;
    const double slice_s1  = do_slice ? std::clamp(range_end_sec, slice_s0 + 0.05, total_dur) : total_dur;

    if (!need_dsp) {
        // Optional timeline range slice (e.g. Loop [L1..L2]) AFTER per-track EQ warm-up & ducking
        if (do_slice) {
            mix = slice_stereo_buffer(mix, slice_s0, slice_s1);
        }
    } else {
        auto process_bus = [&](StereoBuffer& bus, PitchTimeProfile prof) {
            if (bus.empty()) return;
            if (do_slice) bus = slice_stereo_buffer(bus, slice_s0, slice_s1);
            bus = pitch_time_process_stereo(bus, master.speed, total_semi, master.preserve_formants, 0.0f, 0.0f, prof);
        };
        process_bus(drums_bus,  PitchTimeProfile::Drums);
        process_bus(vocals_bus, PitchTimeProfile::Vocal);
        process_bus(harm_bus,   PitchTimeProfile::Harmonic);

        const size_t out_n = std::max({drums_bus.num_frames(), vocals_bus.num_frames(), harm_bus.num_frames()});
        mix.sample_rate = sr;
        mix.left.assign(out_n, 0.0f);
        mix.right.assign(out_n, 0.0f);
        auto sum_into_mix = [&](const StereoBuffer& b) {
            const size_t n = std::min(out_n, b.num_frames());
            for (size_t i = 0; i < n; ++i) {
                mix.left[i]  += b.left[i];
                mix.right[i] += b.right[i];
            }
        };
        sum_into_mix(drums_bus);
        sum_into_mix(vocals_bus);
        sum_into_mix(harm_bus);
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
