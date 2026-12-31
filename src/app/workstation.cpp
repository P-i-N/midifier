#include "app/workstation.hpp"
#include "app/daw_widgets.hpp"
#include "app/icons.hpp"
#include "app/theme.hpp"

#include "core/audio_io.hpp"
#include "core/beat_grid.hpp"
#include "core/dsp.hpp"
#include "core/harmony.hpp"
#include "core/time_stretch.hpp"

#include "imgui_internal.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <ctime>
#include <iostream>
#include <sstream>

namespace stem {

namespace {

using ui_icons::Icon;

struct MeterOption {
    const char* label;
    int         beats_per_bar;
    int         beat_unit;
};

constexpr std::array<MeterOption, 6> kMeterOptions = {{
    {"4/4", 4, 4},
    {"3/4", 3, 4},
    {"2/4", 2, 4},
    {"6/8", 6, 8},
    {"5/4", 5, 4},
    {"7/8", 7, 8},
}};

void format_short_clock(double sec, char* buf, size_t cap) {
    if (sec < 0.0) sec = 0.0;
    const int total_ds = static_cast<int>(std::llround(sec * 10.0));
    const int mins     = (total_ds / 10) / 60;
    const int secs     = (total_ds / 10) % 60;
    const int ds       = total_ds % 10;
    std::snprintf(buf, cap, "%02d:%02d.%d", mins, secs, ds);
}

std::string path_component_utf8(const std::filesystem::path& p) {
    if (p.empty()) return {};
    const auto u8 = p.u8string();
    return std::string(reinterpret_cast<const char*>(u8.data()), u8.size());
}

std::string trim_ascii_whitespace(std::string s) {
    while (!s.empty() && (s.front() == ' ' || s.front() == '\t' || s.front() == '\r' || s.front() == '\n')) {
        s.erase(s.begin());
    }
    while (!s.empty() && (s.back() == ' ' || s.back() == '\t' || s.back() == '\r' || s.back() == '\n')) {
        s.pop_back();
    }
    return s;
}

std::string song_title_from_path(const std::filesystem::path& p) {
    if (p.empty()) return {};
    const std::string fn = path_component_utf8(p.filename());
    if (fn == "session.json" && p.has_parent_path()) {
        return trim_ascii_whitespace(path_component_utf8(p.parent_path().filename()));
    }
    const std::string stem_name = trim_ascii_whitespace(path_component_utf8(p.stem()));
    return stem_name.empty() ? trim_ascii_whitespace(fn) : stem_name;
}

void rebuild_waveform_mips(WaveformEnvelope& env) {
    const size_t n0 = env.max_val.size();
    if (n0 == 0) {
        env.min_mip1.clear();
        env.max_mip1.clear();
        env.min_mip2.clear();
        env.max_mip2.clear();
        return;
    }
    const size_t n1 = (n0 + 7) / 8;
    env.min_mip1.resize(n1);
    env.max_mip1.resize(n1);
    for (size_t i = 0; i < n1; ++i) {
        const size_t a = i * 8;
        const size_t b = std::min(n0, a + 8);
        float lo = env.min_val[a], hi = env.max_val[a];
        for (size_t k = a + 1; k < b; ++k) {
            lo = std::min(lo, env.min_val[k]);
            hi = std::max(hi, env.max_val[k]);
        }
        env.min_mip1[i] = lo;
        env.max_mip1[i] = hi;
    }
    const size_t n2 = (n1 + 7) / 8;
    env.min_mip2.resize(n2);
    env.max_mip2.resize(n2);
    for (size_t i = 0; i < n2; ++i) {
        const size_t a = i * 8;
        const size_t b = std::min(n1, a + 8);
        float lo = env.min_mip1[a], hi = env.max_mip1[a];
        for (size_t k = a + 1; k < b; ++k) {
            lo = std::min(lo, env.min_mip1[k]);
            hi = std::max(hi, env.max_mip1[k]);
        }
        env.min_mip2[i] = lo;
        env.max_mip2[i] = hi;
    }
}

inline void sample_waveform_span(const WaveformEnvelope& wf, int b0, int b1, float& out_lo, float& out_hi) {
    float lo = 0.0f, hi = 0.0f;
    const int span = b1 - b0 + 1;
    if (span >= 128 && !wf.max_mip2.empty()) {
        const int m0 = std::max(0, b0 >> 6);
        const int m1 = std::min(static_cast<int>(wf.max_mip2.size()) - 1, b1 >> 6);
        for (int mi = m0; mi <= m1; ++mi) {
            lo = std::min(lo, wf.min_mip2[static_cast<size_t>(mi)]);
            hi = std::max(hi, wf.max_mip2[static_cast<size_t>(mi)]);
        }
    } else if (span >= 16 && !wf.max_mip1.empty()) {
        const int m0 = std::max(0, b0 >> 3);
        const int m1 = std::min(static_cast<int>(wf.max_mip1.size()) - 1, b1 >> 3);
        for (int mi = m0; mi <= m1; ++mi) {
            lo = std::min(lo, wf.min_mip1[static_cast<size_t>(mi)]);
            hi = std::max(hi, wf.max_mip1[static_cast<size_t>(mi)]);
        }
    } else {
        for (int bi = b0; bi <= b1; ++bi) {
            lo = std::min(lo, wf.min_val[static_cast<size_t>(bi)]);
            hi = std::max(hi, wf.max_val[static_cast<size_t>(bi)]);
        }
    }
    out_lo = lo;
    out_hi = hi;
}

WaveformEnvelope build_waveform_envelope(const StereoBuffer& buf, int bucket_size = 256) {
    WaveformEnvelope env;
    env.samples_per_bucket = std::max(16, bucket_size);
    env.sample_rate        = buf.sample_rate > 0 ? buf.sample_rate : 44100;
    const size_t n         = buf.num_frames();
    if (n == 0) return env;

    const size_t n_buckets = (n + static_cast<size_t>(env.samples_per_bucket) - 1) /
                             static_cast<size_t>(env.samples_per_bucket);
    env.min_val.resize(n_buckets, 0.0f);
    env.max_val.resize(n_buckets, 0.0f);

    const bool has_r = (buf.right.size() == buf.left.size());
    for (size_t b = 0; b < n_buckets; ++b) {
        const size_t i0 = b * static_cast<size_t>(env.samples_per_bucket);
        const size_t i1 = std::min(n, i0 + static_cast<size_t>(env.samples_per_bucket));
        float lo = 1.0f, hi = -1.0f;
        for (size_t i = i0; i < i1; ++i) {
            const float v = has_r ? 0.5f * (buf.left[i] + buf.right[i]) : buf.left[i];
            lo = std::min(lo, v);
            hi = std::max(hi, v);
        }
        env.min_val[b] = std::clamp(lo, -1.0f, 1.0f);
        env.max_val[b] = std::clamp(hi, -1.0f, 1.0f);
    }
    rebuild_waveform_mips(env);
    return env;
}

void draw_waveform_envelope(
    ImDrawList*             dl,
    const WaveformEnvelope& wf,
    ImVec2                  c_min,
    ImVec2                  c_max,
    double                  view_t0,
    float                   px_per_s,
    ImU32                   col) {
    if (wf.empty() || c_max.x <= c_min.x || c_max.y <= c_min.y) return;
    const float canvas_w = c_max.x - c_min.x;
    const float mid_y    = 0.5f * (c_min.y + c_max.y);
    const float half_h   = 0.44f * (c_max.y - c_min.y);
    const double inv_b_sec = static_cast<double>(wf.sample_rate) / static_cast<double>(wf.samples_per_bucket);
    const int px_count   = static_cast<int>(canvas_w);
    const int max_b      = static_cast<int>(wf.max_val.size()) - 1;

    const ImVec4 base_v   = ImGui::ColorConvertU32ToFloat4(col);
    const ImU32  axis_col = detail::to_u32(base_v, 0.22f);
    dl->AddLine(ImVec2(c_min.x, mid_y), ImVec2(c_max.x, mid_y), axis_col, 1.0f);

    const ImU32 body_col = detail::to_u32(base_v, 0.56f);
    const ImU32 core_col = detail::to_u32(detail::lift(base_v, current_daw_theme().is_light ? -0.05f : 0.14f), 0.92f);

    constexpr int   kStepPx = 2;
    constexpr float kColW   = 1.9f;
    const double inv_px_s   = 1.0 / static_cast<double>(px_per_s);
    for (int px_i = 0; px_i < px_count; px_i += kStepPx) {
        const double t_a = view_t0 + static_cast<double>(px_i) * inv_px_s;
        const double t_b = t_a + static_cast<double>(kStepPx) * inv_px_s;
        if (t_b < 0.0) continue;
        const int b0 = std::max(0, static_cast<int>(std::floor(t_a * inv_b_sec)));
        if (b0 > max_b) break;
        const int b1 = std::min(max_b, std::max(b0, static_cast<int>(std::ceil(t_b * inv_b_sec))));
        float lo = 0.0f, hi = 0.0f;
        sample_waveform_span(wf, b0, b1, lo, hi);
        const float x  = c_min.x + static_cast<float>(px_i);
        const float y0 = mid_y - hi * half_h;
        const float y1 = mid_y - lo * half_h;
        if (y1 - y0 >= 0.8f) {
            dl->AddRectFilled(ImVec2(x, y0), ImVec2(x + kColW, y1), body_col);
            const float cy0 = mid_y - hi * half_h * 0.62f;
            const float cy1 = mid_y - lo * half_h * 0.62f;
            if (cy1 - cy0 >= 0.8f) {
                dl->AddRectFilled(ImVec2(x, cy0), ImVec2(x + kColW, cy1), core_col);
            }
        }
    }
}

void merge_time_range(std::vector<std::pair<double, double>>& ranges, double t0, double t1) {
    if (t1 <= t0 + 1e-4) return;
    ranges.push_back({t0, t1});
    std::sort(ranges.begin(), ranges.end(), [](const auto& a, const auto& b) { return a.first < b.first; });
    std::vector<std::pair<double, double>> merged;
    merged.reserve(ranges.size());
    for (const auto& r : ranges) {
        if (!merged.empty() && r.first <= merged.back().second + 0.04) {
            merged.back().second = std::max(merged.back().second, r.second);
        } else {
            merged.push_back(r);
        }
    }
    ranges = std::move(merged);
}

void draw_waveform_envelope_progressive(
    ImDrawList*                                   dl,
    const WaveformEnvelope&                       wf,
    const WaveformEnvelope*                       unproc_fallback_wf,
    ImVec2                                        c_min,
    ImVec2                                        c_max,
    double                                        view_t0,
    float                                         px_per_s,
    ImU32                                         processed_col,
    ImU32                                         unprocessed_col,
    const std::vector<std::pair<double, double>>& processed_ranges) {
    if (c_max.x <= c_min.x || c_max.y <= c_min.y) return;
    const float canvas_w = c_max.x - c_min.x;
    const float mid_y    = 0.5f * (c_min.y + c_max.y);
    const float half_h   = 0.44f * (c_max.y - c_min.y);
    const int px_count   = static_cast<int>(canvas_w);

    const ImVec4 p_base  = ImGui::ColorConvertU32ToFloat4(processed_col);
    const ImU32  p_body  = detail::to_u32(p_base, 0.56f);
    const ImU32  p_core  = detail::to_u32(detail::lift(p_base, current_daw_theme().is_light ? -0.05f : 0.14f), 0.92f);
    const ImVec4 u_base  = ImGui::ColorConvertU32ToFloat4(unprocessed_col);
    const ImU32  u_body  = detail::to_u32(u_base, u_base.w * 0.65f);
    const ImU32  u_core  = detail::to_u32(u_base, u_base.w);
    dl->AddLine(ImVec2(c_min.x, mid_y), ImVec2(c_max.x, mid_y), detail::to_u32(u_base, 0.25f), 1.0f);

    constexpr int   kStepPx = 2;
    constexpr float kColW   = 1.9f;
    const double inv_px_s   = 1.0 / static_cast<double>(px_per_s);
    size_t r_idx            = 0;
    const size_t n_ranges   = processed_ranges.size();

    for (int px_i = 0; px_i < px_count; px_i += kStepPx) {
        const double t_a   = view_t0 + static_cast<double>(px_i) * inv_px_s;
        const double t_b   = t_a + static_cast<double>(kStepPx) * inv_px_s;
        if (t_b < 0.0) continue;
        const double t_mid = 0.5 * (t_a + t_b);
        while (r_idx < n_ranges && processed_ranges[r_idx].second < t_mid) ++r_idx;
        const bool is_done = (r_idx < n_ranges && t_mid >= processed_ranges[r_idx].first);
        const WaveformEnvelope* src = is_done ? &wf : (unproc_fallback_wf ? unproc_fallback_wf : &wf);
        if (!src || src->empty()) continue;

        const double inv_b_sec = static_cast<double>(src->sample_rate) / static_cast<double>(src->samples_per_bucket);
        const int max_b        = static_cast<int>(src->max_val.size()) - 1;
        const int b0           = std::max(0, static_cast<int>(std::floor(t_a * inv_b_sec)));
        if (b0 > max_b) continue;
        const int b1 = std::min(max_b, std::max(b0, static_cast<int>(std::ceil(t_b * inv_b_sec))));
        float lo = 0.0f, hi = 0.0f;
        sample_waveform_span(*src, b0, b1, lo, hi);
        const float x  = c_min.x + static_cast<float>(px_i);
        const float y0 = mid_y - hi * half_h;
        const float y1 = mid_y - lo * half_h;
        if (y1 - y0 >= 0.8f) {
            dl->AddRectFilled(ImVec2(x, y0), ImVec2(x + kColW, y1), is_done ? p_body : u_body);
            const float cy0 = mid_y - hi * half_h * 0.62f;
            const float cy1 = mid_y - lo * half_h * 0.62f;
            if (cy1 - cy0 >= 0.8f) {
                dl->AddRectFilled(ImVec2(x, cy0), ImVec2(x + kColW, cy1), is_done ? p_core : u_core);
            }
        }
    }
}

void draw_diagonal_hatch(ImDrawList* dl, ImVec2 r_min, ImVec2 r_max, ImU32 line_col, float spacing = 10.0f) {
    if (r_max.x <= r_min.x || r_max.y <= r_min.y) return;
    const float h = r_max.y - r_min.y;
    for (float x = r_min.x - h; x < r_max.x; x += spacing) {
        const float t0 = std::max(0.0f, r_min.x - x);
        const float t1 = std::min(h, r_max.x - x);
        if (t1 > t0 + 0.25f) {
            dl->AddLine(ImVec2(x + t0, r_max.y - t0), ImVec2(x + t1, r_max.y - t1), line_col, 1.0f);
        }
    }
}

void draw_guitar_chord_diagram(
    ImDrawList*                       dl,
    ImVec2                            f0,
    float                             fw,
    float                             fh,
    const std::array<int, 6>&         frets,
    const DawThemePalette&            th,
    bool                              compact,
    bool                              has_capo = false,
    const std::array<const char*, 6>* str_names = nullptr) {
    if (fw < 26.0f || fh < 22.0f) return;
    int min_f = 99, max_f = 0;
    for (int f : frets) {
        if (f > 0) { min_f = std::min(min_f, f); max_f = std::max(max_f, f); }
    }
    const int base_f       = (max_f <= 4 || min_f == 99) ? 1 : min_f;
    const float pad_x      = compact ? 5.0f : 12.0f;
    const ImVec4 gold_ink  = detail::legible_gold(th);

    dl->AddRectFilled(f0, ImVec2(f0.x + fw, f0.y + fh), detail::to_u32(th.bg_canvas), compact ? 2.5f : 4.0f);
    // Nut / Capo top bar (highlighted in legible gold when Capo is applied on open/1st-position shapes!)
    const ImVec4 nut_col = (base_f == 1 && has_capo) ? gold_ink : th.text_primary;
    dl->AddLine(f0, ImVec2(f0.x + fw, f0.y), detail::to_u32(nut_col), base_f == 1 ? (compact ? 2.4f : 3.2f) : 1.0f);
    for (int r = 1; r <= 4; ++r) {
        const float y = f0.y + fh * (static_cast<float>(r) / 4.0f);
        dl->AddLine(ImVec2(f0.x, y), ImVec2(f0.x + fw, y), detail::to_u32(th.border), 1.0f);
    }
    static constexpr std::array<const char*, 6> kDefaultStrNames = {"E","A","D","G","B","e"};
    const auto& s_names = str_names ? *str_names : kDefaultStrNames;
    const float dot_r = compact ? std::clamp(fw * 0.068f, 2.2f, 4.2f) : std::clamp(std::min(fw, fh) * 0.055f, 4.2f, 6.5f);
    // Draw authentic rounded barre capsule when all inner strings are held on or above min_f with no open strings
    bool has_open = false;
    int barre_lo = 6, barre_hi = -1;
    for (int s = 0; s < 6; ++s) {
        const int f = frets[static_cast<size_t>(s)];
        if (f == 0) has_open = true;
        if (f > 0 && f == min_f) {
            barre_lo = std::min(barre_lo, s);
            barre_hi = std::max(barre_hi, s);
        }
    }
    if (!has_open && min_f > 0 && min_f < 99 && barre_hi > barre_lo) {
        bool valid_barre = true;
        for (int s = barre_lo; s <= barre_hi; ++s) {
            if (frets[static_cast<size_t>(s)] < min_f) { valid_barre = false; break; }
        }
        if (valid_barre) {
            const float rel_b = static_cast<float>(min_f - base_f) + 0.5f;
            if (rel_b >= 0.0f && rel_b <= 4.0f) {
                const float x_lo = f0.x + pad_x + static_cast<float>(barre_lo) * ((fw - 2.0f * pad_x) / 5.0f);
                const float x_hi = f0.x + pad_x + static_cast<float>(barre_hi) * ((fw - 2.0f * pad_x) / 5.0f);
                const float yb   = f0.y + fh * (rel_b / 4.0f);
                dl->AddRectFilled(ImVec2(x_lo - dot_r, yb - dot_r * 0.85f),
                                  ImVec2(x_hi + dot_r, yb + dot_r * 0.85f),
                                  detail::to_u32(th.accent, 0.92f), dot_r);
            }
        }
    }
    for (int s = 0; s < 6; ++s) {
        const float x = f0.x + pad_x + static_cast<float>(s) * ((fw - 2.0f * pad_x) / 5.0f);
        dl->AddLine(ImVec2(x, f0.y), ImVec2(x, f0.y + fh), detail::to_u32(th.text_secondary, 0.72f), 1.0f);
        const int f = frets[static_cast<size_t>(s)];
        if (f < 0) {
            if (compact) {
                dl->AddLine(ImVec2(x - 2.2f, f0.y - 6.5f), ImVec2(x + 2.2f, f0.y - 2.2f), detail::to_u32(th.danger), 1.2f);
                dl->AddLine(ImVec2(x + 2.2f, f0.y - 6.5f), ImVec2(x - 2.2f, f0.y - 2.2f), detail::to_u32(th.danger), 1.2f);
            } else {
                dl->AddText(ImVec2(x - 3.5f, f0.y - 15.0f), detail::to_u32(th.danger), "x");
            }
        } else if (f == 0) {
            dl->AddCircle(ImVec2(x, f0.y - (compact ? 4.5f : 7.0f)), compact ? 2.3f : 3.8f, detail::to_u32(th.cta_green), 12, 1.3f);
        } else {
            const float rel = static_cast<float>(f - base_f) + 0.5f;
            if (rel >= 0.0f && rel <= 4.0f) {
                const float y = f0.y + fh * (rel / 4.0f);
                dl->AddCircleFilled(ImVec2(x, y), dot_r, detail::to_u32(th.accent), 14);
            }
        }
        if (!compact) {
            const char* sn = s_names[static_cast<size_t>(s)];
            const float sw = ImGui::CalcTextSize(sn).x;
            dl->AddText(ImVec2(x - sw * 0.5f, f0.y + fh + 2.0f), detail::to_u32(th.text_disabled), sn);
        }
    }
    if (base_f > 1) {
        char bf[12];
        std::snprintf(bf, sizeof(bf), compact ? "%d" : "%dfr", base_f);
        dl->AddText(ImVec2(f0.x + fw + (compact ? 2.0f : 5.0f), f0.y + 1.0f), detail::to_u32(gold_ink), bf);
    }
}

} // namespace

ImVec4 stem_color_vec4(StemKind stem, float alpha) {
    return themed_stem_color_vec4(stem, alpha);
}

void WorkstationUI::apply_stem_theme(DawThemeId id, bool persist) {
    apply_daw_theme(id, persist);
}

WorkstationUI::WorkstationUI(
    AudioEngine&                 audio_engine,
    const std::filesystem::path& models_dir,
    int                          vulkan_device,
    bool                         force_cpu)
    : audio_(audio_engine),
      models_dir_(models_dir),
      vulkan_device_(vulkan_device),
      force_cpu_(force_cpu) {
    refresh_yt_dlp_status();
}

void WorkstationUI::refresh_yt_dlp_status(const std::filesystem::path& explicit_path) {
    yt_dlp_status_        = detect_yt_dlp(explicit_path);
    last_yt_dlp_probe_tp_ = std::chrono::steady_clock::now();
}

WorkstationUI::~WorkstationUI() {
    shutdown_gracefully();
}

void WorkstationUI::cancel_active_job() {
    if (is_busy()) {
        worker_cancel_requested_.store(true, std::memory_order_release);
    }
}

void WorkstationUI::set_theme(DawThemeId id, bool persist) {
    apply_stem_theme(id, persist);
    if (persist) {
        theme_preview_active_     = false;
        theme_preview_suppressed_ = false;
        theme_preview_saved_id_   = id;
    }
}

void WorkstationUI::cancel_theme_preview(bool suppress_until_mouse_moves) {
    if (theme_preview_active_) {
        const DawThemeId restore = theme_preview_saved_id_;
        theme_preview_active_    = false;
        if (current_daw_theme().id != restore) {
            apply_stem_theme(restore, false);
        }
    }
    if (suppress_until_mouse_moves && ImGui::GetCurrentContext()) {
        theme_preview_suppressed_ = true;
        theme_preview_suppress_mp_ = ImGui::GetIO().MousePos;
    } else if (!suppress_until_mouse_moves) {
        theme_preview_suppressed_ = false;
    }
}

void WorkstationUI::shutdown_gracefully() {
    cancel_theme_preview();
    worker_cancel_requested_.store(true, std::memory_order_release);
    if (worker_thread_.joinable()) {
        worker_thread_.join();
    }
    worker_busy_.store(false, std::memory_order_release);
    wait_for_audio_cache_writer();
    wait_for_song_backup_writer();
}

void WorkstationUI::enable_state_persistence(const std::filesystem::path& state_dir) {
    state_dir_                 = state_dir.empty() ? default_app_state_dir() : state_dir;
    state_persistence_enabled_ = !state_dir_.empty();
    last_autosave_tp_          = std::chrono::steady_clock::now();
}

void WorkstationUI::enable_song_backup(const std::filesystem::path& backup_dir) {
    backup_root_dir_     = backup_dir.empty() ? default_song_backup_dir() : backup_dir;
    song_backup_enabled_ = !backup_root_dir_.empty();
    if (song_backup_enabled_) {
        std::error_code ec;
        std::filesystem::create_directories(backup_root_dir_, ec);
        refresh_recent_song_backups();
    }
}

void WorkstationUI::refresh_recent_song_backups() {
    if (!song_backup_enabled_ || backup_root_dir_.empty()) {
        recent_backups_.clear();
        return;
    }
    recent_backups_ = list_recent_song_backups(backup_root_dir_);
}

void WorkstationUI::wait_for_song_backup_writer() {
    if (backup_writer_thread_.joinable()) {
        backup_writer_thread_.join();
    }
    backup_writer_busy_.store(false, std::memory_order_release);
    if (backup_dirty_recents_.exchange(false, std::memory_order_acq_rel)) {
        refresh_recent_song_backups();
    }
}

void WorkstationUI::schedule_song_backup_sync(const SongBackupWriteOptions& opts) {
    if (!song_backup_enabled_ || !has_session_ || backup_root_dir_.empty()) return;
    wait_for_song_backup_writer();

    if (active_backup_dir_.empty()) {
        active_backup_dir_ = resolve_song_backup_dir(backup_root_dir_, project_.session.source_path);
    }
    if (active_backup_dir_.empty()) return;

    sync_ui_state_to_project();

    // Build a lightweight snapshot copying only the audio buffers requested by `opts`
    StemProject snap;
    snap.ui                               = project_.ui;
    snap.session.workflow_stage           = project_.session.workflow_stage;
    snap.session.source_path              = project_.session.source_path;
    snap.session.gpu_device_name          = project_.session.gpu_device_name;
    snap.session.used_vulkan              = project_.session.used_vulkan;
    snap.session.dynamic_tempo            = project_.session.dynamic_tempo;
    snap.session.used_separator_kind      = project_.session.used_separator_kind;
    snap.session.extracted_stem_mask      = project_.session.extracted_stem_mask;
    snap.session.sample_rate              = project_.session.sample_rate;
    snap.session.duration_sec             = project_.session.duration_sec;
    snap.session.song_start_sec           = project_.session.song_start_sec;
    snap.session.song_end_sec             = project_.session.song_end_sec;
    snap.session.initial_beat_grid        = project_.session.initial_beat_grid;
    snap.session.source_beat_grid         = project_.session.source_beat_grid;
    snap.session.beat_grid                = project_.session.beat_grid;
    snap.session.tempo_warp               = project_.session.tempo_warp;
    snap.session.harmony                  = project_.session.harmony;
    snap.session.master                   = project_.session.master;
    snap.session.track_mixer              = project_.session.track_mixer;
    snap.session.stem_rms_db              = project_.session.stem_rms_db;
    snap.session.stem_duck_regions        = project_.session.stem_duck_regions;

    if (opts.write_source_copy &&
        (project_.session.source_path.empty() || !std::filesystem::is_regular_file(project_.session.source_path))) {
        snap.session.source_audio = project_.session.source_audio;
    }
    if (opts.write_stems) {
        if (opts.single_stem_only >= 0 && opts.single_stem_only < kNumStems) {
            const size_t si = static_cast<size_t>(opts.single_stem_only);
            snap.session.stems_audio[si] = project_.session.stems_audio[si];
        } else {
            snap.session.trimmed_source_audio = project_.session.trimmed_source_audio;
            snap.session.stems_audio          = project_.session.stems_audio;
        }
    }
    const auto target_dir = active_backup_dir_;
    backup_writer_busy_.store(true, std::memory_order_release);
    backup_writer_thread_ = std::thread([this, target_dir, opts, p = std::move(snap)]() {
        try {
            save_song_backup(target_dir, p, opts);
            backup_dirty_recents_.store(true, std::memory_order_release);
        } catch (...) {
        }
        backup_writer_busy_.store(false, std::memory_order_release);
    });
}

void WorkstationUI::save_active_song_backup_metadata(bool wait_for_writer, bool write_chord_chart, bool mark_recents_dirty) {
    if (!song_backup_enabled_ || !has_session_ || active_backup_dir_.empty()) return;
    if (wait_for_writer) {
        wait_for_song_backup_writer();
    } else if (backup_writer_busy_.load(std::memory_order_acquire)) {
        return;
    }

    sync_ui_state_to_project(wait_for_writer || !audio_.is_playing());
    SongBackupWriteOptions opts;
    opts.write_source_copy = false;
    opts.write_stems       = false;
    opts.write_chord_chart = write_chord_chart;
    try {
        save_song_backup(active_backup_dir_, project_, opts);
        if (mark_recents_dirty) {
            backup_dirty_recents_.store(true, std::memory_order_release);
        }
    } catch (...) {
    }
}

void WorkstationUI::sync_ui_state_to_project(bool include_live_playhead) {
    auto& u = project_.ui;
    u.view_stage             = has_session_ ? view_stage_ : WorkflowStage::Empty;
    if (include_live_playhead) {
        u.playhead_sec       = has_session_ ? std::max(0.0, audio_.position_seconds()) : 0.0;
    }
    u.metronome_enabled      = audio_.metronome_enabled();
    u.metronome_count_in_bars = std::clamp(project_.session.master.count_in_bars, 0, 2);
    u.follow_playhead        = follow_playhead_;
    u.snap_grid_div          = static_cast<int>(snap_grid_div_);
    u.snap_to_grid           = (snap_grid_div_ != SnapGridDiv::Off);
    u.beat_view_px_per_sec   = beat_view_px_per_sec_;
    u.beat_view_scroll_s     = beat_view_scroll_s_;
    u.timeline_scroll_s      = timeline_scroll_s_;
    u.selected_pivot_index   = selected_pivot_index_;
    u.timeline_tool          = static_cast<int>(timeline_tool_);
    u.duck_paint_gain_db     = duck_paint_gain_db_;
    u.duck_paint_fade_ms     = duck_paint_fade_ms_;
    u.separator_model_mode   = separator_model_mode_;
    u.separation_speed_mode  = separation_speed_mode_;
    u.auto_prune_silent      = auto_prune_silent_;
    u.stem_decode_mask       = stem_decode_mask_;
    u.export_preset          = static_cast<int>(export_preset_);
    u.export_format          = static_cast<int>(export_format_);
    u.export_include_silent  = export_include_silent_;
    u.export_bake_fx         = export_bake_fx_;
    u.save_embed_stems       = save_embed_stems_;
}

void WorkstationUI::apply_ui_state_from_project(const ProjectUiState& u) {
    follow_playhead_        = u.follow_playhead;
    snap_grid_div_          = static_cast<SnapGridDiv>(std::clamp(u.snap_grid_div, 0, 4));
    beat_view_px_per_sec_   = std::clamp(u.beat_view_px_per_sec, 3.0f, 600.0f);
    beat_view_scroll_s_     = std::max(0.0f, u.beat_view_scroll_s);
    timeline_scroll_s_      = std::max(0.0f, u.timeline_scroll_s);
    selected_pivot_index_   = std::max(0, u.selected_pivot_index);
    timeline_tool_          = static_cast<TimelineTool>(std::clamp(u.timeline_tool, 0, 1));
    duck_paint_gain_db_     = std::clamp(u.duck_paint_gain_db, -96.0f, 0.0f);
    duck_paint_fade_ms_     = std::clamp(u.duck_paint_fade_ms, 2.0f, 500.0f);
    separator_model_mode_   = std::clamp(u.separator_model_mode, 0, kNumSeparatorKinds - 1);
    separation_speed_mode_  = std::clamp(u.separation_speed_mode, 0, 2);
    auto_prune_silent_      = u.auto_prune_silent;
    stem_decode_mask_       = u.stem_decode_mask ? u.stem_decode_mask : kStemMaskDefault10;
    export_preset_          = static_cast<ExportPreset>(std::clamp(u.export_preset, 0, 7));
    export_format_          = static_cast<ExportFormat>(std::clamp(u.export_format, 0, 6));
    export_include_silent_  = u.export_include_silent;
    export_bake_fx_         = u.export_bake_fx;
    save_embed_stems_       = u.save_embed_stems;
    project_.session.master.count_in_bars = std::clamp(u.metronome_count_in_bars, 0, 2);
    audio_.sync_master(project_.session.master);
    if (fission_avail_probed_ || model_setup_checked_) {
        refresh_fission_model_availability();
    }
}

void WorkstationUI::wait_for_audio_cache_writer() {
    if (cache_writer_thread_.joinable()) {
        cache_writer_thread_.join();
    }
}

void WorkstationUI::schedule_audio_cache_sync() {
    if (!state_persistence_enabled_ || !has_session_ || state_dir_.empty()) return;
    wait_for_audio_cache_writer();

    const auto now_ns = std::chrono::duration_cast<std::chrono::nanoseconds>(
                            std::chrono::steady_clock::now().time_since_epoch())
                            .count();
    const std::string next_id =
        std::to_string(now_ns) + "_" + std::to_string(++audio_cache_seq_);
    audio_cache_id_ = next_id;

    // Copy only the immutable raw audio buffers needed for cache write
    StemSession snap;
    snap.source_path          = project_.session.source_path;
    snap.sample_rate          = project_.session.sample_rate;
    const bool need_src_copy  = !project_.session.source_audio.empty() &&
                                (snap.source_path.empty() || !std::filesystem::is_regular_file(snap.source_path));
    if (need_src_copy) {
        snap.source_audio = project_.session.source_audio;
    }
    snap.trimmed_source_audio = project_.session.trimmed_source_audio;
    snap.stems_audio          = project_.session.stems_audio;

    const auto dir = state_dir_;
    cache_writer_thread_ = std::thread([this, dir, next_id, s = std::move(snap)]() {
        try {
            save_audio_cache(dir, next_id, s);
            std::lock_guard<std::mutex> lk(cache_mutex_);
            audio_cache_written_id_ = next_id;
        } catch (...) {
        }
    });
}

std::string WorkstationUI::serialize_current_last_state_json(const AppWindowState* window_override) const {
    std::string cache_id;
    {
        std::lock_guard<std::mutex> lk(cache_mutex_);
        cache_id = audio_cache_written_id_;
    }
    AppWindowState win;
    if (window_override) {
        win = *window_override;
    } else if (window_state_provider_) {
        win = window_state_provider_();
    }
    return serialize_last_state_json_string(project_, has_session_, current_project_path_, cache_id, win);
}

void WorkstationUI::save_last_state(const AppWindowState* window_override, bool wait_for_cache) {
    if (!state_persistence_enabled_ && !song_backup_enabled_) return;
    // If the user closes the window while startup restore is still loading in the background,
    // or during first-run setup before required models are installed, never overwrite their saved
    // previous session with an empty `has_session = false` file!
    if ((startup_restore_in_flight_ || (model_setup_checked_ && !model_setup_.models_ready)) && !has_session_) return;
    if (wait_for_cache) {
        wait_for_audio_cache_writer();
        wait_for_song_backup_writer();
    }
    const bool include_playhead = wait_for_cache || !audio_.is_playing();
    sync_ui_state_to_project(include_playhead);
    try {
        const std::string payload = serialize_current_last_state_json(window_override);
        const bool changed        = (payload != last_saved_state_json_);
        if (!wait_for_cache && !changed) {
            return;
        }
        if (state_persistence_enabled_ && !state_dir_.empty()) {
            write_last_state_json_atomic(state_dir_, payload);
        }
        if (song_backup_enabled_ && has_session_ && !active_backup_dir_.empty() && (changed || wait_for_cache)) {
            save_active_song_backup_metadata(wait_for_cache, /*write_chord_chart=*/wait_for_cache, /*mark_recents_dirty=*/wait_for_cache);
        }
        last_saved_state_json_ = payload;
    } catch (...) {
    }
}

void WorkstationUI::maybe_autosave_last_state() {
    if (!state_persistence_enabled_ && !song_backup_enabled_) return;
    if (is_busy() || is_any_timeline_drag_active()) return;
    if (model_setup_checked_ && !model_setup_.models_ready && !has_session_) return;
    const auto now = std::chrono::steady_clock::now();
    if (std::chrono::duration_cast<std::chrono::milliseconds>(now - last_autosave_tp_).count() < 3000) {
        return;
    }
    last_autosave_tp_ = now;
    // Wait until initial async audio cache finishes before publishing a new session JSON referencing it
    if (state_persistence_enabled_ && has_session_ && !audio_cache_id_.empty()) {
        std::lock_guard<std::mutex> lk(cache_mutex_);
        if (audio_cache_written_id_ != audio_cache_id_) return;
    }
    save_last_state(nullptr, false);
}

namespace {

uint64_t compute_chords_synth_signature(const StemSession& sess) {
    if (!sess.harmony.analyzed || sess.harmony.chords.empty()) return 0;
    const auto& bg   = sess.active_beat_grid();
    const double dur = sess.active_duration_sec();
    uint64_t h       = 14695981039346656037ULL;
    auto mix_u64     = [&](uint64_t v) { h ^= v; h *= 1099511628211ULL; };
    mix_u64(static_cast<uint64_t>(sess.chords_mixer.waveform));
    mix_u64(static_cast<uint64_t>(std::llround(dur * 1000.0)));
    mix_u64(static_cast<uint64_t>(bg.beats_sec.size()));
    mix_u64(static_cast<uint64_t>(sess.harmony.chords.size()));
    for (const auto& c : sess.harmony.chords) {
        mix_u64(static_cast<uint64_t>(c.root_pc + 16));
        mix_u64(static_cast<uint64_t>(c.bass_pc + 16));
        mix_u64(static_cast<uint64_t>(std::llround(c.start_sec * 1000.0)));
        mix_u64(static_cast<uint64_t>(std::llround(c.end_sec * 1000.0)));
        for (char ch : c.quality) mix_u64(static_cast<unsigned char>(ch));
    }
    return h;
}

} // namespace

bool WorkstationUI::start_restore_last_state_async(bool restore_session) {
    if (!state_persistence_enabled_ || state_dir_.empty()) return false;
    // Fast metadata-only JSON read (<1 ms, zero audio I/O) so preferences apply on Frame 1
    // and the window becomes visible immediately while heavy audio/stems load in the background!
    auto meta = load_last_state(state_dir_, /*load_audio_session=*/false, nullptr);
    if (!meta.has_value()) return false;

    apply_ui_state_from_project(meta->project.ui);
    project_.ui = meta->project.ui;
    audio_.set_metronome(project_.ui.metronome_enabled);
    audio_.set_metronome_volume(project_.ui.metronome_volume);

    if (!restore_session || !meta->has_session) {
        return false;
    }

    if (is_busy()) return false;
    if (worker_thread_.joinable()) worker_thread_.join();

    audio_.stop();
    clear_live_job_visuals();
    startup_restore_in_flight_ = true;
    active_job_kind_           = ActiveJobKind::LoadBackup;

    const std::string title = meta->project.session.source_path.empty()
                                  ? (meta->current_project_path.empty()
                                         ? std::string("Previous Session")
                                         : meta->current_project_path.filename().string())
                                  : meta->project.session.source_path.filename().string();
    loading_song_title_ = !meta->project.session.source_path.empty()
                              ? song_title_from_path(meta->project.session.source_path)
                              : song_title_from_path(meta->current_project_path);

    worker_cancel_requested_.store(false, std::memory_order_release);
    worker_busy_.store(true, std::memory_order_release);
    worker_progress_.store(0.03f, std::memory_order_relaxed);
    worker_start_tp_ = std::chrono::steady_clock::now();
    {
        std::lock_guard<std::mutex> lk(worker_mutex_);
        worker_job_title_  = title;
        worker_stage_msg_  = "Restoring Previous Session";
        worker_detail_msg_ = "Opening " + title + "...";
        reset_completed_worker_outputs_locked();
    }
    status_msg_ = "Restoring previous session: " + title + "...";

    const auto state_dir = state_dir_;
    worker_thread_ = std::thread([this, state_dir]() {
        try {
            auto prog_cb = [this](float p, const std::string& stage, const std::string& detail) {
                worker_progress_.store(std::clamp(p, 0.0f, 0.99f), std::memory_order_relaxed);
                std::lock_guard<std::mutex> lk(worker_mutex_);
                if (!stage.empty())  worker_stage_msg_  = stage;
                if (!detail.empty()) worker_detail_msg_ = detail;
            };

            std::string warn;
            auto loaded = load_last_state(state_dir, true, &warn, prog_cb, &worker_cancel_requested_);
            if (worker_cancel_requested_.load(std::memory_order_acquire)) {
                std::lock_guard<std::mutex> lk(worker_mutex_);
                worker_cancelled_notice_ = true;
            } else {
                CompletedLoadedProject done;
                done.origin      = LoadedProjectOrigin::StartupRestore;
                done.warning_msg = std::move(warn);
                if (loaded.has_value() && loaded->has_session) {
                    done.has_session    = true;
                    done.project        = std::move(loaded->project);
                    done.project_path   = std::move(loaded->current_project_path);
                    done.audio_cache_id = std::move(loaded->audio_cache_id);

                    // Precompute waveform envelopes & chord synth audio off the UI thread (<1 ms handoff!)
                    prog_cb(0.82f, "Building Waveforms", "Generating source waveform...");
                    done.source_waveform = build_waveform_envelope(done.project.session.source_audio, 256);
                    const auto& act_st   = done.project.session.active_stems();
                    for (int s = 0; s < kNumStems; ++s) {
                        if (worker_cancel_requested_.load(std::memory_order_acquire)) break;
                        const size_t idx = static_cast<size_t>(s);
                        if (!act_st[idx].empty()) {
                            prog_cb(0.84f + 0.09f * (static_cast<float>(s) / static_cast<float>(kNumStems)),
                                    "Building Waveforms",
                                    std::string("Rendering ") + kStemRouting[idx].display_name + " waveform...");
                            done.stem_waveforms[idx] = build_waveform_envelope(act_st[idx], 256);
                        }
                    }
                    if (!worker_cancel_requested_.load(std::memory_order_acquire) &&
                        done.project.session.harmony.analyzed &&
                        !done.project.session.harmony.chords.empty()) {
                        prog_cb(0.95f, "Synthesizing Chords", "Preparing chords preview track...");
                        done.project.session.rebuild_chords_synth_audio();
                        done.chords_waveform  = build_waveform_envelope(done.project.session.chords_synth_audio, 256);
                        done.chords_synth_sig = compute_chords_synth_signature(done.project.session);
                    }
                } else {
                    done.has_session = false;
                }

                if (worker_cancel_requested_.load(std::memory_order_acquire)) {
                    std::lock_guard<std::mutex> lk(worker_mutex_);
                    worker_cancelled_notice_ = true;
                } else {
                    worker_progress_.store(0.99f, std::memory_order_relaxed);
                    std::lock_guard<std::mutex> lk(worker_mutex_);
                    completed_loaded_project_ = std::move(done);
                }
            }
        } catch (const std::exception& e) {
            std::lock_guard<std::mutex> lk(worker_mutex_);
            if (worker_cancel_requested_.load(std::memory_order_acquire)) {
                worker_cancelled_notice_ = true;
            } else {
                worker_error_ = e.what();
            }
        }
        worker_busy_.store(false, std::memory_order_release);
    });
    return true;
}

bool WorkstationUI::restore_last_state(bool restore_session) {
    if (!state_persistence_enabled_ || state_dir_.empty()) return false;
    std::string warn;
    auto loaded = load_last_state(state_dir_, restore_session, &warn);
    if (!loaded.has_value()) return false;

    // Always restore user preferences (snap grid, follow playhead, separator/export prefs)
    apply_ui_state_from_project(loaded->project.ui);
    project_.ui = loaded->project.ui;
    audio_.set_metronome(project_.ui.metronome_enabled);
    audio_.set_metronome_volume(project_.ui.metronome_volume);

    if (!restore_session || !loaded->has_session) {
        if (restore_session && !warn.empty()) {
            status_msg_ = warn;
        }
        return false;
    }

    project_              = std::move(loaded->project);
    current_project_path_ = std::move(loaded->current_project_path);
    has_session_          = true;
    history_.clear();
    audio_cache_id_ = loaded->audio_cache_id;
    {
        std::lock_guard<std::mutex> lk(cache_mutex_);
        audio_cache_written_id_ = loaded->audio_cache_id;
    }

    if (project_.session.workflow_stage == WorkflowStage::Empty) {
        bool has_stems = false;
        for (const auto& sb : project_.session.stems_audio) {
            if (!sb.empty()) { has_stems = true; break; }
        }
        project_.session.workflow_stage = has_stems ? WorkflowStage::Studio : WorkflowStage::BeatSetup;
    }

    // Backwards-compat: infer extracted_stem_mask for legacy saved sessions lacking it
    if (project_.session.workflow_stage >= WorkflowStage::Studio && project_.session.extracted_stem_mask == 0) {
        uint16_t inferred = 0;
        for (int s = 0; s < kNumStems; ++s) {
            const size_t idx = static_cast<size_t>(s);
            if (!project_.session.stems_audio[idx].empty() && project_.session.stem_rms_db[idx] > -58.0f) {
                inferred |= static_cast<uint16_t>(1u << s);
            }
        }
        project_.session.extracted_stem_mask = inferred;
    }
    if (project_.session.source_beat_grid.beats_sec.empty()) {
        project_.session.source_beat_grid = project_.session.beat_grid;
    }
    if (project_.session.initial_beat_grid.beats_sec.empty()) {
        project_.session.initial_beat_grid = project_.session.source_beat_grid;
    }
    if (project_.session.song_end_sec <= project_.session.song_start_sec + 0.1) {
        project_.session.song_start_sec = 0.0;
        project_.session.song_end_sec   = !project_.session.source_audio.empty()
                                              ? project_.session.source_audio.duration_sec()
                                              : project_.session.duration_sec;
    }

    // Restore exact stage view tab (respecting available data)
    view_stage_ = project_.ui.view_stage;
    if (view_stage_ == WorkflowStage::Empty ||
        (view_stage_ == WorkflowStage::Studio && project_.session.workflow_stage < WorkflowStage::Studio)) {
        view_stage_ = project_.session.workflow_stage;
    }

    apply_ui_state_from_project(project_.ui);
    if (selected_pivot_index_ >= static_cast<int>(project_.session.source_beat_grid.bar_pivots.size())) {
        selected_pivot_index_ = std::max(0, static_cast<int>(project_.session.source_beat_grid.bar_pivots.size()) - 1);
    }

    need_zoom_to_fit_ = false;
    capo_sugg_dirty_  = true;

    chord_edge_drag_kind_  = ChordEdgeKind::None;
    chord_edge_drag_idx_   = -1;
    chord_edge_drag_moved_ = false;
    chord_edit_idx_        = -1;
    rebuild_waveform_envelopes();
    sync_audio_to_view_stage();
    audio_.set_metronome(project_.ui.metronome_enabled);
    audio_.set_metronome_volume(project_.ui.metronome_volume);
    const double active_dur = (view_stage_ == WorkflowStage::BeatSetup)
                                  ? std::max(0.0, project_.session.source_audio.duration_sec())
                                  : std::max(0.0, project_.session.active_duration_sec());
    audio_.seek_seconds(std::clamp(project_.ui.playhead_sec, 0.0, active_dur));

    // Record baseline serialized state so idle restore doesn't immediately rewrite disk
    if (song_backup_enabled_ && !backup_root_dir_.empty() && !project_.session.source_path.empty()) {
        active_backup_dir_ = resolve_song_backup_dir(backup_root_dir_, project_.session.source_path);
    }
    sync_ui_state_to_project();
    last_saved_state_json_ = serialize_current_last_state_json(nullptr);
    last_autosave_tp_      = std::chrono::steady_clock::now();

    const std::string title = project_.session.source_path.empty()
                                  ? std::string("previous session")
                                  : project_.session.source_path.filename().string();
    status_msg_ = warn.empty() ? ("Restored last session: " + title)
                               : ("Restored " + title + " — " + warn);
    return true;
}

void WorkstationUI::wait_for_worker() {
    if (worker_thread_.joinable()) {
        worker_thread_.join();
    }
    poll_worker_and_queued_actions();
}

std::string WorkstationUI::current_song_title() const {
    if (has_session_ || view_stage_ != WorkflowStage::Empty) {
        std::string t = song_title_from_path(project_.session.source_path);
        if (!t.empty()) return t;
        t = song_title_from_path(current_project_path_);
        if (!t.empty()) return t;
    }
    if (is_busy() &&
        (active_job_kind_ == ActiveJobKind::BeatAnalysis || active_job_kind_ == ActiveJobKind::LoadBackup) &&
        !loading_song_title_.empty()) {
        return loading_song_title_;
    }
    return {};
}

std::string WorkstationUI::window_title() const {
    const std::string song = current_song_title();
    if (song.empty()) {
        return "Stem — Vulkan Audio Stem Splitter, Tempo Warp & Chord Studio";
    }
    return song + " — Stem";
}

void WorkstationUI::select_stem(StemKind stem) {
    project_.ui.selected_stem = stem;
}

BeatSetupSnapshot WorkstationUI::capture_beat_snapshot() const {
    return BeatSetupSnapshot{
        project_.session.source_beat_grid,
        project_.session.song_start_sec,
        project_.session.song_end_sec,
    };
}

void WorkstationUI::record_beat_edit(const std::string& label, const BeatSetupSnapshot& before) {
    history_.record_applied(
        std::make_unique<BeatGridTransitionCommand>(label, before, capture_beat_snapshot()));
}

void WorkstationUI::apply_undo_redo_sync() {
    auto& sess = project_.session;
    if (view_stage_ == WorkflowStage::BeatSetup) {
        const auto& grid = sess.source_beat_grid;
        if (selected_pivot_index_ >= static_cast<int>(grid.bar_pivots.size())) {
            selected_pivot_index_ = static_cast<int>(grid.bar_pivots.size()) - 1;
        }
        audio_.update_beat_grid(grid);
    } else {
        auto eff_ducks = sess.stem_duck_regions;
        if (sess.tempo_warp.enabled && !sess.warp_map.empty()) {
            for (int s = 0; s < kNumStems; ++s) {
                eff_ducks[static_cast<size_t>(s)] = warp_duck_regions(sess.stem_duck_regions[static_cast<size_t>(s)], sess.warp_map, true);
            }
        }
        audio_.update_duck_regions(eff_ducks);
        audio_.update_beat_grid(sess.active_beat_grid());
        chord_edge_drag_kind_  = ChordEdgeKind::None;
        chord_edge_drag_idx_   = -1;
        chord_edge_drag_moved_ = false;
        capo_sugg_dirty_       = true;
        simp_cache_sig_        = 0;
        ensure_chords_synth_synced();
    }
}

bool WorkstationUI::is_any_timeline_drag_active() const {
    return beat_drag_target_ != BeatDragTarget::None ||
           loop_drag_target_ != LoopDragTarget::None ||
           chord_edge_drag_kind_ != ChordEdgeKind::None ||
           duck_dragging_ ||
           ImGui::IsMouseDragging(ImGuiMouseButton_Middle);
}

double WorkstationUI::snap_time_to_grid(double t_sec, const BeatGrid& bg, double max_dur, bool bypass) const {
    const double clamped = std::clamp(t_sec, 0.0, max_dur);
    if (bypass || snap_grid_div_ == SnapGridDiv::Off) return clamped;

    auto snap_to_list = [&](const std::vector<double>& pts) -> double {
        double best_t = clamped;
        double best_d = 1e9;
        auto consider = [&](double cand) {
            const double c = std::clamp(cand, 0.0, max_dur);
            const double d = std::abs(c - clamped);
            if (d < best_d) { best_d = d; best_t = c; }
        };
        consider(0.0);
        consider(max_dur);
        if (!pts.empty()) {
            auto it = std::lower_bound(pts.begin(), pts.end(), clamped);
            if (it != pts.end()) consider(*it);
            if (it != pts.begin()) consider(*(it - 1));
        }
        return best_t;
    };

    if (snap_grid_div_ == SnapGridDiv::Bar) {
        return snap_to_list(bg.downbeats_sec);
    }
    if (snap_grid_div_ == SnapGridDiv::Beat) {
        return snap_to_list(bg.beats_sec);
    }

    // HalfBeat (2) or QuarterBeat (4) subdivisions between adjacent beats
    const int sub_n = (snap_grid_div_ == SnapGridDiv::HalfBeat) ? 2 : 4;
    if (bg.beats_sec.size() < 2) {
        const double beat_s = 60.0 / std::clamp(bg.median_bpm, 30.0, 300.0);
        const double step   = beat_s / static_cast<double>(sub_n);
        return std::clamp(std::round(clamped / step) * step, 0.0, max_dur);
    }
    auto it = std::lower_bound(bg.beats_sec.begin(), bg.beats_sec.end(), clamped);
    double b0 = 0.0, b1 = 0.0;
    if (it == bg.beats_sec.begin()) {
        const double ibi = std::max(0.05, bg.beats_sec[1] - bg.beats_sec[0]);
        b1 = bg.beats_sec[0];
        b0 = b1 - ibi;
    } else if (it == bg.beats_sec.end()) {
        const double ibi = std::max(0.05, bg.beats_sec.back() - bg.beats_sec[bg.beats_sec.size() - 2]);
        b0 = bg.beats_sec.back();
        b1 = b0 + ibi;
    } else {
        b1 = *it;
        b0 = *(it - 1);
    }
    const double step = std::max(0.01, (b1 - b0) / static_cast<double>(sub_n));
    const double k    = std::round((clamped - b0) / step);
    return std::clamp(b0 + k * step, 0.0, max_dur);
}

void WorkstationUI::zoom_active_timeline(float factor) {
    if (!has_session_) return;
    const float cw      = std::max(160.0f, last_timeline_w_);
    const double play_s = audio_.position_seconds();
    if (view_stage_ == WorkflowStage::BeatSetup) {
        const double src_dur = std::max(0.5, project_.session.source_audio.empty()
                                                 ? project_.session.duration_sec
                                                 : project_.session.source_audio.duration_sec());
        const float old_px    = std::clamp(beat_view_px_per_sec_, 3.0f, 600.0f);
        const float new_px    = std::clamp(old_px * factor, 3.0f, 600.0f);
        const double v0       = beat_view_scroll_s_;
        const double v1       = v0 + static_cast<double>(cw / old_px);
        const double anchor_t = (play_s >= v0 && play_s <= v1) ? play_s : (0.5 * (v0 + v1));
        const float anchor_x  = static_cast<float>((anchor_t - v0) * old_px);
        beat_view_px_per_sec_ = new_px;
        const float max_s     = std::max(0.0f, static_cast<float>(src_dur) - (cw / new_px) * 0.98f);
        beat_view_scroll_s_   = std::clamp(static_cast<float>(anchor_t - anchor_x / new_px), 0.0f, max_s);
    } else {
        const double dur      = std::max(0.5, project_.session.active_duration_sec());
        const float old_px    = std::clamp(project_.ui.timeline_px_per_sec, 3.0f, 600.0f);
        const float new_px    = std::clamp(old_px * factor, 3.0f, 600.0f);
        const double v0       = timeline_scroll_s_;
        const double v1       = v0 + static_cast<double>(cw / old_px);
        const double anchor_t = (play_s >= v0 && play_s <= v1) ? play_s : (0.5 * (v0 + v1));
        const float anchor_x  = static_cast<float>((anchor_t - v0) * old_px);
        project_.ui.timeline_px_per_sec = new_px;
        const float max_s     = std::max(0.0f, static_cast<float>(dur) - (cw / new_px) * 0.98f);
        timeline_scroll_s_    = std::clamp(static_cast<float>(anchor_t - anchor_x / new_px), 0.0f, max_s);
    }
}

void WorkstationUI::fit_active_timeline() {
    if (!has_session_) return;
    need_zoom_to_fit_ = true;
}

void WorkstationUI::sync_audio_to_view_stage() {
    if (!has_session_) return;
    auto& sess = project_.session;
    audio_.pause();
    if (view_stage_ == WorkflowStage::BeatSetup) {
        if (!sess.source_audio.empty()) {
            audio_.load_source_audio(sess.source_audio, sess.source_beat_grid);
        }
        audio_.set_loop(false, 0.0, 0.0);
    } else {
        audio_.load_session(sess);
        const double dur = std::max(0.5, sess.active_duration_sec());
        if (project_.ui.loop_end_sec <= project_.ui.loop_start_sec + 0.1 || project_.ui.loop_end_sec > dur + 0.05) {
            project_.ui.loop_start_sec = 0.0;
            project_.ui.loop_end_sec   = std::min(dur, 4.0);
        }
        audio_.set_loop(project_.ui.loop_enabled, project_.ui.loop_start_sec, project_.ui.loop_end_sec);
    }
    audio_.set_metronome_volume(project_.ui.metronome_volume);
}

void WorkstationUI::set_view_stage(WorkflowStage stage) {
    if (!has_session_) return;
    if (stage == WorkflowStage::Studio && project_.session.workflow_stage < WorkflowStage::Studio) return;
    if (view_stage_ == stage) return;
    view_stage_       = stage;
    need_zoom_to_fit_ = true;
    sync_audio_to_view_stage();
}

void WorkstationUI::set_project(StemProject project, const std::filesystem::path& project_path, bool preserve_viewport) {
    capo_sugg_dirty_      = true;
    project_              = std::move(project);
    current_project_path_ = project_path;
    has_session_          = true;
    history_.clear();
    selected_pivot_index_ = 0;

    if (project_.session.workflow_stage == WorkflowStage::Empty) {
        bool has_stems = false;
        for (const auto& sb : project_.session.stems_audio) {
            if (!sb.empty()) { has_stems = true; break; }
        }
        project_.session.workflow_stage = has_stems ? WorkflowStage::Studio : WorkflowStage::BeatSetup;
    }

    // Backwards-compat: infer extracted_stem_mask for legacy saved sessions lacking it
    if (project_.session.workflow_stage >= WorkflowStage::Studio && project_.session.extracted_stem_mask == 0) {
        uint16_t inferred = 0;
        for (int s = 0; s < kNumStems; ++s) {
            const size_t idx = static_cast<size_t>(s);
            if (!project_.session.stems_audio[idx].empty() && project_.session.stem_rms_db[idx] > -58.0f) {
                inferred |= static_cast<uint16_t>(1u << s);
            }
        }
        project_.session.extracted_stem_mask = inferred;
    }

    if (project_.session.source_beat_grid.beats_sec.empty()) {
        project_.session.source_beat_grid = project_.session.beat_grid;
    }
    if (project_.session.initial_beat_grid.beats_sec.empty()) {
        project_.session.initial_beat_grid = project_.session.source_beat_grid;
    }
    if (project_.session.song_end_sec <= project_.session.song_start_sec + 0.1) {
        project_.session.song_start_sec = 0.0;
        project_.session.song_end_sec   = !project_.session.source_audio.empty()
                                              ? project_.session.source_audio.duration_sec()
                                              : project_.session.duration_sec;
    }

    if (preserve_viewport) {
        apply_ui_state_from_project(project_.ui);
        // Respect any manually chosen capo/tuning persisted in a loaded project or backup!
        auto_guitar_setup_user_locked_  = (project_.ui.guitar_capo_fret != 0 || project_.ui.guitar_tuning != 0);
        auto_guitar_setup_applied_live_ = true;
        view_stage_ = (project_.ui.view_stage != WorkflowStage::Empty &&
                       !(project_.ui.view_stage == WorkflowStage::Studio && project_.session.workflow_stage < WorkflowStage::Studio))
                          ? project_.ui.view_stage
                          : project_.session.workflow_stage;
        need_zoom_to_fit_ = false;
    } else {
        view_stage_       = project_.session.workflow_stage;
        need_zoom_to_fit_ = true;
    }

    // Pick Vocals if active, else first loudest active stem
    if (view_stage_ == WorkflowStage::Studio) {
        const auto& stems = project_.session.active_stems();
        if (stems[static_cast<size_t>(project_.ui.selected_stem)].empty() ||
            project_.session.stem_rms_db[static_cast<size_t>(project_.ui.selected_stem)] < -50.0f) {
            int best = static_cast<int>(StemKind::Vocals);
            float best_rms = -120.0f;
            for (int s = 0; s < kNumStems; ++s) {
                if (!stems[static_cast<size_t>(s)].empty() && project_.session.stem_rms_db[static_cast<size_t>(s)] > best_rms) {
                    best_rms = project_.session.stem_rms_db[static_cast<size_t>(s)];
                    best     = s;
                }
            }
            project_.ui.selected_stem = static_cast<StemKind>(best);
        }
    }

    chord_edge_drag_kind_  = ChordEdgeKind::None;
    chord_edge_drag_idx_   = -1;
    chord_edge_drag_moved_ = false;
    chord_edit_idx_        = -1;
    rebuild_waveform_envelopes();
    sync_audio_to_view_stage();
    if (preserve_viewport) {
        audio_.set_metronome(project_.ui.metronome_enabled);
        const double active_dur = (view_stage_ == WorkflowStage::BeatSetup)
                                      ? std::max(0.0, project_.session.source_audio.duration_sec())
                                      : std::max(0.0, project_.session.active_duration_sec());
        audio_.seek_seconds(std::clamp(project_.ui.playhead_sec, 0.0, active_dur));
    }
    schedule_audio_cache_sync();
    status_msg_ = "Loaded " + (project_.session.source_path.empty() ? std::string("session")
                                                                    : project_.session.source_path.filename().string());
}

void WorkstationUI::ensure_chords_synth_synced() {
    if (!has_session_) return;
    if (chord_edge_drag_kind_ != ChordEdgeKind::None) return; // Rebuild once when edge drag finishes
    auto& sess = project_.session;
    if (!sess.harmony.analyzed || sess.harmony.chords.empty()) {
        if (!sess.chords_synth_audio.empty() || !chords_waveform_.empty()) {
            sess.chords_synth_audio = {};
            chords_waveform_        = {};
            chords_synth_sig_       = 0;
            audio_.update_chords_synth_audio({});
        }
        return;
    }
    const uint64_t h = compute_chords_synth_signature(sess);
    if (h != chords_synth_sig_ || sess.chords_synth_audio.empty()) {
        sess.rebuild_chords_synth_audio();
        chords_waveform_  = build_waveform_envelope(sess.chords_synth_audio, 256);
        chords_synth_sig_ = h;
        audio_.update_chords_synth_audio(sess.chords_synth_audio);
        audio_.sync_chords_mixer(sess.chords_mixer);
    }
}

void WorkstationUI::rebuild_waveform_envelopes() {
    source_waveform_ = build_waveform_envelope(project_.session.source_audio, 256);
    const auto& stems = project_.session.active_stems();
    for (int s = 0; s < kNumStems; ++s) {
        const auto idx = static_cast<size_t>(s);
        waveforms_[idx] = build_waveform_envelope(stems[idx], 256);
    }
    chords_synth_sig_ = 0;
    ensure_chords_synth_synced();
}

void WorkstationUI::rebuild_stem_waveform_envelope(StemKind stem, double dirty_t0_sec, double dirty_t1_sec) {
    const size_t idx = static_cast<size_t>(stem);
    if (idx >= kNumStems) return;
    const auto& buf = project_.session.active_stems()[idx];
    if (buf.empty()) {
        waveforms_[idx] = {};
        return;
    }

    constexpr int kSpb = 256;
    const size_t n     = buf.num_frames();
    const size_t nb    = (n + kSpb - 1) / kSpb;
    auto& env          = waveforms_[idx];

    if (dirty_t0_sec >= 0.0 && dirty_t1_sec > dirty_t0_sec &&
        env.samples_per_bucket == kSpb && env.sample_rate == buf.sample_rate && env.max_val.size() == nb) {
        const double pad = 0.25;
        const size_t b0  = static_cast<size_t>(std::max<int64_t>(0, static_cast<int64_t>(std::floor((dirty_t0_sec - pad) * buf.sample_rate)) / kSpb));
        const size_t b1  = std::min(nb, static_cast<size_t>(std::max<int64_t>(0, static_cast<int64_t>(std::ceil((dirty_t1_sec + pad) * buf.sample_rate)) / kSpb + 1)));
        const bool has_r = (buf.right.size() == n);
        for (size_t b = b0; b < b1; ++b) {
            const size_t i0 = b * kSpb;
            const size_t i1 = std::min(n, i0 + kSpb);
            float lo = 0.0f, hi = 0.0f;
            for (size_t i = i0; i < i1; ++i) {
                const float v = has_r ? (0.5f * (buf.left[i] + buf.right[i])) : buf.left[i];
                if (v < lo) lo = v;
                if (v > hi) hi = v;
            }
            env.min_val[b] = lo;
            env.max_val[b] = hi;
        }
        rebuild_waveform_mips(env);
        return;
    }
    env = build_waveform_envelope(buf, kSpb);
}

void WorkstationUI::record_worker_progress(const PipelineProgressUpdate& upd) {
    worker_progress_.store(std::clamp(upd.overall_progress, 0.0f, 1.0f), std::memory_order_relaxed);
    std::lock_guard<std::mutex> lk(worker_mutex_);
    if (!upd.headline.empty()) worker_stage_msg_ = upd.headline;
    if (!upd.detail.empty()) worker_detail_msg_ = upd.detail;
}

void WorkstationUI::clear_live_job_visuals() {
    active_job_kind_      = ActiveJobKind::None;
    loading_song_title_.clear();
    live_sep_target_mask_ = 0;
    live_active_window_   = {-1.0, -1.0};
    live_beat_processed_ranges_.clear();
    for (auto& r : live_stem_processed_ranges_) r.clear();
    live_trimmed_mix_wf_  = {};
    live_rollback_project_.reset();
    live_rollback_path_.clear();
    std::lock_guard<std::mutex> lk(live_mutex_);
    pending_live_audio_.reset();
    pending_live_beats_.clear();
    pending_live_stems_.clear();
    pending_live_harmony_.reset();
}

bool WorkstationUI::maybe_auto_apply_guitar_setup(bool is_final_analysis, double processed_frac, std::string* note_out) {
    if (!has_session_ || auto_guitar_setup_user_locked_) return false;
    if (!is_final_analysis && auto_guitar_setup_applied_live_) return false;

    const auto& sess = project_.session;
    if (!sess.harmony.analyzed || sess.harmony.chords.empty()) return false;

    size_t valid_chords = 0;
    double covered_end  = 0.0;
    for (const auto& c : sess.harmony.chords) {
        if (c.root_pc >= 0) {
            ++valid_chords;
            covered_end = std::max(covered_end, c.end_sec);
        }
    }
    if (valid_chords < 2) return false;

    const double dur = std::max(0.5, sess.active_duration_sec());
    const double eff_frac = is_final_analysis
                                ? 1.0
                                : std::max(processed_frac, std::clamp(covered_end / dur, 0.0, 1.0));
    if (!is_final_analysis && valid_chords < 8 && eff_frac < 0.50) {
        return false;
    }

    const int tr = static_cast<int>(std::lround(sess.master.transpose_semitones));
    const auto setup = suggest_guitar_setup(sess.harmony, tr, 7);
    auto_guitar_setup_applied_live_ = true;

    const int target_tuning = setup.recommended ? static_cast<int>(setup.tuning) : 0;
    const int target_capo   = setup.recommended ? setup.capo_fret : 0;
    const bool changed = (project_.ui.guitar_tuning != target_tuning || project_.ui.guitar_capo_fret != target_capo);

    if (setup.recommended) {
        project_.ui.guitar_tuning    = target_tuning;
        project_.ui.guitar_capo_fret = target_capo;
        capo_sugg_dirty_             = true;
        if (note_out) {
            const auto& tspec = guitar_tuning_spec(setup.tuning);
            if (setup.capo_fret > 0) {
                *note_out = "Capo " + std::to_string(setup.capo_fret) + " (" + setup.played_key_label + ")";
            } else {
                *note_out = std::string(tspec.short_name) + " (" + setup.played_key_label + ")";
            }
        }
        return changed;
    }

    if (is_final_analysis && changed) {
        // Final full-song chords no longer need the partial live suggestion -> revert to Standard Capo 0
        project_.ui.guitar_tuning    = 0;
        project_.ui.guitar_capo_fret = 0;
        capo_sugg_dirty_             = true;
    }
    return false;
}

void WorkstationUI::drain_live_preview_updates() {
    std::optional<PendingLiveAudio>    new_audio;
    std::vector<LiveBeatChunkEvent>    new_beats;
    std::vector<PendingLiveStemUpdate> new_stems;
    std::optional<HarmonicAnalysis>    new_harm;
    {
        std::lock_guard<std::mutex> lk(live_mutex_);
        if (pending_live_audio_.has_value()) {
            new_audio = std::move(pending_live_audio_);
            pending_live_audio_.reset();
        }
        if (!pending_live_beats_.empty()) {
            new_beats.swap(pending_live_beats_);
        }
        if (!pending_live_stems_.empty()) {
            new_stems.swap(pending_live_stems_);
        }
        if (pending_live_harmony_.has_value()) {
            new_harm = std::move(pending_live_harmony_);
            pending_live_harmony_.reset();
        }
    }

    if (new_audio.has_value()) {
        // Transition immediately to Stage 1 Beat & Warp with the full decoded waveform visible!
        audio_.stop();
        project_.session                   = StemSession{};
        project_.session.workflow_stage    = WorkflowStage::BeatSetup;
        project_.session.source_path       = new_audio->source_path;
        project_.session.sample_rate       = new_audio->audio.sample_rate;
        project_.session.duration_sec      = new_audio->audio.duration_sec();
        project_.session.song_start_sec    = 0.0;
        project_.session.song_end_sec      = new_audio->audio.duration_sec();
        project_.session.source_audio      = std::move(new_audio->audio);
        source_waveform_                   = build_waveform_envelope(project_.session.source_audio, 256);
        has_session_                       = true;
        view_stage_                        = WorkflowStage::BeatSetup;
        need_zoom_to_fit_                  = true;
        selected_pivot_index_              = 0;
        live_beat_processed_ranges_.clear();
        live_active_window_                = {0.0, 0.0};
        if (active_job_kind_ == ActiveJobKind::YouTubeDownload) {
            active_job_kind_    = ActiveJobKind::BeatAnalysis;
            loading_song_title_ = song_title_from_path(project_.session.source_path);
        }
        status_msg_ = "Analyzing beats & BPM for " + project_.session.source_path.filename().string() + "...";
    }

    for (const auto& bev : new_beats) {
        if (bev.active_end_sec > bev.active_start_sec && bev.active_start_sec >= 0.0) {
            live_active_window_ = {bev.active_start_sec, bev.active_end_sec};
        }
        if (bev.has_completed_range && bev.t_end_sec > bev.t_start_sec) {
            merge_time_range(live_beat_processed_ranges_, bev.t_start_sec, bev.t_end_sec);
        }
        if (bev.has_grid && has_session_) {
            project_.session.source_beat_grid = bev.partial_grid;
            project_.session.beat_grid        = bev.partial_grid;
            if (bev.partial_grid.median_bpm > 1.0) {
                project_.session.tempo_warp.target_bpm = std::round(bev.partial_grid.median_bpm * 2.0) / 2.0;
            }
        }
    }

    for (const auto& sev : new_stems) {
        if (sev.active_end_sec > sev.active_start_sec && sev.active_start_sec >= 0.0) {
            live_active_window_ = {sev.active_start_sec, sev.active_end_sec};
        }
        if (sev.stem_mask != 0 && sev.total_frames > 0) {
            constexpr int kSpb  = 256;
            const size_t total_b = (sev.total_frames + kSpb - 1) / kSpb;
            const size_t b0      = sev.start_frame / kSpb;
            for (int s = 0; s < kNumStems; ++s) {
                if ((sev.stem_mask & (1u << s)) == 0) continue;
                const size_t idx = static_cast<size_t>(s);
                auto& wf         = waveforms_[idx];
                if (wf.max_val.size() != total_b || wf.sample_rate != sev.sample_rate || wf.samples_per_bucket != kSpb) {
                    wf.samples_per_bucket = kSpb;
                    wf.sample_rate        = sev.sample_rate > 0 ? sev.sample_rate : 44100;
                    wf.min_val.assign(total_b, 0.0f);
                    wf.max_val.assign(total_b, 0.0f);
                }
                wf.min_mip1.clear();
                wf.max_mip1.clear();
                wf.min_mip2.clear();
                wf.max_mip2.clear();
                const auto& sl = sev.bucket_slices[idx];
                const size_t n_copy = std::min(sl.max_val.size(), (b0 < total_b) ? (total_b - b0) : size_t(0));
                for (size_t i = 0; i < n_copy; ++i) {
                    wf.min_val[b0 + i] = sl.min_val[i];
                    wf.max_val[b0 + i] = sl.max_val[i];
                }
                if (sev.slice_rms_db[idx] > project_.session.stem_rms_db[idx]) {
                    project_.session.stem_rms_db[idx] = sev.slice_rms_db[idx];
                }
                merge_time_range(live_stem_processed_ranges_[idx], sev.t_start_sec, sev.t_end_sec);
            }
        }
    }

    if (new_harm.has_value() && has_session_) {
        project_.session.harmony = std::move(*new_harm);
        capo_sugg_dirty_         = true;
    }

    // Automatically switch to suggested capo or tuning once >= 8 chords OR >= 50% of the song is processed!
    if (has_session_ && active_job_kind_ == ActiveJobKind::SeparateStems &&
        !auto_guitar_setup_applied_live_ && !auto_guitar_setup_user_locked_ &&
        project_.session.harmony.analyzed && !project_.session.harmony.chords.empty()) {
        const double dur = std::max(0.5, project_.session.active_duration_sec());
        double max_done_sec = 0.0;
        for (int s = 0; s < kNumStems; ++s) {
            double done_s = 0.0;
            for (const auto& r : live_stem_processed_ranges_[static_cast<size_t>(s)]) {
                done_s += std::max(0.0, r.second - r.first);
            }
            max_done_sec = std::max(max_done_sec, done_s);
        }
        std::string auto_note;
        if (maybe_auto_apply_guitar_setup(/*is_final_analysis=*/false, max_done_sec / dur, &auto_note) && !auto_note.empty()) {
            status_msg_ = "Separating stems live — auto-switched guitar to " + auto_note + ".";
        }
    }
}

void WorkstationUI::refresh_fission_model_availability() {
    fission_avail_probed_ = true;
    const bool safe_pipeline = pipeline_ && !is_busy();
    if (model_setup_checked_) {
        auto is_mod_inst = [&](const char* id) -> bool {
            const auto* m = model_setup_.find_model(id);
            return m && m->installed;
        };
        htdemucs_installed_         = is_mod_inst("htdemucs") || (safe_pipeline && !pipeline_->models_dir().empty());
        deformer_installed_         = is_mod_inst("deformer") || (safe_pipeline && pipeline_->has_deformer());
        roformer_installed_         = is_mod_inst("roformer") || (safe_pipeline && pipeline_->has_roformer());
        fission_small_installed_    = is_mod_inst("fission_small") || (safe_pipeline && pipeline_->has_fission_small());
        fission_large_installed_    = is_mod_inst("fission_large") || (safe_pipeline && pipeline_->has_fission_large());
        fission_dereverb_installed_ = is_mod_inst("fission_dereverb") || (safe_pipeline && pipeline_->has_fission_dereverb());
    } else {
        auto check_pair = [](const std::filesystem::path& dir, const char* a, const char* b) -> bool {
            if (dir.empty()) return false;
            std::error_code ec;
            return std::filesystem::is_regular_file(dir / a, ec) ||
                   (b && b[0] && std::filesystem::is_regular_file(dir / b, ec));
        };
        std::filesystem::path md = models_dir_;
        if (md.empty() && safe_pipeline) md = pipeline_->models_dir();
        if (md.empty()) {
            try {
                md = discover_models_dir(models_dir_);
            } catch (...) {}
        }
        htdemucs_installed_ =
            safe_pipeline || check_pair(md, "htdemucs-6s-f16.gguf", "htdemucs-6s-q8_0.gguf");
        deformer_installed_ =
            (safe_pipeline && pipeline_->has_deformer()) ||
            check_pair(md, "deformer-s-f16.gguf", "deformer-m-f16.gguf");
        roformer_installed_ =
            (safe_pipeline && pipeline_->has_roformer()) ||
            check_pair(md, "mel-band-roformer-vocal-f16.gguf", "mel-band-roformer-vocal-q8_0.gguf");
        fission_small_installed_ =
            (safe_pipeline && pipeline_->has_fission_small()) ||
            check_pair(md, "stem-fission-v1-small-q8_0.gguf", "stem-fission-v1-small-q4_0.gguf");
        fission_large_installed_ =
            (safe_pipeline && pipeline_->has_fission_large()) ||
            check_pair(md, "stem-fission-v1-large-q8_0.gguf", "stem-fission-v1-large-q4_0.gguf");
        fission_dereverb_installed_ =
            (safe_pipeline && pipeline_->has_fission_dereverb()) ||
            check_pair(md, "stem-fission-dereverb-v1-large-q8_0.gguf", "stem-fission-dereverb-v1-large-q4_0.gguf");
    }

    // If user deleted the currently selected optional separator, fall back safely to HTDemucs 6s (mode 0)
    if ((separator_model_mode_ == 1 || separator_model_mode_ == 2) && !deformer_installed_) separator_model_mode_ = 0;
    if ((separator_model_mode_ == 3 || separator_model_mode_ == 4) && !roformer_installed_) separator_model_mode_ = 0;
    if (separator_model_mode_ == 5 && !fission_small_installed_) separator_model_mode_ = 0;
    if (separator_model_mode_ == 6 && !fission_large_installed_) separator_model_mode_ = 0;
    if (separator_model_mode_ == 7 && !fission_small_installed_ && !fission_large_installed_) separator_model_mode_ = 0;
}

PipelineConfig WorkstationUI::make_pipeline_config_snapshot() const {
    static constexpr float kOverlaps[3] = {0.50f, 0.25f, 0.125f};
    PipelineConfig cfg;
    cfg.models_dir              = models_dir_;
    cfg.vulkan_device           = vulkan_device_;
    cfg.force_cpu               = force_cpu_;
    cfg.dynamic_tempo           = true;
    cfg.separator_kind          = static_cast<SeparatorKind>(std::clamp(separator_model_mode_, 0, kNumSeparatorKinds - 1));
    cfg.separation_overlap      = kOverlaps[std::clamp(separation_speed_mode_, 0, 2)];
    cfg.stem_decode_mask        = stem_decode_mask_;
    cfg.auto_prune_silent_stems = auto_prune_silent_;
    return cfg;
}

void WorkstationUI::ensure_pipeline_initialized_on_worker(const PipelineConfig& cfg) {
    if (pipeline_) {
        pipeline_->set_separator_kind(cfg.separator_kind);
        pipeline_->set_separation_overlap(cfg.separation_overlap);
        pipeline_->set_stem_decode_mask(cfg.stem_decode_mask);
        pipeline_->set_auto_prune_silent_stems(cfg.auto_prune_silent_stems);
        return;
    }
    pipeline_ = std::make_unique<StemPipeline>(
        cfg, &worker_cancel_requested_,
        [this](const PipelineProgressUpdate& upd) { record_worker_progress(upd); });
}

void WorkstationUI::reset_completed_worker_outputs_locked() {
    worker_error_.clear();
    worker_cancelled_notice_ = false;
    completed_session_.reset();
    completed_single_stem_.reset();
    completed_dereverb_vocals_.reset();
    completed_reanalyze_chords_.reset();
    completed_loaded_project_.reset();
    completed_downloaded_models_dir_.clear();
}

void WorkstationUI::start_open_audio_async(const std::filesystem::path& audio_path) {
    if (is_busy()) return;
    if (worker_thread_.joinable()) worker_thread_.join();

    if (has_session_ && song_backup_enabled_) {
        save_active_song_backup_metadata(true);
    }

    audio_.stop();
    if (settings_open_) close_settings();
    clear_live_job_visuals();
    live_had_session_before_ = has_session_;
    live_prev_view_stage_    = view_stage_;
    if (has_session_) {
        live_rollback_project_ = project_;
        live_rollback_path_    = current_project_path_;
    }
    active_job_kind_    = ActiveJobKind::BeatAnalysis;
    loading_song_title_ = song_title_from_path(audio_path);

    const PipelineConfig cfg_snap = make_pipeline_config_snapshot();
    worker_cancel_requested_.store(false, std::memory_order_release);
    worker_busy_.store(true, std::memory_order_release);
    worker_progress_.store(0.02f, std::memory_order_relaxed);
    worker_start_tp_ = std::chrono::steady_clock::now();
    {
        std::lock_guard<std::mutex> lk(worker_mutex_);
        worker_job_title_  = audio_path.filename().string();
        worker_stage_msg_  = "Opening Audio";
        worker_detail_msg_ = "Decoding " + audio_path.filename().string() + "...";
        reset_completed_worker_outputs_locked();
    }

    worker_thread_ = std::thread([this, audio_path, cfg_snap]() {
        try {
            ensure_pipeline_initialized_on_worker(cfg_snap);
            PipelineLiveCallbacks live_cb;
            live_cb.on_audio_decoded = [this](const StereoBuffer& wav, const std::filesystem::path& p) {
                std::lock_guard<std::mutex> lk(live_mutex_);
                pending_live_audio_ = PendingLiveAudio{wav, p};
            };
            live_cb.on_beat_chunk = [this](const LiveBeatChunkEvent& ev) {
                std::lock_guard<std::mutex> lk(live_mutex_);
                pending_live_beats_.push_back(ev);
            };
            auto sess = pipeline_->analyze_audio_file(
                audio_path, &worker_cancel_requested_, 2,
                [this](const PipelineProgressUpdate& upd) { record_worker_progress(upd); },
                &live_cb);
            std::lock_guard<std::mutex> lk(worker_mutex_);
            completed_session_ = std::move(sess);
        } catch (const PipelineCancelledException&) {
            std::lock_guard<std::mutex> lk(worker_mutex_);
            worker_cancelled_notice_ = true;
        } catch (const std::exception& e) {
            std::lock_guard<std::mutex> lk(worker_mutex_);
            worker_error_ = e.what();
        }
        worker_busy_.store(false, std::memory_order_release);
    });
}

void WorkstationUI::start_youtube_download_async(const std::string& raw_url) {
    if (is_busy()) return;
    if (!yt_dlp_status_.available) {
        status_msg_ = "YouTube Download requires yt-dlp (not found on PATH).";
        return;
    }
    std::string url_err;
    const std::string norm_url = normalize_youtube_url(raw_url, &url_err);
    if (norm_url.empty()) {
        status_msg_ = url_err.empty() ? "Invalid YouTube URL." : url_err;
        return;
    }
    if (worker_thread_.joinable()) worker_thread_.join();

    if (has_session_ && song_backup_enabled_) {
        save_active_song_backup_metadata(true);
    }

    audio_.stop();
    if (settings_open_) close_settings();
    clear_live_job_visuals();
    live_had_session_before_ = has_session_;
    live_prev_view_stage_    = view_stage_;
    if (has_session_) {
        live_rollback_project_ = project_;
        live_rollback_path_    = current_project_path_;
    }
    active_job_kind_ = ActiveJobKind::YouTubeDownload;

    std::filesystem::path dl_base = !state_dir_.empty() ? state_dir_ : default_app_state_dir();
    if (dl_base.empty()) dl_base = std::filesystem::temp_directory_path() / "stem";
    const std::filesystem::path download_dir = dl_base / "downloads";
    const YtDlpStatus tool_snap              = yt_dlp_status_;
    const PipelineConfig cfg_snap            = make_pipeline_config_snapshot();

    worker_cancel_requested_.store(false, std::memory_order_release);
    worker_busy_.store(true, std::memory_order_release);
    worker_progress_.store(0.02f, std::memory_order_relaxed);
    worker_start_tp_ = std::chrono::steady_clock::now();
    {
        std::lock_guard<std::mutex> lk(worker_mutex_);
        worker_job_title_  = "YouTube Download";
        worker_stage_msg_  = "Downloading from YouTube";
        worker_detail_msg_ = norm_url;
        reset_completed_worker_outputs_locked();
    }

    worker_thread_ = std::thread([this, norm_url, download_dir, tool_snap, cfg_snap]() {
        try {
            const auto audio_path = download_youtube_audio(
                norm_url, download_dir, tool_snap, &worker_cancel_requested_,
                [this](const YouTubeDownloadProgress& yp) {
                    const float overall = std::clamp(yp.fraction * 0.55f, 0.02f, 0.55f);
                    record_worker_progress({overall, yp.fraction, 0, yp.stage, yp.detail, false});
                });

            {
                std::lock_guard<std::mutex> lk(worker_mutex_);
                worker_job_title_ = audio_path.filename().string();
            }
            ensure_pipeline_initialized_on_worker(cfg_snap);
            PipelineLiveCallbacks live_cb;
            live_cb.on_audio_decoded = [this](const StereoBuffer& wav, const std::filesystem::path& p) {
                std::lock_guard<std::mutex> lk(live_mutex_);
                pending_live_audio_ = PendingLiveAudio{wav, p};
            };
            live_cb.on_beat_chunk = [this](const LiveBeatChunkEvent& ev) {
                std::lock_guard<std::mutex> lk(live_mutex_);
                pending_live_beats_.push_back(ev);
            };
            auto sess = pipeline_->analyze_audio_file(
                audio_path, &worker_cancel_requested_, 2,
                [this](const PipelineProgressUpdate& upd) {
                    PipelineProgressUpdate mapped = upd;
                    mapped.overall_progress       = 0.55f + 0.45f * std::clamp(upd.overall_progress, 0.0f, 1.0f);
                    record_worker_progress(mapped);
                },
                &live_cb);
            std::lock_guard<std::mutex> lk(worker_mutex_);
            completed_session_ = std::move(sess);
        } catch (const PipelineCancelledException&) {
            std::lock_guard<std::mutex> lk(worker_mutex_);
            worker_cancelled_notice_ = true;
        } catch (const std::exception& e) {
            std::lock_guard<std::mutex> lk(worker_mutex_);
            worker_error_ = e.what();
        }
        worker_busy_.store(false, std::memory_order_release);
    });
}

void WorkstationUI::start_separate_stems_async() {
    if (is_busy() || !has_session_) return;
    if (worker_thread_.joinable()) worker_thread_.join();

    audio_.stop();
    clear_live_job_visuals();
    live_had_session_before_ = true;
    live_prev_view_stage_    = view_stage_;
    live_rollback_project_   = project_;
    live_rollback_path_      = current_project_path_;
    active_job_kind_         = ActiveJobKind::SeparateStems;

    // Determine exact target stem mask so the Studio track list appears immediately (no modal!)
    const auto sep_kind = static_cast<SeparatorKind>(std::clamp(separator_model_mode_, 0, kNumSeparatorKinds - 1));
    constexpr uint16_t kHt6Mask =
        (1u << static_cast<int>(StemKind::Drums))   |
        (1u << static_cast<int>(StemKind::Bass))    |
        (1u << static_cast<int>(StemKind::Vocals))  |
        (1u << static_cast<int>(StemKind::Piano))   |
        (1u << static_cast<int>(StemKind::EGuitar)) |
        (1u << static_cast<int>(StemKind::Keys));
    constexpr uint16_t kRf2Mask =
        (1u << static_cast<int>(StemKind::Vocals)) |
        (1u << static_cast<int>(StemKind::Keys));
    constexpr uint16_t kSf4Mask =
        (1u << static_cast<int>(StemKind::Drums))  |
        (1u << static_cast<int>(StemKind::Bass))   |
        (1u << static_cast<int>(StemKind::Vocals)) |
        (1u << static_cast<int>(StemKind::Keys));
    const uint16_t umask = (stem_decode_mask_ & kStemMaskAll12) ? static_cast<uint16_t>(stem_decode_mask_ & kStemMaskAll12)
                                                                : kStemMaskDefault10;
    if (sep_kind == SeparatorKind::RoFormerKaraoke) live_sep_target_mask_ = kRf2Mask;
    else if (sep_kind == SeparatorKind::StemFissionSmall || sep_kind == SeparatorKind::StemFissionLarge) live_sep_target_mask_ = kSf4Mask;
    else if (sep_kind == SeparatorKind::HTDemucs6 || sep_kind == SeparatorKind::RoFormerHybrid || sep_kind == SeparatorKind::StemFissionHybrid) live_sep_target_mask_ = kHt6Mask;
    else live_sep_target_mask_ = umask;

    // Prepare immediate Studio preview: slice trimmed waveform silhouette & beat grid, switch straight to 2 Studio!
    StemSession session_copy = project_.session;
    const double src_dur = std::max(0.5, project_.session.source_audio.duration_sec());
    const double s0      = std::clamp(project_.session.song_start_sec, 0.0, std::max(0.0, src_dur - 0.1));
    const double s1      = std::clamp(project_.session.song_end_sec > s0 + 0.1 ? project_.session.song_end_sec : src_dur, s0 + 0.1, src_dur);
    StereoBuffer trimmed_prev = slice_stereo_buffer(project_.session.source_audio, s0, s1);
    live_trimmed_mix_wf_ = build_waveform_envelope(trimmed_prev, 256);

    project_.session.trimmed_source_audio = trimmed_prev;
    project_.session.beat_grid            = slice_beat_grid(project_.session.source_beat_grid, s0, s1, project_.session.dynamic_tempo);
    project_.session.duration_sec         = trimmed_prev.duration_sec();
    project_.session.harmony              = {};
    project_.session.extracted_stem_mask  = live_sep_target_mask_;
    project_.session.used_separator_kind  = sep_kind;
    project_.ui.guitar_capo_fret          = 0;
    project_.ui.guitar_tuning             = 0;
    auto_guitar_setup_applied_live_       = false;
    auto_guitar_setup_user_locked_        = false;
    capo_sugg_dirty_                      = true;
    const size_t total_b = live_trimmed_mix_wf_.max_val.size();
    for (int s = 0; s < kNumStems; ++s) {
        const size_t idx = static_cast<size_t>(s);
        project_.session.stem_rms_db[idx] = -120.0f;
        project_.session.stems_audio[idx] = {};
        project_.session.warped_stems_audio[idx] = {};
        waveforms_[idx].samples_per_bucket = 256;
        waveforms_[idx].sample_rate        = trimmed_prev.sample_rate > 0 ? trimmed_prev.sample_rate : 44100;
        waveforms_[idx].min_val.assign(total_b, 0.0f);
        waveforms_[idx].max_val.assign(total_b, 0.0f);
        waveforms_[idx].min_mip1.clear();
        waveforms_[idx].max_mip1.clear();
        waveforms_[idx].min_mip2.clear();
        waveforms_[idx].max_mip2.clear();
    }
    view_stage_       = WorkflowStage::Studio;
    need_zoom_to_fit_ = true;
    status_msg_       = "Separating stems live with " + std::string(separator_kind_display_name(sep_kind)) + "...";

    const PipelineConfig cfg_snap = make_pipeline_config_snapshot();
    worker_cancel_requested_.store(false, std::memory_order_release);
    worker_busy_.store(true, std::memory_order_release);
    worker_progress_.store(0.02f, std::memory_order_relaxed);
    worker_start_tp_ = std::chrono::steady_clock::now();
    {
        std::lock_guard<std::mutex> lk(worker_mutex_);
        worker_job_title_  = separator_kind_display_name(sep_kind);
        worker_stage_msg_  = "Separating Stems";
        worker_detail_msg_ = "Preparing Vulkan neural separator...";
        reset_completed_worker_outputs_locked();
    }

    worker_thread_ = std::thread([this, cfg_snap, sess = std::move(session_copy)]() mutable {
        try {
            ensure_pipeline_initialized_on_worker(cfg_snap);
            PipelineLiveCallbacks live_cb;
            live_cb.on_stem_window = [this](const LiveStemWindowEvent& ev) {
                PendingLiveStemUpdate upd;
                upd.t_start_sec      = ev.t_start_sec;
                upd.t_end_sec        = ev.t_end_sec;
                upd.active_start_sec = ev.active_start_sec;
                upd.active_end_sec   = ev.active_end_sec;
                upd.sample_rate      = ev.sample_rate;
                upd.start_frame      = ev.start_frame;
                upd.total_frames     = ev.total_frames;
                upd.stem_mask        = ev.stem_mask;
                upd.slice_rms_db.fill(-120.0f);
                for (int s = 0; s < kNumStems; ++s) {
                    if ((ev.stem_mask & (1u << s)) == 0) continue;
                    const size_t idx = static_cast<size_t>(s);
                    upd.bucket_slices[idx] = build_waveform_envelope(ev.window_stems[idx], 256);
                    upd.slice_rms_db[idx]  = compute_rms_db(ev.window_stems[idx]);
                }
                std::lock_guard<std::mutex> lk(live_mutex_);
                pending_live_stems_.push_back(std::move(upd));
            };
            live_cb.on_live_harmony = [this](const HarmonicAnalysis& ha) {
                std::lock_guard<std::mutex> lk(live_mutex_);
                pending_live_harmony_ = ha;
            };
            pipeline_->separate_stems(
                sess, &worker_cancel_requested_, 2,
                [this](const PipelineProgressUpdate& upd) { record_worker_progress(upd); },
                &live_cb);
            std::lock_guard<std::mutex> lk(worker_mutex_);
            completed_session_ = std::move(sess);
        } catch (const PipelineCancelledException&) {
            std::lock_guard<std::mutex> lk(worker_mutex_);
            worker_cancelled_notice_ = true;
        } catch (const std::exception& e) {
            std::lock_guard<std::mutex> lk(worker_mutex_);
            worker_error_ = e.what();
        }
        worker_busy_.store(false, std::memory_order_release);
    });
}

void WorkstationUI::start_extract_single_stem_async(StemKind target_stem) {
    if (is_busy() || !has_session_) return;
    if (worker_thread_.joinable()) worker_thread_.join();

    // Build a lightweight work session carrying only the trimmed audio + warp metadata (no copy of other 11 stems!)
    StemSession work_sess;
    work_sess.source_path          = project_.session.source_path;
    work_sess.song_start_sec       = project_.session.song_start_sec;
    work_sess.song_end_sec         = project_.session.song_end_sec;
    work_sess.used_separator_kind  = project_.session.used_separator_kind;
    work_sess.tempo_warp           = project_.session.tempo_warp;
    work_sess.warp_map             = project_.session.warp_map;
    work_sess.trimmed_source_audio = project_.session.trimmed_source_audio;
    if (work_sess.trimmed_source_audio.empty()) {
        work_sess.source_audio = project_.session.source_audio;
    }

    const size_t idx      = static_cast<size_t>(target_stem);
    const char* stem_name = kStemRouting[idx].display_name;

    clear_live_job_visuals();
    active_job_kind_         = ActiveJobKind::ExtractSingleStem;
    live_single_target_stem_ = target_stem;
    live_sep_target_mask_    = static_cast<uint16_t>(1u << static_cast<int>(target_stem));
    const auto& src_trim     = !work_sess.trimmed_source_audio.empty() ? work_sess.trimmed_source_audio : work_sess.source_audio;
    live_trimmed_mix_wf_     = build_waveform_envelope(src_trim, 256);
    waveforms_[idx].samples_per_bucket = 256;
    waveforms_[idx].sample_rate        = src_trim.sample_rate > 0 ? src_trim.sample_rate : 44100;
    waveforms_[idx].min_val.assign(live_trimmed_mix_wf_.max_val.size(), 0.0f);
    waveforms_[idx].max_val.assign(live_trimmed_mix_wf_.max_val.size(), 0.0f);
    waveforms_[idx].min_mip1.clear();
    waveforms_[idx].max_mip1.clear();
    waveforms_[idx].min_mip2.clear();
    waveforms_[idx].max_mip2.clear();
    status_msg_ = std::string("Extracting ") + stem_name + " live...";

    const PipelineConfig cfg_snap = make_pipeline_config_snapshot();
    worker_cancel_requested_.store(false, std::memory_order_release);
    worker_busy_.store(true, std::memory_order_release);
    worker_progress_.store(0.02f, std::memory_order_relaxed);
    worker_start_tp_ = std::chrono::steady_clock::now();
    {
        std::lock_guard<std::mutex> lk(worker_mutex_);
        worker_job_title_  = std::string(stem_name) + " Only";
        worker_stage_msg_  = std::string("Extracting ") + stem_name;
        worker_detail_msg_ = "Running neural stem extraction for " + std::string(stem_name) + "...";
        reset_completed_worker_outputs_locked();
    }

    worker_thread_ = std::thread([this, target_stem, idx, cfg_snap, sess = std::move(work_sess)]() mutable {
        try {
            const auto t0 = std::chrono::steady_clock::now();
            ensure_pipeline_initialized_on_worker(cfg_snap);
            const auto used_backend = pipeline_->resolve_single_stem_backend(sess.used_separator_kind, target_stem);
            PipelineLiveCallbacks live_cb;
            live_cb.on_stem_window = [this, idx](const LiveStemWindowEvent& ev) {
                PendingLiveStemUpdate upd;
                upd.t_start_sec      = ev.t_start_sec;
                upd.t_end_sec        = ev.t_end_sec;
                upd.active_start_sec = ev.active_start_sec;
                upd.active_end_sec   = ev.active_end_sec;
                upd.sample_rate      = ev.sample_rate;
                upd.start_frame      = ev.start_frame;
                upd.total_frames     = ev.total_frames;
                upd.stem_mask        = ev.stem_mask;
                upd.slice_rms_db.fill(-120.0f);
                if ((ev.stem_mask & (1u << idx)) != 0) {
                    upd.bucket_slices[idx] = build_waveform_envelope(ev.window_stems[idx], 256);
                    upd.slice_rms_db[idx]  = compute_rms_db(ev.window_stems[idx]);
                }
                std::lock_guard<std::mutex> lk(live_mutex_);
                pending_live_stems_.push_back(std::move(upd));
            };
            pipeline_->extract_single_stem(
                sess, target_stem, &worker_cancel_requested_, 2,
                [this](const PipelineProgressUpdate& upd) { record_worker_progress(upd); },
                &live_cb);

            const size_t tidx = static_cast<size_t>(target_stem);
            CompletedSingleStem out;
            out.stem         = target_stem;
            out.raw_audio    = std::move(sess.stems_audio[tidx]);
            out.warped_audio = std::move(sess.warped_stems_audio[tidx]);
            out.rms_db       = sess.stem_rms_db[tidx];
            out.elapsed_sec  = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            out.backend      = used_backend;

            std::lock_guard<std::mutex> lk(worker_mutex_);
            completed_single_stem_ = std::move(out);
        } catch (const PipelineCancelledException&) {
            std::lock_guard<std::mutex> lk(worker_mutex_);
            worker_cancelled_notice_ = true;
        } catch (const std::exception& e) {
            std::lock_guard<std::mutex> lk(worker_mutex_);
            worker_error_ = e.what();
        }
        worker_busy_.store(false, std::memory_order_release);
    });
}

void WorkstationUI::start_dereverb_vocals_async() {
    if (is_busy() || !has_session_) return;
    constexpr size_t kVocIdx = static_cast<size_t>(StemKind::Vocals);
    const StereoBuffer wet = !project_.session.vocals_pre_dereverb_audio.empty()
                                 ? project_.session.vocals_pre_dereverb_audio
                                 : project_.session.stems_audio[kVocIdx];
    if (wet.empty()) {
        status_msg_ = "No Vocals stem available to de-reverb.";
        return;
    }
    if (worker_thread_.joinable()) worker_thread_.join();

    StemSession work_sess;
    work_sess.source_path          = project_.session.source_path;
    work_sess.tempo_warp           = project_.session.tempo_warp;
    work_sess.warp_map             = project_.session.warp_map;
    work_sess.harmony              = project_.session.harmony;
    work_sess.stems_audio[kVocIdx] = wet;

    clear_live_job_visuals();
    active_job_kind_         = ActiveJobKind::DereverbVocals;
    live_single_target_stem_ = StemKind::Vocals;
    live_sep_target_mask_    = static_cast<uint16_t>(1u << static_cast<int>(StemKind::Vocals));
    live_trimmed_mix_wf_     = build_waveform_envelope(wet, 256);
    status_msg_              = "De-reverbing Vocals with Meta Stem Fission dereverb-v1-Large (Q8_0)...";

    const PipelineConfig cfg_snap = make_pipeline_config_snapshot();
    worker_cancel_requested_.store(false, std::memory_order_release);
    worker_busy_.store(true, std::memory_order_release);
    worker_progress_.store(0.02f, std::memory_order_relaxed);
    worker_start_tp_ = std::chrono::steady_clock::now();
    {
        std::lock_guard<std::mutex> lk(worker_mutex_);
        worker_job_title_  = "Stem Fission De-Reverb";
        worker_stage_msg_  = "De-Reverbing Vocals";
        worker_detail_msg_ = "Running quantized dereverb-v1-Large on Vocals...";
        reset_completed_worker_outputs_locked();
    }

    worker_thread_ = std::thread([this, cfg_snap, sess = std::move(work_sess)]() mutable {
        try {
            const auto t0 = std::chrono::steady_clock::now();
            ensure_pipeline_initialized_on_worker(cfg_snap);
            PipelineLiveCallbacks live_cb;
            live_cb.on_stem_window = [this](const LiveStemWindowEvent& ev) {
                PendingLiveStemUpdate upd;
                upd.t_start_sec      = ev.t_start_sec;
                upd.t_end_sec        = ev.t_end_sec;
                upd.active_start_sec = ev.active_start_sec;
                upd.active_end_sec   = ev.active_end_sec;
                upd.sample_rate      = ev.sample_rate;
                upd.start_frame      = ev.start_frame;
                upd.total_frames     = ev.total_frames;
                upd.stem_mask        = ev.stem_mask;
                upd.slice_rms_db.fill(-120.0f);
                constexpr size_t vi = static_cast<size_t>(StemKind::Vocals);
                if ((ev.stem_mask & (1u << vi)) != 0) {
                    upd.bucket_slices[vi] = build_waveform_envelope(ev.window_stems[vi], 256);
                    upd.slice_rms_db[vi]  = compute_rms_db(ev.window_stems[vi]);
                }
                std::lock_guard<std::mutex> lk(live_mutex_);
                pending_live_stems_.push_back(std::move(upd));
            };
            pipeline_->dereverb_session_vocals(
                sess, &worker_cancel_requested_, 2,
                [this](const PipelineProgressUpdate& upd) { record_worker_progress(upd); },
                &live_cb);

            CompletedDereverbVocals out;
            out.pre_dereverb_audio = std::move(sess.vocals_pre_dereverb_audio);
            out.dry_audio          = std::move(sess.vocals_dereverb_audio);
            out.reverb_audio       = std::move(sess.vocals_reverb_audio);
            out.warped_dry_audio   = std::move(sess.warped_stems_audio[kVocIdx]);
            out.dry_rms_db         = sess.stem_rms_db[kVocIdx];
            out.reverb_rms_db      = compute_rms_db(out.reverb_audio);
            out.elapsed_sec        = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();

            std::lock_guard<std::mutex> lk(worker_mutex_);
            completed_dereverb_vocals_ = std::move(out);
        } catch (const PipelineCancelledException&) {
            std::lock_guard<std::mutex> lk(worker_mutex_);
            worker_cancelled_notice_ = true;
        } catch (const std::exception& e) {
            std::lock_guard<std::mutex> lk(worker_mutex_);
            worker_error_ = e.what();
        }
        worker_busy_.store(false, std::memory_order_release);
    });
}

void WorkstationUI::toggle_vocals_dereverb_ab() {
    if (!has_session_ || !project_.session.has_dereverb_vocals()) return;
    const bool next_dry = !project_.session.vocals_dereverbed;
    const double prev_pos = audio_.position_seconds();
    const bool was_play   = audio_.is_playing();
    project_.session.set_vocals_dereverb_active(next_dry);
    rebuild_stem_waveform_envelope(StemKind::Vocals);
    sync_audio_to_view_stage();
    audio_.seek_seconds(std::clamp(prev_pos, 0.0, std::max(0.0, project_.session.active_duration_sec())));
    if (was_play) audio_.play();
    status_msg_ = next_dry ? "Switched Vocals to Dry (Stem Fission De-Reverb)."
                           : "Switched Vocals back to Original Wet mix.";
}

void WorkstationUI::start_download_models_subset_async(const std::string& models_subset) {
    if (is_busy() || models_subset.empty()) return;
    if (!model_setup_checked_) refresh_model_setup_status();

    std::vector<ModelInstallRequest> reqs;
    std::stringstream ss(models_subset);
    std::string tok;
    while (std::getline(ss, tok, ',')) {
        if (tok == "fission") {
            reqs.push_back({"fission_small", ""});
            reqs.push_back({"fission_dereverb", ""});
        } else if (!tok.empty()) {
            reqs.push_back({tok, ""});
        }
    }
    if (reqs.empty()) return;
    start_install_models_async(reqs);
}

void WorkstationUI::start_reanalyze_chords_async() {
    if (is_busy() || !has_session_) return;
    if (worker_thread_.joinable()) worker_thread_.join();

    auto& sess = project_.session;
    const auto stems_copy  = sess.active_stems();
    const auto trim_copy   = sess.active_trimmed_source();
    const auto bg_copy     = sess.active_beat_grid();
    const auto before_harm = sess.harmony;

    clear_live_job_visuals();
    active_job_kind_ = ActiveJobKind::ReanalyzeChords;
    status_msg_      = "Re-analyzing chords and key...";

    worker_cancel_requested_.store(false, std::memory_order_release);
    worker_busy_.store(true, std::memory_order_release);
    worker_progress_.store(0.15f, std::memory_order_relaxed);
    worker_start_tp_ = std::chrono::steady_clock::now();
    {
        std::lock_guard<std::mutex> lk(worker_mutex_);
        worker_job_title_  = "Chord Analysis";
        worker_stage_msg_  = "Analyzing Chords & Key";
        worker_detail_msg_ = "Computing multi-octave CQT chroma & Viterbi progression...";
        reset_completed_worker_outputs_locked();
    }

    worker_thread_ = std::thread([this, stems_copy, trim_copy, bg_copy, before_harm]() mutable {
        try {
            auto fresh     = analyze_harmony_from_stems(stems_copy, trim_copy, bg_copy);
            fresh.sections = before_harm.sections;
            if (worker_cancel_requested_.load(std::memory_order_acquire)) {
                std::lock_guard<std::mutex> lk(worker_mutex_);
                worker_cancelled_notice_ = true;
            } else {
                std::lock_guard<std::mutex> lk(worker_mutex_);
                completed_reanalyze_chords_ = CompletedReanalyzeChords{std::move(before_harm), std::move(fresh)};
            }
        } catch (const std::exception& e) {
            std::lock_guard<std::mutex> lk(worker_mutex_);
            worker_error_ = e.what();
        }
        worker_busy_.store(false, std::memory_order_release);
    });
}

void WorkstationUI::start_tempo_warp_async(bool enable, double target_bpm) {
    if (is_busy() || !has_session_) return;
    if (worker_thread_.joinable()) worker_thread_.join();

    StemSession session_copy         = project_.session;
    session_copy.tempo_warp.enabled  = enable;
    session_copy.tempo_warp.target_bpm = std::clamp(target_bpm, 30.0, 300.0);

    if (!enable) {
        project_.session.tempo_warp.enabled = false;
        project_.session.rebuild_tempo_warp();
        chord_edge_drag_kind_  = ChordEdgeKind::None;
        chord_edge_drag_idx_   = -1;
        chord_edge_drag_moved_ = false;
        chord_edit_idx_        = -1;
        rebuild_waveform_envelopes();
        sync_audio_to_view_stage();
        status_msg_ = "Restored original recording timing.";
        return;
    }

    clear_live_job_visuals();
    active_job_kind_ = ActiveJobKind::TempoWarp;
    worker_cancel_requested_.store(false, std::memory_order_release);
    worker_busy_.store(true, std::memory_order_release);
    worker_progress_.store(0.05f, std::memory_order_relaxed);
    worker_start_tp_ = std::chrono::steady_clock::now();
    {
        std::lock_guard<std::mutex> lk(worker_mutex_);
        char tbuf[96];
        std::snprintf(tbuf, sizeof(tbuf), "Tempo Straightening -> %.2f BPM", target_bpm);
        worker_job_title_  = tbuf;
        worker_stage_msg_  = "Phase-Locked Tempo Warp";
        worker_detail_msg_ = "Warping all stems simultaneously with Signalsmith Stretch...";
        reset_completed_worker_outputs_locked();
    }

    worker_thread_ = std::thread([this, sess = std::move(session_copy)]() mutable {
        try {
            sess.rebuild_tempo_warp(&worker_cancel_requested_, [this](float f) {
                record_worker_progress({f, f, 4, "Phase-Locked Tempo Warp", "Aligning beat grid across stems...", false});
            });
            std::lock_guard<std::mutex> lk(worker_mutex_);
            completed_session_ = std::move(sess);
        } catch (const PipelineCancelledException&) {
            std::lock_guard<std::mutex> lk(worker_mutex_);
            worker_cancelled_notice_ = true;
        } catch (const std::exception& e) {
            std::lock_guard<std::mutex> lk(worker_mutex_);
            worker_error_ = e.what();
        }
        worker_busy_.store(false, std::memory_order_release);
    });
}

bool WorkstationUI::load_project_file(const std::filesystem::path& project_path) {
    try {
        if (has_session_ && song_backup_enabled_) {
            save_active_song_backup_metadata(true);
        }
        set_project(load_project(project_path), project_path, true);
        if (song_backup_enabled_ && !backup_root_dir_.empty()) {
            active_backup_dir_ = resolve_song_backup_dir(backup_root_dir_,
                                                         project_.session.source_path.empty() ? project_path
                                                                                              : project_.session.source_path);
            SongBackupWriteOptions bopts;
            bopts.write_source_copy = true;
            bopts.write_stems       = (project_.session.workflow_stage >= WorkflowStage::Studio);
            bopts.write_chord_chart = true;
            schedule_song_backup_sync(bopts);
        }
        return true;
    } catch (const std::exception& e) {
        status_msg_ = std::string("Project load failed: ") + e.what();
        return false;
    }
}

void WorkstationUI::start_load_project_file_async(const std::filesystem::path& project_path) {
    if (is_busy() || project_path.empty()) return;
    if (worker_thread_.joinable()) worker_thread_.join();

    if (has_session_ && song_backup_enabled_) {
        save_active_song_backup_metadata(true);
    }

    audio_.stop();
    if (settings_open_) close_settings();
    clear_live_job_visuals();
    active_job_kind_    = ActiveJobKind::LoadBackup;
    loading_song_title_ = song_title_from_path(project_path);

    worker_cancel_requested_.store(false, std::memory_order_release);
    worker_busy_.store(true, std::memory_order_release);
    worker_progress_.store(0.03f, std::memory_order_relaxed);
    worker_start_tp_ = std::chrono::steady_clock::now();
    {
        std::lock_guard<std::mutex> lk(worker_mutex_);
        worker_job_title_  = project_path.filename().string();
        worker_stage_msg_  = "Opening Project";
        worker_detail_msg_ = "Loading " + project_path.filename().string() + "...";
        reset_completed_worker_outputs_locked();
    }
    status_msg_ = "Opening project: " + project_path.filename().string() + "...";

    worker_thread_ = std::thread([this, project_path]() {
        try {
            auto prog_cb = [this](float p, const std::string& stage, const std::string& detail) {
                worker_progress_.store(std::clamp(p, 0.0f, 0.99f), std::memory_order_relaxed);
                std::lock_guard<std::mutex> lk(worker_mutex_);
                if (!stage.empty())  worker_stage_msg_  = stage;
                if (!detail.empty()) worker_detail_msg_ = detail;
            };

            StemProject loaded = load_project(project_path, prog_cb, &worker_cancel_requested_);
            CompletedLoadedProject done;
            done.origin       = LoadedProjectOrigin::ProjectFile;
            done.project      = std::move(loaded);
            done.project_path = project_path;

            prog_cb(0.82f, "Building Waveforms", "Generating source waveform...");
            done.source_waveform = build_waveform_envelope(done.project.session.source_audio, 256);
            const auto& act_st   = done.project.session.active_stems();
            for (int s = 0; s < kNumStems; ++s) {
                if (worker_cancel_requested_.load(std::memory_order_acquire)) break;
                const size_t idx = static_cast<size_t>(s);
                if (!act_st[idx].empty()) {
                    prog_cb(0.84f + 0.09f * (static_cast<float>(s) / static_cast<float>(kNumStems)),
                            "Building Waveforms",
                            std::string("Rendering ") + kStemRouting[idx].display_name + " waveform...");
                    done.stem_waveforms[idx] = build_waveform_envelope(act_st[idx], 256);
                }
            }
            if (!worker_cancel_requested_.load(std::memory_order_acquire) &&
                done.project.session.harmony.analyzed &&
                !done.project.session.harmony.chords.empty()) {
                prog_cb(0.95f, "Synthesizing Chords", "Preparing chords preview track...");
                done.project.session.rebuild_chords_synth_audio();
                done.chords_waveform  = build_waveform_envelope(done.project.session.chords_synth_audio, 256);
                done.chords_synth_sig = compute_chords_synth_signature(done.project.session);
            }

            if (worker_cancel_requested_.load(std::memory_order_acquire)) {
                std::lock_guard<std::mutex> lk(worker_mutex_);
                worker_cancelled_notice_ = true;
            } else {
                worker_progress_.store(0.99f, std::memory_order_relaxed);
                std::lock_guard<std::mutex> lk(worker_mutex_);
                completed_loaded_project_ = std::move(done);
            }
        } catch (const std::exception& e) {
            std::lock_guard<std::mutex> lk(worker_mutex_);
            if (worker_cancel_requested_.load(std::memory_order_acquire)) {
                worker_cancelled_notice_ = true;
            } else {
                worker_error_ = e.what();
            }
        }
        worker_busy_.store(false, std::memory_order_release);
    });
}

void WorkstationUI::start_open_recent_backup_async(const std::filesystem::path& song_dir) {
    if (is_busy() || song_dir.empty()) return;
    if (worker_thread_.joinable()) worker_thread_.join();

    if (has_session_ && song_backup_enabled_) {
        save_active_song_backup_metadata(true);
    }

    audio_.stop();
    if (settings_open_) close_settings();
    clear_live_job_visuals();
    active_job_kind_    = ActiveJobKind::LoadBackup;
    loading_song_title_ = trim_ascii_whitespace(path_component_utf8(song_dir.filename()));

    worker_cancel_requested_.store(false, std::memory_order_release);
    worker_busy_.store(true, std::memory_order_release);
    worker_progress_.store(0.03f, std::memory_order_relaxed);
    worker_start_tp_ = std::chrono::steady_clock::now();
    {
        std::lock_guard<std::mutex> lk(worker_mutex_);
        worker_job_title_  = song_dir.filename().string();
        worker_stage_msg_  = "Opening Recent Backup";
        worker_detail_msg_ = "Loading " + song_dir.filename().string() + "...";
        reset_completed_worker_outputs_locked();
    }
    status_msg_ = "Opening recent backup: " + song_dir.filename().string() + "...";

    worker_thread_ = std::thread([this, song_dir]() {
        try {
            auto prog_cb = [this](float p, const std::string& stage, const std::string& detail) {
                worker_progress_.store(std::clamp(p, 0.0f, 0.99f), std::memory_order_relaxed);
                std::lock_guard<std::mutex> lk(worker_mutex_);
                if (!stage.empty())  worker_stage_msg_  = stage;
                if (!detail.empty()) worker_detail_msg_ = detail;
            };

            StemProject loaded = load_song_backup(song_dir, prog_cb, &worker_cancel_requested_);
            CompletedLoadedProject done;
            done.origin     = LoadedProjectOrigin::SongBackup;
            done.project    = std::move(loaded);
            done.backup_dir = song_dir;

            prog_cb(0.82f, "Building Waveforms", "Generating source waveform...");
            done.source_waveform = build_waveform_envelope(done.project.session.source_audio, 256);
            const auto& act_st   = done.project.session.active_stems();
            for (int s = 0; s < kNumStems; ++s) {
                if (worker_cancel_requested_.load(std::memory_order_acquire)) break;
                const size_t idx = static_cast<size_t>(s);
                if (!act_st[idx].empty()) {
                    prog_cb(0.84f + 0.09f * (static_cast<float>(s) / static_cast<float>(kNumStems)),
                            "Building Waveforms",
                            std::string("Rendering ") + kStemRouting[idx].display_name + " waveform...");
                    done.stem_waveforms[idx] = build_waveform_envelope(act_st[idx], 256);
                }
            }
            if (!worker_cancel_requested_.load(std::memory_order_acquire) &&
                done.project.session.harmony.analyzed &&
                !done.project.session.harmony.chords.empty()) {
                prog_cb(0.95f, "Synthesizing Chords", "Preparing chords preview track...");
                done.project.session.rebuild_chords_synth_audio();
                done.chords_waveform  = build_waveform_envelope(done.project.session.chords_synth_audio, 256);
                done.chords_synth_sig = compute_chords_synth_signature(done.project.session);
            }

            if (worker_cancel_requested_.load(std::memory_order_acquire)) {
                std::lock_guard<std::mutex> lk(worker_mutex_);
                worker_cancelled_notice_ = true;
            } else {
                worker_progress_.store(0.99f, std::memory_order_relaxed);
                std::lock_guard<std::mutex> lk(worker_mutex_);
                completed_loaded_project_ = std::move(done);
            }
        } catch (const std::exception& e) {
            std::lock_guard<std::mutex> lk(worker_mutex_);
            if (worker_cancel_requested_.load(std::memory_order_acquire)) {
                worker_cancelled_notice_ = true;
            } else {
                worker_error_ = e.what();
            }
        }
        worker_busy_.store(false, std::memory_order_release);
    });
}

void WorkstationUI::refresh_model_setup_status() {
    model_setup_         = inspect_model_setup(models_dir_, setup_explicit_python_, setup_explicit_catalog_, setup_allow_system_python_);
    model_setup_checked_ = true;
    yt_dlp_status_       = model_setup_.yt_dlp;
    last_yt_dlp_probe_tp_ = std::chrono::steady_clock::now();

    for (const auto& m : model_setup_.models) {
        if (m.installed && m.spec.supports_quant(m.installed_quant)) {
            model_selected_quant_[m.spec.id] = m.installed_quant;
        } else {
            auto it = model_selected_quant_.find(m.spec.id);
            if (it == model_selected_quant_.end() || !m.spec.supports_quant(it->second)) {
                model_selected_quant_[m.spec.id] = m.spec.default_quant;
            }
        }
    }

    if (model_setup_.models_ready) {
        models_dir_ = model_setup_.resolved_models_dir;
        model_setup_error_.clear();
    } else if (!model_setup_.python.ready()) {
        model_setup_error_ = model_setup_.python.error_message;
    } else {
        model_setup_error_.clear();
    }
    refresh_fission_model_availability();
}

void WorkstationUI::open_settings(SettingsTab tab) {
    if (settings_tab_ == SettingsTab::Appearance && tab != SettingsTab::Appearance) {
        cancel_theme_preview();
    }
    if (!is_busy() || active_job_kind_ != ActiveJobKind::DownloadModels) {
        refresh_model_setup_status();
    }
    settings_tab_  = tab;
    settings_open_ = true;
}

void WorkstationUI::set_settings_tab(SettingsTab tab) {
    if (settings_tab_ == tab) return;
    if (settings_tab_ == SettingsTab::Appearance) {
        cancel_theme_preview();
    }
    settings_tab_ = tab;
}

void WorkstationUI::close_settings() {
    cancel_theme_preview();
    if (model_setup_checked_ && !model_setup_.models_ready) {
        settings_tab_ = SettingsTab::Models;
        return;
    }
    settings_open_    = false;
    last_autosave_tp_ = {};
}

bool WorkstationUI::check_and_bootstrap_models_on_startup(
    const std::filesystem::path& explicit_python,
    const std::filesystem::path& explicit_catalog,
    bool                         allow_system_python) {
    setup_explicit_python_     = explicit_python;
    setup_explicit_catalog_    = explicit_catalog;
    setup_allow_system_python_ = allow_system_python;
    refresh_model_setup_status();

    if (model_setup_.models_ready) {
        settings_open_ = false;
        return true;
    }

    // Required models missing — open Settings directly on the Models & Setup tab!
    settings_tab_  = SettingsTab::Models;
    settings_open_ = true;
    if (!model_setup_.python.ready()) {
        model_setup_error_ = model_setup_.python.error_message;
        status_msg_        = "First-run setup: Python 3.8+ required to download missing AI models.";
        std::cerr << "[stem] Setup prerequisite missing: " << model_setup_error_ << "\n";
    } else {
        model_setup_error_.clear();
        status_msg_ = "First-run setup: install required AI models (~98 MiB) to get started.";
    }
    return false;
}

void WorkstationUI::start_install_models_async(const std::vector<ModelInstallRequest>& requests_in) {
    if (is_busy()) return;
    if (worker_thread_.joinable()) worker_thread_.join();

    refresh_model_setup_status();
    if (!model_setup_.python.ready()) {
        model_setup_error_ = model_setup_.python.error_message;
        status_msg_        = "Error: Python 3.8+ not found — cannot download AI models.";
        settings_tab_      = SettingsTab::Models;
        settings_open_     = true;
        return;
    }

    auto requests = requests_in.empty() ? model_setup_.missing_required_requests() : requests_in;
    if (requests.empty()) {
        status_msg_ = "All requested AI models are already installed.";
        return;
    }

    // Fill selected quantization for any request that left `quant` empty
    bool any_required = false;
    for (auto& r : requests) {
        if (const auto* ms = model_setup_.find_model(r.model_id)) {
            if (ms->spec.required) any_required = true;
            if (r.quant.empty()) {
                auto it = model_selected_quant_.find(r.model_id);
                r.quant = (it != model_selected_quant_.end() && ms->spec.supports_quant(it->second))
                              ? it->second
                              : ms->spec.default_quant;
            }
        }
    }
    downloading_optional_models_ = !any_required;

    if (any_required) audio_.stop();
    clear_live_job_visuals();
    active_job_kind_ = ActiveJobKind::DownloadModels;
    model_setup_error_.clear();
    status_msg_ = "Installing " + std::to_string(requests.size()) + " AI model" +
                  (requests.size() == 1 ? "" : "s") + "...";

    worker_cancel_requested_.store(false, std::memory_order_release);
    worker_busy_.store(true, std::memory_order_release);
    worker_progress_.store(0.01f, std::memory_order_relaxed);
    worker_start_tp_ = std::chrono::steady_clock::now();
    {
        std::lock_guard<std::mutex> lk(worker_mutex_);
        worker_job_title_           = any_required ? "First-Run Model Setup" : "AI Model Manager";
        worker_stage_msg_           = "Preparing Model Installation";
        worker_detail_msg_          = "Using " + model_setup_.python.version_text + " + native C++ GGUF converter...";
        active_model_dl_id_    = requests.front().model_id;
        active_model_dl_phase_ = "Downloading";
        active_model_dl_eta_   = -1.0;
        reset_completed_worker_outputs_locked();
        model_dl_log_.clear();
        model_dl_log_.push_back("Target models directory: " + model_setup_.target_models_dir.string());
        model_dl_log_.push_back("Helper runtime: " + model_setup_.python.version_text + " (stdlib only) + native C++ GGUF quantizer");
    }

    const ModelSetupStatus setup_snap = model_setup_;
    worker_thread_ = std::thread([this, setup_snap, requests]() {
        try {
            const auto installed_dir = install_catalog_models(
                setup_snap,
                requests,
                &worker_cancel_requested_,
                [this](const ModelDownloadProgress& p) {
                    record_worker_progress({p.overall_fraction, p.overall_fraction, p.model_index, p.stage, p.detail, false});
                    std::lock_guard<std::mutex> lk(worker_mutex_);
                    active_model_dl_id_    = p.model_id;
                    active_model_dl_phase_ = p.phase;
                    active_model_dl_eta_   = p.eta_sec;
                    if (!p.log_line.empty()) {
                        if (model_dl_log_.size() >= 120) model_dl_log_.erase(model_dl_log_.begin());
                        model_dl_log_.push_back(p.log_line);
                    }
                },
                true);
            std::lock_guard<std::mutex> lk(worker_mutex_);
            completed_downloaded_models_dir_ = installed_dir;
        } catch (const PipelineCancelledException&) {
            std::lock_guard<std::mutex> lk(worker_mutex_);
            worker_cancelled_notice_ = true;
        } catch (const std::exception& e) {
            std::lock_guard<std::mutex> lk(worker_mutex_);
            worker_error_ = e.what();
        }
        worker_busy_.store(false, std::memory_order_release);
    });
}

bool WorkstationUI::delete_installed_model(const std::string& model_id) {
    if (is_busy() || model_id.empty()) return false;
    if (!model_setup_checked_) refresh_model_setup_status();

    try {
        const auto target_dir = !model_setup_.target_models_dir.empty()
                                    ? model_setup_.target_models_dir
                                    : default_models_install_dir(models_dir_);
        const uint64_t freed = delete_catalog_model(target_dir, model_id, setup_explicit_catalog_);
        pipeline_.reset();
        refresh_model_setup_status();

        status_msg_ = "Deleted model '" + model_id + "' (freed " + format_bytes_human(freed) + ").";
        return true;
    } catch (const std::exception& e) {
        model_setup_error_ = e.what();
        status_msg_        = std::string("Delete failed: ") + e.what();
        return false;
    }
}

bool WorkstationUI::save_project_file(const std::filesystem::path& project_path, bool embed_stems) {
    if (!has_session_) return false;
    try {
        sync_ui_state_to_project();
        save_project(project_path, project_, embed_stems);
        current_project_path_ = project_path;
        status_msg_           = "Saved project -> " + project_path.filename().string();
        return true;
    } catch (const std::exception& e) {
        status_msg_ = std::string("Save failed: ") + e.what();
        return false;
    }
}

std::string WorkstationUI::suggested_export_filename() const {
    std::string base = "mixdown";
    if (has_session_ && !project_.session.source_path.empty()) {
        base = sanitize_song_backup_name(project_.session.source_path.stem().string());
    }
    const bool has_loop =
        has_session_ && (project_.ui.loop_end_sec > project_.ui.loop_start_sec + 0.05);
    const bool is_loop = (export_range_ == ExportRange::Loop && has_loop);
    std::string suffix;
    if (export_preset_ == ExportPreset::Karaoke)        suffix = "_karaoke";
    else if (export_preset_ == ExportPreset::Acapella)  suffix = "_acapella";
    else if (export_preset_ == ExportPreset::NoGuitar)  suffix = "_no_guitar";
    else if (export_preset_ == ExportPreset::NoDrums)   suffix = "_no_drums";
    else if (export_preset_ == ExportPreset::NoBass)    suffix = "_no_bass";
    else if (export_preset_ == ExportPreset::NoPiano)   suffix = "_no_piano";
    else                                                suffix = "_mix";
    if (is_loop) suffix += "_loop";
    return base + suffix + export_format_extension(export_format_);
}

bool WorkstationUI::export_mixdown_file(const std::filesystem::path& out_path, ExportPreset preset, ExportFormat fmt) {
    return export_mixdown_file(out_path, preset, fmt, export_range_);
}

bool WorkstationUI::export_mixdown_file(
    const std::filesystem::path& out_path,
    ExportPreset                 preset,
    ExportFormat                 fmt,
    ExportRange                  range) {
    if (!has_session_) return false;
    try {
        std::filesystem::path final_path = out_path;
        ExportFormat eff_fmt = fmt;
        std::string ext_low = final_path.extension().string();
        std::transform(ext_low.begin(), ext_low.end(), ext_low.begin(),
                       [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
        if (ext_low.empty()) {
            final_path += export_format_extension(eff_fmt);
        } else if (ext_low == ".mp3" && !export_format_is_mp3(eff_fmt)) {
            eff_fmt = ExportFormat::Mp3_320;
        } else if (ext_low == ".wav" && (export_format_is_mp3(eff_fmt) || eff_fmt == ExportFormat::Flac16 || eff_fmt == ExportFormat::Flac24)) {
            eff_fmt = ExportFormat::Wav24;
        } else if (ext_low == ".flac" && eff_fmt != ExportFormat::Flac16 && eff_fmt != ExportFormat::Flac24) {
            eff_fmt = ExportFormat::Flac24;
        }

        const bool use_loop =
            (range == ExportRange::Loop) && (project_.ui.loop_end_sec > project_.ui.loop_start_sec + 0.05);
        const double r0 = use_loop ? project_.ui.loop_start_sec : 0.0;
        const double r1 = use_loop ? project_.ui.loop_end_sec : -1.0;

        project_.session.export_mixdown(final_path, preset, eff_fmt, r0, r1, export_bake_fx_);
        status_msg_ = std::string("Exported ") + (use_loop ? "Loop " : "") + export_preset_label(preset) +
                      " (" + export_format_label(eff_fmt) + ") -> " + final_path.filename().string();
        return true;
    } catch (const std::exception& e) {
        status_msg_ = std::string("Export failed: ") + e.what();
        return false;
    }
}

bool WorkstationUI::export_stems_folder(const std::filesystem::path& folder_path, ExportFormat fmt, bool include_silent) {
    if (!has_session_) return false;
    try {
        const bool use_loop =
            (export_range_ == ExportRange::Loop) && (project_.ui.loop_end_sec > project_.ui.loop_start_sec + 0.05);
        const double r0 = use_loop ? project_.ui.loop_start_sec : 0.0;
        const double r1 = use_loop ? project_.ui.loop_end_sec : -1.0;
        auto files = project_.session.export_stems(folder_path, fmt, include_silent, export_bake_fx_, r0, r1);
        status_msg_ = "Exported " + std::to_string(files.size()) + (use_loop ? " loop stems -> " : " stems -> ") + folder_path.string();
        return true;
    } catch (const std::exception& e) {
        status_msg_ = std::string("Batch stem export failed: ") + e.what();
        return false;
    }
}

bool WorkstationUI::export_chord_chart_file(const std::filesystem::path& out_path, bool roman_numerals) {
    if (!has_session_ || !project_.session.harmony.analyzed || project_.session.harmony.chords.empty()) return false;
    try {
        std::filesystem::path final_path = out_path;
        if (final_path.extension().empty()) final_path += ".md";
        std::string ext_low = final_path.extension().string();
        std::transform(ext_low.begin(), ext_low.end(), ext_low.begin(),
                       [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
        const bool is_cho = (ext_low == ".cho" || ext_low == ".chopro");
        const auto& sess  = project_.session;
        const std::string title = sess.source_path.empty() ? std::string("Untitled") : sess.source_path.stem().string();
        const int tr      = static_cast<int>(std::lround(sess.master.transpose_semitones));
        const int capo    = std::clamp(project_.ui.guitar_capo_fret, 0, 11);
        const auto tuning = static_cast<GuitarTuning>(std::clamp(project_.ui.guitar_tuning, 0, kNumGuitarTunings - 1));
        export_chord_chart(final_path, sess.harmony, sess.active_beat_grid(), title, tr, is_cho, capo, tuning, roman_numerals);
        status_msg_ = "Exported Chord Chart -> " + final_path.filename().string();
        return true;
    } catch (const std::exception& e) {
        status_msg_ = std::string("Chord chart export failed: ") + e.what();
        return false;
    }
}

void WorkstationUI::enqueue_external_path(const std::filesystem::path& path, const std::string& action) {
    std::lock_guard<std::mutex> lk(ext_queue_mutex_);
    ext_queue_.push_back({path, action});
}

void WorkstationUI::poll_worker_and_queued_actions() {
    // 0. Drain incremental live preview events while GPU worker is actively running
    if (is_busy()) {
        drain_live_preview_updates();
    }

    if (backup_dirty_recents_.exchange(false, std::memory_order_acq_rel)) {
        refresh_recent_song_backups();
    }

    // 1. Complete finished background worker jobs
    if (!is_busy()) {
        std::optional<StemSession>             done_sess;
        std::optional<CompletedSingleStem>     done_stem;
        std::optional<CompletedDereverbVocals>  done_derev;
        std::optional<CompletedReanalyzeChords> done_reharm;
        std::optional<CompletedLoadedProject>   done_loaded_proj;
        std::filesystem::path                   done_models_dir;
        std::string err_msg;
        bool was_cancelled = false;
        {
            std::lock_guard<std::mutex> lk(worker_mutex_);
            if (completed_session_.has_value()) {
                done_sess = std::move(completed_session_);
                completed_session_.reset();
            }
            if (completed_single_stem_.has_value()) {
                done_stem = std::move(completed_single_stem_);
                completed_single_stem_.reset();
            }
            if (completed_dereverb_vocals_.has_value()) {
                done_derev = std::move(completed_dereverb_vocals_);
                completed_dereverb_vocals_.reset();
            }
            if (completed_reanalyze_chords_.has_value()) {
                done_reharm = std::move(completed_reanalyze_chords_);
                completed_reanalyze_chords_.reset();
            }
            if (completed_loaded_project_.has_value()) {
                done_loaded_proj = std::move(completed_loaded_project_);
                completed_loaded_project_.reset();
            }
            if (!completed_downloaded_models_dir_.empty()) {
                done_models_dir = std::move(completed_downloaded_models_dir_);
                completed_downloaded_models_dir_.clear();
            }
            if (!worker_error_.empty()) {
                err_msg = std::move(worker_error_);
                worker_error_.clear();
            }
            was_cancelled            = worker_cancelled_notice_;
            worker_cancelled_notice_ = false;
        }

        if (!done_models_dir.empty()) {
            const bool was_opt           = downloading_optional_models_;
            downloading_optional_models_ = false;
            clear_live_job_visuals();
            {
                std::lock_guard<std::mutex> lk(worker_mutex_);
                active_model_dl_id_.clear();
                active_model_dl_phase_.clear();
                active_model_dl_eta_ = -1.0;
            }
            models_dir_ = done_models_dir;
            pipeline_.reset();
            refresh_model_setup_status();
            model_setup_error_.clear();
            status_msg_ = was_opt ? "AI model installed and ready!"
                                  : "Required AI models installed and ready! Click Continue to Stem or install optional models.";
        } else if (done_reharm.has_value()) {
            clear_live_job_visuals();
            if (has_session_) {
                auto& sess       = project_.session;
                const int tr     = static_cast<int>(std::lround(sess.master.transpose_semitones));
                sess.harmony     = std::move(done_reharm->after);
                capo_sugg_dirty_ = true;
                simp_cache_sig_  = 0;
                auto_guitar_setup_applied_live_ = false;
                auto_guitar_setup_user_locked_  = false;
                std::string auto_note;
                const bool switched = maybe_auto_apply_guitar_setup(/*is_final_analysis=*/true, 1.0, &auto_note);
                history_.record_applied(std::make_unique<HarmonyTransitionCommand>(
                    "Re-Analyze Chords", std::move(done_reharm->before), sess.harmony));
                ensure_chords_synth_synced();
                status_msg_ = "Re-analyzed chords (" + sess.harmony.key.label(tr) + ", " +
                              std::to_string(sess.harmony.chords.size()) + " chords)" +
                              (switched && !auto_note.empty() ? (" — Guitar: " + auto_note) : std::string{}) + ".";
            }
        } else if (done_derev.has_value() && has_session_) {
            clear_live_job_visuals();
            constexpr size_t kVocIdx = static_cast<size_t>(StemKind::Vocals);
            auto& sess = project_.session;
            sess.vocals_pre_dereverb_audio    = std::move(done_derev->pre_dereverb_audio);
            sess.vocals_dereverb_audio        = std::move(done_derev->dry_audio);
            sess.vocals_reverb_audio          = std::move(done_derev->reverb_audio);
            sess.vocals_dereverbed            = true;
            sess.stems_audio[kVocIdx]         = sess.vocals_dereverb_audio;
            sess.warped_stems_audio[kVocIdx]  = std::move(done_derev->warped_dry_audio);
            sess.stem_rms_db[kVocIdx]         = done_derev->dry_rms_db;

            const double prev_pos = audio_.position_seconds();
            const bool   was_play = audio_.is_playing();
            rebuild_stem_waveform_envelope(StemKind::Vocals);
            sync_audio_to_view_stage();
            audio_.seek_seconds(std::clamp(prev_pos, 0.0, std::max(0.0, sess.active_duration_sec())));
            if (was_play) audio_.play();
            schedule_audio_cache_sync();
            if (song_backup_enabled_) {
                SongBackupWriteOptions bopts;
                bopts.write_source_copy = false;
                bopts.write_stems       = true;
                bopts.single_stem_only  = static_cast<int>(StemKind::Vocals);
                bopts.write_chord_chart = false;
                schedule_song_backup_sync(bopts);
            }
            last_autosave_tp_ = {};
            char msg[192];
            std::snprintf(msg, sizeof(msg),
                          "Vocals de-reverbed in %.1fs (Dry %.1f dB | Reverb %.1f dB) — click Dry Vox to A/B!",
                          done_derev->elapsed_sec, done_derev->dry_rms_db, done_derev->reverb_rms_db);
            status_msg_ = msg;
        } else if (done_loaded_proj.has_value()) {
            clear_live_job_visuals();
            auto done = std::move(*done_loaded_proj);
            if (done.origin == LoadedProjectOrigin::StartupRestore) {
                startup_restore_in_flight_ = false;
                if (!done.has_session) {
                    if (!done.warning_msg.empty()) status_msg_ = done.warning_msg;
                } else {
                    project_              = std::move(done.project);
                    current_project_path_ = std::move(done.project_path);
                    has_session_          = true;
                    history_.clear();
                    audio_cache_id_ = done.audio_cache_id;
                    {
                        std::lock_guard<std::mutex> lk(cache_mutex_);
                        audio_cache_written_id_ = done.audio_cache_id;
                    }
                    if (project_.session.workflow_stage == WorkflowStage::Empty) {
                        bool has_stems = false;
                        for (const auto& sb : project_.session.stems_audio) {
                            if (!sb.empty()) { has_stems = true; break; }
                        }
                        project_.session.workflow_stage = has_stems ? WorkflowStage::Studio : WorkflowStage::BeatSetup;
                    }
                    if (project_.session.workflow_stage >= WorkflowStage::Studio && project_.session.extracted_stem_mask == 0) {
                        uint16_t inferred = 0;
                        for (int s = 0; s < kNumStems; ++s) {
                            const size_t idx = static_cast<size_t>(s);
                            if (!project_.session.stems_audio[idx].empty() && project_.session.stem_rms_db[idx] > -58.0f) {
                                inferred |= static_cast<uint16_t>(1u << s);
                            }
                        }
                        project_.session.extracted_stem_mask = inferred;
                    }
                    if (project_.session.source_beat_grid.beats_sec.empty()) {
                        project_.session.source_beat_grid = project_.session.beat_grid;
                    }
                    if (project_.session.initial_beat_grid.beats_sec.empty()) {
                        project_.session.initial_beat_grid = project_.session.source_beat_grid;
                    }
                    if (project_.session.song_end_sec <= project_.session.song_start_sec + 0.1) {
                        project_.session.song_start_sec = 0.0;
                        project_.session.song_end_sec   = !project_.session.source_audio.empty()
                                                              ? project_.session.source_audio.duration_sec()
                                                              : project_.session.duration_sec;
                    }
                    view_stage_ = project_.ui.view_stage;
                    if (view_stage_ == WorkflowStage::Empty ||
                        (view_stage_ == WorkflowStage::Studio && project_.session.workflow_stage < WorkflowStage::Studio)) {
                        view_stage_ = project_.session.workflow_stage;
                    }
                    apply_ui_state_from_project(project_.ui);
                    auto_guitar_setup_user_locked_  = (project_.ui.guitar_capo_fret != 0 || project_.ui.guitar_tuning != 0);
                    auto_guitar_setup_applied_live_ = true;
                    if (selected_pivot_index_ >= static_cast<int>(project_.session.source_beat_grid.bar_pivots.size())) {
                        selected_pivot_index_ = std::max(0, static_cast<int>(project_.session.source_beat_grid.bar_pivots.size()) - 1);
                    }
                    need_zoom_to_fit_      = false;
                    capo_sugg_dirty_       = true;
                    simp_cache_sig_        = 0;
                    chord_edge_drag_kind_  = ChordEdgeKind::None;
                    chord_edge_drag_idx_   = -1;
                    chord_edge_drag_moved_ = false;
                    chord_edit_idx_        = -1;

                    // O(1) handoff of precomputed waveforms & chord synth audio from worker thread!
                    source_waveform_  = std::move(done.source_waveform);
                    waveforms_        = std::move(done.stem_waveforms);
                    chords_waveform_  = std::move(done.chords_waveform);
                    chords_synth_sig_ = done.chords_synth_sig;
                    if (!project_.session.chords_synth_audio.empty()) {
                        audio_.update_chords_synth_audio(project_.session.chords_synth_audio);
                        audio_.sync_chords_mixer(project_.session.chords_mixer);
                    } else {
                        ensure_chords_synth_synced();
                    }

                    sync_audio_to_view_stage();
                    audio_.set_metronome(project_.ui.metronome_enabled);
                    audio_.set_metronome_volume(project_.ui.metronome_volume);
                    const double active_dur = (view_stage_ == WorkflowStage::BeatSetup)
                                                  ? std::max(0.0, project_.session.source_audio.duration_sec())
                                                  : std::max(0.0, project_.session.active_duration_sec());
                    audio_.seek_seconds(std::clamp(project_.ui.playhead_sec, 0.0, active_dur));

                    if (song_backup_enabled_ && !backup_root_dir_.empty() && !project_.session.source_path.empty()) {
                        active_backup_dir_ = resolve_song_backup_dir(backup_root_dir_, project_.session.source_path);
                    }
                    sync_ui_state_to_project();
                    last_saved_state_json_ = serialize_current_last_state_json(nullptr);
                    last_autosave_tp_      = std::chrono::steady_clock::now();

                    const std::string title = project_.session.source_path.empty()
                                                  ? std::string("previous session")
                                                  : project_.session.source_path.filename().string();
                    status_msg_ = done.warning_msg.empty()
                                      ? ("Restored last session: " + title)
                                      : ("Restored " + title + " — " + done.warning_msg);
                }
            } else {
                // Fast O(1) handoff for SongBackup or ProjectFile!
                startup_restore_in_flight_ = false;
                auto apply_precomputed = [&](StemProject proj, const std::filesystem::path& proj_path) {
                    project_              = std::move(proj);
                    current_project_path_ = proj_path;
                    has_session_          = true;
                    history_.clear();
                    if (project_.session.workflow_stage == WorkflowStage::Empty) {
                        bool has_stems = false;
                        for (const auto& sb : project_.session.stems_audio) {
                            if (!sb.empty()) { has_stems = true; break; }
                        }
                        project_.session.workflow_stage = has_stems ? WorkflowStage::Studio : WorkflowStage::BeatSetup;
                    }
                    if (project_.session.workflow_stage >= WorkflowStage::Studio && project_.session.extracted_stem_mask == 0) {
                        uint16_t inferred = 0;
                        for (int s = 0; s < kNumStems; ++s) {
                            const size_t idx = static_cast<size_t>(s);
                            if (!project_.session.stems_audio[idx].empty() && project_.session.stem_rms_db[idx] > -58.0f) {
                                inferred |= static_cast<uint16_t>(1u << s);
                            }
                        }
                        project_.session.extracted_stem_mask = inferred;
                    }
                    if (project_.session.source_beat_grid.beats_sec.empty()) {
                        project_.session.source_beat_grid = project_.session.beat_grid;
                    }
                    if (project_.session.initial_beat_grid.beats_sec.empty()) {
                        project_.session.initial_beat_grid = project_.session.source_beat_grid;
                    }
                    if (project_.session.song_end_sec <= project_.session.song_start_sec + 0.1) {
                        project_.session.song_start_sec = 0.0;
                        project_.session.song_end_sec   = !project_.session.source_audio.empty()
                                                              ? project_.session.source_audio.duration_sec()
                                                              : project_.session.duration_sec;
                    }
                    apply_ui_state_from_project(project_.ui);
                    auto_guitar_setup_user_locked_  = (project_.ui.guitar_capo_fret != 0 || project_.ui.guitar_tuning != 0);
                    auto_guitar_setup_applied_live_ = true;
                    view_stage_ = (project_.ui.view_stage != WorkflowStage::Empty &&
                                   !(project_.ui.view_stage == WorkflowStage::Studio && project_.session.workflow_stage < WorkflowStage::Studio))
                                      ? project_.ui.view_stage
                                      : project_.session.workflow_stage;
                    need_zoom_to_fit_      = false;
                    capo_sugg_dirty_       = true;
                    simp_cache_sig_        = 0;
                    chord_edge_drag_kind_  = ChordEdgeKind::None;
                    chord_edge_drag_idx_   = -1;
                    chord_edge_drag_moved_ = false;
                    chord_edit_idx_        = -1;

                    if (view_stage_ == WorkflowStage::Studio) {
                        const auto& stems = project_.session.active_stems();
                        if (stems[static_cast<size_t>(project_.ui.selected_stem)].empty() ||
                            project_.session.stem_rms_db[static_cast<size_t>(project_.ui.selected_stem)] < -50.0f) {
                            int best = static_cast<int>(StemKind::Vocals);
                            float best_rms = -120.0f;
                            for (int s = 0; s < kNumStems; ++s) {
                                if (!stems[static_cast<size_t>(s)].empty() && project_.session.stem_rms_db[static_cast<size_t>(s)] > best_rms) {
                                    best_rms = project_.session.stem_rms_db[static_cast<size_t>(s)];
                                    best     = s;
                                }
                            }
                            project_.ui.selected_stem = static_cast<StemKind>(best);
                        }
                    }

                    source_waveform_  = std::move(done.source_waveform);
                    waveforms_        = std::move(done.stem_waveforms);
                    chords_waveform_  = std::move(done.chords_waveform);
                    chords_synth_sig_ = done.chords_synth_sig;
                    if (!project_.session.chords_synth_audio.empty()) {
                        audio_.update_chords_synth_audio(project_.session.chords_synth_audio);
                        audio_.sync_chords_mixer(project_.session.chords_mixer);
                    } else {
                        ensure_chords_synth_synced();
                    }
                    sync_audio_to_view_stage();
                    audio_.set_metronome(project_.ui.metronome_enabled);
                    audio_.set_metronome_volume(project_.ui.metronome_volume);
                    const double active_dur = (view_stage_ == WorkflowStage::BeatSetup)
                                                  ? std::max(0.0, project_.session.source_audio.duration_sec())
                                                  : std::max(0.0, project_.session.active_duration_sec());
                    audio_.seek_seconds(std::clamp(project_.ui.playhead_sec, 0.0, active_dur));
                    schedule_audio_cache_sync();
                };

                if (done.origin == LoadedProjectOrigin::SongBackup) {
                    active_backup_dir_ = done.backup_dir;
                    apply_precomputed(std::move(done.project), {});
                    if (song_backup_enabled_) {
                        save_active_song_backup_metadata(false);
                        refresh_recent_song_backups();
                    }
                    last_autosave_tp_ = {};
                    status_msg_       = "Opened recent backup: " + done.backup_dir.filename().string();
                } else {
                    const auto proj_path = done.project_path;
                    apply_precomputed(std::move(done.project), proj_path);
                    if (song_backup_enabled_ && !backup_root_dir_.empty()) {
                        active_backup_dir_ = resolve_song_backup_dir(
                            backup_root_dir_,
                            project_.session.source_path.empty() ? proj_path : project_.session.source_path);
                        SongBackupWriteOptions bopts;
                        bopts.write_source_copy = true;
                        bopts.write_stems       = (project_.session.workflow_stage >= WorkflowStage::Studio);
                        bopts.write_chord_chart = true;
                        schedule_song_backup_sync(bopts);
                    }
                    last_autosave_tp_ = {};
                    status_msg_       = "Opened project: " + proj_path.filename().string();
                }
            }
        } else if (done_stem.has_value() && has_session_) {
            clear_live_job_visuals();
            const size_t idx = static_cast<size_t>(done_stem->stem);
            auto& sess       = project_.session;
            sess.stems_audio[idx]        = std::move(done_stem->raw_audio);
            sess.warped_stems_audio[idx] = std::move(done_stem->warped_audio);
            sess.stem_rms_db[idx]        = done_stem->rms_db;
            sess.extracted_stem_mask    |= static_cast<uint16_t>(1u << static_cast<int>(done_stem->stem));

            // Refresh waveform, AudioEngine (preserving current playhead & play state!) & cache
            const double prev_pos  = audio_.position_seconds();
            const bool   was_play  = audio_.is_playing();
            rebuild_stem_waveform_envelope(done_stem->stem);
            sync_audio_to_view_stage();
            audio_.seek_seconds(std::clamp(prev_pos, 0.0, std::max(0.0, sess.active_duration_sec())));
            if (was_play) audio_.play();
            schedule_audio_cache_sync();
            if (song_backup_enabled_) {
                SongBackupWriteOptions bopts;
                bopts.write_source_copy = false;
                bopts.write_stems       = true;
                bopts.single_stem_only  = static_cast<int>(done_stem->stem);
                bopts.write_chord_chart = false;
                schedule_song_backup_sync(bopts);
            }
            last_autosave_tp_ = {};

            char msg[192];
            if (done_stem->rms_db < -60.0f) {
                std::snprintf(msg, sizeof(msg), "Extracted %s in %.1fs (%s) — track is silent (-inf dB).",
                              kStemRouting[idx].display_name, done_stem->elapsed_sec,
                              separator_kind_display_name(done_stem->backend));
            } else {
                std::snprintf(msg, sizeof(msg), "Extracted %s (%.1f dB) in %.1fs using %s.",
                              kStemRouting[idx].display_name, done_stem->rms_db, done_stem->elapsed_sec,
                              separator_kind_display_name(done_stem->backend));
            }
            status_msg_ = msg;
        } else if (done_sess.has_value()) {
            const auto finished_kind = active_job_kind_;
            clear_live_job_visuals();
            StemProject next_proj = project_;
            next_proj.session     = std::move(*done_sess);
            const bool is_new_audio = (next_proj.session.workflow_stage == WorkflowStage::BeatSetup);
            if (is_new_audio) {
                next_proj.session.master.count_in_bars = std::clamp(next_proj.ui.metronome_count_in_bars, 0, 2);
                next_proj.ui.guitar_capo_fret          = 0;
                next_proj.ui.guitar_tuning             = 0;
                auto_guitar_setup_applied_live_        = false;
                auto_guitar_setup_user_locked_         = false;
            }
            const auto keep_path  = is_new_audio
                                        ? std::filesystem::path{}
                                        : current_project_path_;
            set_project(std::move(next_proj), keep_path);
            std::string auto_guitar_note;
            if (finished_kind == ActiveJobKind::SeparateStems) {
                maybe_auto_apply_guitar_setup(/*is_final_analysis=*/true, 1.0, &auto_guitar_note);
            }
            if (song_backup_enabled_ && !backup_root_dir_.empty()) {
                if (is_new_audio || active_backup_dir_.empty()) {
                    active_backup_dir_ = resolve_song_backup_dir(backup_root_dir_, project_.session.source_path);
                }
                if (finished_kind == ActiveJobKind::TempoWarp) {
                    save_active_song_backup_metadata(false);
                } else {
                    SongBackupWriteOptions bopts;
                    bopts.write_source_copy = true;
                    bopts.write_stems       = (project_.session.workflow_stage >= WorkflowStage::Studio);
                    bopts.write_chord_chart = (project_.session.workflow_stage >= WorkflowStage::Studio);
                    schedule_song_backup_sync(bopts);
                }
            }
            last_autosave_tp_ = {};
            if (project_.session.workflow_stage == WorkflowStage::BeatSetup) {
                char msg[160];
                std::snprintf(msg, sizeof(msg), "Measured %.2f BPM (%d/%d) — adjust Bar Pivots, Trim & Warp, then Decompose.",
                              project_.session.beat_grid.median_bpm, project_.session.beat_grid.beats_per_bar,
                              project_.session.beat_grid.beat_unit);
                status_msg_ = msg;
            } else if (project_.session.tempo_warp.enabled) {
                char msg[192];
                std::snprintf(msg, sizeof(msg), "Studio Ready — Tempo Straightened to %.2f BPM%s.",
                              project_.session.tempo_warp.target_bpm,
                              auto_guitar_note.empty() ? " (phase-locked)" : (" | Guitar: " + auto_guitar_note).c_str());
                status_msg_ = msg;
            } else if (!auto_guitar_note.empty()) {
                status_msg_ = "Stems ready — auto-applied Guitar " + auto_guitar_note + " (Ctrl+E to export).";
            } else {
                status_msg_ = "Stems ready — mix, paint duck regions, inspect chords & guitar capo, or press Ctrl+E to export.";
            }
        } else if (!err_msg.empty() || was_cancelled) {
            // Roll back any in-progress live preview cleanly to the exact pre-job state!
            const auto failed_kind = active_job_kind_;
            if (failed_kind == ActiveJobKind::ExtractSingleStem) {
                const size_t tidx = static_cast<size_t>(live_single_target_stem_);
                waveforms_[tidx]  = {};
                project_.session.stem_rms_db[tidx] = -120.0f;
                clear_live_job_visuals();
            } else if (failed_kind == ActiveJobKind::DereverbVocals) {
                if (has_session_) rebuild_stem_waveform_envelope(StemKind::Vocals);
                clear_live_job_visuals();
            } else if (failed_kind == ActiveJobKind::BeatAnalysis ||
                       failed_kind == ActiveJobKind::YouTubeDownload ||
                       failed_kind == ActiveJobKind::SeparateStems) {
                if (live_had_session_before_ && live_rollback_project_.has_value()) {
                    auto rb_proj  = std::move(*live_rollback_project_);
                    auto rb_path  = live_rollback_path_;
                    auto rb_stage = live_prev_view_stage_;
                    clear_live_job_visuals();
                    set_project(std::move(rb_proj), rb_path, true);
                    view_stage_ = rb_stage;
                    sync_audio_to_view_stage();
                } else {
                    clear_live_job_visuals();
                    has_session_ = false;
                    view_stage_  = WorkflowStage::Empty;
                    project_     = StemProject{};
                }
            } else if (failed_kind == ActiveJobKind::DownloadModels) {
                downloading_optional_models_ = false;
                clear_live_job_visuals();
                {
                    std::lock_guard<std::mutex> lk(worker_mutex_);
                    active_model_dl_id_.clear();
                    active_model_dl_phase_.clear();
                    active_model_dl_eta_ = -1.0;
                }
                refresh_model_setup_status();
                model_setup_error_ = !err_msg.empty()
                                         ? err_msg
                                         : "Model installation was cancelled.";
            } else if (failed_kind == ActiveJobKind::LoadBackup) {
                const bool was_startup = startup_restore_in_flight_;
                startup_restore_in_flight_ = false;
                clear_live_job_visuals();
                status_msg_ = !err_msg.empty()
                                  ? ("Load failed: " + err_msg)
                                  : (was_startup ? "Session restore cancelled — ready to open a song." : "Project load cancelled.");
                return;
            } else {
                clear_live_job_visuals();
            }
            status_msg_ = !err_msg.empty() ? ("Error: " + err_msg) : "Operation cancelled.";
        }
    }

    // 2. Drain external file drop / native dialog queue (wait while any worker job or setup is active!)
    if (!is_busy() && !(model_setup_checked_ && !model_setup_.models_ready)) {
        std::vector<QueuedExternalAction> pending;
        {
            std::lock_guard<std::mutex> lk(ext_queue_mutex_);
            pending.swap(ext_queue_);
        }
        for (const auto& act : pending) {
            if (act.path.empty()) continue;
            if (act.action == "save_project") {
                save_project_file(act.path, save_embed_stems_);
            } else if (act.action == "export_mix") {
                export_mixdown_file(act.path, export_preset_, export_format_);
            } else if (act.action == "export_stems") {
                export_stems_folder(act.path, export_format_, export_include_silent_);
            } else if (act.action == "export_chords") {
                export_chord_chart_file(act.path, export_chords_roman_);
            } else if (act.action == "open_project" || act.path.extension() == ".stem" || act.path.extension() == ".json") {
                start_load_project_file_async(act.path);
            } else {
                start_open_audio_async(act.path);
            }
        }
    }

    // 3. Keep UI speed synced if Loop Speed Trainer stepped speed on audio thread
    if (has_session_ && project_.session.master.loop_trainer_enabled) {
        project_.session.master.speed = audio_.current_speed();
    }
}

void WorkstationUI::format_musical_time(double time_sec, char* out_buf, size_t out_cap) const {
    if (!has_session_) {
        std::snprintf(out_buf, out_cap, "001:1.0");
        return;
    }
    const auto& bg = (view_stage_ == WorkflowStage::BeatSetup) ? project_.session.source_beat_grid
                                                               : project_.session.active_beat_grid();
    if (bg.downbeats_sec.empty()) {
        const double beat_s = 60.0 / std::clamp(bg.median_bpm, 30.0, 300.0);
        const int total_b   = static_cast<int>(std::floor(std::max(0.0, time_sec) / beat_s));
        const int bpb       = std::clamp(bg.beats_per_bar, 1, 16);
        std::snprintf(out_buf, out_cap, "%03d:%d.0", (total_b / bpb) + 1, (total_b % bpb) + 1);
        return;
    }

    auto it = std::upper_bound(bg.downbeats_sec.begin(), bg.downbeats_sec.end(), time_sec + 1e-4);
    const int bar_idx = (it == bg.downbeats_sec.begin())
                            ? 0
                            : static_cast<int>(std::distance(bg.downbeats_sec.begin(), it) - 1);
    const double bar_t0  = bg.downbeats_sec[static_cast<size_t>(bar_idx)];
    const double bar_t1  = (bar_idx + 1 < static_cast<int>(bg.downbeats_sec.size()))
                               ? bg.downbeats_sec[static_cast<size_t>(bar_idx + 1)]
                               : (bar_t0 + (60.0 / std::clamp(bg.median_bpm, 30.0, 300.0)) * bg.beats_per_bar);
    const double frac    = std::clamp((time_sec - bar_t0) / std::max(0.05, bar_t1 - bar_t0), 0.0, 0.999);
    const double beats_f = frac * static_cast<double>(std::clamp(bg.beats_per_bar, 1, 16));
    const int    beat_i  = static_cast<int>(std::floor(beats_f));
    const int    sub_i   = static_cast<int>(std::floor((beats_f - beat_i) * 10.0));
    std::snprintf(out_buf, out_cap, "%03d:%d.%d", bar_idx + 1, beat_i + 1, sub_i);
}

void WorkstationUI::handle_global_shortcuts() {
    snap_scroll_to_playhead_ = false;
    const ImGuiIO& io        = ImGui::GetIO();
    if (io.WantTextInput) return;
    if (ImGui::IsPopupOpen(nullptr, ImGuiPopupFlags_AnyPopupId)) return;

    const bool models_blocked = model_setup_checked_ && !model_setup_.models_ready;
    if (io.KeyCtrl && ImGui::IsKeyPressed(ImGuiKey_Comma)) {
        if (is_settings_open() && !models_blocked) close_settings();
        else open_settings(models_blocked ? SettingsTab::Models : settings_tab_);
        return;
    }
    if (io.KeyCtrl && ImGui::IsKeyPressed(ImGuiKey_O) && !is_busy() && !models_blocked) {
        if (dialog_hooks_.open_audio_dialog) dialog_hooks_.open_audio_dialog();
        else { popup_mode_ = PathPopupMode::OpenAudio; open_popup_next_ = true; path_focus_next_ = true; }
        return;
    }

    if (ImGui::IsKeyPressed(ImGuiKey_Escape)) {
        if (theme_preview_active_) {
            cancel_theme_preview(/*suppress_until_mouse_moves=*/true);
            return;
        }
        if (is_busy()) {
            cancel_active_job();
            return;
        }
        if (settings_open_ && (!model_setup_checked_ || model_setup_.models_ready)) {
            close_settings();
            return;
        }
        if (has_session_ && !is_any_timeline_drag_active() &&
            view_stage_ == WorkflowStage::Studio && timeline_tool_ == TimelineTool::Duck) {
            timeline_tool_ = TimelineTool::Seek;
            status_msg_    = "Switched to Seek & Select tool.";
            return;
        }
    }
    if (is_settings_open()) return;
    if (!has_session_) return;
    if (is_busy() && (active_job_kind_ == ActiveJobKind::BeatAnalysis ||
                      active_job_kind_ == ActiveJobKind::YouTubeDownload ||
                      active_job_kind_ == ActiveJobKind::SeparateStems ||
                      active_job_kind_ == ActiveJobKind::TempoWarp ||
                      active_job_kind_ == ActiveJobKind::LoadBackup)) {
        return;
    }

    if ((ImGui::IsKeyPressed(ImGuiKey_Space) && !ImGui::IsAnyItemActive()) ||
        ImGui::IsKeyPressed(ImGuiKey_KeypadEnter)) {
        audio_.toggle_play_pause();
    }
    if (io.KeyCtrl && ImGui::IsKeyPressed(ImGuiKey_S) && !is_busy()) {
        if (dialog_hooks_.save_project_dialog) dialog_hooks_.save_project_dialog();
        else { popup_mode_ = PathPopupMode::SaveProject; open_popup_next_ = true; path_focus_next_ = true; }
    }
    if (io.KeyCtrl && ImGui::IsKeyPressed(ImGuiKey_E) && view_stage_ == WorkflowStage::Studio) {
        open_export_modal();
    }
    if (!is_any_timeline_drag_active() && io.KeyCtrl && ImGui::IsKeyPressed(ImGuiKey_Z)) {
        if (io.KeyShift) {
            if (history_.redo(project_.session)) apply_undo_redo_sync();
        } else {
            if (history_.undo(project_.session)) apply_undo_redo_sync();
        }
    }
    if (!is_any_timeline_drag_active() && io.KeyCtrl && ImGui::IsKeyPressed(ImGuiKey_Y)) {
        if (history_.redo(project_.session)) apply_undo_redo_sync();
    }

    // Numpad 0 / 1 / 3 / Divide + laptop-friendly Home / L / F shortcuts
    const bool no_mods = !io.KeyCtrl && !io.KeyAlt && !io.KeyShift;
    if (ImGui::IsKeyPressed(ImGuiKey_Keypad0) || (no_mods && ImGui::IsKeyPressed(ImGuiKey_Home))) {
        audio_.seek_seconds(0.0);
        snap_scroll_to_playhead_ = true;
    }
    if (ImGui::IsKeyPressed(ImGuiKey_Keypad1)) {
        if (view_stage_ == WorkflowStage::BeatSetup) {
            audio_.seek_seconds(project_.session.song_start_sec);
        } else {
            audio_.seek_seconds(project_.ui.loop_start_sec);
        }
        snap_scroll_to_playhead_ = true;
    }
    if (ImGui::IsKeyPressed(ImGuiKey_Keypad3)) {
        if (view_stage_ == WorkflowStage::BeatSetup) {
            audio_.seek_seconds(project_.session.song_end_sec);
        } else {
            audio_.seek_seconds(project_.ui.loop_end_sec);
        }
        snap_scroll_to_playhead_ = true;
    }
    if ((ImGui::IsKeyPressed(ImGuiKey_KeypadDivide) || (no_mods && ImGui::IsKeyPressed(ImGuiKey_L))) &&
        view_stage_ == WorkflowStage::Studio) {
        project_.ui.loop_enabled = !project_.ui.loop_enabled;
        audio_.set_loop(project_.ui.loop_enabled, project_.ui.loop_start_sec, project_.ui.loop_end_sec);
    }
    if (no_mods && ImGui::IsKeyPressed(ImGuiKey_F)) {
        fit_active_timeline();
    }

    // Delete selected pivot in Stage 1
    if (view_stage_ == WorkflowStage::BeatSetup && ImGui::IsKeyPressed(ImGuiKey_Delete)) {
        auto& grid = project_.session.source_beat_grid;
        if (selected_pivot_index_ >= 0 && selected_pivot_index_ < static_cast<int>(grid.bar_pivots.size()) &&
            grid.bar_pivots.size() > 1) {
            const auto before   = capture_beat_snapshot();
            const double src_d  = std::max(0.5, project_.session.source_audio.duration_sec());
            if (remove_bar_pivot(grid, static_cast<size_t>(selected_pivot_index_), src_d, project_.session.dynamic_tempo)) {
                selected_pivot_index_ = std::max(0, selected_pivot_index_ - 1);
                project_.session.beat_grid = slice_beat_grid(grid, project_.session.song_start_sec, project_.session.song_end_sec, project_.session.dynamic_tempo);
                audio_.update_beat_grid(grid);
                record_beat_edit("Remove Bar Pivot", before);
            }
        }
    }
}

constexpr ImGuiWindowFlags kFixedPanelFlags =
    ImGuiWindowFlags_NoScrollbar | ImGuiWindowFlags_NoScrollWithMouse;

// ============================================================================
// Top Studio Bar (File, 2-Stage Stepper, OLED LCD, Speed/Key, A/B, Metronome, Themes)
// ============================================================================
void WorkstationUI::render_top_toolbar() {
    const auto& th = current_daw_theme();
    constexpr float kBarH  = 46.0f;
    constexpr float kCtrlH = 28.0f;
    const float pad_y      = (kBarH - kCtrlH) * 0.5f; // 9.0f top & bottom -> exact 28.0f inner height!
    const float ctrl_fp_y  = std::max(2.0f, std::floor((kCtrlH - ImGui::GetFontSize()) * 0.5f));
    const ImVec4 lcd_accent = th.is_light ? detail::mix_col(th.accent, ImVec4(1.0f, 1.0f, 1.0f, 1.0f), 0.45f) : th.accent;
    const ImVec4 lcd_gold   = th.is_light ? detail::mix_col(th.warning_gold, ImVec4(1.0f, 1.0f, 1.0f, 1.0f), 0.30f) : th.warning_gold;

    ImGui::PushStyleColor(ImGuiCol_ChildBg, th.bg_header);
    ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding, ImVec2(8.0f, pad_y));
    ImGui::PushStyleVar(ImGuiStyleVar_FramePadding, ImVec2(7.0f, ctrl_fp_y));
    ImGui::BeginChild("##TopToolbar", ImVec2(0.0f, kBarH), ImGuiChildFlags_Borders, kFixedPanelFlags);

    const bool live_transport_locked =
        is_busy() && (active_job_kind_ == ActiveJobKind::BeatAnalysis ||
                      active_job_kind_ == ActiveJobKind::YouTubeDownload ||
                      active_job_kind_ == ActiveJobKind::SeparateStems ||
                      active_job_kind_ == ActiveJobKind::TempoWarp ||
                      active_job_kind_ == ActiveJobKind::LoadBackup);

    const float tb_win_w       = ImGui::GetWindowWidth();
    const bool  tb_compact     = (tb_win_w < 1520.0f);
    const bool  models_blocked = model_setup_checked_ && !model_setup_.models_ready;

    // 1. File / Project icon group
    ImGui::BeginDisabled(is_busy() || models_blocked);
    if (ui_icons::icon_button("##open_a", Icon::FolderOpen,
                              models_blocked ? "AI models must finish downloading before opening audio" : "Open Audio File (Ctrl+O)",
                              false, th.accent, ImVec2(kCtrlH, kCtrlH))) {
        if (dialog_hooks_.open_audio_dialog) dialog_hooks_.open_audio_dialog();
        else { popup_mode_ = PathPopupMode::OpenAudio; open_popup_next_ = true; path_focus_next_ = true; }
    }
    ImGui::EndDisabled();
    ImGui::SameLine(0.0f, 4.0f);
    ImGui::BeginDisabled(is_busy());
    {
        bool open_rec_clicked = false;
        if (!has_session_) {
            open_rec_clicked = ui_icons::icon_text_button(
                "##open_recent_top", Icon::History, "Open Recent...",
                "Open a previously processed song backup from ~/.stem", false, th.accent, kCtrlH);
        } else if (!tb_compact) {
            open_rec_clicked = ui_icons::icon_text_button(
                "##open_recent_top", Icon::History, "Recent",
                "Open Recent... (previously processed songs from ~/.stem)", false, th.accent, kCtrlH);
        } else {
            open_rec_clicked = ui_icons::icon_button(
                "##open_recent_top", Icon::History,
                "Open Recent... (previously processed songs from ~/.stem)", false, th.accent, ImVec2(kCtrlH, kCtrlH));
        }
        if (open_rec_clicked) {
            refresh_recent_song_backups();
            ImGui::OpenPopup("##OpenRecentToolbarPop");
        }
    }
    ImGui::EndDisabled();
    render_open_recent_popup("##OpenRecentToolbarPop");
    ImGui::SameLine(0.0f, 4.0f);
    {
        const bool yt_disabled = !yt_dlp_status_.available || is_busy() || models_blocked;
        ImGui::BeginDisabled(yt_disabled);
        if (ui_icons::icon_button("##yt_dl_top", Icon::YouTube, nullptr, false, th.danger, ImVec2(kCtrlH, kCtrlH))) {
            open_youtube_modal_next_ = true;
            yt_focus_input_next_     = true;
            yt_modal_error_.clear();
        }
        ImGui::EndDisabled();
        if (ImGui::IsItemHovered(ImGuiHoveredFlags_AllowWhenDisabled)) {
            if (models_blocked) {
                ImGui::SetTooltip("AI models must finish downloading before downloading from YouTube");
            } else if (yt_dlp_status_.available) {
                ImGui::SetTooltip("YouTube Download (via yt-dlp)");
            } else {
                ImGui::SetTooltip("%s", yt_dlp_install_help_text().c_str());
            }
        }
    }
    ImGui::SameLine(0.0f, 4.0f);
    ImGui::BeginDisabled(!has_session_ || is_busy());
    if (ui_icons::icon_button("##save_p", Icon::Save, "Save .stem Project (Ctrl+S)", false, th.accent, ImVec2(kCtrlH, kCtrlH))) {
        if (dialog_hooks_.save_project_dialog) dialog_hooks_.save_project_dialog();
        else { popup_mode_ = PathPopupMode::SaveProject; open_popup_next_ = true; path_focus_next_ = true; }
    }
    ImGui::EndDisabled();

    // 2. Stage Stepper (1 Beat & Warp -> 2 Studio)
    if (has_session_) {
        daw_widgets::toolbar_divider(kCtrlH, tb_compact ? 4.0f : 6.0f);
        auto stage_pill = [&](const char* lbl, WorkflowStage target, bool enabled) {
            const bool active = (view_stage_ == target);
            ImGui::BeginDisabled(!enabled);
            if (daw_widgets::styled_button(lbl, ImVec2(0.0f, kCtrlH), th.accent, active)) {
                set_view_stage(target);
            }
            ImGui::EndDisabled();
        };

        stage_pill(tb_compact ? "1 Beat" : "1 Beat & Warp", WorkflowStage::BeatSetup, !is_busy());
        ImGui::SameLine(0.0f, 3.0f);
        const bool has_studio = (project_.session.workflow_stage >= WorkflowStage::Studio);
        stage_pill("2 Studio", WorkflowStage::Studio, has_studio && !is_busy());

        // Primary CTA in Stage 1: Decompose button + Separator Gear
        if (view_stage_ == WorkflowStage::BeatSetup) {
            ImGui::SameLine(0.0f, tb_compact ? 6.0f : 8.0f);
            ImGui::BeginDisabled(is_busy());
            if (ui_icons::icon_text_button("##decompose_cta", Icon::Layers,
                                           tb_compact ? "Decompose" : "Decompose Stems",
                                           "Separate song into stems & analyze chords using the active AI separator",
                                           true, th.cta_green, kCtrlH)) {
                start_separate_stems_async();
            }
            ImGui::EndDisabled();

            ImGui::SameLine(0.0f, 3.0f);
            const auto cur_sep        = static_cast<SeparatorKind>(std::clamp(separator_model_mode_, 0, kNumSeparatorKinds - 1));
            const std::string sep_tip = std::string("Active Separator: ") + separator_kind_short_name(cur_sep) +
                                        "\nClick to configure Separator Engine, Quality & AI Models in Settings";
            if (ui_icons::icon_button("##sep_opts", Icon::Sliders, sep_tip.c_str(),
                                      is_settings_open() && settings_tab_ == SettingsTab::Separation,
                                      th.accent, ImVec2(kCtrlH, kCtrlH))) {
                open_settings(SettingsTab::Separation);
            }
        }
        daw_widgets::toolbar_divider(kCtrlH, tb_compact ? 4.0f : 6.0f);
    }

    // 3. Transport + Recessed OLED Studio LCD (dynamically sized to prevent overflow at 1280x720+)
    const float fit_w          = tb_compact ? 28.0f : 32.0f;
    const float snap_w         = tb_compact ? 64.0f : 72.0f;
    const float out_w          = tb_compact ? 74.0f : 86.0f;
    const float settings_btn_w = has_session_
                                     ? kCtrlH
                                     : (ImGui::CalcTextSize("Settings").x + 44.0f);
    const float right_w        = has_session_
                                     ? (26.0f + 2.0f + 26.0f + 2.0f + fit_w + 4.0f + kCtrlH + 4.0f + snap_w + 6.0f + out_w + 6.0f + settings_btn_w)
                                     : settings_btn_w;
    const float spd_w    = tb_compact ? 72.0f : 84.0f;
    const float key_w    = tb_compact ? 64.0f : 74.0f;
    const float ab_w     = tb_compact ? 44.0f : 48.0f;
    const float ci_w     = tb_compact ? 34.0f : 38.0f;
    const float studio_w = (has_session_ && view_stage_ == WorkflowStage::Studio)
                               ? ((tb_compact ? 6.0f : 8.0f) + spd_w + 4.0f + key_w + 4.0f + ab_w + 3.0f + ci_w)
                               : 0.0f;

    if (has_session_) {
        ImGui::BeginDisabled(live_transport_locked);
        const bool playing = audio_.is_playing();
        if (ui_icons::icon_button("##play", playing ? Icon::Pause : Icon::Play,
                                  playing ? "Pause (Space / Num Enter)" : "Play (Space / Num Enter)",
                                  playing, th.cta_green, ImVec2(30.0f, kCtrlH))) {
            audio_.toggle_play_pause();
        }
        ImGui::SameLine(0.0f, 3.0f);
        if (ui_icons::icon_button("##stop", Icon::Stop, "Stop (Home / Num 0)", false, th.danger, ImVec2(kCtrlH, kCtrlH))) {
            audio_.stop();
        }
        ImGui::SameLine(0.0f, 3.0f);
        if (view_stage_ == WorkflowStage::Studio) {
            if (ui_icons::icon_button("##loop", Icon::Loop, "Toggle Loop (L / Num /)", project_.ui.loop_enabled,
                                      th.accent, ImVec2(kCtrlH, kCtrlH))) {
                project_.ui.loop_enabled = !project_.ui.loop_enabled;
                audio_.set_loop(project_.ui.loop_enabled, project_.ui.loop_start_sec, project_.ui.loop_end_sec);
            }
            ImGui::SameLine(0.0f, 3.0f);
        }

        // Metronome toggle + volume fader when enabled
        const bool metro = audio_.metronome_enabled();
        if (ui_icons::icon_button("##metro", Icon::Metronome, "Toggle Metronome Click", metro,
                                  th.warning_gold, ImVec2(kCtrlH, kCtrlH))) {
            audio_.set_metronome(!metro);
        }
        if (metro) {
            ImGui::SameLine(0.0f, 4.0f);
            char clk_v_lbl[24];
            std::snprintf(clk_v_lbl, sizeof(clk_v_lbl), "Clk %.0f%%", project_.ui.metronome_volume * 100.0f);
            if (daw_widgets::daw_fader("##metro_v", &project_.ui.metronome_volume, 0.0f, 2.5f, 1.2f,
                                       ImVec2(tb_compact ? 58.0f : 74.0f, kCtrlH), th.warning_gold, clk_v_lbl)) {
                audio_.set_metronome_volume(project_.ui.metronome_volume);
            }
        }
        ImGui::EndDisabled();

        // Recessed OLED LCD (Clock | Bar:Beat | BPM | Key) — adapts cleanly to available width so nothing clips!
        ImGui::SameLine(0.0f, tb_compact ? 6.0f : 8.0f);
        const float avail_lcd = std::max(140.0f, tb_win_w - ImGui::GetCursorPosX() - studio_w - right_w - 16.0f);
        char clk_buf[24]{}, bar_buf[24]{}, lcd_line[128]{};
        format_short_clock(audio_.position_seconds(), clk_buf, sizeof(clk_buf));
        format_musical_time(audio_.position_seconds(), bar_buf, sizeof(bar_buf));
        const auto& active_bg = (view_stage_ == WorkflowStage::BeatSetup) ? project_.session.source_beat_grid
                                                                          : project_.session.active_beat_grid();
        if (audio_.is_counting_in()) {
            std::snprintf(lcd_line, sizeof(lcd_line), "COUNT-IN  BEAT %d  |  %.1f BPM",
                          audio_.count_in_beat(), active_bg.median_bpm);
        } else if (is_busy() && active_job_kind_ == ActiveJobKind::BeatAnalysis && active_bg.median_bpm <= 1.0) {
            std::snprintf(lcd_line, sizeof(lcd_line), "LIVE SCAN  |  DETECTING BPM...");
        } else if (project_.session.harmony.analyzed) {
            const int tr = static_cast<int>(std::lround(project_.session.master.transpose_semitones));
            std::snprintf(lcd_line, sizeof(lcd_line), "%s | %s | %.1f BPM | %s",
                          clk_buf, bar_buf, active_bg.median_bpm, project_.session.harmony.key.label(tr).c_str());
        } else {
            std::snprintf(lcd_line, sizeof(lcd_line), "%s | %s | %.1f BPM %d/%d",
                          clk_buf, bar_buf, active_bg.median_bpm, active_bg.beats_per_bar, active_bg.beat_unit);
        }

        if (ui_fonts().mono) ImGui::PushFont(ui_fonts().mono);
        ImVec2 ts = ImGui::CalcTextSize(lcd_line);
        if (ts.x + 14.0f > avail_lcd && !audio_.is_counting_in() && active_bg.median_bpm > 1.0) {
            if (project_.session.harmony.analyzed) {
                const int tr = static_cast<int>(std::lround(project_.session.master.transpose_semitones));
                std::snprintf(lcd_line, sizeof(lcd_line), "%s|%s|%.0f|%s",
                              clk_buf, bar_buf, active_bg.median_bpm, project_.session.harmony.key.label(tr).c_str());
            } else {
                std::snprintf(lcd_line, sizeof(lcd_line), "%s|%s|%.1f %d/%d",
                              clk_buf, bar_buf, active_bg.median_bpm, active_bg.beats_per_bar, active_bg.beat_unit);
            }
            ts = ImGui::CalcTextSize(lcd_line);
        }
        const float max_lcd  = std::min(avail_lcd, tb_compact ? 310.0f : 360.0f);
        const float min_lcd  = std::min(max_lcd, tb_compact ? 190.0f : 264.0f);
        const float lcd_w    = std::clamp(ts.x + 18.0f, min_lcd, max_lcd);
        const ImVec2 lp0     = ImGui::GetCursorScreenPos();
        const ImVec2 lp1(lp0.x + lcd_w, lp0.y + kCtrlH);
        ImDrawList* dl       = ImGui::GetWindowDrawList();
        dl->AddRectFilled(lp0, lp1, detail::to_u32(th.bg_lcd), 4.0f);
        dl->AddRect(lp0, lp1, detail::to_u32(th.border, 0.90f), 4.0f);
        dl->PushClipRect(ImVec2(lp0.x + 4.0f, lp0.y), ImVec2(lp1.x - 4.0f, lp1.y), true);
        const float text_x = (ts.x + 10.0f <= lcd_w) ? (lp0.x + (lcd_w - ts.x) * 0.5f) : (lp0.x + 6.0f);
        dl->AddText(ImVec2(text_x, lp0.y + (kCtrlH - ts.y) * 0.5f),
                    detail::to_u32(audio_.is_counting_in() ? lcd_gold : lcd_accent), lcd_line);
        dl->PopClipRect();
        if (ui_fonts().mono) ImGui::PopFont();
        ImGui::Dummy(ImVec2(lcd_w, kCtrlH));

        // 4. Studio Real-Time Speed, Master Transpose & A/B Reference (Stage 2)
        if (view_stage_ == WorkflowStage::Studio) {
            ImGui::BeginDisabled(live_transport_locked);
            auto& mst = project_.session.master;
            ImGui::SameLine(0.0f, tb_compact ? 6.0f : 8.0f);
            char spd_lbl[24];
            std::snprintf(spd_lbl, sizeof(spd_lbl), "Spd %.0f%%", mst.speed * 100.0f);
            if (daw_widgets::daw_fader("##spd", &mst.speed, 0.50f, 1.50f, 1.0f,
                                       ImVec2(spd_w, kCtrlH), th.accent, spd_lbl)) {
                audio_.set_speed(mst.speed);
            }
            if (ImGui::IsItemHovered() && ImGui::IsMouseDoubleClicked(ImGuiMouseButton_Left)) {
                mst.speed = 1.0f;
                audio_.set_speed(1.0f);
            }
            if (ImGui::IsItemHovered()) ImGui::SetTooltip("Playback Speed 50%%..150%% (double-click to reset 100%%)");

            ImGui::SameLine(0.0f, 4.0f);
            int semi_i = static_cast<int>(std::lround(mst.transpose_semitones));
            char key_lbl[24];
            std::snprintf(key_lbl, sizeof(key_lbl), "Key %+dst", semi_i);
            const bool key_shifted = (semi_i != 0);
            if (key_shifted) {
                ImGui::PushStyleColor(ImGuiCol_FrameBg, detail::mix_col(th.bg_input, th.accent, th.is_light ? 0.22f : 0.28f));
                ImGui::PushStyleColor(ImGuiCol_FrameBgHovered, detail::mix_col(th.bg_input, th.accent, th.is_light ? 0.30f : 0.36f));
            }
            ImGui::SetNextItemWidth(key_w);
            if (ImGui::DragInt("##key_tr", &semi_i, 0.15f, -12, 12, key_lbl)) {
                mst.transpose_semitones = static_cast<float>(std::clamp(semi_i, -12, 12));
                audio_.set_transpose(mst.transpose_semitones, mst.fine_cents);
            }
            if (key_shifted) ImGui::PopStyleColor(2);
            if (ImGui::IsItemHovered() && ImGui::IsMouseDoubleClicked(ImGuiMouseButton_Left)) {
                mst.transpose_semitones = 0.0f;
                audio_.set_transpose(0.0f, mst.fine_cents);
            }
            if (ImGui::IsItemHovered()) ImGui::SetTooltip("Master Pitch Transpose -12..+12 semitones (double-click to reset)");

            // A/B Original Mix reference toggle + Count-In (compact horizontal padding for centered text!)
            ImGui::PushStyleVar(ImGuiStyleVar_FramePadding, ImVec2(3.0f, ctrl_fp_y));
            ImGui::SameLine(0.0f, 4.0f);
            const bool ab = mst.ab_original_mix;
            if (daw_widgets::styled_button(ab ? "ORIG" : "STEM", ImVec2(ab_w, kCtrlH), th.warning_gold, ab)) {
                mst.ab_original_mix = !mst.ab_original_mix;
                audio_.set_ab_original(mst.ab_original_mix);
            }
            if (ImGui::IsItemHovered()) ImGui::SetTooltip("A/B Reference: toggle between your Stem Mix and Original Mix");

            ImGui::SameLine(0.0f, 3.0f);
            char ci_lbl[16];
            std::snprintf(ci_lbl, sizeof(ci_lbl), "CI:%d", mst.count_in_bars);
            if (daw_widgets::styled_button(ci_lbl, ImVec2(ci_w, kCtrlH), th.accent_secondary, mst.count_in_bars > 0)) {
                mst.count_in_bars                   = (mst.count_in_bars + 1) % 3;
                project_.ui.metronome_count_in_bars = mst.count_in_bars;
                audio_.sync_master(mst);
            }
            ImGui::PopStyleVar();
            if (ImGui::IsItemHovered()) ImGui::SetTooltip("Metronome Count-In before playback (0 / 1 / 2 bars)");
            ImGui::EndDisabled();
        }
    }

    // 5. Right-aligned Shared Navigation (Zoom, Fit, Follow Playhead, Beat-Grid Snap) + Master Gain + Theme
    const float rx = tb_win_w - right_w - 8.0f;
    if (rx > ImGui::GetCursorPosX() + 4.0f) ImGui::SameLine(rx);
    else ImGui::SameLine(0.0f, 6.0f);

    if (has_session_) {
        if (ui_icons::icon_button("##tb_zout", Icon::ZoomOut, "Zoom Out (Mouse Wheel)", false, th.accent, ImVec2(26.0f, kCtrlH))) {
            zoom_active_timeline(1.0f / 1.3f);
        }
        ImGui::SameLine(0.0f, 2.0f);
        if (ui_icons::icon_button("##tb_zin", Icon::ZoomIn, "Zoom In (Mouse Wheel)", false, th.accent, ImVec2(26.0f, kCtrlH))) {
            zoom_active_timeline(1.3f);
        }
        ImGui::SameLine(0.0f, 2.0f);
        ImGui::PushStyleVar(ImGuiStyleVar_FramePadding, ImVec2(3.0f, ctrl_fp_y));
        if (ImGui::Button("Fit", ImVec2(fit_w, kCtrlH))) {
            fit_active_timeline();
        }
        ImGui::PopStyleVar();
        if (ImGui::IsItemHovered()) ImGui::SetTooltip("Fit entire song in timeline (F)");

        ImGui::SameLine(0.0f, 4.0f);
        if (ui_icons::icon_button("##tb_fol", Icon::Follow,
                                  "Follow Playhead (automatically pauses while dragging markers)",
                                  follow_playhead_, th.accent, ImVec2(kCtrlH, kCtrlH))) {
            follow_playhead_ = !follow_playhead_;
        }

        // Shared Beat-Grid Snap control (Off / Bar / Beat / 1/2 / 1/4)
        ImGui::SameLine(0.0f, 4.0f);
        static const char* kSnapShort[5] = {"Off", "Bar", "Beat", "1/2", "1/4"};
        const bool snap_on = (snap_grid_div_ != SnapGridDiv::Off);
        char snap_btn[24];
        std::snprintf(snap_btn, sizeof(snap_btn), "Snap:%s", kSnapShort[static_cast<int>(snap_grid_div_)]);
        ImGui::PushStyleVar(ImGuiStyleVar_FramePadding, ImVec2(3.0f, ctrl_fp_y));
        if (daw_widgets::styled_button(snap_btn, ImVec2(snap_w, kCtrlH), th.accent, snap_on)) {
            ImGui::OpenPopup("##SnapDivPop");
        }
        ImGui::PopStyleVar();
        if (ImGui::IsItemHovered()) {
            ImGui::SetTooltip("Beat-Grid Snap for Loop, Trim & Duck timing\n(Click to choose grid | Hold Alt while dragging to bypass)");
        }
        if (ImGui::BeginPopup("##SnapDivPop")) {
            ImGui::TextColored(th.accent, "Snap to Beat Grid");
            ImGui::Separator();
            static const char* kSnapFull[5] = {"Off (Free)", "Bar (Downbeats)", "Beat (1/1 Beat)", "Half Beat (1/2)", "Quarter Beat (1/4)"};
            for (int i = 0; i < 5; ++i) {
                if (ImGui::Selectable(kSnapFull[i], static_cast<int>(snap_grid_div_) == i)) {
                    snap_grid_div_ = static_cast<SnapGridDiv>(i);
                }
            }
            ImGui::EndPopup();
        }

        ImGui::SameLine(0.0f, 6.0f);
        char mst_lbl[24];
        std::snprintf(mst_lbl, sizeof(mst_lbl), "Out %.0f%%", project_.session.master.master_gain * 100.0f);
        if (daw_widgets::daw_fader("##mst_g", &project_.session.master.master_gain, 0.0f, 1.5f, 0.90f,
                                   ImVec2(out_w, kCtrlH), th.cta_green, mst_lbl)) {
            audio_.set_master_gain(project_.session.master.master_gain);
        }
        ImGui::SameLine(0.0f, 6.0f);
    }

    {
        const bool settings_active = is_settings_open();
        const ImVec4 gear_accent   = models_blocked ? th.warning_gold : th.accent;
        const char* gear_tip       = models_blocked
                                         ? "First-Run Setup — Missing Required AI Models (Settings)"
                                         : "Settings — Themes, AI Models, Separation & Studio Preferences (Ctrl+,)";
        bool clicked = false;
        if (!has_session_) {
            clicked = ui_icons::icon_text_button("##settings_btn", Icon::Gear, "Settings", gear_tip,
                                                 settings_active || models_blocked, gear_accent, kCtrlH);
        } else {
            clicked = ui_icons::icon_button("##settings_btn", Icon::Gear, gear_tip,
                                            settings_active || models_blocked, gear_accent, ImVec2(kCtrlH, kCtrlH));
        }
        if (clicked) {
            if (settings_active && !models_blocked) close_settings();
            else open_settings(models_blocked ? SettingsTab::Models : settings_tab_);
        }
    }

    ImGui::EndChild();
    ImGui::PopStyleVar(2);
    ImGui::PopStyleColor();
}

void WorkstationUI::render_status_bar() {
    const auto& th = current_daw_theme();
    constexpr float kBarH = 26.0f;
    ImGui::PushStyleColor(ImGuiCol_ChildBg, th.bg_header);
    ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding, ImVec2(10.0f, 0.0f));
    ImGui::BeginChild("##StatusBar", ImVec2(0.0f, kBarH), ImGuiChildFlags_Borders, kFixedPanelFlags);

    ImDrawList* dl      = ImGui::GetWindowDrawList();
    const ImVec2 win_p0 = ImGui::GetWindowPos();
    const float  win_w  = ImGui::GetWindowWidth();
    const float  cy     = win_p0.y + kBarH * 0.5f;
    const float  txt_h  = ImGui::GetTextLineHeight();
    const float  txt_y  = win_p0.y + (kBarH - txt_h) * 0.5f;

    // Right-aligned clickable Theme Swatch Pill + GPU device label (measured right-to-left -> zero overlap!)
    const float theme_tw  = ImGui::CalcTextSize(th.name).x;
    const float theme_pw  = 34.0f + theme_tw + 10.0f;
    const float theme_ph  = 18.0f;
    const float theme_x0  = win_p0.x + win_w - theme_pw - 12.0f;
    const float theme_y0  = win_p0.y + (kBarH - theme_ph) * 0.5f;

    const char* gpu_lbl = (has_session_ && !project_.session.gpu_device_name.empty())
                              ? project_.session.gpu_device_name.c_str()
                              : (model_setup_checked_ && model_setup_.vulkan.available
                                     ? model_setup_.vulkan.device_name.c_str()
                                     : "Vulkan Ready");
    const float gpu_tw = ImGui::CalcTextSize(gpu_lbl).x;
    const float gpu_x  = theme_x0 - gpu_tw - 14.0f;

    // Live indicator dot (with subtle pulse halo while busy) + vertically centered status message
    const ImVec4 dot_col = is_busy() ? th.warning_gold : (has_session_ ? th.cta_green : th.text_disabled);
    const ImVec2 dot_c(win_p0.x + 14.0f, cy);
    if (is_busy()) {
        const float pulse = 0.5f + 0.5f * std::sin(static_cast<float>(ImGui::GetTime()) * 5.0f);
        dl->AddCircleFilled(dot_c, 4.0f + pulse * 3.0f, detail::to_u32(dot_col, 0.25f * (1.0f - pulse * 0.5f)), 16);
    }
    dl->AddCircleFilled(dot_c, 4.0f, detail::to_u32(dot_col), 16);

    const float msg_x      = win_p0.x + 25.0f;
    const float msg_clip_r = std::max(msg_x + 40.0f, (gpu_x > msg_x + 100.0f ? gpu_x : theme_x0) - 14.0f);
    dl->PushClipRect(ImVec2(msg_x, win_p0.y), ImVec2(msg_clip_r, win_p0.y + kBarH), true);
    dl->AddText(ImVec2(msg_x, txt_y), detail::to_u32(th.text_primary), status_msg_.c_str());
    dl->PopClipRect();

    if (gpu_x > msg_x + 100.0f) {
        dl->AddText(ImVec2(gpu_x, txt_y), detail::to_u32(th.text_disabled), gpu_lbl);
    }

    if (theme_x0 > msg_x + 60.0f) {
        ImGui::SetCursorScreenPos(ImVec2(theme_x0, theme_y0));
        const bool clicked_theme = ImGui::InvisibleButton("##status_theme_pill", ImVec2(theme_pw, theme_ph));
        const bool hov_theme     = ImGui::IsItemHovered();
        if (hov_theme) {
            ImGui::SetMouseCursor(ImGuiMouseCursor_Hand);
            ImGui::SetTooltip("Active Theme: %s\nClick to switch Studio Color Themes in Settings", th.name);
        }
        const ImVec2 tp0(theme_x0, theme_y0);
        const ImVec2 tp1(theme_x0 + theme_pw, theme_y0 + theme_ph);
        dl->AddRectFilled(tp0, tp1, detail::to_u32(hov_theme ? th.bg_button_hover : th.bg_button, 0.85f), 4.0f);
        if (hov_theme) {
            dl->AddRect(tp0, tp1, detail::to_u32(th.accent, 0.72f), 4.0f);
        }
        for (int i = 0; i < 3; ++i) {
            const ImVec2 sc(tp0.x + 9.0f + static_cast<float>(i) * 8.0f, cy);
            dl->AddCircleFilled(sc, 3.3f, detail::to_u32(th.swatches[static_cast<size_t>(i)]), 12);
            dl->AddCircle(sc, 3.3f, detail::to_u32(th.border, 0.85f), 12, 0.8f);
        }
        dl->AddText(ImVec2(tp0.x + 33.0f, txt_y),
                    detail::to_u32(hov_theme ? th.text_primary : th.text_secondary), th.name);
        if (clicked_theme) {
            open_settings(SettingsTab::Appearance);
        }
    }

    ImGui::EndChild();
    ImGui::PopStyleVar();
    ImGui::PopStyleColor();
}

// ============================================================================
// Consolidated Settings Page (Models & Setup | Appearance | Separation | Studio & System)
// ============================================================================
void WorkstationUI::render_settings_sidebar(float side_w, float body_h) {
    const auto& th = current_daw_theme();
    ImGui::PushStyleColor(ImGuiCol_ChildBg, th.bg_canvas);
    ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding, ImVec2(8.0f, 8.0f));
    ImGui::BeginChild("##SettingsSidebar", ImVec2(side_w, body_h), ImGuiChildFlags_Borders, kFixedPanelFlags);

    ImDrawList* sdl       = ImGui::GetWindowDrawList();
    const float sw        = ImGui::GetContentRegionAvail().x;
    constexpr float kNavH = 48.0f;

    auto nav_item = [&](SettingsTab tab, ui_icons::Icon icon, const char* title,
                        const std::string& subtitle, const char* status_pill = nullptr,
                        ImVec4 pill_col = ImVec4(0, 0, 0, 0), bool draw_theme_swatches = false) {
        const bool active = (settings_tab_ == tab);
        const ImVec2 p0   = ImGui::GetCursorScreenPos();
        const ImVec2 p1(p0.x + sw, p0.y + kNavH);

        ImGui::PushID(static_cast<int>(tab) + 700);
        const bool clicked = ImGui::InvisibleButton("##nav_tab", ImVec2(sw, kNavH));
        const bool hov     = ImGui::IsItemHovered();
        if (hov) ImGui::SetMouseCursor(ImGuiMouseCursor_Hand);
        ImGui::PopID();

        const float rad = std::clamp(ImGui::GetStyle().FrameRounding + 1.0f, 2.0f, 6.0f);
        if (active || hov) {
            const ImVec4 bg = active ? detail::with_alpha(th.accent, th.is_light ? 0.16f : 0.22f)
                                     : detail::with_alpha(th.bg_button_hover, 0.72f);
            sdl->AddRectFilled(p0, p1, detail::to_u32(bg), rad);
            if (active) {
                sdl->AddRectFilled(ImVec2(p0.x, p0.y + 6.0f), ImVec2(p0.x + 3.5f, p1.y - 6.0f),
                                   detail::to_u32(th.accent), 2.0f);
                sdl->AddRect(p0, p1, detail::to_u32(th.accent, 0.48f), rad);
            }
        }

        const float top_y = p0.y + 8.0f;
        const float sub_y = p0.y + 27.0f;
        ui_icons::draw_icon(sdl, icon, ImVec2(p0.x + 18.0f, top_y + 7.5f), 7.2f,
                            detail::to_u32(active ? th.accent : th.text_secondary));

        float right_edge = p1.x - 8.0f;
        if (status_pill && status_pill[0] != '\0') {
            const ImVec2 bts = ImGui::CalcTextSize(status_pill);
            const float bw   = bts.x + 10.0f;
            const ImVec2 bp0(p1.x - bw - 6.0f, top_y - 1.0f);
            const ImVec2 bp1(p1.x - 6.0f, top_y + 15.0f);
            sdl->AddRectFilled(bp0, bp1, detail::to_u32(pill_col, th.is_light ? 0.20f : 0.24f), 3.5f);
            sdl->AddText(ImVec2(bp0.x + 5.0f, bp0.y + (16.0f - bts.y) * 0.5f),
                         detail::to_u32(detail::legible_text(th, pill_col)), status_pill);
            right_edge = bp0.x - 6.0f;
        }

        sdl->PushClipRect(ImVec2(p0.x + 33.0f, p0.y + 4.0f), ImVec2(right_edge, p0.y + 25.0f), true);
        sdl->AddText(ImVec2(p0.x + 33.0f, top_y),
                     detail::to_u32(active ? th.text_primary : th.text_secondary), title);
        sdl->PopClipRect();

        float sub_right = p1.x - 8.0f;
        if (draw_theme_swatches) {
            const float sw_x0 = p1.x - 35.0f;
            const float sw_cy = sub_y + 6.5f;
            for (int i = 0; i < 3; ++i) {
                const ImVec2 sc(sw_x0 + static_cast<float>(i) * 9.5f, sw_cy);
                sdl->AddCircleFilled(sc, 4.0f, detail::to_u32(th.swatches[static_cast<size_t>(i)]), 14);
                sdl->AddCircle(sc, 4.0f, detail::to_u32(th.border, 0.85f), 14, 1.0f);
            }
            sub_right = sw_x0 - 6.0f;
        }
        sdl->PushClipRect(ImVec2(p0.x + 33.0f, sub_y - 2.0f), ImVec2(sub_right, p1.y - 4.0f), true);
        sdl->AddText(ImVec2(p0.x + 33.0f, sub_y),
                     detail::to_u32(active ? th.text_secondary : th.text_disabled), subtitle.c_str());
        sdl->PopClipRect();

        if (clicked) set_settings_tab(tab);
        ImGui::Dummy(ImVec2(1.0f, 4.0f));
    };

    const int n_inst  = model_setup_.required_installed_count + model_setup_.optional_installed_count;
    const int n_total = model_setup_.required_total_count + model_setup_.optional_total_count;
    const std::string mod_sub =
        model_setup_.models_ready
            ? (std::to_string(n_inst) + "/" + std::to_string(n_total) + " · " +
               format_bytes_human(model_setup_.total_installed_bytes))
            : (std::to_string(model_setup_.required_total_count - model_setup_.required_installed_count) + " required missing");
    nav_item(SettingsTab::Models, Icon::Layers, "Models & Setup", mod_sub,
             model_setup_.models_ready ? nullptr : "Setup",
             th.warning_gold);

    nav_item(SettingsTab::Appearance, Icon::Palette, "Appearance", th.name, nullptr, th.accent, true);

    const auto cur_sep = static_cast<SeparatorKind>(std::clamp(separator_model_mode_, 0, kNumSeparatorKinds - 1));
    nav_item(SettingsTab::Separation, Icon::Sliders, "Separation", separator_kind_short_name(cur_sep));

    nav_item(SettingsTab::Studio, Icon::Gear, "Studio & System", "Playback, Guitar & Paths");

    ImGui::EndChild();
    ImGui::PopStyleVar();
    ImGui::PopStyleColor();
}

void WorkstationUI::render_settings_models_tab(
    bool                              models_downloading,
    const std::string&                active_mid,
    const std::string&                active_phase,
    std::string&                      pending_delete_id,
    std::vector<ModelInstallRequest>& pending_install_reqs) {
    const auto& th  = current_daw_theme();
    ImDrawList* cdl = ImGui::GetWindowDrawList();
    const float pw  = ImGui::GetContentRegionAvail().x;
    const float rad = std::clamp(ImGui::GetStyle().FrameRounding + 1.0f, 2.0f, 6.0f);

    // Top section header with flush-right contextual "Re-check" button
    const float hdr_x0 = ImGui::GetCursorPosX();
    ImGui::AlignTextToFramePadding();
    ImGui::TextColored(th.accent, "SYSTEM PREREQUISITES");
    const float rech_w = 104.0f;
    ImGui::SameLine(hdr_x0 + std::max(180.0f, pw - rech_w));
    ImGui::BeginDisabled(is_busy());
    if (ui_icons::icon_text_button("##recheck_prereq", Icon::Reset, "Re-check",
                                   "Re-scan Vulkan GPU, Python 3, yt-dlp, and installed GGUF models on disk",
                                   false, th.accent, 24.0f, rech_w)) {
        refresh_model_setup_status();
        status_msg_ = "Re-checked system prerequisites and installed models.";
    }
    ImGui::EndDisabled();
    ImGui::Spacing();

    constexpr float kCardH = 56.0f;
    constexpr float kGap   = 8.0f;
    const float card_w     = std::floor((pw - 2.0f * kGap) / 3.0f);

    auto draw_prereq_card = [&](const char* id, const char* title, const char* badge,
                                ImVec4 badge_col, const std::string& sub, const char* tip) {
        const ImVec2 p0      = ImGui::GetCursorScreenPos();
        const ImVec2 p1(p0.x + card_w, p0.y + kCardH);
        const ImVec4 card_bg = detail::mix_col(th.bg_panel, badge_col, th.is_light ? 0.05f : 0.08f);
        cdl->AddRectFilled(p0, p1, detail::to_u32(card_bg), rad);
        cdl->AddRect(p0, p1, detail::to_u32(badge_col, 0.55f), rad);

        cdl->AddCircleFilled(ImVec2(p0.x + 12.0f, p0.y + 17.0f), 4.2f, detail::to_u32(badge_col));
        cdl->AddText(ImVec2(p0.x + 22.0f, p0.y + 9.0f), detail::to_u32(th.text_primary), title);

        const ImVec2 bts = ImGui::CalcTextSize(badge);
        const float bw   = bts.x + 10.0f;
        const ImVec2 bp0(p1.x - bw - 7.0f, p0.y + 8.0f);
        const ImVec2 bp1(p1.x - 7.0f, p0.y + 25.0f);
        cdl->AddRectFilled(bp0, bp1, detail::to_u32(badge_col, th.is_light ? 0.20f : 0.26f), 3.5f);
        cdl->AddText(ImVec2(bp0.x + 5.0f, bp0.y + (17.0f - bts.y) * 0.5f),
                     detail::to_u32(detail::legible_text(th, badge_col)), badge);

        cdl->PushClipRect(ImVec2(p0.x + 10.0f, p0.y + 28.0f), ImVec2(p1.x - 10.0f, p1.y - 4.0f), true);
        cdl->AddText(ImVec2(p0.x + 10.0f, p0.y + 32.0f), detail::to_u32(th.text_secondary), sub.c_str());
        cdl->PopClipRect();

        ImGui::InvisibleButton(id, ImVec2(card_w, kCardH));
        if (tip && tip[0] && ImGui::IsItemHovered()) {
            ImGui::SetTooltip("%s", tip);
        }
    };

    const std::string vk_badge =
        model_setup_.vulkan.available
            ? (model_setup_.vulkan.vram_total_bytes > 0
                   ? ("Ready · " + format_bytes_human(model_setup_.vulkan.vram_total_bytes))
                   : std::string("Ready"))
            : std::string("CPU");
    const std::string vk_sub =
        model_setup_.vulkan.available
            ? model_setup_.vulkan.device_name
            : std::string("No Vulkan GPU (CPU fallback)");
    const std::string vk_tip =
        model_setup_.vulkan.available
            ? (model_setup_.vulkan.device_name + " (" + format_bytes_human(model_setup_.vulkan.vram_total_bytes) + " VRAM)")
            : model_setup_.vulkan.error_message;
    draw_prereq_card("##PreVk", "Vulkan GPU",
                     vk_badge.c_str(),
                     model_setup_.vulkan.available ? th.cta_green : th.warning_gold,
                     vk_sub,
                     vk_tip.c_str());
    ImGui::SameLine(0.0f, kGap);

    const std::string py_sub = model_setup_.python.ready()
                                   ? (model_setup_.python.version_text + " (stdlib — no NumPy)")
                                   : "Python 3.8+ required";
    draw_prereq_card("##PrePy", "Python 3",
                     model_setup_.python.ready() ? "Ready" : "Missing",
                     model_setup_.python.ready() ? th.cta_green : th.danger,
                     py_sub,
                     model_setup_.python.ready() ? model_setup_.python.executable_path.string().c_str()
                                                 : model_setup_.python.error_message.c_str());
    ImGui::SameLine(0.0f, kGap);

    const std::string yt_sub = model_setup_.yt_dlp.available
                                   ? (model_setup_.yt_dlp.has_ffmpeg ? "yt-dlp + ffmpeg ready" : "yt-dlp ready")
                                   : "Optional (YouTube import)";
    draw_prereq_card("##PreYt", "yt-dlp",
                     model_setup_.yt_dlp.available ? "Ready" : "Optional",
                     model_setup_.yt_dlp.available ? th.cta_green : th.text_disabled,
                     yt_sub,
                     model_setup_.yt_dlp.available ? model_setup_.yt_dlp.yt_dlp_path.string().c_str()
                                                   : yt_dlp_install_help_text().c_str());

    // Dynamic-height alert card when Python is missing or an install error occurred (never clips!)
    const bool show_alert = !model_setup_error_.empty() || !model_setup_.python.ready();
    if (show_alert) {
        ImGui::Spacing();
        const std::string& alert_txt = !model_setup_error_.empty() ? model_setup_error_ : model_setup_.python.error_message;
        const auto sc = daw_widgets::begin_section_card(pw, 12.0f, 9.0f);
        ImGui::PushTextWrapPos(ImGui::GetCursorPosX() + pw - 24.0f);
        ImGui::TextColored(detail::legible_text(th, th.danger), "%s", alert_txt.c_str());
        ImGui::PopTextWrapPos();
        daw_widgets::end_section_card(sc, &th.danger);
    }

    ImGui::Spacing();

    auto render_model_group = [&](const char* heading, bool want_required) {
        ImGui::PushStyleColor(ImGuiCol_Text, want_required ? th.accent : th.text_secondary);
        ImGui::TextUnformatted(heading);
        ImGui::PopStyleColor();
        ImGui::Separator();
        ImGui::Spacing();

        int row_idx = 0;
        for (const auto& ms : model_setup_.models) {
            if (ms.spec.required != want_required) continue;

            const float rw        = ImGui::GetContentRegionAvail().x;
            constexpr float row_h = 54.0f;
            const ImVec2 rp0      = ImGui::GetCursorScreenPos();
            const ImVec2 rp1(rp0.x + rw, rp0.y + row_h);

            const bool is_active_dl = models_downloading && (active_mid == ms.spec.id);
            const ImVec4 stripe_col = is_active_dl
                                          ? th.accent
                                          : (ms.installed ? th.cta_green
                                                          : (ms.spec.required ? th.warning_gold : th.border));
            const ImVec4 row_bg = is_active_dl
                                      ? detail::mix_col(th.bg_panel, th.accent, th.is_light ? 0.12f : 0.18f)
                                      : ((row_idx % 2 == 0) ? th.bg_panel
                                                            : detail::mix_col(th.bg_panel, th.bg_canvas, 0.45f));
            cdl->AddRectFilled(rp0, rp1, detail::to_u32(row_bg), rad);
            cdl->AddRectFilled(ImVec2(rp0.x, rp0.y + 4.0f), ImVec2(rp0.x + 3.5f, rp1.y - 4.0f),
                               detail::to_u32(stripe_col), 2.0f);
            cdl->AddRect(rp0, rp1,
                         detail::to_u32(is_active_dl ? th.accent : th.border, is_active_dl ? 0.85f : 0.52f), rad);

            const float col_act_w    = 124.0f;
            const float col_quant_w  = 78.0f;
            const float col_status_w = 148.0f;
            const float col_name_w   = std::max(160.0f, rw - col_status_w - col_quant_w - col_act_w - 30.0f);

            // Col 1: Name + Tag + Description
            const float x_name = rp0.x + 12.0f;
            cdl->PushClipRect(ImVec2(x_name, rp0.y + 4.0f), ImVec2(x_name + col_name_w, rp1.y - 4.0f), true);
            cdl->AddText(ImVec2(x_name, rp0.y + 9.0f), detail::to_u32(th.text_primary), ms.spec.name.c_str());
            const float name_tw = ImGui::CalcTextSize(ms.spec.name.c_str()).x;
            const char* tag_txt = ms.spec.required ? "REQUIRED" : "OPTIONAL";
            const ImVec4 tag_c  = ms.spec.required ? th.warning_gold : th.text_disabled;
            const ImVec2 tag_ts = ImGui::CalcTextSize(tag_txt);
            const ImVec2 tp0(x_name + name_tw + 8.0f, rp0.y + 8.0f);
            const ImVec2 tp1(tp0.x + tag_ts.x + 10.0f, tp0.y + 16.0f);
            if (tp1.x < x_name + col_name_w) {
                cdl->AddRectFilled(tp0, tp1, detail::to_u32(tag_c, th.is_light ? 0.18f : 0.22f), 3.0f);
                cdl->AddText(ImVec2(tp0.x + 5.0f, tp0.y + (16.0f - tag_ts.y) * 0.5f),
                             detail::to_u32(detail::legible_text(th, tag_c)), tag_txt);
            }
            cdl->AddText(ImVec2(x_name, rp0.y + 30.0f), detail::to_u32(th.text_secondary), ms.spec.description.c_str());
            cdl->PopClipRect();

            ImGui::SetCursorScreenPos(ImVec2(x_name, rp0.y + 4.0f));
            ImGui::InvisibleButton(("##mhover_" + ms.spec.id).c_str(), ImVec2(col_name_w, row_h - 8.0f));
            if (ImGui::IsItemHovered()) {
                ImGui::BeginTooltip();
                ImGui::TextUnformatted(ms.spec.name.c_str());
                ImGui::TextDisabled("%s", ms.spec.description.c_str());
                ImGui::Separator();
                ImGui::TextDisabled("License: %s", ms.spec.license.c_str());
                ImGui::TextDisabled("Download size: ~%d MiB (converted & quantized locally in C++)", ms.spec.approx_download_mib);
                if (ms.installed) ImGui::TextDisabled("File: %s", ms.installed_path.filename().string().c_str());
                ImGui::EndTooltip();
            }

            // Col 2: Installed / Quant / Size Status
            std::string& sel_q = model_selected_quant_[ms.spec.id];
            if (sel_q.empty() || !ms.spec.supports_quant(sel_q)) {
                sel_q = (ms.installed && ms.spec.supports_quant(ms.installed_quant)) ? ms.installed_quant : ms.spec.default_quant;
            }
            const float x_st = x_name + col_name_w + 8.0f;
            cdl->PushClipRect(ImVec2(x_st, rp0.y + 4.0f), ImVec2(x_st + col_status_w, rp1.y - 4.0f), true);
            if (is_active_dl) {
                const std::string ph = active_phase.empty() ? "Installing..." : (active_phase + "...");
                cdl->AddCircleFilled(ImVec2(x_st + 6.0f, rp0.y + 18.0f), 4.0f, detail::to_u32(th.accent));
                cdl->AddText(ImVec2(x_st + 16.0f, rp0.y + 10.0f), detail::to_u32(detail::legible_text(th, th.accent)), ph.c_str());
                cdl->AddText(ImVec2(x_st + 16.0f, rp0.y + 30.0f), detail::to_u32(th.text_secondary),
                             ("Target: " + quant_label_upper(sel_q)).c_str());
            } else if (ms.installed) {
                const std::string sz_str = format_bytes_human(ms.size_bytes);
                const std::string top_st = "Installed (" + quant_label_upper(ms.installed_quant) + ")";
                cdl->AddCircleFilled(ImVec2(x_st + 6.0f, rp0.y + 18.0f), 4.0f, detail::to_u32(th.cta_green));
                cdl->AddText(ImVec2(x_st + 16.0f, rp0.y + 10.0f),
                             detail::to_u32(detail::legible_text(th, th.cta_green)), top_st.c_str());
                cdl->AddText(ImVec2(x_st + 16.0f, rp0.y + 30.0f), detail::to_u32(th.text_secondary), sz_str.c_str());
            } else {
                const ImVec4 miss_c = ms.spec.required ? th.warning_gold : th.text_disabled;
                char est_b[48];
                std::snprintf(est_b, sizeof(est_b), "~%d MiB GGUF", ms.spec.approx_gguf_mib_for_quant(sel_q));
                cdl->AddCircleFilled(ImVec2(x_st + 6.0f, rp0.y + 18.0f), 4.0f, detail::to_u32(miss_c));
                cdl->AddText(ImVec2(x_st + 16.0f, rp0.y + 10.0f),
                             detail::to_u32(ms.spec.required ? detail::legible_text(th, miss_c) : miss_c),
                             ms.spec.required ? "Missing" : "Not Installed");
                cdl->AddText(ImVec2(x_st + 16.0f, rp0.y + 30.0f), detail::to_u32(th.text_secondary), est_b);
            }
            cdl->PopClipRect();

            // Col 3: Quantization Picker
            const float x_q = x_st + col_status_w + 6.0f;
            ImGui::SetCursorScreenPos(ImVec2(x_q, rp0.y + 14.0f));
            if (ms.spec.supported_quants.size() > 1) {
                ImGui::BeginDisabled(is_busy());
                ImGui::SetNextItemWidth(col_quant_w - 6.0f);
                const std::string cur_lbl = quant_label_upper(sel_q);
                if (ImGui::BeginCombo(("##q_" + ms.spec.id).c_str(), cur_lbl.c_str())) {
                    for (const auto& qopt : ms.spec.supported_quants) {
                        char qlbl[48];
                        std::snprintf(qlbl, sizeof(qlbl), "%s (~%d MiB)",
                                      quant_label_upper(qopt).c_str(), ms.spec.approx_gguf_mib_for_quant(qopt));
                        if (ImGui::Selectable(qlbl, sel_q == qopt)) sel_q = qopt;
                    }
                    ImGui::EndCombo();
                }
                ImGui::EndDisabled();
                if (ImGui::IsItemHovered(ImGuiHoveredFlags_AllowWhenDisabled)) {
                    ImGui::SetTooltip("Choose C++ GGUF quantization format (Q8_0 = highest quality, Q4_0 = smallest)");
                }
            } else {
                const std::string q_lbl = quant_label_upper(sel_q);
                const ImVec2 qts        = ImGui::CalcTextSize(q_lbl.c_str());
                const ImVec2 qp0(x_q + 4.0f, rp0.y + 16.0f);
                const ImVec2 qp1(x_q + col_quant_w - 10.0f, rp0.y + 38.0f);
                cdl->AddRectFilled(qp0, qp1, detail::to_u32(th.bg_button, 0.70f), 4.0f);
                cdl->AddText(ImVec2(qp0.x + (qp1.x - qp0.x - qts.x) * 0.5f, qp0.y + (22.0f - qts.y) * 0.5f),
                             detail::to_u32(th.text_secondary), q_lbl.c_str());
            }

            // Col 4: Action Buttons
            const float x_act    = x_q + col_quant_w + 6.0f;
            const bool can_dl    = !is_busy() && model_setup_.python.ready();
            const bool want_swap = ms.installed && !ms.installed_quant.empty() && (sel_q != ms.installed_quant);

            ImGui::SetCursorScreenPos(ImVec2(x_act, rp0.y + 13.0f));
            if (!ms.installed) {
                ImGui::BeginDisabled(!can_dl);
                if (daw_widgets::styled_button(("Download##dl_" + ms.spec.id).c_str(),
                                               ImVec2(col_act_w - 8.0f, 28.0f),
                                               th.accent, ms.spec.required)) {
                    pending_install_reqs.push_back({ms.spec.id, sel_q});
                }
                ImGui::EndDisabled();
                if (!model_setup_.python.ready() && ImGui::IsItemHovered(ImGuiHoveredFlags_AllowWhenDisabled)) {
                    ImGui::SetTooltip("Install Python 3.8+ first, then click Re-check");
                }
            } else if (want_swap) {
                const float w_del = 30.0f;
                const float w_sw  = col_act_w - 8.0f - w_del - 6.0f;
                ImGui::BeginDisabled(!can_dl);
                if (daw_widgets::styled_button(("Use " + quant_label_upper(sel_q) + "##sw_" + ms.spec.id).c_str(),
                                               ImVec2(w_sw, 28.0f), th.accent, true)) {
                    pending_install_reqs.push_back({ms.spec.id, sel_q});
                }
                ImGui::EndDisabled();
                ImGui::SameLine(0.0f, 6.0f);
                ImGui::BeginDisabled(is_busy());
                ImGui::PushStyleColor(ImGuiCol_ButtonHovered, detail::mix_col(th.bg_button, th.danger, 0.45f));
                if (ui_icons::icon_button(("##del_" + ms.spec.id).c_str(), Icon::Trash,
                                          "Delete installed model from disk", false, th.danger, ImVec2(w_del, 28.0f))) {
                    pending_delete_id = ms.spec.id;
                }
                ImGui::PopStyleColor();
                ImGui::EndDisabled();
            } else {
                ImGui::BeginDisabled(is_busy());
                ImGui::PushStyleColor(ImGuiCol_ButtonHovered, detail::mix_col(th.bg_button, th.danger, 0.42f));
                ImGui::PushStyleColor(ImGuiCol_ButtonActive, detail::mix_col(th.bg_button, th.danger, 0.56f));
                if (ui_icons::icon_text_button(("##del_" + ms.spec.id).c_str(), Icon::Trash, "Delete",
                                               ms.spec.required
                                                   ? "Delete this required model (must re-download before processing songs)"
                                                   : "Delete this optional model from disk to free space",
                                               false, th.danger, 28.0f, col_act_w - 8.0f)) {
                    pending_delete_id = ms.spec.id;
                }
                ImGui::PopStyleColor(2);
                ImGui::EndDisabled();
            }

            ImGui::SetCursorScreenPos(ImVec2(rp0.x, rp1.y));
            ImGui::Dummy(ImVec2(1.0f, 6.0f));
            ++row_idx;
        }
    };

    render_model_group("REQUIRED MODELS (First-Run Essentials — ~98 MiB)", true);
    ImGui::Spacing();
    render_model_group("OPTIONAL MODELS (Download, Quantize, or Delete Anytime)", false);
}

void WorkstationUI::render_settings_appearance_tab(std::optional<std::pair<DawThemeId, bool>>& deferred_theme_change) {
    const auto& th            = current_daw_theme();
    const float pw            = ImGui::GetContentRegionAvail().x;
    const DawThemeId saved_id = theme_preview_active_ ? theme_preview_saved_id_ : current_daw_theme().id;
    const auto& saved_pal     = daw_theme_catalog()[static_cast<size_t>(saved_id)];

    ImGui::TextColored(th.accent, "Studio Color Themes (%d)", kNumDawThemes);
    ImGui::SameLine(0.0f, 12.0f);
    if (theme_preview_active_) {
        ImGui::TextColored(detail::legible_text(th, th.warning_gold), "Previewing: %s  (Saved: %s — click to keep)",
                           th.name, saved_pal.name);
    } else {
        ImGui::TextDisabled("Active: %s", saved_pal.name);
    }
    ImGui::TextDisabled("Hover any studio theme card to preview live. Click to save, or move away / press Esc to cancel.");
    ImGui::Spacing();
    ImGui::Separator();
    ImGui::Spacing();

    int dark_ids[kNumDawThemes], light_ids[kNumDawThemes];
    size_t n_dark = 0, n_light = 0;
    for (int i = 0; i < kNumDawThemes; ++i) {
        if (daw_theme_catalog()[static_cast<size_t>(i)].is_light) light_ids[n_light++] = i;
        else dark_ids[n_dark++] = i;
    }

    std::optional<DawThemeId> hovered_theme_id;
    std::optional<DawThemeId> clicked_theme_id;
    const bool kb_nav_visible = ImGui::GetCurrentContext()->NavCursorVisible;
    const float col_w         = std::max(240.0f, std::floor((pw - 14.0f) * 0.5f));
    const ImVec2 grid_p0      = ImGui::GetCursorScreenPos();
    ImVec2 grid_p1            = grid_p0;

    if (ImGui::BeginTable("##SettingsThemeGrid", 2, ImGuiTableFlags_SizingFixedFit)) {
        ImGui::TableSetupColumn("Dark", ImGuiTableColumnFlags_WidthFixed, col_w);
        ImGui::TableSetupColumn("Light", ImGuiTableColumnFlags_WidthFixed, col_w);
        ImGui::TableNextRow();
        ImGui::TableSetColumnIndex(0);
        ImGui::TextDisabled("DARK THEMES (%zu)", n_dark);
        ImGui::TableSetColumnIndex(1);
        ImGui::TextDisabled("LIGHT THEMES (%zu)", n_light);

        const size_t n_rows = std::max(n_dark, n_light);
        for (size_t r = 0; r < n_rows; ++r) {
            ImGui::TableNextRow();
            if (r < n_dark) {
                ImGui::TableSetColumnIndex(0);
                const auto id   = static_cast<DawThemeId>(dark_ids[r]);
                const auto& pal = daw_theme_catalog()[static_cast<size_t>(dark_ids[r])];
                bool row_hov    = false;
                if (daw_widgets::draw_theme_preview_card(
                        pal, current_daw_theme().id == id, col_w - 6.0f, &row_hov, id == saved_id)) {
                    clicked_theme_id = id;
                }
                if (row_hov || (kb_nav_visible && ImGui::IsItemFocused())) hovered_theme_id = id;
            }
            if (r < n_light) {
                ImGui::TableSetColumnIndex(1);
                const auto id   = static_cast<DawThemeId>(light_ids[r]);
                const auto& pal = daw_theme_catalog()[static_cast<size_t>(light_ids[r])];
                bool row_hov    = false;
                if (daw_widgets::draw_theme_preview_card(
                        pal, current_daw_theme().id == id, col_w - 6.0f, &row_hov, id == saved_id)) {
                    clicked_theme_id = id;
                }
                if (row_hov || (kb_nav_visible && ImGui::IsItemFocused())) hovered_theme_id = id;
            }
        }
        ImGui::EndTable();
        grid_p1 = ImVec2(grid_p0.x + col_w * 2.0f + 12.0f, ImGui::GetCursorScreenPos().y);
    }

    const ImVec2 mp        = ImGui::GetIO().MousePos;
    const bool in_grid_box = (mp.x >= grid_p0.x - 4.0f && mp.x <= grid_p1.x + 4.0f &&
                              mp.y >= grid_p0.y - 4.0f && mp.y <= grid_p1.y + 4.0f);

    if (theme_preview_suppressed_) {
        const float dx = mp.x - theme_preview_suppress_mp_.x;
        const float dy = mp.y - theme_preview_suppress_mp_.y;
        if (!in_grid_box || (dx * dx + dy * dy) > 9.0f) {
            theme_preview_suppressed_ = false;
        }
    }

    if (clicked_theme_id.has_value()) {
        theme_preview_active_     = false;
        theme_preview_suppressed_ = false;
        theme_preview_saved_id_   = *clicked_theme_id;
        deferred_theme_change     = {*clicked_theme_id, true};
    } else if (ImGui::GetIO().AppFocusLost) {
        if (theme_preview_active_) {
            theme_preview_active_ = false;
            if (current_daw_theme().id != theme_preview_saved_id_) {
                deferred_theme_change = {theme_preview_saved_id_, false};
            }
        }
    } else if (hovered_theme_id.has_value() && !theme_preview_suppressed_) {
        if (!theme_preview_active_) {
            theme_preview_saved_id_ = current_daw_theme().id;
            theme_preview_active_   = true;
        }
        if (*hovered_theme_id != current_daw_theme().id) {
            deferred_theme_change = {*hovered_theme_id, false};
        }
    } else if (theme_preview_active_ && !in_grid_box) {
        theme_preview_active_ = false;
        if (current_daw_theme().id != theme_preview_saved_id_) {
            deferred_theme_change = {theme_preview_saved_id_, false};
        }
    }
}

void WorkstationUI::render_settings_separation_tab() {
    const auto& th   = current_daw_theme();
    ImDrawList* cdl  = ImGui::GetWindowDrawList();
    const float pw   = ImGui::GetContentRegionAvail().x;
    const float rad  = std::clamp(ImGui::GetStyle().FrameRounding + 1.0f, 2.0f, 6.0f);
    const bool locked = is_busy();

    ImGui::TextColored(th.accent, "STEM SEPARATOR ENGINE");
    if (locked) {
        ImGui::SameLine(0.0f, 12.0f);
        ImGui::TextColored(detail::legible_text(th, th.warning_gold), "(Locked while a job is running)");
    }
    ImGui::TextDisabled("Choose the AI model used when clicking \"Decompose Stems\" in Stage 1.");
    ImGui::Spacing();

    struct SepCardSpec {
        int         mode;
        const char* title;
        const char* tag;
        const char* desc;
        bool        installed;
        const char* req_model_id;
    };
    const SepCardSpec cards[] = {
        {0, "HTDemucs 6-Stem", "6 STEMS",
         "Drums, Bass, Vocals, Guitar, Piano & Other. Fast required baseline.",
         htdemucs_installed_, "htdemucs"},
        {5, "Stem Fission v1-Small", "4 STEMS · SOTA",
         "Quantized PupuM2D + SFC RoFormer separator (Drums, Bass, Vocals, Other).",
         fission_small_installed_, "fission_small"},
        {7, "Fission + HTDemucs Hybrid", "6 STEMS · SOTA",
         "Combines Stem Fission Vocals/Drums/Bass with HTDemucs Guitar & Piano.",
         fission_small_installed_ || fission_large_installed_, "fission_small"},
        {3, "Mel-Band RoFormer", "2 STEMS · VOCAL",
         "Ultra-clean vocal isolation and karaoke backing track extraction.",
         roformer_installed_, "roformer"},
        {4, "RoFormer + HTDemucs", "6 STEMS · VOCAL",
         "Pairs RoFormer studio vocals with HTDemucs 6-stem instruments.",
         roformer_installed_, "roformer"},
        {1, "Hybrid (HTD -> DeFormer)", "12 STEMS · SMART",
         "Uses HTDemucs to skip silent groups before running DeFormer-S.",
         deformer_installed_, "deformer"},
        {2, "DeFormer-S Full 12-Stem", "12 STEMS",
         "Detailed acoustic/electric guitar, strings, wind, keys & vocals.",
         deformer_installed_, "deformer"},
        {6, "Stem Fission v1-Large", "4 STEMS · SLOW",
         "1B-parameter 3-submodel separator. Studio max quality; slow on iGPUs.",
         fission_large_installed_, "fission_large"},
    };

    const float gap_x  = 8.0f;
    const float card_w = std::max(220.0f, std::floor((pw - gap_x) * 0.5f));
    constexpr float card_h = 64.0f;
    bool jump_to_models = false;

    ImGui::BeginDisabled(locked);
    for (size_t i = 0; i < std::size(cards); ++i) {
        const auto& c   = cards[i];
        const bool sel  = (separator_model_mode_ == c.mode);
        if (i % 2 == 1) ImGui::SameLine(0.0f, gap_x);

        const ImVec2 p0 = ImGui::GetCursorScreenPos();
        const ImVec2 p1(p0.x + card_w, p0.y + card_h);

        ImGui::PushID(static_cast<int>(i) + 1500);
        const bool clicked = ImGui::InvisibleButton("##sep_card", ImVec2(card_w, card_h));
        const bool hov     = ImGui::IsItemHovered();
        if (hov && !locked) ImGui::SetMouseCursor(ImGuiMouseCursor_Hand);
        ImGui::PopID();

        const ImVec4 bg = sel
                              ? detail::mix_col(th.bg_panel, th.accent, th.is_light ? 0.14f : 0.20f)
                              : (hov ? detail::mix_col(th.bg_panel, th.bg_button_hover, 0.55f) : th.bg_panel);
        const ImVec4 brd = sel ? th.accent : (hov ? detail::hover_shift(th.border, th.is_light, 0.15f) : th.border);
        cdl->AddRectFilled(p0, p1, detail::to_u32(bg, c.installed ? 1.0f : 0.72f), rad);
        if (sel) {
            cdl->AddRectFilled(ImVec2(p0.x, p0.y + 4.0f), ImVec2(p0.x + 3.5f, p1.y - 4.0f),
                               detail::to_u32(th.accent), 2.0f);
        }
        cdl->AddRect(p0, p1, detail::to_u32(brd, sel ? 0.90f : 0.58f), rad, sel ? 1.4f : 1.0f);

        // Radio indicator circle
        const ImVec2 rc(p0.x + 15.0f, p0.y + 17.0f);
        cdl->AddCircle(rc, 5.5f, detail::to_u32(sel ? th.accent : (c.installed ? th.text_secondary : th.text_disabled)), 16, 1.5f);
        if (sel) cdl->AddCircleFilled(rc, 3.0f, detail::to_u32(th.accent), 12);

        // Top-right badge (tag or "Install ->")
        const char* pill_txt = c.installed ? c.tag : "Install ->";
        const ImVec4 pill_c  = c.installed ? (sel ? th.accent : th.text_secondary) : th.warning_gold;
        const ImVec2 pts     = ImGui::CalcTextSize(pill_txt);
        const float pill_w   = pts.x + 10.0f;
        const ImVec2 bp0(p1.x - pill_w - 8.0f, p0.y + 8.0f);
        const ImVec2 bp1(p1.x - 8.0f, p0.y + 24.0f);
        cdl->AddRectFilled(bp0, bp1, detail::to_u32(pill_c, th.is_light ? 0.16f : 0.22f), 3.0f);
        cdl->AddText(ImVec2(bp0.x + 5.0f, bp0.y + (16.0f - pts.y) * 0.5f),
                     detail::to_u32(c.installed && !sel ? th.text_secondary : detail::legible_text(th, pill_c)),
                     pill_txt);

        // Title + 2-line clipped description
        cdl->PushClipRect(ImVec2(p0.x + 26.0f, p0.y + 5.0f), ImVec2(bp0.x - 6.0f, p0.y + 26.0f), true);
        cdl->AddText(ImVec2(p0.x + 27.0f, p0.y + 9.0f),
                     detail::to_u32(c.installed ? th.text_primary : th.text_secondary), c.title);
        cdl->PopClipRect();

        cdl->PushClipRect(ImVec2(p0.x + 12.0f, p0.y + 28.0f), ImVec2(p1.x - 10.0f, p1.y - 4.0f), true);
        cdl->AddText(nullptr, ImGui::GetFontSize(), ImVec2(p0.x + 12.0f, p0.y + 29.0f),
                     detail::to_u32(th.text_secondary), c.desc, nullptr, card_w - 22.0f);
        cdl->PopClipRect();

        if (clicked) {
            if (c.installed) {
                separator_model_mode_ = c.mode;
                status_msg_ = std::string("Separator engine set to ") + c.title + ".";
            } else {
                jump_to_models = true;
            }
        }
        if (i % 2 == 1 || i + 1 == std::size(cards)) {
            ImGui::Dummy(ImVec2(1.0f, 4.0f));
        }
    }

    ImGui::Spacing();

    // Quality & Post-Processing Section Card
    {
        const auto sc = daw_widgets::begin_section_card(pw, 12.0f, 10.0f);
        const float iw = pw - 24.0f;
        ImGui::TextColored(th.accent, "OVERLAP QUALITY & POST-PROCESSING");
        ImGui::Spacing();

        static const char* kQualLabels[3] = {
            "Balanced · 50% (Best)",
            "Fast · 25% (Recommended)",
            "Turbo · 12.5% (Quick)"};
        const float seg_w = std::floor((iw - 12.0f) / 3.0f);
        for (int q = 0; q < 3; ++q) {
            if (q > 0) ImGui::SameLine(0.0f, 6.0f);
            if (daw_widgets::styled_button(kQualLabels[q], ImVec2(seg_w, 28.0f), th.accent, separation_speed_mode_ == q)) {
                separation_speed_mode_ = q;
            }
        }
        if (separator_model_mode_ == 6) {
            ImGui::Spacing();
            ImGui::TextDisabled("Stem Fission v1-Large: Fast/Turbo runs 1 refinement pass (3x faster); Balanced runs 3 passes.");
        }
        ImGui::Spacing();
        ImGui::Checkbox("Automatically prune near-silent stems after separation", &auto_prune_silent_);
        daw_widgets::end_section_card(sc);
    }

    // DeFormer 12-Stem Mask Section Card
    {
        const auto sc = daw_widgets::begin_section_card(pw, 12.0f, 10.0f);
        ImGui::AlignTextToFramePadding();
        ImGui::TextColored(th.accent, "DEFORMER 12-STEM SUB-STEMS");
        ImGui::SameLine(0.0f, 14.0f);
        if (daw_widgets::styled_button("Default 10", ImVec2(76.0f, 22.0f), th.accent, stem_decode_mask_ == kStemMaskDefault10)) {
            stem_decode_mask_ = kStemMaskDefault10;
        }
        ImGui::SameLine(0.0f, 4.0f);
        if (daw_widgets::styled_button("Band 7", ImVec2(58.0f, 22.0f), th.accent, stem_decode_mask_ == kStemMaskBand7)) {
            stem_decode_mask_ = kStemMaskBand7;
        }
        ImGui::SameLine(0.0f, 4.0f);
        if (daw_widgets::styled_button("All 12", ImVec2(54.0f, 22.0f), th.accent, stem_decode_mask_ == kStemMaskAll12)) {
            stem_decode_mask_ = kStemMaskAll12;
        }
        ImGui::Spacing();

        if (ImGui::BeginTable("##DeformerMaskGrid", 3, ImGuiTableFlags_SizingStretchSame)) {
            for (int s = 0; s < kNumStems; ++s) {
                if (s % 3 == 0) ImGui::TableNextRow();
                ImGui::TableSetColumnIndex(s % 3);
                const auto sk     = static_cast<StemKind>(s);
                const ImVec4 scol = stem_color_vec4(sk, 1.0f);
                const ImVec2 dp   = ImGui::GetCursorScreenPos();
                const float fh    = ImGui::GetFrameHeight();
                cdl->AddCircleFilled(ImVec2(dp.x + 5.0f, dp.y + fh * 0.5f), 4.0f, detail::to_u32(scol), 12);
                ImGui::SetCursorPosX(ImGui::GetCursorPosX() + 14.0f);
                bool bit = (stem_decode_mask_ & (1u << s)) != 0;
                if (ImGui::Checkbox(kStemRouting[static_cast<size_t>(s)].display_name, &bit)) {
                    if (bit) stem_decode_mask_ |= static_cast<uint16_t>(1u << s);
                    else stem_decode_mask_ &= static_cast<uint16_t>(~(1u << s));
                }
            }
            ImGui::EndTable();
        }
        daw_widgets::end_section_card(sc);
    }
    ImGui::EndDisabled();

    if (jump_to_models) {
        set_settings_tab(SettingsTab::Models);
    }
}

void WorkstationUI::render_settings_studio_tab() {
    const auto& th = current_daw_theme();
    const float pw = ImGui::GetContentRegionAvail().x;
    constexpr float kCtrlW = 240.0f;

    // 1. Playback & Timeline Card
    {
        const auto sc = daw_widgets::begin_section_card(pw, 12.0f, 10.0f);
        ImGui::TextColored(th.accent, "PLAYBACK & TIMELINE WORKFLOW");
        ImGui::Spacing();

        ImGui::Checkbox("Follow playhead while playing (auto-pauses while dragging markers)", &follow_playhead_);
        ImGui::Spacing();

        static const char* kSnapFull[5] = {
            "Off (Free)", "Bar (Downbeats)", "Beat (1/1 Beat)", "Half Beat (1/2)", "Quarter Beat (1/4)"};
        int snap_i = static_cast<int>(snap_grid_div_);
        ImGui::SetNextItemWidth(kCtrlW);
        if (ImGui::Combo("Beat-Grid Snap", &snap_i, kSnapFull, 5)) {
            snap_grid_div_ = static_cast<SnapGridDiv>(std::clamp(snap_i, 0, 4));
        }

        char mv_lbl[32];
        std::snprintf(mv_lbl, sizeof(mv_lbl), "%.0f%%", project_.ui.metronome_volume * 100.0f);
        if (daw_widgets::daw_fader("##set_metro_v", &project_.ui.metronome_volume, 0.0f, 2.5f, 1.2f,
                                   ImVec2(kCtrlW, ImGui::GetFrameHeight()), th.warning_gold, mv_lbl)) {
            audio_.set_metronome_volume(project_.ui.metronome_volume);
        }
        ImGui::SameLine(0.0f, ImGui::GetStyle().ItemInnerSpacing.x);
        ImGui::AlignTextToFramePadding();
        ImGui::TextUnformatted("Metronome Volume");

        static const char* kCountInLabels[3] = {"Off (0 Bars)", "1 Bar Count-In", "2 Bars Count-In"};
        int ci = std::clamp(project_.session.master.count_in_bars, 0, 2);
        ImGui::SetNextItemWidth(kCtrlW);
        if (ImGui::Combo("Metronome Count-In", &ci, kCountInLabels, 3)) {
            project_.session.master.count_in_bars = ci;
            project_.ui.metronome_count_in_bars   = ci;
            audio_.sync_master(project_.session.master);
        }
        daw_widgets::end_section_card(sc);
    }

    // 2. Guitar & Chords Card
    {
        const auto sc = daw_widgets::begin_section_card(pw, 12.0f, 10.0f);
        ImGui::TextColored(th.accent, "GUITAR & CHORDS DISPLAY");
        ImGui::Spacing();

        ImGui::Checkbox("Show guitar chord diagrams below the chords track", &project_.ui.show_guitar_chords_track);
        ImGui::SetNextItemWidth(kCtrlW);
        const auto cur_tun = static_cast<GuitarTuning>(std::clamp(project_.ui.guitar_tuning, 0, kNumGuitarTunings - 1));
        if (ImGui::BeginCombo("Guitar Tuning", guitar_tuning_spec(cur_tun).display_name)) {
            for (int ti = 0; ti < kNumGuitarTunings; ++ti) {
                const auto& ts = guitar_tuning_spec(static_cast<GuitarTuning>(ti));
                if (ImGui::Selectable(ts.display_name, project_.ui.guitar_tuning == ti)) {
                    project_.ui.guitar_tuning      = ti;
                    auto_guitar_setup_user_locked_ = true;
                    capo_sugg_dirty_               = true;
                }
            }
            ImGui::EndCombo();
        }

        static const char* kCapoLabels[12] = {
            "No Capo (0)", "Capo 1", "Capo 2", "Capo 3", "Capo 4", "Capo 5",
            "Capo 6", "Capo 7", "Capo 8", "Capo 9", "Capo 10", "Capo 11"};
        int capo_i = std::clamp(project_.ui.guitar_capo_fret, 0, 11);
        ImGui::SetNextItemWidth(kCtrlW);
        if (ImGui::Combo("Guitar Capo", &capo_i, kCapoLabels, 12)) {
            project_.ui.guitar_capo_fret   = capo_i;
            auto_guitar_setup_user_locked_ = true;
        }
        daw_widgets::end_section_card(sc);
    }

    // 3. Export & Project Defaults Card
    {
        const auto sc = daw_widgets::begin_section_card(pw, 12.0f, 10.0f);
        ImGui::TextColored(th.accent, "EXPORT & PROJECT DEFAULTS");
        ImGui::Spacing();

        ImGui::SetNextItemWidth(kCtrlW);
        if (ImGui::BeginCombo("Default Audio Format", export_format_label(export_format_))) {
            static constexpr ExportFormat kFmtOrder[] = {
                ExportFormat::Wav24, ExportFormat::Wav16, ExportFormat::Wav32F,
                ExportFormat::Mp3_320, ExportFormat::Mp3_192,
                ExportFormat::Flac24, ExportFormat::Flac16};
            const bool has_mp3 = mp3_encoder_available();
            for (ExportFormat f : kFmtOrder) {
                const bool mp3_dis = export_format_is_mp3(f) && !has_mp3;
                ImGui::BeginDisabled(mp3_dis);
                if (ImGui::Selectable(export_format_label(f), export_format_ == f)) {
                    export_format_ = f;
                }
                ImGui::EndDisabled();
                if (mp3_dis && ImGui::IsItemHovered(ImGuiHoveredFlags_AllowWhenDisabled)) {
                    ImGui::SetTooltip("MP3 export requires libmp3lame, lame, or ffmpeg on this system.");
                }
            }
            ImGui::EndCombo();
        }
        ImGui::Checkbox("Bake Mute / Solo / Pan / EQ / Ducking into exported mixdowns", &export_bake_fx_);
        ImGui::Checkbox("Include silent stems when exporting individual stems", &export_include_silent_);
        ImGui::Checkbox("Embed audio stems inside saved .stem project bundles", &save_embed_stems_);
        daw_widgets::end_section_card(sc);
    }

    // 4. Storage Paths & Runtime Info Card
    {
        const auto sc = daw_widgets::begin_section_card(pw, 12.0f, 10.0f);
        ImGui::TextColored(th.accent, "STORAGE PATHS & RUNTIME DIAGNOSTICS");
        ImGui::Spacing();

        if (ImGui::BeginTable("##SettingsDiagTable", 2, ImGuiTableFlags_SizingFixedFit)) {
            ImGui::TableSetupColumn("Key", ImGuiTableColumnFlags_WidthFixed, 126.0f);
            ImGui::TableSetupColumn("Val", ImGuiTableColumnFlags_WidthFixed, std::max(200.0f, pw - 160.0f));
            auto info_row = [&](const char* k, const std::string& v) {
                ImGui::TableNextRow();
                ImGui::TableSetColumnIndex(0);
                ImGui::TextDisabled("%s", k);
                ImGui::TableSetColumnIndex(1);
                if (ui_fonts().mono) ImGui::PushFont(ui_fonts().mono);
                ImGui::PushTextWrapPos(0.0f);
                ImGui::TextUnformatted(v.c_str());
                ImGui::PopTextWrapPos();
                if (ui_fonts().mono) ImGui::PopFont();
            };

            info_row("Models Dir", model_setup_.target_models_dir.string());
            info_row("Model Catalog", model_setup_.catalog_path.empty()
                                          ? std::string("Built-in default catalog (models_catalog.json not found)")
                                          : model_setup_.catalog_path.string());
            info_row("Song Backups", backup_root_dir_.empty()
                                         ? default_song_backup_dir().string()
                                         : (backup_root_dir_.string() + " (" + std::to_string(recent_backups_.size()) + " recent)"));
            info_row("App State Dir", state_dir_.empty() ? default_app_state_dir().string() : state_dir_.string());
            info_row("Vulkan Compute",
                     model_setup_.vulkan.available
                         ? (model_setup_.vulkan.device_name + " (" +
                            format_bytes_human(model_setup_.vulkan.vram_total_bytes) + " VRAM)")
                         : std::string("Unavailable (CPU fallback)"));
            info_row("Python Helper",
                     model_setup_.python.ready()
                         ? (model_setup_.python.version_text + " — " + model_setup_.python.executable_path.string())
                         : std::string("Not found (Python 3.8+ stdlib required for model downloads)"));
            info_row("YouTube Tool",
                     model_setup_.yt_dlp.available
                         ? (model_setup_.yt_dlp.yt_dlp_path.string() +
                            (model_setup_.yt_dlp.has_ffmpeg ? " (+ ffmpeg)" : " (no ffmpeg)"))
                         : std::string("Not installed (optional)"));
            ImGui::EndTable();
        }
        daw_widgets::end_section_card(sc);
    }
}

void WorkstationUI::render_settings_footer(
    float                           in_w,
    float                           pad_x,
    bool                            models_downloading,
    bool                            other_busy,
    const std::string&              active_phase,
    const std::string&              dl_stage,
    const std::string&              dl_detail,
    double                          dl_eta,
    const std::vector<std::string>& log_copy) {
    const auto& th = current_daw_theme();
    ImDrawList* dl = ImGui::GetWindowDrawList();

    if (models_downloading) {
        const float p         = std::clamp(worker_progress_.load(std::memory_order_relaxed), 0.0f, 1.0f);
        const bool cancelling = is_cancelling();
        const ImVec4 bar_c    = cancelling ? th.danger : th.accent;
        const float btn_log_w = 88.0f;
        const float btn_can_w = 88.0f;
        const float bar_w     = std::max(180.0f, in_w - btn_log_w - btn_can_w - 16.0f);
        constexpr float bar_h = 26.0f;

        char pct_txt[96];
        if (cancelling) {
            std::snprintf(pct_txt, sizeof(pct_txt), "CANCELLING...");
        } else if (dl_eta >= 1.0) {
            const int s = static_cast<int>(std::lround(dl_eta));
            std::snprintf(pct_txt, sizeof(pct_txt), "%s  —  %.0f%%  (ETA %02d:%02d)",
                          active_phase.empty() ? "Installing" : active_phase.c_str(),
                          p * 100.0f, s / 60, s % 60);
        } else {
            std::snprintf(pct_txt, sizeof(pct_txt), "%s  —  %.0f%%",
                          active_phase.empty() ? "Installing" : active_phase.c_str(), p * 100.0f);
        }

        const ImVec2 bp0 = ImGui::GetCursorScreenPos();
        daw_widgets::draw_shimmer_progress_bar(dl, bp0, ImVec2(bp0.x + bar_w, bp0.y + bar_h),
                                               p, bar_c, pct_txt, cancelling, ui_fonts().mono);
        ImGui::Dummy(ImVec2(bar_w, bar_h));

        ImGui::SameLine(0.0f, 8.0f);
        if (ImGui::Button(setup_log_expanded_ ? "Hide Log" : "Show Log", ImVec2(btn_log_w, bar_h))) {
            setup_log_expanded_ = !setup_log_expanded_;
        }
        ImGui::SameLine(0.0f, 8.0f);
        ImGui::BeginDisabled(cancelling);
        if (daw_widgets::styled_button(cancelling ? "Stopping" : "Cancel", ImVec2(btn_can_w, bar_h), th.danger, true)) {
            cancel_active_job();
        }
        ImGui::EndDisabled();

        ImGui::Spacing();
        const std::string line = dl_stage.empty() ? dl_detail : (dl_stage + (dl_detail.empty() ? "" : (" — " + dl_detail)));
        const ImVec2 lp0 = ImGui::GetCursorScreenPos();
        dl->PushClipRect(lp0, ImVec2(lp0.x + in_w, lp0.y + ImGui::GetTextLineHeight() + 2.0f), true);
        dl->AddText(lp0, detail::to_u32(th.text_secondary), line.c_str());
        dl->PopClipRect();
        ImGui::Dummy(ImVec2(in_w, ImGui::GetTextLineHeight() + 2.0f));

        if (setup_log_expanded_) {
            ImGui::Spacing();
            ImGui::PushStyleColor(ImGuiCol_ChildBg, th.bg_canvas);
            ImGui::BeginChild("##SetupLiveLog", ImVec2(0.0f, 82.0f), ImGuiChildFlags_Borders);
            if (ui_fonts().mono) ImGui::PushFont(ui_fonts().mono);
            ImGui::PushTextWrapPos(0.0f);
            for (const auto& ln : log_copy) ImGui::TextUnformatted(ln.c_str());
            ImGui::PopTextWrapPos();
            if (ui_fonts().mono) ImGui::PopFont();
            ImGui::SetScrollHereY(1.0f);
            ImGui::EndChild();
            ImGui::PopStyleColor();
        }
        return;
    }

    const auto missing_req = model_setup_.missing_required_requests();
    int missing_mib        = 0;
    for (const auto& r : missing_req) {
        if (const auto* ms = model_setup_.find_model(r.model_id)) {
            missing_mib += ms->spec.approx_gguf_mib_for_quant(r.quant);
        }
    }

    const float btn_inst_w = missing_req.empty() ? 0.0f : 236.0f;
    const float btn_cont_w = 166.0f;
    const float right_w    = btn_cont_w + (btn_inst_w > 0.0f ? (btn_inst_w + 10.0f) : 0.0f);

    const auto cur_sep = static_cast<SeparatorKind>(std::clamp(separator_model_mode_, 0, kNumSeparatorKinds - 1));
    ImGui::SetCursorPosY(ImGui::GetCursorPosY() + 6.0f);
    if (model_setup_.models_ready) {
        ImGui::TextDisabled("Theme: %s   ·   Separator: %s   ·   Required models ready",
                            th.name, separator_kind_short_name(cur_sep));
    } else {
        ImGui::TextColored(detail::legible_text(th, th.warning_gold), "%zu required model%s missing (~%d MiB total).",
                           missing_req.size(), missing_req.size() == 1 ? "" : "s", missing_mib);
    }

    ImGui::SameLine(pad_x + std::max(260.0f, in_w - right_w));
    ImGui::SetCursorPosY(ImGui::GetCursorPosY() - 6.0f);
    if (!missing_req.empty()) {
        char cta_lbl[64];
        std::snprintf(cta_lbl, sizeof(cta_lbl), "Install Required (~%d MiB)", missing_mib);
        ImGui::BeginDisabled(other_busy || !model_setup_.python.ready());
        if (daw_widgets::styled_button(cta_lbl, ImVec2(btn_inst_w, 32.0f), th.accent, true)) {
            start_install_models_async(missing_req);
        }
        ImGui::EndDisabled();
        ImGui::SameLine(0.0f, 10.0f);
    }

    ImGui::BeginDisabled(!model_setup_.models_ready);
    if (daw_widgets::styled_button(has_session_ ? "Back to Studio" : "Continue to Stem",
                                   ImVec2(btn_cont_w, 32.0f), th.cta_green, model_setup_.models_ready)) {
        close_settings();
    }
    ImGui::EndDisabled();
}

void WorkstationUI::render_settings_page() {
    if (!model_setup_checked_) {
        refresh_model_setup_status();
    }
    if (!fission_avail_probed_) {
        refresh_fission_model_availability();
    }

    const auto& th                = current_daw_theme();
    const ImVec2 av               = ImGui::GetContentRegionAvail();
    const bool models_downloading = is_busy() && (active_job_kind_ == ActiveJobKind::DownloadModels);
    const bool other_busy         = is_busy() && !models_downloading;
    const bool can_close          = model_setup_.models_ready;

    const float cw = std::min(1120.0f, std::max(680.0f, av.x - 24.0f));
    const float ch = std::max(440.0f, av.y - 16.0f);
    ImGui::SetCursorPos(ImVec2(std::max(12.0f, std::floor((av.x - cw) * 0.5f)),
                               std::max(8.0f, std::floor((av.y - ch) * 0.5f))));

    ImGui::PushStyleColor(ImGuiCol_ChildBg, th.bg_panel);
    ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding, ImVec2(18.0f, 14.0f));
    ImGui::BeginChild("##SettingsPagePanel", ImVec2(cw, ch), ImGuiChildFlags_Borders, kFixedPanelFlags);

    ImDrawList* dl    = ImGui::GetWindowDrawList();
    const float in_w  = ImGui::GetContentRegionAvail().x;
    const float pad_x = ImGui::GetCursorPosX();

    std::optional<std::pair<DawThemeId, bool>> deferred_theme_change;
    std::string pending_delete_id;
    std::vector<ModelInstallRequest> pending_install_reqs;

    // 1. Clean Header Bar (Emblem + Title + single Close icon button)
    {
        const ImVec2 h0 = ImGui::GetCursorScreenPos();
        daw_widgets::draw_stem_emblem(dl, ImVec2(h0.x + 19.0f, h0.y + 19.0f), 38.0f);
        ImGui::Dummy(ImVec2(46.0f, 38.0f));
        ImGui::SameLine(0.0f, 6.0f);

        ImGui::BeginGroup();
        if (ui_fonts().title) ImGui::PushFont(ui_fonts().title);
        ImGui::TextColored(th.text_primary, "%s",
                           model_setup_.models_ready ? "Settings" : "First-Run Setup — Welcome to Stem");
        if (ui_fonts().title) ImGui::PopFont();

        ImGui::TextDisabled("Models, Themes, Stem Separation & Studio Preferences   ·   %d/%d models (%s)",
                            model_setup_.required_installed_count + model_setup_.optional_installed_count,
                            model_setup_.required_total_count + model_setup_.optional_total_count,
                            format_bytes_human(model_setup_.total_installed_bytes).c_str());
        ImGui::EndGroup();

        if (can_close) {
            ImGui::SameLine(pad_x + std::max(340.0f, in_w - 28.0f));
            ImGui::SetCursorPosY(ImGui::GetCursorPosY() + 4.0f);
            if (ui_icons::icon_button("##settings_close_x", Icon::Close, "Close Settings (Esc)",
                                      false, th.accent, ImVec2(28.0f, 28.0f))) {
                close_settings();
            }
        }
    }

    ImGui::Spacing();
    ImGui::Separator();
    ImGui::Spacing();

    // Compute exact footer height first so split sidebar + content pane never overflow!
    const float footer_h = models_downloading
                               ? (setup_log_expanded_ ? 174.0f : 78.0f)
                               : 48.0f;
    const float body_h   = std::max(180.0f, ImGui::GetContentRegionAvail().y - footer_h - ImGui::GetStyle().ItemSpacing.y * 2.0f);

    std::string active_mid, active_phase, dl_stage, dl_detail;
    double dl_eta = -1.0;
    std::vector<std::string> log_copy;
    if (models_downloading) {
        std::lock_guard<std::mutex> lk(worker_mutex_);
        active_mid   = active_model_dl_id_;
        active_phase = active_model_dl_phase_;
        dl_stage     = worker_stage_msg_;
        dl_detail    = worker_detail_msg_;
        dl_eta       = active_model_dl_eta_;
        if (setup_log_expanded_) log_copy = model_dl_log_;
    }

    // 2. Left Navigation Sidebar + Right Scrollable Tab Content Pane
    constexpr float kSideW = 212.0f;
    constexpr float kGapW  = 12.0f;
    const float content_w  = std::max(320.0f, in_w - kSideW - kGapW);

    render_settings_sidebar(kSideW, body_h);
    ImGui::SameLine(0.0f, kGapW);

    ImGui::PushStyleColor(ImGuiCol_ChildBg, th.bg_canvas);
    ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding, ImVec2(14.0f, 12.0f));
    ImGui::BeginChild("##SettingsContentPane", ImVec2(content_w, body_h), ImGuiChildFlags_Borders, ImGuiWindowFlags_None);
    if (settings_tab_ == SettingsTab::Models) {
        render_settings_models_tab(models_downloading, active_mid, active_phase, pending_delete_id, pending_install_reqs);
    } else if (settings_tab_ == SettingsTab::Appearance) {
        render_settings_appearance_tab(deferred_theme_change);
    } else if (settings_tab_ == SettingsTab::Separation) {
        render_settings_separation_tab();
    } else {
        render_settings_studio_tab();
    }
    ImGui::EndChild();
    ImGui::PopStyleVar();
    ImGui::PopStyleColor();

    if (!pending_delete_id.empty()) {
        delete_installed_model(pending_delete_id);
    } else if (!pending_install_reqs.empty()) {
        start_install_models_async(pending_install_reqs);
    }

    ImGui::Spacing();
    render_settings_footer(in_w, pad_x, models_downloading, other_busy, active_phase, dl_stage, dl_detail, dl_eta, log_copy);

    ImGui::EndChild();
    ImGui::PopStyleVar();
    ImGui::PopStyleColor();

    // Apply live hover preview / confirm / cancel outside pushed style vars & colors!
    if (deferred_theme_change.has_value()) {
        set_theme(deferred_theme_change->first, deferred_theme_change->second);
    }
}

// ============================================================================
// Welcome / Empty Landing Hero
// ============================================================================
void WorkstationUI::render_empty_landing() {
    const auto& th             = current_daw_theme();
    const ImVec2 av            = ImGui::GetContentRegionAvail();
    const bool loading_project = is_busy() && (active_job_kind_ == ActiveJobKind::LoadBackup);
    const float cw             = std::min(680.0f, std::max(360.0f, av.x - 24.0f));
    const float ch             = std::min(loading_project ? 310.0f : 342.0f,
                                          std::max(260.0f, av.y - 24.0f));
    ImGui::SetCursorPos(ImVec2(std::max(12.0f, std::floor((av.x - cw) * 0.5f)),
                               std::max(12.0f, std::floor((av.y - ch) * 0.5f))));

    ImGui::PushStyleColor(ImGuiCol_ChildBg, th.bg_panel);
    ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding, ImVec2(26.0f, 22.0f));
    ImGui::BeginChild("##WelcomeHero", ImVec2(cw, ch), ImGuiChildFlags_Borders, kFixedPanelFlags);

    ImDrawList* dl    = ImGui::GetWindowDrawList();
    const ImVec2 wp0  = ImGui::GetWindowPos();
    const float  ww   = ImGui::GetWindowWidth();
    dl->AddRectFilled(wp0, ImVec2(wp0.x + ww, wp0.y + 3.0f), detail::to_u32(th.accent, 0.90f), 2.0f, ImDrawFlags_RoundCornersTop);

    const ImVec2 top = ImGui::GetCursorScreenPos();
    daw_widgets::draw_stem_emblem(dl, ImVec2(top.x + 30.0f, top.y + 30.0f), 60.0f);
    ImGui::Dummy(ImVec2(72.0f, 60.0f));
    ImGui::SameLine(0.0f, 6.0f);
    ImGui::BeginGroup();
    ImGui::SetCursorPosY(ImGui::GetCursorPosY() + 8.0f);
    if (ui_fonts().title) ImGui::PushFont(ui_fonts().title);
    ImGui::TextColored(th.text_primary, "Stem");
    if (ui_fonts().title) ImGui::PopFont();
    ImGui::TextDisabled("Native Vulkan Stem Splitter, Tempo Warp & Chord Analysis Studio");
    ImGui::EndGroup();

    ImGui::Spacing();
    ImGui::Separator();
    ImGui::Spacing();

    const float inner_w = cw - 52.0f;
    if (loading_project) {
        const float p         = std::clamp(worker_progress_.load(std::memory_order_relaxed), 0.0f, 1.0f);
        const bool cancelling = is_cancelling();
        std::string title, stage, detail;
        {
            std::lock_guard<std::mutex> lk(worker_mutex_);
            title  = worker_job_title_;
            stage  = worker_stage_msg_;
            detail = worker_detail_msg_;
        }
        const double elapsed_s = std::max(
            0.0, std::chrono::duration<double>(std::chrono::steady_clock::now() - worker_start_tp_).count());

        const ImVec4 lead_c = cancelling ? th.danger : th.accent;
        ImGui::TextColored(detail::legible_text(th, lead_c), "%s",
                           cancelling ? "Cancelling Session Load..."
                                      : (stage.empty() ? "Restoring Previous Session" : stage.c_str()));
        if (!title.empty()) {
            ImGui::PushTextWrapPos(ImGui::GetCursorPosX() + inner_w);
            ImGui::TextColored(th.text_primary, "%s", title.c_str());
            ImGui::PopTextWrapPos();
        }
        ImGui::Spacing();

        char pct_lbl[64];
        if (cancelling) {
            std::snprintf(pct_lbl, sizeof(pct_lbl), "CANCELLING...");
        } else {
            std::snprintf(pct_lbl, sizeof(pct_lbl), "%.0f%%  (%02d:%02d)",
                          p * 100.0f, static_cast<int>(elapsed_s) / 60, static_cast<int>(elapsed_s) % 60);
        }
        const ImVec2 bp0 = ImGui::GetCursorScreenPos();
        const float bh   = 24.0f;
        daw_widgets::draw_shimmer_progress_bar(dl, bp0, ImVec2(bp0.x + inner_w, bp0.y + bh),
                                               p, lead_c, pct_lbl, cancelling, ui_fonts().mono);
        ImGui::Dummy(ImVec2(inner_w, bh));

        ImGui::Spacing();
        ImGui::TextDisabled("%s", detail.empty() ? "Reading audio cache and preparing studio tracks..." : detail.c_str());

        ImGui::Spacing();
        ImGui::Spacing();
        ImGui::BeginDisabled(cancelling);
        ImGui::PushStyleColor(ImGuiCol_ButtonHovered, detail::mix_col(th.bg_button, th.danger, 0.35f));
        if (ImGui::Button(cancelling ? "Stopping..." : "Cancel & Start Fresh", ImVec2(178.0f, 32.0f))) {
            cancel_active_job();
        }
        ImGui::PopStyleColor();
        ImGui::EndDisabled();
        ImGui::SameLine(0.0f, 12.0f);
        ImGui::SetCursorPosY(ImGui::GetCursorPosY() + 7.0f);
        ImGui::TextDisabled("Press Esc anytime to cancel");

        ImGui::EndChild();
        ImGui::PopStyleVar();
        ImGui::PopStyleColor();
        return;
    }

    // 3 Workflow Step Cards with filled circular step badges
    const float chip_w = (inner_w - 16.0f) / 3.0f;
    const float rad    = std::clamp(ImGui::GetStyle().FrameRounding + 1.5f, 2.0f, 6.0f);
    auto draw_chip = [&](const char* num, const char* title, const char* sub, ImVec4 accent) {
        const ImVec2 cp0 = ImGui::GetCursorScreenPos();
        const ImVec2 cp1(cp0.x + chip_w, cp0.y + 72.0f);
        dl->AddRectFilled(cp0, cp1, detail::to_u32(th.bg_canvas), rad);
        dl->AddRect(cp0, cp1, detail::to_u32(accent, 0.45f), rad);
        const ImVec2 bc(cp0.x + 19.0f, cp0.y + 18.0f);
        dl->AddCircleFilled(bc, 9.5f, detail::to_u32(accent, th.is_light ? 0.22f : 0.26f), 18);
        const ImVec2 nts = ImGui::CalcTextSize(num);
        dl->AddText(ImVec2(bc.x - nts.x * 0.5f, bc.y - nts.y * 0.5f),
                    detail::to_u32(detail::legible_text(th, accent)), num);
        dl->AddText(ImVec2(cp0.x + 34.0f, cp0.y + 10.0f), detail::to_u32(th.text_primary), title);
        dl->AddText(ImVec2(cp0.x + 11.0f, cp0.y + 34.0f), detail::to_u32(th.text_secondary), sub);
        ImGui::Dummy(ImVec2(chip_w, 72.0f));
    };
    draw_chip("1", "Beat & Warp", "Bar Pivots, Trim\n& Tempo Straighten", th.warning_gold);
    ImGui::SameLine(0.0f, 8.0f);
    draw_chip("2", "Stem Split", "Stem Fission, RoFormer\n& HTDemucs + De-Reverb", th.accent);
    ImGui::SameLine(0.0f, 8.0f);
    draw_chip("3", "Chords & Mix", "Chords, Guitar Capo,\nKaraoke & Audio Export", th.cta_green);

    ImGui::Spacing();
    ImGui::Spacing();

    // Balanced 2x2 Action Grid (Primary row: Open Audio + YouTube | Secondary row: Open Recent + Open .stem)
    const float half_w = std::floor((inner_w - 10.0f) * 0.5f);
    const float btn_r1_w = half_w;
    const float btn_r2_w = inner_w - half_w - 10.0f;

    ImGui::BeginDisabled(is_busy());
    if (ui_icons::icon_text_button("##open_audio_hero", Icon::FolderOpen, "Open Audio File",
                                   "Open a local audio file (WAV / FLAC / MP3)  [Ctrl+O]",
                                   true, th.accent, 38.0f, btn_r1_w)) {
        if (dialog_hooks_.open_audio_dialog) dialog_hooks_.open_audio_dialog();
        else { popup_mode_ = PathPopupMode::OpenAudio; open_popup_next_ = true; }
    }
    ImGui::EndDisabled();

    ImGui::SameLine(0.0f, 10.0f);
    {
        const bool yt_avail    = yt_dlp_status_.available;
        const bool yt_disabled = !yt_avail || is_busy();
        const ImVec4 yt_bg     = detail::mix_col(th.bg_button, th.danger, th.is_light ? 0.14f : 0.22f);
        const ImVec4 yt_hov    = detail::mix_col(th.bg_button_hover, th.danger, th.is_light ? 0.22f : 0.32f);
        const ImVec4 yt_act    = detail::mix_col(th.bg_button_active, th.danger, 0.38f);
        ImGui::BeginDisabled(yt_disabled);
        ImGui::PushStyleColor(ImGuiCol_Button, yt_bg);
        ImGui::PushStyleColor(ImGuiCol_ButtonHovered, yt_hov);
        ImGui::PushStyleColor(ImGuiCol_ButtonActive, yt_act);
        if (ui_icons::icon_text_button("##yt_download_hero", Icon::YouTube, "YouTube Download", nullptr,
                                       false, th.danger, 38.0f, btn_r2_w, yt_avail ? th.danger : th.text_disabled)) {
            open_youtube_modal_next_ = true;
            yt_focus_input_next_     = true;
            yt_modal_error_.clear();
        }
        ImGui::PopStyleColor(3);
        ImGui::EndDisabled();
        if (ImGui::IsItemHovered(ImGuiHoveredFlags_AllowWhenDisabled)) {
            ImGui::SetTooltip("%s", yt_avail ? "Download audio from a YouTube link using yt-dlp"
                                             : yt_dlp_install_help_text().c_str());
        }
    }

    ImGui::Spacing();

    ImGui::BeginDisabled(is_busy());
    if (ui_icons::icon_text_button("##open_recent_hero", Icon::History, "Open Recent...",
                                   "Browse previously processed song backups from ~/.stem",
                                   false, th.accent, 34.0f, btn_r1_w, th.accent)) {
        refresh_recent_song_backups();
        ImGui::OpenPopup("##OpenRecentHeroPop");
    }
    render_open_recent_popup("##OpenRecentHeroPop");

    ImGui::SameLine(0.0f, 10.0f);
    if (ui_icons::icon_text_button("##open_stem_hero", Icon::FolderOpen, "Open .stem Project",
                                   "Open a saved .stem project bundle or .json workspace",
                                   false, th.accent, 34.0f, btn_r2_w, th.text_secondary)) {
        if (dialog_hooks_.open_project_dialog) dialog_hooks_.open_project_dialog();
        else { popup_mode_ = PathPopupMode::OpenProject; open_popup_next_ = true; }
    }
    ImGui::EndDisabled();

    ImGui::Spacing();
    ImGui::Spacing();
    const char* drop_hint = "Supports WAV / FLAC / MP3 — or drag & drop any song directly onto this window.";
    const float hint_w    = ImGui::CalcTextSize(drop_hint).x;
    if (hint_w < inner_w) ImGui::SetCursorPosX(ImGui::GetCursorPosX() + (inner_w - hint_w) * 0.5f);
    ImGui::TextDisabled("%s", drop_hint);

    ImGui::EndChild();
    ImGui::PopStyleVar();
    ImGui::PopStyleColor();
}

// ============================================================================
// Stage 1: Beat Pivots/Shadows, Trim START/END & Tempo Straighten Warp
// ============================================================================
void WorkstationUI::render_beat_setup_stage() {
    auto& sess      = project_.session;
    auto& grid      = sess.source_beat_grid;
    const bool live_beat_scan =
        is_busy() && (active_job_kind_ == ActiveJobKind::BeatAnalysis ||
                      active_job_kind_ == ActiveJobKind::YouTubeDownload);
    const double src_dur = std::max(0.5, sess.source_audio.empty() ? sess.duration_sec : sess.source_audio.duration_sec());
    if (sess.song_end_sec <= sess.song_start_sec + 0.1 || sess.song_end_sec > src_dur + 0.01) {
        sess.song_start_sec = std::clamp(sess.song_start_sec, 0.0, std::max(0.0, src_dur - 0.5));
        sess.song_end_sec   = src_dur;
    }

    if (!live_beat_scan && grid.bar_pivots.empty()) {
        double seed = !grid.downbeats_sec.empty() ? grid.downbeats_sec.front()
                                                  : (!grid.beats_sec.empty() ? grid.beats_sec.front() : 0.0);
        grid.bar_pivots.push_back(BarPivot{std::max(0.0, seed),
                                           grid.median_bpm > 1.0 ? grid.median_bpm : 120.0,
                                           std::clamp(grid.beats_per_bar, 1, 16),
                                           grid.beat_unit > 0 ? grid.beat_unit : 4});
        rebuild_grid_from_pivots(grid, src_dur, sess.dynamic_tempo);
    }
    if (selected_pivot_index_ >= static_cast<int>(grid.bar_pivots.size())) {
        selected_pivot_index_ = static_cast<int>(grid.bar_pivots.size()) - 1;
    } else if (selected_pivot_index_ < 0 && !grid.bar_pivots.empty()) {
        selected_pivot_index_ = 0;
    }

    auto notify_grid_edited = [&]() {
        sess.beat_grid = slice_beat_grid(grid, sess.song_start_sec, sess.song_end_sec, sess.dynamic_tempo);
        audio_.update_beat_grid(grid);
    };

    const auto& th = current_daw_theme();

    // 1. Controls Strip: Undo/Redo, Pivot BPM & Metrum, +Pivot/-Pivot, Tempo Straighten Warp, Trim Readout
    constexpr float kBeatBarH  = 38.0f;
    constexpr float kBeatCtrlH = 24.0f;
    const float beat_pad_y     = (kBeatBarH - kBeatCtrlH) * 0.5f; // 7.0f top & bottom -> exact 24px row!
    const float beat_fp_y      = std::max(2.0f, std::floor((kBeatCtrlH - ImGui::GetFontSize()) * 0.5f));
    ImGui::PushStyleColor(ImGuiCol_ChildBg, th.bg_panel);
    ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding, ImVec2(8.0f, beat_pad_y));
    ImGui::PushStyleVar(ImGuiStyleVar_FramePadding, ImVec2(6.0f, beat_fp_y));
    ImGui::BeginChild("##BeatControls", ImVec2(0.0f, kBeatBarH), ImGuiChildFlags_Borders, kFixedPanelFlags);

    ImGui::BeginDisabled(live_beat_scan);
    ImGui::BeginDisabled(!history_.can_undo());
    if (ui_icons::icon_button("##b_undo", Icon::Undo, "Undo (Ctrl+Z)", false, th.accent, ImVec2(kBeatCtrlH, kBeatCtrlH))) {
        if (history_.undo(project_.session)) apply_undo_redo_sync();
    }
    ImGui::EndDisabled();
    ImGui::SameLine(0.0f, 2.0f);
    ImGui::BeginDisabled(!history_.can_redo());
    if (ui_icons::icon_button("##b_redo", Icon::Redo, "Redo (Ctrl+Shift+Z)", false, th.accent, ImVec2(kBeatCtrlH, kBeatCtrlH))) {
        if (history_.redo(project_.session)) apply_undo_redo_sync();
    }
    ImGui::EndDisabled();

    const bool has_sel_piv =
        (selected_pivot_index_ >= 0 && selected_pivot_index_ < static_cast<int>(grid.bar_pivots.size()));
    if (has_sel_piv) {
        const size_t spi = static_cast<size_t>(selected_pivot_index_);
        const auto&  pv  = grid.bar_pivots[spi];

        daw_widgets::toolbar_divider(kBeatCtrlH, 5.0f);
        ImGui::AlignTextToFramePadding();
        ImGui::TextColored(detail::legible_text(th, th.warning_gold), "P%zu", spi + 1);
        ImGui::SameLine(0.0f, 4.0f);

        float bpm_f = static_cast<float>(pv.bpm > 1.0 ? pv.bpm : 120.0);
        ImGui::SetNextItemWidth(68.0f);
        if (ui_fonts().mono) ImGui::PushFont(ui_fonts().mono);
        if (ImGui::DragFloat("##bpm_drag", &bpm_f, 0.05f, 30.0f, 300.0f, "%.2f")) {
            if (!bpm_drag_active_) { bpm_drag_before_ = capture_beat_snapshot(); bpm_drag_active_ = true; }
            set_pivot_tempo_and_meter(grid, spi, bpm_f, pv.beats_per_bar, pv.beat_unit, src_dur, sess.dynamic_tempo);
            notify_grid_edited();
        }
        if (ui_fonts().mono) ImGui::PopFont();
        if (bpm_drag_active_ && (ImGui::IsItemDeactivatedAfterEdit() || !ImGui::IsItemActive())) {
            record_beat_edit("Change Pivot BPM", bpm_drag_before_);
            bpm_drag_active_ = false;
        }

        ImGui::PushStyleVar(ImGuiStyleVar_FramePadding, ImVec2(3.0f, beat_fp_y));
        ImGui::SameLine(0.0f, 3.0f);
        if (ImGui::Button("1/2x", ImVec2(36.0f, kBeatCtrlH))) {
            const auto before = capture_beat_snapshot();
            set_pivot_tempo_and_meter(grid, spi, pv.bpm * 0.5, pv.beats_per_bar, pv.beat_unit, src_dur, sess.dynamic_tempo);
            notify_grid_edited();
            record_beat_edit("Halve Pivot BPM", before);
        }
        ImGui::SameLine(0.0f, 2.0f);
        if (ImGui::Button("2x", ImVec2(26.0f, kBeatCtrlH))) {
            const auto before = capture_beat_snapshot();
            set_pivot_tempo_and_meter(grid, spi, pv.bpm * 2.0, pv.beats_per_bar, pv.beat_unit, src_dur, sess.dynamic_tempo);
            notify_grid_edited();
            record_beat_edit("Double Pivot BPM", before);
        }
        ImGui::PopStyleVar();

        ImGui::SameLine(0.0f, 5.0f);
        char cur_meter[16];
        std::snprintf(cur_meter, sizeof(cur_meter), "%d/%d", pv.beats_per_bar, pv.beat_unit);
        ImGui::SetNextItemWidth(54.0f);
        if (ImGui::BeginCombo("##meter_sel", cur_meter)) {
            for (const auto& opt : kMeterOptions) {
                if (ImGui::Selectable(opt.label, pv.beats_per_bar == opt.beats_per_bar && pv.beat_unit == opt.beat_unit)) {
                    const auto before = capture_beat_snapshot();
                    set_pivot_tempo_and_meter(grid, spi, pv.bpm, opt.beats_per_bar, opt.beat_unit, src_dur, sess.dynamic_tempo);
                    notify_grid_edited();
                    record_beat_edit("Change Pivot Metrum", before);
                }
            }
            ImGui::EndCombo();
        }
    } else if (live_beat_scan) {
        ImGui::SameLine(0.0f, 10.0f);
        ImGui::AlignTextToFramePadding();
        ImGui::TextColored(th.accent, "Detecting BPM & bar pivots live...");
    }

    ImGui::SameLine(0.0f, 6.0f);
    if (ImGui::Button("+Pivot", ImVec2(54.0f, kBeatCtrlH))) {
        const auto before  = capture_beat_snapshot();
        const double cur_t = std::clamp(audio_.position_seconds(), 0.0, src_dur);
        const size_t pi    = add_or_promote_bar_pivot(grid, cur_t, src_dur, sess.dynamic_tempo);
        selected_pivot_index_ = static_cast<int>(pi);
        notify_grid_edited();
        record_beat_edit("Add Bar Pivot", before);
    }
    ImGui::SameLine(0.0f, 2.0f);
    ImGui::BeginDisabled(grid.bar_pivots.size() <= 1 || !has_sel_piv);
    if (ImGui::Button("-Pivot", ImVec2(52.0f, kBeatCtrlH))) {
        const auto before = capture_beat_snapshot();
        if (remove_bar_pivot(grid, static_cast<size_t>(selected_pivot_index_), src_dur, sess.dynamic_tempo)) {
            selected_pivot_index_ = std::max(0, selected_pivot_index_ - 1);
            notify_grid_edited();
            record_beat_edit("Remove Bar Pivot", before);
        }
    }
    ImGui::EndDisabled();

    ImGui::SameLine(0.0f, 4.0f);
    if (ui_icons::icon_button("##reset_grid", Icon::Reset, "Reset pivots & Start/End to AI detection", false, th.accent, ImVec2(kBeatCtrlH, kBeatCtrlH))) {
        const auto before = capture_beat_snapshot();
        if (!sess.initial_beat_grid.beats_sec.empty()) grid = sess.initial_beat_grid;
        sess.song_start_sec   = 0.0;
        sess.song_end_sec     = src_dur;
        selected_pivot_index_ = 0;
        notify_grid_edited();
        record_beat_edit("Reset Beat Grid", before);
    }

    // Beat-Grid Tempo Straightening (Warp) Toggle & Target BPM right in Stage 1!
    daw_widgets::toolbar_divider(kBeatCtrlH, 6.0f);
    ImGui::Checkbox("Straighten Tempo", &sess.tempo_warp.enabled);
    if (ImGui::IsItemHovered()) {
        ImGui::SetTooltip("Phase-locked time-stretch all stems so every bar lands on an exact constant BPM");
    }
    if (sess.tempo_warp.enabled) {
        ImGui::SameLine(0.0f, 4.0f);
        float target_f = static_cast<float>(sess.tempo_warp.target_bpm > 1.0 ? sess.tempo_warp.target_bpm : grid.median_bpm);
        ImGui::SetNextItemWidth(74.0f);
        if (ImGui::DragFloat("##warp_bpm", &target_f, 0.1f, 40.0f, 240.0f, "%.1f BPM")) {
            sess.tempo_warp.target_bpm = std::clamp(static_cast<double>(target_f), 40.0, 240.0);
        }
    }
    ImGui::EndDisabled(); // live_beat_scan

    // Right-aligned Trim Start/End readout (cleanly vertically centered!)
    char s_buf[24]{}, e_buf[24]{};
    format_short_clock(sess.song_start_sec, s_buf, sizeof(s_buf));
    format_short_clock(sess.song_end_sec, e_buf, sizeof(e_buf));
    if (ui_fonts().mono) ImGui::PushFont(ui_fonts().mono);
    char s_disp[32], e_disp[32];
    std::snprintf(s_disp, sizeof(s_disp), "S %s", s_buf);
    std::snprintf(e_disp, sizeof(e_disp), "E %s", e_buf);
    const float trim_w = ImGui::CalcTextSize(s_disp).x + 10.0f + ImGui::CalcTextSize(e_disp).x;
    const float trim_x = ImGui::GetWindowWidth() - trim_w - 10.0f;
    if (trim_x > ImGui::GetCursorPosX() + 10.0f) ImGui::SameLine(trim_x);
    else ImGui::SameLine(0.0f, 10.0f);
    ImGui::AlignTextToFramePadding();
    ImGui::TextColored(detail::legible_text(th, th.cta_green), "%s", s_disp);
    ImGui::SameLine(0.0f, 10.0f);
    ImGui::AlignTextToFramePadding();
    ImGui::TextColored(detail::legible_text(th, th.danger), "%s", e_disp);
    if (ui_fonts().mono) ImGui::PopFont();

    ImGui::EndChild();
    ImGui::PopStyleVar(2);
    ImGui::PopStyleColor();

    // 2. Interactive Waveform + Bar Pivots / Shadows + START/END Handles
    ImGui::BeginChild("##BeatCanvasWrap", ImVec2(0.0f, 0.0f), ImGuiChildFlags_None, kFixedPanelFlags);
    const ImVec2 avail   = ImGui::GetContentRegionAvail();
    const float canvas_w = std::max(180.0f, avail.x);
    const float ruler_h  = 46.0f;
    last_timeline_w_     = canvas_w;

    const float min_fit_px = std::clamp(canvas_w / static_cast<float>(src_dur), 3.0f, 220.0f);
    if (need_zoom_to_fit_) {
        if (live_beat_scan) {
            // Show the ENTIRE song timeline during live beat analysis so processed/unprocessed color progress is visible!
            beat_view_px_per_sec_ = min_fit_px;
        } else {
            beat_view_px_per_sec_ = std::max(min_fit_px, 65.0f);
            if (src_dur * beat_view_px_per_sec_ <= canvas_w * 1.15f) beat_view_px_per_sec_ = min_fit_px;
        }
        beat_view_scroll_s_ = 0.0f;
        need_zoom_to_fit_   = false;
    }

    const float px_per_s = std::clamp(beat_view_px_per_sec_, 3.0f, 600.0f);
    const double play_s  = audio_.position_seconds();
    // Freeze auto-follow while dragging any marker or panning so the view NEVER jumps under the cursor!
    if (snap_scroll_to_playhead_) {
        const float px = static_cast<float>(play_s - beat_view_scroll_s_) * px_per_s;
        if (px < canvas_w * 0.05f || px > canvas_w * 0.92f) {
            beat_view_scroll_s_ = static_cast<float>(std::max(0.0, play_s - (canvas_w * 0.20f) / px_per_s));
        }
    } else if (follow_playhead_ && audio_.is_playing() && !is_any_timeline_drag_active()) {
        const float px = static_cast<float>(play_s - beat_view_scroll_s_) * px_per_s;
        if (px > canvas_w * 0.78f || px < canvas_w * 0.04f) {
            beat_view_scroll_s_ = static_cast<float>(std::max(0.0, play_s - (canvas_w * 0.16f) / px_per_s));
        }
    }

    const float max_scroll = std::max(0.0f, static_cast<float>(src_dur) - (canvas_w / px_per_s) * 0.98f);
    beat_view_scroll_s_    = std::clamp(beat_view_scroll_s_, 0.0f, max_scroll);

    const float item_sp_y  = ImGui::GetStyle().ItemSpacing.y;
    const float hscroll_h  = (max_scroll > 0.01f) ? (18.0f + item_sp_y) : 0.0f;
    const float hint_h     = ImGui::GetTextLineHeight() + 2.0f;
    const float wave_h     = std::max(60.0f, avail.y - ruler_h - 4.0f - hscroll_h - hint_h);

    const double view_t0 = beat_view_scroll_s_;
    const double view_t1 = view_t0 + canvas_w / px_per_s;

    const ImVec2 origin   = ImGui::GetCursorScreenPos();
    const ImVec2 r_min    = origin;
    const ImVec2 r_max(origin.x + canvas_w, origin.y + ruler_h);
    const ImVec2 w_min(origin.x, r_max.y);
    const ImVec2 w_max(origin.x + canvas_w, r_max.y + wave_h);

    auto time_to_x = [&](double t) -> float { return r_min.x + static_cast<float>(t - view_t0) * px_per_s; };
    auto x_to_time = [&](float x) -> double { return view_t0 + static_cast<double>(x - r_min.x) / px_per_s; };

    const float sx = time_to_x(sess.song_start_sec);
    const float ex = time_to_x(sess.song_end_sec);

    struct BarHit { BeatDragTarget target = BeatDragTarget::None; size_t index = 0; double time_sec = 0.0; int bar_num = 0; };
    auto hit_test = [&](ImVec2 p) -> BarHit {
        const bool in_upper = (p.y >= r_min.y && p.y <= r_min.y + 22.0f);
        const bool in_ruler = (p.y >= r_min.y && p.y <= r_max.y + 6.0f);
        if ((in_upper && p.x >= sx - 4.0f && p.x <= sx + 48.0f) || std::abs(p.x - sx) <= 7.0f)
            return {BeatDragTarget::StartMarker, 0, sess.song_start_sec, 0};
        if ((in_upper && p.x >= ex - 48.0f && p.x <= ex + 4.0f) || std::abs(p.x - ex) <= 7.0f)
            return {BeatDragTarget::EndMarker, 0, sess.song_end_sec, 0};
        BarHit best{};
        float best_dx = 999.0f;
        const double t_center = x_to_time(p.x);
        const double t_rad    = 16.0 / static_cast<double>(px_per_s);
        auto it_db = std::lower_bound(grid.downbeats_sec.begin(), grid.downbeats_sec.end(), t_center - t_rad);
        for (; it_db != grid.downbeats_sec.end() && *it_db <= t_center + t_rad; ++it_db) {
            const size_t bi = static_cast<size_t>(std::distance(grid.downbeats_sec.begin(), it_db));
            const double bt = *it_db;
            const float dx  = std::abs(p.x - time_to_x(bt));
            size_t piv_idx  = 0;
            const bool is_p = is_bar_pivot(grid, bt, &piv_idx, 0.025);
            const float tol = in_ruler ? (is_p ? 11.0f : 9.0f) : (is_p ? 7.5f : 6.0f);
            if (dx <= tol && dx < best_dx) {
                best_dx = dx;
                best = {is_p ? BeatDragTarget::PivotMarker : BeatDragTarget::ShadowMarker, is_p ? piv_idx : bi, bt, static_cast<int>(bi + 1)};
            }
        }
        return best;
    };

    // Pre-register canvas hitbox? Wait: inspect mouse pos relative to canvas before drawing so hover highlights are immediate!
    const ImGuiIO& io = ImGui::GetIO();
    const ImVec2 mp   = io.MousePos;
    const bool mouse_in_canvas =
        !ImGui::IsPopupOpen("", ImGuiPopupFlags_AnyPopupId) &&
        mp.x >= r_min.x && mp.x <= w_max.x && mp.y >= r_min.y && mp.y <= w_max.y;
    const BarHit hov_pre =
        (!live_beat_scan && mouse_in_canvas && beat_drag_target_ == BeatDragTarget::None) ? hit_test(mp) : BarHit{};

    ImDrawList* dl = ImGui::GetWindowDrawList();
    dl->AddRectFilled(r_min, r_max, detail::to_u32(th.bg_ruler), 4.0f, ImDrawFlags_RoundCornersTop);
    dl->AddRectFilled(w_min, w_max, detail::to_u32(th.bg_canvas));
    dl->AddLine(ImVec2(r_min.x, r_max.y), ImVec2(r_max.x, r_max.y), detail::to_u32(th.border), 1.0f);

    dl->PushClipRect(r_min, w_max, true);

    if (grid.downbeats_sec.size() >= 2) {
        auto it_sh = std::lower_bound(grid.downbeats_sec.begin(), grid.downbeats_sec.end(), view_t0);
        size_t bar_i = static_cast<size_t>(std::distance(grid.downbeats_sec.begin(), it_sh));
        if (bar_i > 0) --bar_i;
        bar_i &= ~size_t(1);
        for (; bar_i + 1 < grid.downbeats_sec.size(); bar_i += 2) {
            const float bx0 = time_to_x(grid.downbeats_sec[bar_i]);
            if (bx0 > w_max.x) break;
            const float bx1 = time_to_x(grid.downbeats_sec[bar_i + 1]);
            if (bx1 < w_min.x) continue;
            dl->AddRectFilled(ImVec2(std::max(w_min.x, bx0), w_min.y),
                              ImVec2(std::min(w_max.x, bx1), w_max.y),
                              detail::to_u32(th.bg_canvas_alt, th.is_light ? 0.35f : 0.28f));
        }
    }

    if (live_beat_scan) {
        draw_waveform_envelope_progressive(
            dl, source_waveform_, &source_waveform_, w_min, w_max, view_t0, px_per_s,
            detail::to_u32(th.waveform_main, 0.96f),
            detail::to_u32(th.text_disabled, th.is_light ? 0.45f : 0.40f),
            live_beat_processed_ranges_);

        // Highlight the currently-scanning neural beat chunk with a glowing scanner band + sweep beam
        if (live_active_window_.second > live_active_window_.first + 0.01) {
            const float ax0 = std::max(w_min.x, time_to_x(live_active_window_.first));
            const float ax1 = std::min(w_max.x, time_to_x(live_active_window_.second));
            if (ax1 > ax0 + 2.0f) {
                dl->AddRectFilled(ImVec2(ax0, w_min.y), ImVec2(ax1, w_max.y),
                                  detail::to_u32(th.accent, th.is_light ? 0.14f : 0.18f));
                const float phase = static_cast<float>(std::fmod(ImGui::GetTime() * 0.85, 1.0));
                const float beam_x = ax0 + phase * (ax1 - ax0);
                const float bw     = std::min(48.0f, (ax1 - ax0) * 0.35f);
                dl->AddRectFilledMultiColor(
                    ImVec2(std::max(ax0, beam_x - bw), w_min.y),
                    ImVec2(beam_x, w_max.y),
                    detail::to_u32(th.accent, 0.0f), detail::to_u32(th.accent, 0.28f),
                    detail::to_u32(th.accent, 0.28f), detail::to_u32(th.accent, 0.0f));
                dl->AddLine(ImVec2(beam_x, w_min.y), ImVec2(beam_x, w_max.y), detail::to_u32(th.accent, 0.85f), 1.6f);
                dl->AddLine(ImVec2(ax0, w_min.y), ImVec2(ax0, w_max.y), detail::to_u32(th.accent, 0.72f), 1.5f);
                dl->AddLine(ImVec2(ax1, w_min.y), ImVec2(ax1, w_max.y), detail::to_u32(th.accent, 0.72f), 1.5f);
                if (ax1 - ax0 >= 76.0f) {
                    const ImVec2 pill0(ax0 + 6.0f, w_min.y + 6.0f);
                    const ImVec2 pill1(pill0.x + 68.0f, pill0.y + 18.0f);
                    dl->AddRectFilled(pill0, pill1, detail::to_u32(th.accent, 0.88f), 3.0f);
                    dl->AddText(ImVec2(pill0.x + 6.0f, pill0.y + 2.0f),
                                detail::to_u32(detail::contrast_ink(th.accent)), "SCANNING");
                }
            }
        }
    } else {
        draw_waveform_envelope(dl, source_waveform_, w_min, w_max, view_t0, px_per_s, detail::to_u32(th.waveform_main, 0.92f));
    }

    if (sx > w_min.x) {
        const ImVec2 tm(std::min(sx, w_max.x), w_max.y);
        dl->AddRectFilled(w_min, tm, detail::to_u32(th.trim_veil));
        draw_diagonal_hatch(dl, w_min, tm, detail::to_u32(th.trim_hatch), 12.0f);
    }
    if (ex < w_max.x) {
        const ImVec2 tm(std::max(ex, w_min.x), w_min.y);
        dl->AddRectFilled(tm, w_max, detail::to_u32(th.trim_veil));
        draw_diagonal_hatch(dl, tm, w_max, detail::to_u32(th.trim_hatch), 12.0f);
    }

    const float px_per_beat_s1 = px_per_s * static_cast<float>(60.0 / std::clamp(grid.median_bpm, 30.0, 300.0));
    if (px_per_beat_s1 >= 5.0f && !grid.beats_sec.empty()) {
        auto it_bt = std::lower_bound(grid.beats_sec.begin(), grid.beats_sec.end(), view_t0 - 0.1);
        for (; it_bt != grid.beats_sec.end() && *it_bt <= view_t1 + 0.1; ++it_bt) {
            const float x = time_to_x(*it_bt);
            dl->AddLine(ImVec2(x, r_max.y - 5.0f), ImVec2(x, r_max.y), detail::to_u32(th.grid_bar, 0.65f), 1.0f);
        }
    }

    // While Ctrl-dragging a pivot, render faint accent ticks for that pivot's own BPM snap grid
    if (!live_beat_scan && beat_drag_target_ == BeatDragTarget::PivotMarker && beat_drag_moved_ &&
        beat_drag_snap_kind_ == PivotDragSnapKind::BpmGrid &&
        beat_drag_index_ < beat_drag_before_.source_beat_grid.bar_pivots.size()) {
        const auto& orig_pv  = beat_drag_before_.source_beat_grid.bar_pivots[beat_drag_index_];
        const double beat_s  = 60.0 / std::clamp(orig_pv.bpm > 1.0 ? orig_pv.bpm : 120.0, 30.0, 300.0);
        const double step_b  = (snap_grid_div_ == SnapGridDiv::Bar)
                                   ? static_cast<double>(std::clamp(orig_pv.beats_per_bar, 1, 16))
                                   : ((snap_grid_div_ == SnapGridDiv::HalfBeat)
                                          ? 0.5
                                          : ((snap_grid_div_ == SnapGridDiv::QuarterBeat) ? 0.25 : 1.0));
        const double step_s  = beat_s * step_b;
        if (step_s * px_per_s >= 5.0) {
            const long long k0 = static_cast<long long>(std::floor((view_t0 - orig_pv.time_sec) / step_s));
            const long long k1 = static_cast<long long>(std::ceil((view_t1 - orig_pv.time_sec) / step_s));
            for (long long k = k0; k <= k1; ++k) {
                const double gt = orig_pv.time_sec + static_cast<double>(k) * step_s;
                if (gt < 0.0 || gt > src_dur) continue;
                const float gx = time_to_x(gt);
                const bool is_bar_step = (orig_pv.beats_per_bar > 0) &&
                                         (std::abs(std::fmod(static_cast<double>(k) * step_b,
                                                             static_cast<double>(orig_pv.beats_per_bar))) < 1e-3);
                dl->AddLine(ImVec2(gx, is_bar_step ? (r_max.y - 12.0f) : (r_max.y - 7.0f)),
                            ImVec2(gx, r_max.y),
                            detail::to_u32(th.accent, is_bar_step ? 0.85f : 0.48f),
                            is_bar_step ? 1.5f : 1.0f);
            }
        }
    }

    const ImVec4 gold_pivot = detail::legible_gold(th);
    float last_bar_lbl_x = -1e9f;
    if (!grid.downbeats_sec.empty()) {
        auto it_db = std::lower_bound(grid.downbeats_sec.begin(), grid.downbeats_sec.end(), view_t0 - 0.5);
        for (; it_db != grid.downbeats_sec.end() && *it_db <= view_t1 + 0.5; ++it_db) {
            const size_t bar_i = static_cast<size_t>(std::distance(grid.downbeats_sec.begin(), it_db));
            const double bt    = *it_db;
            const float x      = time_to_x(bt);
            size_t piv_idx     = 0;
            const bool is_piv  = is_bar_pivot(grid, bt, &piv_idx, 0.025);
            const bool is_sel  = is_piv && (static_cast<int>(piv_idx) == selected_pivot_index_);
            const bool is_drag_piv = is_piv && (beat_drag_target_ == BeatDragTarget::PivotMarker) &&
                                     (beat_drag_live_piv_idx_ == piv_idx);
            const bool is_hov  =
                (is_piv && ((hov_pre.target == BeatDragTarget::PivotMarker && hov_pre.index == piv_idx) || is_drag_piv)) ||
                (!is_piv && hov_pre.target == BeatDragTarget::ShadowMarker && hov_pre.index == bar_i);
            const float cy     = r_max.y - 11.0f;

            if (is_piv) {
                const auto& pv     = grid.bar_pivots[piv_idx];
                const bool merging = is_drag_piv && beat_drag_moved_ &&
                                     beat_drag_snap_kind_ == PivotDragSnapKind::OtherPivotMerge;
                const bool snapped = is_drag_piv && beat_drag_moved_ &&
                                     beat_drag_snap_kind_ != PivotDragSnapKind::None && !merging;
                const ImVec4 pv_v  = merging
                                         ? th.danger
                                         : ((is_sel || is_hov) ? detail::hover_shift(gold_pivot, th.is_light, is_hov ? 0.18f : 0.09f)
                                                               : gold_pivot);
                const ImU32 line_c = detail::to_u32(pv_v, 1.0f);
                if (is_hov) {
                    dl->AddLine(ImVec2(x, r_min.y + 18.0f), ImVec2(x, w_max.y),
                                detail::to_u32(pv_v, merging ? 0.42f : 0.30f), merging ? 9.0f : 7.0f);
                }
                dl->AddLine(ImVec2(x, r_min.y + 18.0f), ImVec2(x, w_max.y), line_c, is_hov ? 3.0f : (is_sel ? 2.4f : 1.8f));
                const float dx_c = std::max(r_min.x + 7.5f, x);
                const float rad  = is_hov ? 8.0f : 6.5f;
                if (merging) {
                    dl->AddCircle(ImVec2(dx_c, cy), rad + 4.5f, detail::to_u32(th.danger, 0.95f), 20, 2.2f);
                } else if (snapped) {
                    dl->AddCircle(ImVec2(dx_c, cy), rad + 3.5f, detail::to_u32(th.accent, 0.92f), 18, 2.0f);
                } else if (is_hov) {
                    dl->AddCircle(ImVec2(dx_c, cy), rad + 3.0f, detail::to_u32(th.text_primary, 0.80f), 16, 1.6f);
                }
                dl->AddQuadFilled(ImVec2(dx_c, cy - rad), ImVec2(dx_c + rad - 0.5f, cy),
                                  ImVec2(dx_c, cy + rad), ImVec2(dx_c - rad + 0.5f, cy), line_c);
                char p_lbl[64];
                if (merging) {
                    std::snprintf(p_lbl, sizeof(p_lbl), "%zu MERGE (%.1f %d/%d)", bar_i + 1, pv.bpm, pv.beats_per_bar, pv.beat_unit);
                } else {
                    std::snprintf(p_lbl, sizeof(p_lbl), "%zu (%.1f %d/%d)", bar_i + 1, pv.bpm, pv.beats_per_bar, pv.beat_unit);
                }
                dl->AddText(ImVec2(dx_c + rad + 4.0f, r_max.y - 19.0f), line_c, p_lbl);
                last_bar_lbl_x = dx_c + rad + 4.0f + ImGui::CalcTextSize(p_lbl).x + 8.0f;
            } else {
                const ImVec4 sh_v = is_hov ? detail::hover_shift(th.shadow_bar, th.is_light, 0.22f) : th.shadow_bar;
                if (is_hov) {
                    dl->AddLine(ImVec2(x, r_min.y + 20.0f), ImVec2(x, w_max.y), detail::to_u32(sh_v, 0.25f), 6.0f);
                }
                dl->AddLine(ImVec2(x, r_min.y + 20.0f), ImVec2(x, w_max.y), detail::to_u32(sh_v, is_hov ? 0.96f : 0.56f), is_hov ? 2.2f : 1.2f);
                const float cr = is_hov ? 5.8f : 4.0f;
                dl->AddCircleFilled(ImVec2(x, cy), cr, detail::to_u32(is_hov ? sh_v : th.bg_ruler));
                dl->AddCircle(ImVec2(x, cy), cr, detail::to_u32(is_hov ? th.text_primary : sh_v, 0.95f), 14, is_hov ? 1.8f : 1.4f);
                if (is_hov || x + cr + 3.0f >= last_bar_lbl_x) {
                    char b_lbl[24];
                    std::snprintf(b_lbl, sizeof(b_lbl), "%zu", bar_i + 1);
                    dl->AddText(ImVec2(x + cr + 3.0f, r_max.y - 18.0f), detail::to_u32(is_hov ? th.text_primary : th.text_secondary, 0.92f), b_lbl);
                    last_bar_lbl_x = x + cr + 3.0f + ImGui::CalcTextSize(b_lbl).x + 10.0f;
                }
            }
        }
    }

    auto draw_trim_flag = [&](float x, const char* lbl, ImVec4 col_v, bool align_left, bool is_hov) {
        const ImVec4 draw_v = is_hov ? detail::hover_shift(col_v, th.is_light, 0.14f) : col_v;
        const ImU32 col     = detail::to_u32(draw_v, 1.0f);
        if (is_hov) {
            dl->AddLine(ImVec2(x, r_min.y), ImVec2(x, w_max.y), detail::to_u32(draw_v, 0.30f), 7.5f);
        }
        dl->AddLine(ImVec2(x, r_min.y), ImVec2(x, w_max.y), col, is_hov ? 3.2f : 2.3f);
        const float fw = 48.0f, fh = 18.0f;
        const float fx0 = align_left ? x : (x - fw);
        dl->AddRectFilled(ImVec2(fx0, r_min.y + 1.0f), ImVec2(fx0 + fw, r_min.y + 1.0f + fh), col, 3.5f);
        if (is_hov) {
            dl->AddRect(ImVec2(fx0, r_min.y + 1.0f), ImVec2(fx0 + fw, r_min.y + 1.0f + fh),
                        detail::to_u32(th.text_primary, 0.95f), 3.5f, 1.6f);
        }
        const ImVec2 ts = ImGui::CalcTextSize(lbl);
        dl->AddText(ImVec2(fx0 + (fw - ts.x) * 0.5f, r_min.y + 1.0f + (fh - ts.y) * 0.5f),
                    detail::to_u32(detail::contrast_ink(draw_v)), lbl);
    };
    const bool hov_start = (hov_pre.target == BeatDragTarget::StartMarker || beat_drag_target_ == BeatDragTarget::StartMarker);
    const bool hov_end   = (hov_pre.target == BeatDragTarget::EndMarker || beat_drag_target_ == BeatDragTarget::EndMarker);
    draw_trim_flag(sx, "START", th.cta_green, true, hov_start);
    draw_trim_flag(ex, "END", th.danger, false, hov_end);

    if (!live_beat_scan) {
        const float play_x = time_to_x(play_s);
        dl->AddLine(ImVec2(play_x, r_min.y), ImVec2(play_x, w_max.y), detail::to_u32(th.playhead, 0.95f), 1.9f);
        dl->AddTriangleFilled(ImVec2(play_x - 5.5f, r_max.y - 8.5f), ImVec2(play_x + 5.5f, r_max.y - 8.5f),
                              ImVec2(play_x, r_max.y + 1.0f), detail::to_u32(th.playhead, 1.0f));
    }

    dl->PopClipRect();
    dl->AddRect(r_min, w_max, detail::to_u32(th.border), 4.0f);

    ImGui::SetCursorScreenPos(r_min);
    ImGui::InvisibleButton("##beat_canvas_hit", ImVec2(canvas_w, ruler_h + wave_h),
                           ImGuiButtonFlags_MouseButtonLeft | ImGuiButtonFlags_MouseButtonRight | ImGuiButtonFlags_MouseButtonMiddle);
    const bool hovered = ImGui::IsItemHovered();

    if (hovered) {
        if (std::abs(io.MouseWheel) > 0.0f) {
            const double anchor_t = x_to_time(mp.x);
            const float new_px    = std::clamp(beat_view_px_per_sec_ * std::pow(1.18f, io.MouseWheel), 3.0f, 600.0f);
            beat_view_px_per_sec_ = new_px;
            const float new_max   = std::max(0.0f, static_cast<float>(src_dur) - (canvas_w / new_px) * 0.98f);
            beat_view_scroll_s_   = std::clamp(static_cast<float>(anchor_t - static_cast<double>(mp.x - r_min.x) / new_px), 0.0f, new_max);
        }
        if (std::abs(io.MouseWheelH) > 0.0f) {
            beat_view_scroll_s_ = std::clamp(beat_view_scroll_s_ + io.MouseWheelH * (95.0f / px_per_s), 0.0f, max_scroll);
        }
    }

    if (hovered && beat_drag_target_ == BeatDragTarget::None) {
        if (ImGui::IsMouseDragging(ImGuiMouseButton_Middle)) {
            beat_view_scroll_s_ = std::clamp(beat_view_scroll_s_ - io.MouseDelta.x / px_per_s, 0.0f, max_scroll);
        }
        if (!live_beat_scan) {
        const BarHit& hov = hov_pre;
        if (hov.target != BeatDragTarget::None) {
            ImGui::SetMouseCursor(ImGuiMouseCursor_ResizeEW);
            if (hov.target == BeatDragTarget::StartMarker) {
                ImGui::SetTooltip("START Trim Marker — drag to trim intro (Hold Alt to bypass Snap)");
            } else if (hov.target == BeatDragTarget::EndMarker) {
                ImGui::SetTooltip("END Trim Marker — drag to trim outro (Hold Alt to bypass Snap)");
            } else if (hov.target == BeatDragTarget::PivotMarker && hov.index < grid.bar_pivots.size()) {
                const auto& pv = grid.bar_pivots[hov.index];
                ImGui::SetTooltip("Bar %d Pivot (%.2f BPM, %d/%d)\nDrag to move & snap (drop on another pivot to merge) | Ctrl+Drag = BPM grid | Right-click = menu / cancel drag",
                                  hov.bar_num, pv.bpm, pv.beats_per_bar, pv.beat_unit);
            } else if (hov.target == BeatDragTarget::ShadowMarker) {
                ImGui::SetTooltip("Shadow Bar %d — drag to fine-tune Pivot BPM (Right-click while dragging cancels) | Double-click to promote to Pivot", hov.bar_num);
            }
        }

        if (ImGui::IsMouseClicked(ImGuiMouseButton_Right)) {
            beat_ctx_time_s_        = std::clamp(x_to_time(mp.x), 0.0, src_dur);
            beat_ctx_pivot_idx_     = (hov.target == BeatDragTarget::PivotMarker) ? static_cast<int>(hov.index) : -1;
            beat_ctx_shadow_time_s_ = (hov.target == BeatDragTarget::ShadowMarker) ? hov.time_sec : -1.0;
            beat_ctx_bar_num_       = hov.bar_num;
            if (beat_ctx_pivot_idx_ >= 0) selected_pivot_index_ = beat_ctx_pivot_idx_;
            ImGui::OpenPopup("##BeatMarkerCtx");
        } else if (ImGui::IsMouseDoubleClicked(ImGuiMouseButton_Left) && hov.target == BeatDragTarget::ShadowMarker) {
            const auto before = capture_beat_snapshot();
            selected_pivot_index_ = static_cast<int>(add_or_promote_bar_pivot(grid, hov.time_sec, src_dur, sess.dynamic_tempo));
            notify_grid_edited();
            record_beat_edit("Convert Shadow to Pivot", before);
        } else if (ImGui::IsMouseClicked(ImGuiMouseButton_Left)) {
            if (hov.target == BeatDragTarget::StartMarker || hov.target == BeatDragTarget::EndMarker) {
                beat_drag_target_       = hov.target;
                beat_drag_orig_sel_piv_ = selected_pivot_index_;
                beat_drag_snap_kind_    = PivotDragSnapKind::None;
                beat_drag_merged_orig_  = -1;
                beat_drag_start_mx_     = mp.x;
                beat_drag_orig_time_    = hov.time_sec;
                beat_drag_moved_        = false;
                beat_drag_before_       = capture_beat_snapshot();
            } else if (hov.target == BeatDragTarget::PivotMarker) {
                beat_drag_target_       = BeatDragTarget::PivotMarker;
                beat_drag_index_        = hov.index;
                beat_drag_live_piv_idx_ = hov.index;
                beat_drag_orig_sel_piv_ = selected_pivot_index_;
                beat_drag_snap_kind_    = PivotDragSnapKind::None;
                beat_drag_merged_orig_  = -1;
                beat_drag_start_mx_     = mp.x;
                beat_drag_orig_time_    = hov.time_sec;
                beat_drag_moved_        = false;
                selected_pivot_index_   = static_cast<int>(hov.index);
                beat_drag_before_       = capture_beat_snapshot();
            } else if (hov.target == BeatDragTarget::ShadowMarker) {
                size_t owner_pi = 0; int bar_k = 0;
                if (find_shadow_owner_pivot(grid, hov.time_sec, owner_pi, bar_k)) {
                    beat_drag_before_       = capture_beat_snapshot();
                    beat_drag_target_       = BeatDragTarget::ShadowMarker;
                    beat_drag_index_        = owner_pi;
                    beat_drag_orig_sel_piv_ = selected_pivot_index_;
                    beat_drag_snap_kind_    = PivotDragSnapKind::None;
                    beat_drag_merged_orig_  = -1;
                    shadow_drag_bar_offset_ = bar_k;
                    beat_drag_start_mx_     = mp.x;
                    beat_drag_orig_time_    = hov.time_sec;
                    beat_drag_moved_        = false;
                    selected_pivot_index_   = static_cast<int>(owner_pi);
                }
            } else {
                audio_.seek_seconds(std::clamp(x_to_time(mp.x), 0.0, src_dur));
            }
        }
        } // !live_beat_scan
    }

    if (ImGui::BeginPopup("##BeatMarkerCtx")) {
        if (beat_ctx_pivot_idx_ >= 0 && beat_ctx_pivot_idx_ < static_cast<int>(grid.bar_pivots.size())) {
            if (ImGui::MenuItem("Auto-Align to Transients", nullptr, false, !sess.source_audio.empty())) {
                const auto before = capture_beat_snapshot();
                const auto ares   = auto_align_pivot_to_transients(
                    grid, static_cast<size_t>(beat_ctx_pivot_idx_), sess.source_audio,
                    sess.song_start_sec, sess.song_end_sec, sess.dynamic_tempo);
                if (ares.applied) {
                    notify_grid_edited();
                    record_beat_edit("Auto-Align Pivot to Transients", before);
                    char msg[192];
                    std::snprintf(msg, sizeof(msg),
                                  "Auto-aligned P%d: %+.1f ms, %.2f -> %.2f BPM (%d/%d bars on beat edges).",
                                  beat_ctx_pivot_idx_ + 1,
                                  (ares.new_time_sec - ares.old_time_sec) * 1000.0,
                                  ares.old_bpm, ares.new_bpm,
                                  ares.bars_aligned, ares.bars_checked);
                    status_msg_ = msg;
                } else {
                    char msg[160];
                    std::snprintf(msg, sizeof(msg),
                                  "Pivot P%d is already locked onto beat edges (%d/%d bars aligned).",
                                  beat_ctx_pivot_idx_ + 1, ares.bars_aligned, ares.bars_checked);
                    status_msg_ = msg;
                }
            }
            if (ImGui::IsItemHovered(ImGuiHoveredFlags_AllowWhenDisabled)) {
                ImGui::SetTooltip("Fine-tune this pivot's offset & BPM so its bar and beat markers land on acoustic beat transients");
            }
            if (ImGui::MenuItem("Remove Pivot", "Del", false, grid.bar_pivots.size() > 1)) {
                const auto before = capture_beat_snapshot();
                if (remove_bar_pivot(grid, static_cast<size_t>(beat_ctx_pivot_idx_), src_dur, sess.dynamic_tempo)) {
                    selected_pivot_index_ = std::max(0, beat_ctx_pivot_idx_ - 1);
                    notify_grid_edited();
                    record_beat_edit("Remove Bar Pivot", before);
                }
            }
        } else if (beat_ctx_shadow_time_s_ >= 0.0) {
            if (ImGui::MenuItem("Convert Shadow to Pivot")) {
                const auto before = capture_beat_snapshot();
                selected_pivot_index_ = static_cast<int>(add_or_promote_bar_pivot(grid, beat_ctx_shadow_time_s_, src_dur, sess.dynamic_tempo));
                notify_grid_edited();
                record_beat_edit("Convert Shadow to Pivot", before);
            }
        } else if (ImGui::MenuItem("Add Pivot Here")) {
            const auto before = capture_beat_snapshot();
            selected_pivot_index_ = static_cast<int>(add_or_promote_bar_pivot(grid, beat_ctx_time_s_, src_dur, sess.dynamic_tempo));
            notify_grid_edited();
            record_beat_edit("Add Bar Pivot", before);
        }
        ImGui::Separator();
        if (ImGui::MenuItem("Set START Here")) {
            const auto before   = capture_beat_snapshot();
            sess.song_start_sec = std::clamp(snap_time_to_grid(beat_ctx_time_s_, grid, src_dur, io.KeyAlt),
                                             0.0, std::max(0.0, sess.song_end_sec - 0.5));
            notify_grid_edited();
            record_beat_edit("Set START Marker", before);
        }
        if (ImGui::MenuItem("Set END Here")) {
            const auto before = capture_beat_snapshot();
            sess.song_end_sec = std::clamp(snap_time_to_grid(beat_ctx_time_s_, grid, src_dur, io.KeyAlt),
                                           std::min(src_dur, sess.song_start_sec + 0.5), src_dur);
            notify_grid_edited();
            record_beat_edit("Set END Marker", before);
        }
        ImGui::EndPopup();
    }

    // Pure delta-based drag with 3px deadzone — single clicking NEVER moves a marker!
    // Right-click or Escape cancels any active marker drag cleanly.
    if (beat_drag_target_ != BeatDragTarget::None &&
        (ImGui::IsKeyPressed(ImGuiKey_Escape) || ImGui::IsMouseClicked(ImGuiMouseButton_Right))) {
        sess.source_beat_grid = beat_drag_before_.source_beat_grid;
        sess.song_start_sec   = beat_drag_before_.song_start_sec;
        sess.song_end_sec     = beat_drag_before_.song_end_sec;
        selected_pivot_index_ = std::clamp(
            beat_drag_orig_sel_piv_, 0,
            std::max(0, static_cast<int>(sess.source_beat_grid.bar_pivots.size()) - 1));
        notify_grid_edited();
        beat_drag_target_      = BeatDragTarget::None;
        beat_drag_moved_       = false;
        beat_drag_snap_kind_   = PivotDragSnapKind::None;
        beat_drag_merged_orig_ = -1;
        status_msg_            = "Cancelled beat marker drag.";
    } else if (beat_drag_target_ != BeatDragTarget::None && ImGui::IsMouseDown(ImGuiMouseButton_Left)) {
        ImGui::SetMouseCursor(ImGuiMouseCursor_ResizeEW);
        const float dx_px = mp.x - beat_drag_start_mx_;
        if (!beat_drag_moved_ && std::abs(dx_px) >= 3.0f) {
            beat_drag_moved_ = true;
        }
        if (beat_drag_moved_) {
            const double raw_t = std::clamp(beat_drag_orig_time_ + static_cast<double>(dx_px) / px_per_s, 0.0, src_dur);
            if (beat_drag_target_ == BeatDragTarget::StartMarker) {
                const double st = snap_time_to_grid(raw_t, grid, src_dur, io.KeyAlt);
                sess.song_start_sec = std::clamp(st, 0.0, std::max(0.0, sess.song_end_sec - 0.5));
                notify_grid_edited();
                char cb[24]; format_short_clock(sess.song_start_sec, cb, sizeof(cb));
                ImGui::SetTooltip("START: %s  |  Right-click / Esc cancels", cb);
            } else if (beat_drag_target_ == BeatDragTarget::EndMarker) {
                const double et = snap_time_to_grid(raw_t, grid, src_dur, io.KeyAlt);
                sess.song_end_sec = std::clamp(et, std::min(src_dur, sess.song_start_sec + 0.5), src_dur);
                notify_grid_edited();
                char cb[24]; format_short_clock(sess.song_end_sec, cb, sizeof(cb));
                ImGui::SetTooltip("END: %s  |  Right-click / Esc cancels", cb);
            } else if (beat_drag_target_ == BeatDragTarget::PivotMarker) {
                const auto& orig_bg = beat_drag_before_.source_beat_grid;
                const int orig_bpb  = (beat_drag_index_ < orig_bg.bar_pivots.size())
                                          ? std::clamp(orig_bg.bar_pivots[beat_drag_index_].beats_per_bar, 1, 16)
                                          : std::clamp(grid.beats_per_bar, 1, 16);
                const double step_beats = (snap_grid_div_ == SnapGridDiv::Bar)
                                              ? static_cast<double>(orig_bpb)
                                              : ((snap_grid_div_ == SnapGridDiv::HalfBeat)
                                                     ? 0.5
                                                     : ((snap_grid_div_ == SnapGridDiv::QuarterBeat) ? 0.25 : 1.0));
                const double pivot_snap_tol  = std::min(13.0 / static_cast<double>(px_per_s), 0.35);
                const double marker_snap_tol = std::min(10.0 / static_cast<double>(px_per_s), 0.25);

                const PivotDragResult dres = preview_drag_bar_pivot(
                    orig_bg, beat_drag_index_, raw_t, src_dur,
                    sess.song_start_sec, sess.song_end_sec,
                    pivot_snap_tol, marker_snap_tol,
                    io.KeyCtrl, step_beats,
                    grid, sess.dynamic_tempo);
                beat_drag_live_piv_idx_ = dres.new_pivot_index;
                beat_drag_snap_kind_    = dres.snap_kind;
                beat_drag_merged_orig_  = dres.merged_orig_index;
                selected_pivot_index_   = static_cast<int>(dres.new_pivot_index);
                notify_grid_edited();

                char cb[24];
                format_short_clock(dres.applied_time_sec, cb, sizeof(cb));
                if (dres.snap_kind == PivotDragSnapKind::OtherPivotMerge) {
                    ImGui::SetTooltip("Pivot P%zu -> Merge onto P%d (%s) — deletes P%d  |  Right-click / Esc cancels",
                                      beat_drag_index_ + 1, dres.merged_orig_index + 1, cb, dres.merged_orig_index + 1);
                } else if (dres.snap_kind == PivotDragSnapKind::BpmGrid) {
                    const char* unit = (snap_grid_div_ == SnapGridDiv::Bar) ? "bar(s)" : "beat(s)";
                    const double disp_off = (snap_grid_div_ == SnapGridDiv::Bar)
                                                ? dres.grid_step_offset
                                                : (dres.grid_step_offset * step_beats);
                    ImGui::SetTooltip("Pivot P%zu: %s  [Ctrl: BPM Grid %+.2g %s]  |  Right-click / Esc cancels",
                                      beat_drag_index_ + 1, cb, disp_off, unit);
                } else if (dres.snap_kind == PivotDragSnapKind::StartMarker) {
                    ImGui::SetTooltip("Pivot P%zu: %s  [Snapped to START]  |  Right-click / Esc cancels",
                                      beat_drag_index_ + 1, cb);
                } else if (dres.snap_kind == PivotDragSnapKind::EndMarker) {
                    ImGui::SetTooltip("Pivot P%zu: %s  [Snapped to END]  |  Right-click / Esc cancels",
                                      beat_drag_index_ + 1, cb);
                } else if (dres.snap_kind == PivotDragSnapKind::ShadowBar) {
                    ImGui::SetTooltip("Pivot P%zu: %s  [Snapped to Bar %d]  |  Right-click / Esc cancels",
                                      beat_drag_index_ + 1, cb, dres.snapped_bar_num);
                } else {
                    ImGui::SetTooltip("Pivot P%zu: %s (%+.3fs)  |  Ctrl = BPM grid | Right-click / Esc cancels",
                                      beat_drag_index_ + 1, cb, dres.applied_time_sec - beat_drag_orig_time_);
                }
            } else if (beat_drag_target_ == BeatDragTarget::ShadowMarker) {
                adjust_pivot_bpm_from_shadow(grid, beat_drag_index_, shadow_drag_bar_offset_, raw_t, src_dur, sess.dynamic_tempo);
                notify_grid_edited();
                if (beat_drag_index_ < grid.bar_pivots.size()) {
                    ImGui::SetTooltip("Pivot P%zu BPM: %.2f  |  Right-click / Esc cancels",
                                      beat_drag_index_ + 1, grid.bar_pivots[beat_drag_index_].bpm);
                }
            }
        }
    } else if (beat_drag_target_ != BeatDragTarget::None) {
        if (beat_drag_moved_) {
            const bool merged = (beat_drag_target_ == BeatDragTarget::PivotMarker &&
                                 beat_drag_snap_kind_ == PivotDragSnapKind::OtherPivotMerge);
            record_beat_edit(merged ? "Merge Bar Pivot" : "Edit Beat Grid", beat_drag_before_);
            if (merged) {
                status_msg_ = "Merged pivot onto P" + std::to_string(beat_drag_merged_orig_ + 1) +
                              " (deleted non-dragged pivot; Ctrl+Z to undo).";
            }
        }
        beat_drag_target_      = BeatDragTarget::None;
        beat_drag_moved_       = false;
        beat_drag_snap_kind_   = PivotDragSnapKind::None;
        beat_drag_merged_orig_ = -1;
    }

    ImGui::SetCursorScreenPos(ImVec2(origin.x, w_max.y + 4.0f));
    if (max_scroll > 0.01f) {
        ImGui::PushStyleVar(ImGuiStyleVar_FramePadding, ImVec2(4.0f, 1.5f));
        ImGui::SetNextItemWidth(canvas_w);
        ImGui::SliderFloat("##beat_scroll", &beat_view_scroll_s_, 0.0f, max_scroll, "");
        ImGui::PopStyleVar();
    }
    if (live_beat_scan) {
        ImGui::TextColored(th.accent, "Live beat analysis running — processed sections light up as BPM pivots & bar markers lock in (wheel zooms, Esc cancels)");
    } else {
        ImGui::TextDisabled("Gold = Pivot (drag to snap/merge, Ctrl+Drag = BPM grid) | Blue = Shadow (drag to tune BPM) | Right-click / Esc cancels drag");
    }
    ImGui::EndChild();
}

// ============================================================================
// Stage 2: Full-Height Stem Mixer, Chords & Guitar Capo Timeline + Export Modal
// ============================================================================
void WorkstationUI::render_studio_stage() {
    auto& sess      = project_.session;
    const auto& th  = current_daw_theme();
    const double dur = std::max(0.5, sess.active_duration_sec());
    const bool live_sep_all = is_busy() && (active_job_kind_ == ActiveJobKind::SeparateStems);
    const bool live_sep_one = is_busy() && (active_job_kind_ == ActiveJobKind::ExtractSingleStem ||
                                            active_job_kind_ == ActiveJobKind::DereverbVocals);

    // 1. Studio Action Strip (Seek vs Duck Paint, Duck dB/Fade, Tempo Warp live apply, Quick Karaoke, Rack toggle)
    constexpr float kStBarH  = 38.0f;
    constexpr float kStCtrlH = 24.0f;
    const float st_pad_y     = (kStBarH - kStCtrlH) * 0.5f; // Exact 7.0f top & bottom
    const float st_fp_y      = std::max(2.0f, std::floor((kStCtrlH - ImGui::GetFontSize()) * 0.5f));
    ImGui::PushStyleColor(ImGuiCol_ChildBg, th.bg_panel);
    ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding, ImVec2(8.0f, st_pad_y));
    ImGui::PushStyleVar(ImGuiStyleVar_FramePadding, ImVec2(6.0f, st_fp_y));
    ImGui::BeginChild("##StudioTools", ImVec2(0.0f, kStBarH), ImGuiChildFlags_Borders, kFixedPanelFlags);

    ImGui::BeginDisabled(live_sep_all);
    ImGui::BeginDisabled(!history_.can_undo());
    if (ui_icons::icon_button("##st_undo", Icon::Undo, "Undo (Ctrl+Z)", false, th.accent, ImVec2(kStCtrlH, kStCtrlH))) {
        if (history_.undo(sess)) apply_undo_redo_sync();
    }
    ImGui::EndDisabled();
    ImGui::SameLine(0.0f, 2.0f);
    ImGui::BeginDisabled(!history_.can_redo());
    if (ui_icons::icon_button("##st_redo", Icon::Redo, "Redo (Ctrl+Shift+Z)", false, th.accent, ImVec2(kStCtrlH, kStCtrlH))) {
        if (history_.redo(sess)) apply_undo_redo_sync();
    }
    ImGui::EndDisabled();

    ImGui::SameLine(0.0f, 10.0f);
    const bool is_seek = (timeline_tool_ == TimelineTool::Seek);
    if (ui_icons::icon_button("##t_seek", Icon::Cursor, "Seek & Select Tool", is_seek, th.accent, ImVec2(26.0f, kStCtrlH))) {
        timeline_tool_ = TimelineTool::Seek;
    }
    ImGui::SameLine(0.0f, 2.0f);
    if (ui_icons::icon_button("##t_duck", Icon::Scissors, "Paint Duck / Mute Regions on Waveforms", !is_seek, th.danger, ImVec2(26.0f, kStCtrlH))) {
        timeline_tool_ = TimelineTool::Duck;
    }
    if (!is_seek) {
        ImGui::SameLine(0.0f, 6.0f);
        ImGui::SetNextItemWidth(76.0f);
        ImGui::DragFloat("##duck_db", &duck_paint_gain_db_, 1.0f, -96.0f, 0.0f,
                         duck_paint_gain_db_ <= -90.0f ? "Mute" : "%.0f dB");
        if (ImGui::IsItemHovered()) ImGui::SetTooltip("Target attenuation for painted Duck regions (-96 = full mute, -18 = vocal guide)");
        ImGui::SameLine(0.0f, 4.0f);
        ImGui::SetNextItemWidth(62.0f);
        ImGui::DragFloat("##duck_fade", &duck_paint_fade_ms_, 1.0f, 5.0f, 250.0f, "%.0fms");
        if (ImGui::IsItemHovered()) ImGui::SetTooltip("Crossfade ramp at Duck region edges");
    }

    // One-click Karaoke & Reset Mix pills
    daw_widgets::toolbar_divider(kStCtrlH, 6.0f);
    const bool vocals_muted = sess.track_mixer[static_cast<size_t>(StemKind::Vocals)].mute;
    if (daw_widgets::styled_button("Karaoke", ImVec2(66.0f, kStCtrlH), th.accent, vocals_muted)) {
        sess.track_mixer[static_cast<size_t>(StemKind::Vocals)].mute = !vocals_muted;
        audio_.sync_track_mixers(sess.track_mixer);
    }
    if (ImGui::IsItemHovered()) ImGui::SetTooltip("Quick-toggle Vocal mute for instant Karaoke");

    // Non-destructive Meta Stem Fission De-Reverb Vocals button / Dry-Wet A/B toggle
    ImGui::SameLine(0.0f, 6.0f);
    if (!fission_avail_probed_) refresh_fission_model_availability();
    const bool has_vox_audio = !sess.stems_audio[static_cast<size_t>(StemKind::Vocals)].empty() &&
                               sess.stem_rms_db[static_cast<size_t>(StemKind::Vocals)] > -65.0f;
    if (sess.has_dereverb_vocals()) {
        const bool dry_on = sess.vocals_dereverbed;
        if (daw_widgets::styled_button("Dry Vox", ImVec2(66.0f, kStCtrlH), th.cta_green, dry_on)) {
            toggle_vocals_dereverb_ab();
        }
        if (ImGui::IsItemHovered()) {
            ImGui::SetTooltip("Stem Fission De-Reverb: %s active\nClick to toggle Dry Booth vs Original Wet Vocals instantaneously",
                              dry_on ? "Dry Vocals" : "Original Wet Vocals");
        }
    } else {
        ImGui::BeginDisabled(is_busy() || !has_vox_audio);
        if (daw_widgets::styled_button("De-Reverb", ImVec2(76.0f, kStCtrlH), th.accent, false)) {
            if (fission_dereverb_installed_) start_dereverb_vocals_async();
            else start_download_models_subset_async("fission_dereverb");
        }
        ImGui::EndDisabled();
        if (ImGui::IsItemHovered(ImGuiHoveredFlags_AllowWhenDisabled)) {
            if (!has_vox_audio) {
                ImGui::SetTooltip("De-Reverb Vocals requires an extracted Vocals stem");
            } else if (fission_dereverb_installed_) {
                ImGui::SetTooltip("Remove room reverb & echoes from Vocals using Meta Stem Fission dereverb-v1-Large (Q8_0).\nNon-destructive: keeps original wet vocals for instant Dry/Wet A/B toggle.");
            } else {
                ImGui::SetTooltip("Install Meta Stem Fission dereverb-v1-Large (Q8_0, ~934 MB) to remove vocal room reverb");
            }
        }
    }

    // Live Tempo Straighten Warp toggle
    ImGui::SameLine(0.0f, 8.0f);
    ImGui::BeginDisabled(is_busy());
    bool warp_en = sess.tempo_warp.enabled;
    if (ImGui::Checkbox("Warp", &warp_en)) {
        start_tempo_warp_async(warp_en, sess.tempo_warp.target_bpm > 1.0 ? sess.tempo_warp.target_bpm : sess.beat_grid.median_bpm);
    }
    if (sess.tempo_warp.enabled) {
        ImGui::SameLine(0.0f, 4.0f);
        if (!warp_bpm_editing_) {
            warp_bpm_draft_ = static_cast<float>(sess.tempo_warp.target_bpm);
        }
        ImGui::SetNextItemWidth(70.0f);
        if (ImGui::DragFloat("##st_wbpm", &warp_bpm_draft_, 0.25f, 40.0f, 240.0f, "%.1f")) {
            warp_bpm_editing_ = true;
        }
        if (ImGui::IsItemHovered()) {
            ImGui::SetTooltip("Target Warp BPM (release or press Enter to re-warp all stems)");
        }
        if (ImGui::IsItemDeactivatedAfterEdit()) {
            warp_bpm_editing_ = false;
            start_tempo_warp_async(true, static_cast<double>(warp_bpm_draft_));
        } else if (!ImGui::IsItemActive()) {
            warp_bpm_editing_ = false;
        }
    } else {
        warp_bpm_editing_ = false;
    }
    ImGui::EndDisabled(); // is_busy
    ImGui::EndDisabled(); // live_sep_all

    // Right-aligned Show Silent/Skipped Stems & Export Modal trigger (exact measured right edge!)
    const auto& st_style = ImGui::GetStyle();
    const float all_cb_w = ImGui::GetFrameHeight() + st_style.ItemInnerSpacing.x + ImGui::CalcTextSize("All Stems").x;
    const float exp_bt_w = 96.0f;
    const float rx       = ImGui::GetWindowWidth() - (all_cb_w + 8.0f + exp_bt_w + 8.0f);
    if (rx > ImGui::GetCursorPosX() + 6.0f) ImGui::SameLine(rx);
    else ImGui::SameLine(0.0f, 8.0f);

    ImGui::Checkbox("All Stems", &project_.ui.show_silent_stems);
    if (ImGui::IsItemHovered()) ImGui::SetTooltip("Show silent and skipped stems (click Extract on skipped tracks)");
    ImGui::SameLine(0.0f, 8.0f);
    ImGui::BeginDisabled(live_sep_all);
    if (ui_icons::icon_text_button("##studio_export_btn", Icon::ExportMidi, "Export...",
                                   "Export Mixdown, Loop, Individual Stems, or Chord Chart (Ctrl+E)",
                                   true, th.cta_green, kStCtrlH, exp_bt_w)) {
        open_export_modal();
    }
    ImGui::EndDisabled();

    ImGui::EndChild();
    ImGui::PopStyleVar(2);
    ImGui::PopStyleColor();

    // Give Stem Tracks + Chords + Guitar Capo 100% of available vertical workspace (zero overflow!)
    const float total_h   = ImGui::GetContentRegionAvail().y;
    const float item_sp_y = ImGui::GetStyle().ItemSpacing.y;
    const float tracks_h  = std::max(120.0f, total_h);

    // 2. Stem Tracks Timeline & Mixer Strip
    ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding, ImVec2(6.0f, 6.0f));
    ImGui::BeginChild("##StemTracksArea", ImVec2(0.0f, tracks_h), ImGuiChildFlags_Borders, kFixedPanelFlags);

    const float header_w   = kStudioHeaderW;
    const ImVec2 area_av   = ImGui::GetContentRegionAvail();
    const float avail_w    = area_av.x;
    const float sb_gutter  = ImGui::GetStyle().ScrollbarSize + 2.0f;
    const float wave_w     = std::max(160.0f, avail_w - header_w - sb_gutter);
    const float min_fit_px = std::clamp(wave_w / static_cast<float>(dur), 3.0f, 200.0f);
    if (need_zoom_to_fit_) {
        if (live_sep_all) {
            // Fit entire trimmed song during live stem separation so all tracks + chords visibly fill left-to-right!
            project_.ui.timeline_px_per_sec = min_fit_px;
        } else {
            project_.ui.timeline_px_per_sec = std::max(min_fit_px, 60.0f);
            if (dur * project_.ui.timeline_px_per_sec <= wave_w * 1.15f) project_.ui.timeline_px_per_sec = min_fit_px;
        }
        timeline_scroll_s_ = 0.0f;
        need_zoom_to_fit_  = false;
    }

    const float px_per_s   = std::clamp(project_.ui.timeline_px_per_sec, 3.0f, 600.0f);
    const double play_s    = audio_.position_seconds();
    // Freeze Follow Playhead while any interactive drag is active so timeline never jumps under mouse!
    if (snap_scroll_to_playhead_) {
        const float px = static_cast<float>(play_s - timeline_scroll_s_) * px_per_s;
        if (px < wave_w * 0.05f || px > wave_w * 0.92f) {
            timeline_scroll_s_ = static_cast<float>(std::max(0.0, play_s - (wave_w * 0.20f) / px_per_s));
        }
    } else if (follow_playhead_ && audio_.is_playing() && !is_any_timeline_drag_active()) {
        const float px = static_cast<float>(play_s - timeline_scroll_s_) * px_per_s;
        if (px > wave_w * 0.80f || px < wave_w * 0.04f) {
            timeline_scroll_s_ = static_cast<float>(std::max(0.0, play_s - (wave_w * 0.16f) / px_per_s));
        }
    }

    const float max_scroll = std::max(0.0f, static_cast<float>(dur) - (wave_w / px_per_s) * 0.98f);
    timeline_scroll_s_     = std::clamp(timeline_scroll_s_, 0.0f, max_scroll);
    const double view_t0   = timeline_scroll_s_;
    const double view_t1   = view_t0 + wave_w / px_per_s;

    const ImVec2 area_p0   = ImGui::GetCursorScreenPos();
    const float ruler_h    = 28.0f;
    const ImVec2 r_min(area_p0.x + header_w, area_p0.y);
    const ImVec2 r_max(r_min.x + wave_w, r_min.y + ruler_h);
    last_timeline_w_       = wave_w;

    auto time_to_x = [&](double t) -> float { return r_min.x + static_cast<float>(t - view_t0) * px_per_s; };
    auto x_to_time = [&](float x) -> double { return view_t0 + static_cast<double>(x - r_min.x) / px_per_s; };

    const ImGuiIO& io = ImGui::GetIO();
    const ImVec2 mp   = io.MousePos;
    const bool no_pop = !ImGui::IsPopupOpen("", ImGuiPopupFlags_AnyPopupId);

    const float lx0 = time_to_x(project_.ui.loop_start_sec);
    const float lx1 = time_to_x(project_.ui.loop_end_sec);
    const bool in_ruler_pre = no_pop && mp.x >= r_min.x && mp.x <= r_max.x && mp.y >= r_min.y && mp.y <= r_max.y;
    const bool hov_l_start  = (loop_drag_target_ == LoopDragTarget::LoopStart) ||
                              (in_ruler_pre && loop_drag_target_ == LoopDragTarget::None && std::abs(mp.x - lx0) <= 9.0f);
    const bool hov_l_end    = (loop_drag_target_ == LoopDragTarget::LoopEnd) ||
                              (in_ruler_pre && loop_drag_target_ == LoopDragTarget::None && !hov_l_start && std::abs(mp.x - lx1) <= 9.0f);
    const bool hov_l_bar    = (loop_drag_target_ == LoopDragTarget::LoopMove) ||
                              (in_ruler_pre && loop_drag_target_ == LoopDragTarget::None && !hov_l_start && !hov_l_end &&
                               mp.y <= r_min.y + 12.0f && mp.x > lx0 + 9.0f && mp.x < lx1 - 9.0f);

    ImDrawList* dl = ImGui::GetWindowDrawList();
    dl->AddRectFilled(area_p0, ImVec2(r_min.x - 2.0f, r_max.y), detail::to_u32(th.bg_ruler));
    dl->AddText(ImVec2(area_p0.x + 8.0f, area_p0.y + 6.0f), detail::to_u32(th.text_primary), "STEM MIXER");
    const char* mix_hint = "M/S · Gain · Pan · EQ";
    const float mh_w     = ImGui::CalcTextSize(mix_hint).x;
    dl->AddText(ImVec2(r_min.x - mh_w - 8.0f, area_p0.y + 6.0f), detail::to_u32(th.text_disabled), mix_hint);
    dl->AddRectFilled(r_min, r_max, detail::to_u32(th.bg_ruler));
    dl->PushClipRect(r_min, r_max, true);

    const auto& bg = sess.active_beat_grid();
    const float px_per_beat_s2 = px_per_s * static_cast<float>(60.0 / std::clamp(bg.median_bpm, 30.0, 300.0));
    if (px_per_beat_s2 >= 6.0f && !bg.beats_sec.empty()) {
        auto it_bt = std::lower_bound(bg.beats_sec.begin(), bg.beats_sec.end(), view_t0 - 0.1);
        for (; it_bt != bg.beats_sec.end() && *it_bt <= view_t1 + 0.1; ++it_bt) {
            const float x = time_to_x(*it_bt);
            dl->AddLine(ImVec2(x, r_max.y - 5.0f), ImVec2(x, r_max.y), detail::to_u32(th.grid_beat, 0.70f), 1.0f);
        }
    }
    float last_st_bar_x = -1e9f;
    if (!bg.downbeats_sec.empty()) {
        auto it_db = std::lower_bound(bg.downbeats_sec.begin(), bg.downbeats_sec.end(), view_t0 - 0.5);
        for (; it_db != bg.downbeats_sec.end() && *it_db <= view_t1 + 0.5; ++it_db) {
            const size_t bi = static_cast<size_t>(std::distance(bg.downbeats_sec.begin(), it_db));
            const float x   = time_to_x(*it_db);
            dl->AddLine(ImVec2(x, r_min.y), ImVec2(x, r_max.y), detail::to_u32(th.grid_bar, 0.85f), 1.0f);
            if (x + 4.0f >= last_st_bar_x) {
                char bl[24];
                std::snprintf(bl, sizeof(bl), "%zu", bi + 1);
                dl->AddText(ImVec2(x + 4.0f, r_min.y + 6.0f), detail::to_u32(th.text_secondary), bl);
                last_st_bar_x = x + 4.0f + ImGui::CalcTextSize(bl).x + 10.0f;
            }
        }
    }

    // Loop bar highlight + Loop Start / End draggable handles with clear hover highlights
    if (project_.ui.loop_enabled || hov_l_bar || hov_l_start || hov_l_end) {
        const float alpha = hov_l_bar ? 0.42f : (project_.ui.loop_enabled ? 0.28f : 0.14f);
        dl->AddRectFilled(ImVec2(lx0, r_min.y), ImVec2(lx1, r_max.y), detail::to_u32(th.accent, alpha));
        dl->AddLine(ImVec2(lx0, r_min.y + 1.0f), ImVec2(lx1, r_min.y + 1.0f),
                    detail::to_u32(hov_l_bar ? th.text_primary : th.accent, 0.90f), hov_l_bar ? 2.5f : 1.5f);
    }
    {
        const ImVec4 c0 = hov_l_start ? detail::hover_shift(th.accent, th.is_light, 0.18f) : (project_.ui.loop_enabled ? th.accent : th.text_disabled);
        const ImVec4 c1 = hov_l_end   ? detail::hover_shift(th.accent, th.is_light, 0.18f) : (project_.ui.loop_enabled ? th.accent : th.text_disabled);
        const float sz0 = hov_l_start ? 11.0f : 8.5f;
        const float sz1 = hov_l_end   ? 11.0f : 8.5f;
        dl->AddLine(ImVec2(lx0, r_min.y), ImVec2(lx0, r_max.y), detail::to_u32(c0, hov_l_start ? 1.0f : 0.85f), hov_l_start ? 2.6f : 1.6f);
        dl->AddTriangleFilled(ImVec2(lx0, r_min.y), ImVec2(lx0 + sz0, r_min.y), ImVec2(lx0, r_min.y + sz0 + 1.5f), detail::to_u32(c0));
        dl->AddLine(ImVec2(lx1, r_min.y), ImVec2(lx1, r_max.y), detail::to_u32(c1, hov_l_end ? 1.0f : 0.85f), hov_l_end ? 2.6f : 1.6f);
        dl->AddTriangleFilled(ImVec2(lx1, r_min.y), ImVec2(lx1 - sz1, r_min.y), ImVec2(lx1, r_min.y + sz1 + 1.5f), detail::to_u32(c1));
    }

    const float px_play = time_to_x(play_s);
    dl->AddTriangleFilled(ImVec2(px_play - 5.0f, r_max.y - 8.0f), ImVec2(px_play + 5.0f, r_max.y - 8.0f),
                          ImVec2(px_play, r_max.y), detail::to_u32(th.playhead));
    dl->PopClipRect();

    // Ruler interaction (zoom, seek, delta-drag & beat-snap loop start/end/bar)
    ImGui::SetCursorScreenPos(r_min);
    ImGui::InvisibleButton("##studio_ruler_hit", ImVec2(wave_w, ruler_h),
                           ImGuiButtonFlags_MouseButtonLeft | ImGuiButtonFlags_MouseButtonRight | ImGuiButtonFlags_MouseButtonMiddle);
    if (ImGui::IsItemHovered()) {
        if (std::abs(io.MouseWheel) > 0.0f) {
            const double anchor_t = x_to_time(mp.x);
            const float new_px = std::clamp(project_.ui.timeline_px_per_sec * std::pow(1.18f, io.MouseWheel), 3.0f, 600.0f);
            project_.ui.timeline_px_per_sec = new_px;
            const float nm = std::max(0.0f, static_cast<float>(dur) - (wave_w / new_px) * 0.98f);
            timeline_scroll_s_ = std::clamp(static_cast<float>(anchor_t - static_cast<double>(mp.x - r_min.x) / new_px), 0.0f, nm);
        }
        if (std::abs(io.MouseWheelH) > 0.0f) {
            timeline_scroll_s_ = std::clamp(timeline_scroll_s_ + io.MouseWheelH * (95.0f / px_per_s), 0.0f, max_scroll);
        }
        if (ImGui::IsMouseDragging(ImGuiMouseButton_Middle)) {
            timeline_scroll_s_ = std::clamp(timeline_scroll_s_ - io.MouseDelta.x / px_per_s, 0.0f, max_scroll);
        }

        if (hov_l_start) {
            ImGui::SetMouseCursor(ImGuiMouseCursor_ResizeEW);
            ImGui::SetTooltip("Loop Start — drag to adjust (Alt bypasses Snap)");
        } else if (hov_l_end) {
            ImGui::SetMouseCursor(ImGuiMouseCursor_ResizeEW);
            ImGui::SetTooltip("Loop End — drag to adjust (Alt bypasses Snap)");
        } else if (hov_l_bar) {
            ImGui::SetMouseCursor(ImGuiMouseCursor_Hand);
            ImGui::SetTooltip("Loop Region — drag to slide whole loop (Alt bypasses Snap)");
        }

        if (ImGui::IsMouseClicked(ImGuiMouseButton_Left)) {
            if (hov_l_start || hov_l_end || hov_l_bar) {
                loop_drag_target_   = hov_l_start ? LoopDragTarget::LoopStart
                                                  : (hov_l_end ? LoopDragTarget::LoopEnd : LoopDragTarget::LoopMove);
                loop_drag_start_mx_ = mp.x;
                loop_drag_orig_t0_  = project_.ui.loop_start_sec;
                loop_drag_orig_t1_  = project_.ui.loop_end_sec;
                loop_drag_moved_    = false;
            } else {
                audio_.seek_seconds(std::clamp(x_to_time(mp.x), 0.0, dur));
            }
        }
        if (ImGui::IsMouseClicked(ImGuiMouseButton_Right)) {
            loop_ctx_time_s_ = snap_time_to_grid(std::clamp(x_to_time(mp.x), 0.0, dur), bg, dur, io.KeyAlt);
            ImGui::OpenPopup("##LoopRulerCtx");
        }
    }
    if (loop_drag_target_ != LoopDragTarget::None && ImGui::IsKeyPressed(ImGuiKey_Escape)) {
        project_.ui.loop_start_sec = loop_drag_orig_t0_;
        project_.ui.loop_end_sec   = loop_drag_orig_t1_;
        audio_.set_loop(project_.ui.loop_enabled, project_.ui.loop_start_sec, project_.ui.loop_end_sec);
        loop_drag_target_ = LoopDragTarget::None;
        loop_drag_moved_  = false;
    } else if (loop_drag_target_ != LoopDragTarget::None && ImGui::IsMouseDown(ImGuiMouseButton_Left)) {
        ImGui::SetMouseCursor(loop_drag_target_ == LoopDragTarget::LoopMove ? ImGuiMouseCursor_Hand : ImGuiMouseCursor_ResizeEW);
        const float dx_px = mp.x - loop_drag_start_mx_;
        if (!loop_drag_moved_ && std::abs(dx_px) >= 3.0f) loop_drag_moved_ = true;
        if (loop_drag_moved_) {
            const double dt = static_cast<double>(dx_px) / px_per_s;
            if (loop_drag_target_ == LoopDragTarget::LoopStart) {
                const double t = snap_time_to_grid(loop_drag_orig_t0_ + dt, bg, dur, io.KeyAlt);
                project_.ui.loop_start_sec = std::clamp(t, 0.0, std::max(0.0, project_.ui.loop_end_sec - 0.1));
            } else if (loop_drag_target_ == LoopDragTarget::LoopEnd) {
                const double t = snap_time_to_grid(loop_drag_orig_t1_ + dt, bg, dur, io.KeyAlt);
                project_.ui.loop_end_sec = std::clamp(t, std::min(dur, project_.ui.loop_start_sec + 0.1), dur);
            } else {
                const double span = std::max(0.1, loop_drag_orig_t1_ - loop_drag_orig_t0_);
                double nt0 = snap_time_to_grid(loop_drag_orig_t0_ + dt, bg, std::max(0.0, dur - span), io.KeyAlt);
                nt0        = std::clamp(nt0, 0.0, std::max(0.0, dur - span));
                project_.ui.loop_start_sec = nt0;
                project_.ui.loop_end_sec   = std::min(dur, nt0 + span);
            }
            audio_.set_loop(project_.ui.loop_enabled, project_.ui.loop_start_sec, project_.ui.loop_end_sec);
            char b0[24], b1[24];
            format_short_clock(project_.ui.loop_start_sec, b0, sizeof(b0));
            format_short_clock(project_.ui.loop_end_sec, b1, sizeof(b1));
            ImGui::SetTooltip("Loop: %s – %s", b0, b1);
        }
    } else if (loop_drag_target_ != LoopDragTarget::None) {
        loop_drag_target_ = LoopDragTarget::None;
        loop_drag_moved_  = false;
    }

    if (ImGui::BeginPopup("##LoopRulerCtx")) {
        if (ImGui::MenuItem("Set Loop Start Here")) {
            project_.ui.loop_start_sec = std::clamp(loop_ctx_time_s_, 0.0, std::max(0.0, project_.ui.loop_end_sec - 0.1));
            project_.ui.loop_enabled   = true;
            audio_.set_loop(true, project_.ui.loop_start_sec, project_.ui.loop_end_sec);
        }
        if (ImGui::MenuItem("Set Loop End Here")) {
            project_.ui.loop_end_sec = std::clamp(loop_ctx_time_s_, std::min(dur, project_.ui.loop_start_sec + 0.1), dur);
            project_.ui.loop_enabled = true;
            audio_.set_loop(true, project_.ui.loop_start_sec, project_.ui.loop_end_sec);
        }
        ImGui::EndPopup();
    }

    // Section Banner + Timeline Chord Label Lane + Guitar Chords Diagram Lane directly below bar ruler!
    float lanes_h = 0.0f;
    const int transpose_i = static_cast<int>(std::lround(sess.master.transpose_semitones));
    project_.ui.guitar_capo_fret = std::clamp(project_.ui.guitar_capo_fret, 0, 11);
    project_.ui.guitar_tuning    = std::clamp(project_.ui.guitar_tuning, 0, kNumGuitarTunings - 1);
    const int capo_fret          = project_.ui.guitar_capo_fret;
    const auto gtr_tuning        = static_cast<GuitarTuning>(project_.ui.guitar_tuning);
    const auto& tuning_spec      = guitar_tuning_spec(gtr_tuning);
    const int guitar_tr          = transpose_i - capo_fret;
    const int shape_lbl_tr       = guitar_tr + tuning_spec.shape_offset;

    // Keep whole-song Capo & Tuning Suggestions cached (recomputed only on harmony/transpose/tuning change)
    if (sess.harmony.analyzed && !sess.harmony.chords.empty()) {
        if (capo_sugg_dirty_ ||
            cached_capo_tr_ != transpose_i ||
            cached_capo_chords_n_ != sess.harmony.chords.size() ||
            cached_capo_key_pc_ != sess.harmony.key.tonic_pc ||
            cached_capo_key_mode_ != static_cast<int>(sess.harmony.key.mode) ||
            cached_capo_tuning_ != project_.ui.guitar_tuning) {
            cached_capo_sugg_     = suggest_guitar_capo(sess.harmony, transpose_i, 7, gtr_tuning);
            cached_setup_sugg_    = suggest_guitar_setup(sess.harmony, transpose_i, 7);
            cached_capo_tr_       = transpose_i;
            cached_capo_chords_n_ = sess.harmony.chords.size();
            cached_capo_key_pc_   = sess.harmony.key.tonic_pc;
            cached_capo_key_mode_ = static_cast<int>(sess.harmony.key.mode);
            cached_capo_tuning_   = project_.ui.guitar_tuning;
            capo_sugg_dirty_      = false;
        }
    }

    // Keep synthesized Chords audio track + waveform envelope synced automatically on any chord edit/undo/waveform change!
    ensure_chords_synth_synced();

    const bool show_harmony_lanes =
        (sess.harmony.analyzed && (!sess.harmony.sections.empty() || !sess.harmony.chords.empty())) || live_sep_all;
    if (show_harmony_lanes) {
        const float sec_h    = sess.harmony.sections.empty() ? 0.0f : 20.0f;
        const float ch_lbl_h = (!sess.harmony.chords.empty() || live_sep_all) ? 22.0f : 0.0f;
        const float ch_wf_h  = (!sess.harmony.chords.empty() || live_sep_all) ? 18.0f : 0.0f;
        const float ch_h     = ch_lbl_h + ch_wf_h;
        const float gtr_h    = ((!sess.harmony.chords.empty() || live_sep_all) && project_.ui.show_guitar_chords_track) ? 72.0f : 0.0f;
        lanes_h = sec_h + ch_h + gtr_h;

        const ImVec2 l0(r_min.x, r_max.y);
        const ImVec2 l1(r_max.x, r_max.y + lanes_h);

        // Left lane header panel (Sections + Chords Audio Track + Guitar Capo controls — flush aligned 8..254px!)
        dl->AddRectFilled(ImVec2(area_p0.x, r_max.y), ImVec2(r_min.x - 4.0f, l1.y), detail::to_u32(th.bg_panel));
        if (sec_h > 0.0f) {
            dl->AddText(ImVec2(area_p0.x + 8.0f, r_max.y + 3.0f), detail::to_u32(th.text_disabled), "SECTIONS (dbl-click = loop)");
        }
        if (ch_h > 0.0f) {
            const float ch_hdr_y = r_max.y + sec_h;
            const std::string ch_hdr_lbl =
                (sess.harmony.analyzed && !sess.harmony.chords.empty())
                    ? ("CHORDS (" + sess.harmony.key.label(transpose_i) + (live_sep_all ? " live)" : ")"))
                    : std::string("CHORDS (scanning...)");
            // Clickable CHORDS (Key) header button -> Key/Mode override, A4 tuning, Re-Analyze, Simplify & Export .md!
            ImGui::SetCursorScreenPos(ImVec2(area_p0.x + 6.0f, ch_hdr_y + 1.0f));
            const bool ch_hdr_clicked =
                ImGui::InvisibleButton("##chords_opts_btn", ImVec2(172.0f, 19.0f),
                                       ImGuiButtonFlags_MouseButtonLeft | ImGuiButtonFlags_MouseButtonRight);
            const bool ch_hdr_hov = ImGui::IsItemHovered();
            if (ch_hdr_hov) {
                ImGui::SetMouseCursor(ImGuiMouseCursor_Hand);
                dl->AddRectFilled(ImVec2(area_p0.x + 6.0f, ch_hdr_y + 1.0f),
                                  ImVec2(area_p0.x + 178.0f, ch_hdr_y + 20.0f),
                                  detail::to_u32(th.accent, th.is_light ? 0.14f : 0.18f), 3.0f);
                ImGui::SetTooltip("Click for Key / Scale Mode override, A4 tuning, Re-Analyze Chords & Export Chord Chart (.md)");
            }
            if (!live_sep_all && (ch_hdr_clicked || (ch_hdr_hov && ImGui::IsMouseClicked(ImGuiMouseButton_Right)))) {
                ImGui::OpenPopup("##ChordsOptsPop");
            }
            dl->PushClipRect(ImVec2(area_p0.x + 6.0f, ch_hdr_y), ImVec2(area_p0.x + 166.0f, ch_hdr_y + 20.0f), true);
            dl->AddText(ImVec2(area_p0.x + 8.0f, ch_hdr_y + 3.0f), detail::to_u32(th.accent), ch_hdr_lbl.c_str());
            dl->PopClipRect();
            if (!live_sep_all) {
                const float tri_x = area_p0.x + 170.0f;
                const float tri_y = ch_hdr_y + 8.5f;
                dl->AddTriangleFilled(ImVec2(tri_x - 3.0f, tri_y), ImVec2(tri_x + 3.0f, tri_y),
                                      ImVec2(tri_x, tri_y + 4.0f),
                                      detail::to_u32(ch_hdr_hov ? th.text_primary : th.accent, 0.85f));
            }
            render_chords_options_popup("##ChordsOptsPop");

            // Compact live LED peak dots for Chords audio track (x + 181..215)
            const float ch_pk = audio_.chords_meter_level();
            for (int led = 0; led < 5; ++led) {
                const float thr = 0.05f + static_cast<float>(led) * 0.17f;
                const bool lit  = !sess.chords_mixer.mute && ch_pk >= thr;
                const ImVec4 lc = (led >= 4) ? th.warning_gold : th.accent;
                dl->AddRectFilled(ImVec2(area_p0.x + 181.0f + led * 6.5f, ch_hdr_y + 7.0f),
                                  ImVec2(area_p0.x + 186.0f + led * 6.5f, ch_hdr_y + 14.0f),
                                  detail::to_u32(lit ? lc : th.bg_canvas, lit ? 0.95f : 0.75f), 1.5f);
            }

            // Row 1 right: Guitar Track show/hide toggle aligned flush with right edge of mixer cards (x + 254)
            ImGui::PushStyleVar(ImGuiStyleVar_FramePadding, ImVec2(3.0f, 1.0f));
            ImGui::SetCursorScreenPos(ImVec2(area_p0.x + 220.0f, ch_hdr_y + 2.0f));
            if (daw_widgets::styled_button("Gtr##tog_gtr_lane", ImVec2(34.0f, 18.0f), th.cta_green, project_.ui.show_guitar_chords_track)) {
                project_.ui.show_guitar_chords_track = !project_.ui.show_guitar_chords_track;
            }
            if (ImGui::IsItemHovered()) ImGui::SetTooltip("Show / hide Guitar Chords & Capo track below Chords lane");

            // Row 2: Chords Audio Track Mixer (Mute [default ON], Solo, Volume slider, Sine/Triangle Wave toggle!)
            const float row2_y = ch_hdr_y + 21.0f;
            auto& cmx = sess.chords_mixer;
            ImGui::SetCursorScreenPos(ImVec2(area_p0.x + 8.0f, row2_y));
            if (daw_widgets::styled_button("M##chords_mute", ImVec2(22.0f, 17.0f), th.danger, cmx.mute)) {
                cmx.mute = !cmx.mute;
                audio_.sync_chords_mixer(cmx);
            }
            if (ImGui::IsItemHovered()) {
                ImGui::SetTooltip("Mute / unmute synthesized Chords audio track (muted by default) to audition detected chords alongside stems.");
            }

            ImGui::SetCursorScreenPos(ImVec2(area_p0.x + 33.0f, row2_y));
            if (daw_widgets::styled_button("S##chords_solo", ImVec2(22.0f, 17.0f), th.warning_gold, cmx.solo)) {
                cmx.solo = !cmx.solo;
                if (cmx.solo) cmx.mute = false;
                audio_.sync_chords_mixer(cmx);
            }
            if (ImGui::IsItemHovered()) ImGui::SetTooltip("Solo synthesized Chords audio track");

            ImGui::SetCursorScreenPos(ImVec2(area_p0.x + 59.0f, row2_y));
            char ch_vol_lbl[24];
            std::snprintf(ch_vol_lbl, sizeof(ch_vol_lbl), "Synth %.0f%%", cmx.gain * 100.0f);
            if (daw_widgets::daw_fader("##chords_vol", &cmx.gain, 0.0f, 1.5f, 0.75f,
                                       ImVec2(157.0f, 17.0f), th.accent, ch_vol_lbl, cmx.mute)) {
                if (cmx.mute && cmx.gain > 0.01f) cmx.mute = false;
                audio_.sync_chords_mixer(cmx);
            }
            if (ImGui::IsItemHovered()) ImGui::SetTooltip("Synthesized Chords audio volume (drag unmutes, double-click resets 75%%)");

            ImGui::SetCursorScreenPos(ImVec2(area_p0.x + 220.0f, row2_y));
            char wav_btn[32];
            std::snprintf(wav_btn, sizeof(wav_btn), "%s##chords_wave", chord_synth_wave_short(cmx.waveform));
            if (ImGui::Button(wav_btn, ImVec2(34.0f, 17.0f))) {
                cmx.waveform = static_cast<ChordSynthWave>((static_cast<int>(cmx.waveform) + 1) % 3);
                chords_synth_sig_ = 0;
                ensure_chords_synth_synced();
            }
            if (ImGui::IsItemHovered()) {
                ImGui::SetTooltip("Chords waveform: %s (click to cycle Sine+Tri / Pure Sine / Triangle)",
                                  chord_synth_wave_label(cmx.waveform));
            }
            ImGui::PopStyleVar();
        }
        if (gtr_h > 0.0f) {
            const float g_hdr_y = r_max.y + sec_h + ch_h;
            dl->AddLine(ImVec2(area_p0.x + 4.0f, g_hdr_y), ImVec2(r_min.x - 6.0f, g_hdr_y), detail::to_u32(th.border_subtle, 0.8f), 1.0f);
            dl->AddText(ImVec2(area_p0.x + 8.0f, g_hdr_y + 6.0f), detail::to_u32(detail::legible_text(th, th.cta_green)), "GUITAR");

            ImGui::PushStyleVar(ImGuiStyleVar_FramePadding, ImVec2(5.0f, 2.0f));

            // Row 1: Tuning selector + Capo selector side by side (flush right at x + 254!)
            ImGui::SetCursorScreenPos(ImVec2(area_p0.x + 58.0f, g_hdr_y + 3.0f));
            ImGui::SetNextItemWidth(106.0f);
            const bool alt_tuning = (gtr_tuning != GuitarTuning::Standard);
            if (alt_tuning) ImGui::PushStyleColor(ImGuiCol_FrameBg, detail::mix_col(th.bg_input, th.cta_green, 0.24f));
            if (ImGui::BeginCombo("##gtr_tuning_top", tuning_spec.short_name)) {
                for (int ti = 0; ti < kNumGuitarTunings; ++ti) {
                    const auto& ts  = guitar_tuning_spec(static_cast<GuitarTuning>(ti));
                    const bool is_s = (project_.ui.guitar_tuning == ti);
                    if (ImGui::Selectable(ts.display_name, is_s)) {
                        project_.ui.guitar_tuning      = ti;
                        capo_sugg_dirty_               = true;
                        auto_guitar_setup_user_locked_ = true;
                    }
                    if (is_s) ImGui::SetItemDefaultFocus();
                }
                ImGui::EndCombo();
            }
            if (alt_tuning) ImGui::PopStyleColor();
            if (ImGui::IsItemHovered()) {
                ImGui::SetTooltip("Guitar Tuning: %s\nAdjusts chord diagrams, string labels & capo suggestions",
                                  tuning_spec.display_name);
            }

            static const char* kCapoLabels[12] = {
                "Capo Off", "Capo 1", "Capo 2", "Capo 3", "Capo 4", "Capo 5",
                "Capo 6", "Capo 7", "Capo 8", "Capo 9", "Capo 10", "Capo 11"};
            ImGui::SetCursorScreenPos(ImVec2(area_p0.x + 168.0f, g_hdr_y + 3.0f));
            ImGui::SetNextItemWidth(86.0f);
            if (capo_fret > 0) ImGui::PushStyleColor(ImGuiCol_FrameBg, detail::mix_col(th.bg_input, th.warning_gold, 0.25f));
            if (ImGui::Combo("##gtr_capo_top", &project_.ui.guitar_capo_fret, kCapoLabels, 12)) {
                project_.ui.guitar_capo_fret   = std::clamp(project_.ui.guitar_capo_fret, 0, 11);
                auto_guitar_setup_user_locked_ = true;
            }
            if (capo_fret > 0) ImGui::PopStyleColor();
            if (ImGui::IsItemHovered()) {
                ImGui::SetTooltip("Guitar Capo fret (0..11) — adjusts all guitar chord shapes & diagrams below");
            }

            auto compact_key_str = [&](int shift_semi) -> std::string {
                const int pc = ((sess.harmony.key.tonic_pc + shift_semi) % 12 + 12) % 12;
                const char* m = "Maj";
                switch (sess.harmony.key.mode) {
                    case ScaleMode::Ionian:        m = " Maj";   break;
                    case ScaleMode::Aeolian:       m = "m";      break;
                    case ScaleMode::Dorian:        m = " Dor";   break;
                    case ScaleMode::Mixolydian:    m = " Mix";   break;
                    case ScaleMode::Phrygian:      m = " Phr";   break;
                    case ScaleMode::Lydian:        m = " Lyd";   break;
                    case ScaleMode::HarmonicMinor: m = " H.Min"; break;
                    case ScaleMode::Chromatic:     m = " Chr";   break;
                }
                return std::string(pitch_class_name(pc)) + m;
            };

            // Row 2: Played key readout + quick Off/Std button OR one-click Capo/Tuning Suggestion pill!
            ImGui::SetCursorScreenPos(ImVec2(area_p0.x + 8.0f, g_hdr_y + 27.0f));
            if (live_sep_all && sess.harmony.chords.empty()) {
                ImGui::TextDisabled("Detecting chords live...");
            } else if (capo_fret > 0) {
                ImGui::TextColored(detail::legible_gold(th), "Plays in %s (-%dst)",
                                   compact_key_str(shape_lbl_tr).c_str(), capo_fret);
                ImGui::SetCursorScreenPos(ImVec2(area_p0.x + 220.0f, g_hdr_y + 26.0f));
                if (ImGui::Button("Off##clr_capo_top", ImVec2(34.0f, 18.0f))) {
                    project_.ui.guitar_capo_fret   = 0;
                    auto_guitar_setup_user_locked_ = true;
                }
            } else if (gtr_tuning == GuitarTuning::Standard && cached_setup_sugg_.recommended &&
                       cached_setup_sugg_.tuning != GuitarTuning::Standard && cached_setup_sugg_.capo_fret == 0) {
                const auto& sug_spec = guitar_tuning_spec(cached_setup_sugg_.tuning);
                char sbtn[96];
                const std::string skey = compact_key_str(transpose_i + sug_spec.shape_offset);
                std::snprintf(sbtn, sizeof(sbtn), "Try %s (%s, %d%% open)##apply_tuning_sugg",
                              sug_spec.short_name, skey.c_str(), cached_setup_sugg_.open_pct_at_setup);
                const ImVec4 pill_bg  = detail::mix_col(th.bg_button, th.cta_green, th.is_light ? 0.32f : 0.26f);
                const ImVec4 pill_hov = detail::mix_col(th.bg_button_hover, th.cta_green, th.is_light ? 0.46f : 0.42f);
                const ImVec4 pill_fg  = th.is_light ? detail::contrast_ink(pill_bg) : th.cta_green;
                ImGui::PushStyleColor(ImGuiCol_Button, pill_bg);
                ImGui::PushStyleColor(ImGuiCol_ButtonHovered, pill_hov);
                ImGui::PushStyleColor(ImGuiCol_Text, pill_fg);
                if (ImGui::Button(sbtn, ImVec2(246.0f, 19.0f))) {
                    project_.ui.guitar_tuning      = static_cast<int>(cached_setup_sugg_.tuning);
                    project_.ui.guitar_capo_fret   = 0;
                    capo_sugg_dirty_               = true;
                    auto_guitar_setup_user_locked_ = true;
                }
                if (ImGui::IsItemHovered()) {
                    ImGui::SetTooltip("Suggested tuning: %s — plays in %s, raising open/easy chords from %d%% to %d%%!\nClick to apply.",
                                      sug_spec.display_name, cached_setup_sugg_.played_key_label.c_str(),
                                      cached_setup_sugg_.open_pct_at_default, cached_setup_sugg_.open_pct_at_setup);
                }
                ImGui::PopStyleColor(3);
            } else if (cached_capo_sugg_.recommended) {
                char sbtn[96];
                const std::string skey = compact_key_str(transpose_i - cached_capo_sugg_.capo_fret + tuning_spec.shape_offset);
                std::snprintf(sbtn, sizeof(sbtn), "Try Capo %d (%s, %d%% open)##apply_capo_sugg",
                              cached_capo_sugg_.capo_fret, skey.c_str(),
                              cached_capo_sugg_.open_pct_at_capo);
                const ImVec4 pill_bg  = detail::mix_col(th.bg_button, th.warning_gold, th.is_light ? 0.36f : 0.28f);
                const ImVec4 pill_hov = detail::mix_col(th.bg_button_hover, th.warning_gold, th.is_light ? 0.50f : 0.44f);
                const ImVec4 pill_fg  = th.is_light ? detail::contrast_ink(pill_bg) : th.warning_gold;
                ImGui::PushStyleColor(ImGuiCol_Button, pill_bg);
                ImGui::PushStyleColor(ImGuiCol_ButtonHovered, pill_hov);
                ImGui::PushStyleColor(ImGuiCol_Text, pill_fg);
                if (ImGui::Button(sbtn, ImVec2(246.0f, 19.0f))) {
                    project_.ui.guitar_capo_fret   = cached_capo_sugg_.capo_fret;
                    auto_guitar_setup_user_locked_ = true;
                }
                if (ImGui::IsItemHovered()) {
                    ImGui::SetTooltip("Suggested for %s: plays in %s, raising open/easy chords from %d%% to %d%%!\nClick to apply Capo %d.",
                                      tuning_spec.short_name,
                                      cached_capo_sugg_.played_key_label.c_str(),
                                      cached_capo_sugg_.open_pct_at_0, cached_capo_sugg_.open_pct_at_capo,
                                      cached_capo_sugg_.capo_fret);
                }
                ImGui::PopStyleColor(3);
            } else if (alt_tuning) {
                ImGui::TextColored(detail::legible_text(th, th.cta_green), "Plays in %s (%d%% open)",
                                   compact_key_str(shape_lbl_tr).c_str(), cached_capo_sugg_.open_pct_at_0);
                ImGui::SetCursorScreenPos(ImVec2(area_p0.x + 220.0f, g_hdr_y + 26.0f));
                if (ImGui::Button("Std##clr_tun_top", ImVec2(34.0f, 18.0f))) {
                    project_.ui.guitar_tuning      = 0;
                    capo_sugg_dirty_               = true;
                    auto_guitar_setup_user_locked_ = true;
                }
            } else {
                ImGui::TextDisabled("No capo needed (%d%% open)", cached_capo_sugg_.open_pct_at_0);
            }

            // Row 3: Secondary suggestion shortcut OR active tuning open-string readout
            ImGui::SetCursorScreenPos(ImVec2(area_p0.x + 8.0f, g_hdr_y + 49.0f));
            if (capo_fret > 0 && cached_capo_sugg_.recommended && capo_fret != cached_capo_sugg_.capo_fret) {
                char alt_btn[64];
                const std::string skey = compact_key_str(transpose_i - cached_capo_sugg_.capo_fret + tuning_spec.shape_offset);
                std::snprintf(alt_btn, sizeof(alt_btn), "Suggested: Capo %d (%s)##apply_capo_alt",
                              cached_capo_sugg_.capo_fret, skey.c_str());
                if (ImGui::SmallButton(alt_btn)) {
                    project_.ui.guitar_capo_fret   = cached_capo_sugg_.capo_fret;
                    auto_guitar_setup_user_locked_ = true;
                }
            } else if (alt_tuning) {
                ImGui::TextColored(detail::legible_text(th, th.cta_green), "%s", tuning_spec.notes_label);
                if (capo_fret > 0) {
                    ImGui::SameLine(0.0f, 8.0f);
                    ImGui::TextDisabled("| Capo %d", capo_fret);
                }
            } else if (capo_fret > 0) {
                ImGui::TextDisabled("%s  |  Capo %d", tuning_spec.notes_label, capo_fret);
            } else {
                ImGui::TextDisabled("%s  |  Dbl-click=loop", tuning_spec.notes_label);
            }
            ImGui::PopStyleVar();
        }

        dl->AddRectFilled(l0, l1, detail::to_u32(th.bg_canvas));
        dl->PushClipRect(l0, l1, true);

        // Draw Song Sections with hover highlights
        const bool in_lanes_pre = no_pop && mp.x >= l0.x && mp.x <= l1.x && mp.y >= l0.y && mp.y <= l1.y;
        const double hov_lane_t = in_lanes_pre ? std::clamp(x_to_time(mp.x), 0.0, dur) : -1.0;
        static const ImVec4 kSecCols[6] = {
            detail::rgb(86, 148, 224), detail::rgb(78, 186, 142), detail::rgb(232, 134, 72),
            detail::rgb(176, 118, 232), detail::rgb(224, 178, 66), detail::rgb(122, 136, 158)
        };
        if (sec_h > 0.0f) {
            const bool in_sec_row = in_lanes_pre && mp.y < l0.y + sec_h;
            for (const auto& sec : sess.harmony.sections) {
                const float x0 = std::max(l0.x, time_to_x(sec.start_sec));
                const float x1 = std::min(l1.x, time_to_x(sec.end_sec));
                if (x1 <= x0 + 2.0f) continue;
                const bool hov = in_sec_row && hov_lane_t >= sec.start_sec && hov_lane_t < sec.end_sec;
                const ImVec4 c = kSecCols[static_cast<size_t>(std::abs(sec.color_idx) % 6)];
                dl->AddRectFilled(ImVec2(x0 + 1.0f, l0.y + 1.0f), ImVec2(x1 - 1.0f, l0.y + sec_h - 1.0f),
                                  detail::to_u32(hov ? detail::hover_shift(c, th.is_light, 0.12f) : c, hov ? 0.56f : 0.32f), 3.0f);
                dl->AddRect(ImVec2(x0 + 1.0f, l0.y + 1.0f), ImVec2(x1 - 1.0f, l0.y + sec_h - 1.0f),
                            detail::to_u32(hov ? th.text_primary : c, hov ? 0.95f : 0.78f), 3.0f, hov ? 1.6f : 1.0f);
                if (x1 - x0 > 32.0f) {
                    dl->AddText(ImVec2(x0 + 6.0f, l0.y + 3.0f), detail::to_u32(th.text_primary), sec.label.c_str());
                }
            }
        }

        // Draw Beat-Synced Chords label lane + Guitar Chord Diagrams lane directly below!
        ChordEdgeKind hov_edge_kind = ChordEdgeKind::None;
        int           hov_edge_idx  = -1;
        double        hov_edge_t    = 0.0;
        if (ch_h > 0.0f) {
            const float cy0     = l0.y + sec_h;
            const float cy_lbl1 = cy0 + ch_lbl_h;
            const float cy1     = cy0 + ch_h;
            const float gy0     = cy1;
            const float gy1     = gy0 + gtr_h;
            const bool in_ch_or_gtr = in_lanes_pre && mp.y >= cy0 && mp.y <= gy1;
            const int key_t         = sess.harmony.key.tonic_pc;
            auto top_roman = [&](const ChordEvent& ch) -> std::string {
                if (ch.root_pc < 0) return "";
                static const char* kMajDeg[12] = {"I","bII","II","bIII","III","IV","#IV","V","bVI","VI","bVII","VII"};
                static const char* kMinDeg[12] = {"i","bii","ii","biii","iii","iv","#iv","v","bvi","vi","bvii","vii"};
                const int rel = ((ch.root_pc - key_t) % 12 + 12) % 12;
                const bool is_min = (!ch.quality.empty() && (ch.quality[0] == 'm' && ch.quality.rfind("maj", 0) != 0)) ||
                                    ch.quality == "dim";
                return std::string(is_min ? kMinDeg[rel] : kMajDeg[rel]) + (ch.quality == "dim" ? "o" : "");
            };
            auto top_tint = [&](const ChordEvent& ch) -> ImVec4 {
                if (ch.root_pc < 0) return th.bg_panel;
                const int rel = ((ch.root_pc - key_t) % 12 + 12) % 12;
                if (rel == 0) return detail::mix_col(th.bg_header, th.accent, 0.24f);
                if (rel == 5 || rel == 2) return detail::mix_col(th.bg_header, th.cta_green, 0.20f);
                if (rel == 7 || rel == 11) return detail::mix_col(th.bg_header, th.warning_gold, 0.20f);
                if (rel == 9 || rel == 4) return detail::mix_col(th.bg_header, detail::rgb(168, 124, 224), 0.18f);
                return detail::mix_col(th.bg_header, detail::rgb(220, 126, 98), 0.16f);
            };

            // Subtle bar grid separators inside Guitar track (binary searched to visible range)
            if (gtr_h > 0.0f && !bg.downbeats_sec.empty()) {
                auto it_db = std::lower_bound(bg.downbeats_sec.begin(), bg.downbeats_sec.end(), view_t0 - 0.5);
                for (; it_db != bg.downbeats_sec.end() && *it_db <= view_t1 + 0.5; ++it_db) {
                    const float bx = time_to_x(*it_db);
                    dl->AddLine(ImVec2(bx, gy0), ImVec2(bx, gy1), detail::to_u32(th.grid_bar, 0.35f), 1.0f);
                }
            }

            if (live_sep_all && sess.harmony.chords.empty()) {
                dl->AddText(ImVec2(l0.x + 12.0f, cy0 + 3.0f), detail::to_u32(th.text_disabled, 0.90f),
                            "Chords & guitar diagrams will appear live as each window finishes...");
            }
            if (live_sep_all && live_active_window_.second > live_active_window_.first + 0.01) {
                const float ax0 = std::max(l0.x, time_to_x(live_active_window_.first));
                const float ax1 = std::min(l1.x, time_to_x(live_active_window_.second));
                if (ax1 > ax0 + 1.0f) {
                    dl->AddRectFilled(ImVec2(ax0, cy0), ImVec2(ax1, gy1), detail::to_u32(th.accent, th.is_light ? 0.12f : 0.16f));
                    dl->AddLine(ImVec2(ax0, cy0), ImVec2(ax0, gy1), detail::to_u32(th.accent, 0.70f), 1.3f);
                    dl->AddLine(ImVec2(ax1, cy0), ImVec2(ax1, gy1), detail::to_u32(th.accent, 0.70f), 1.3f);
                }
            }

            // Hit-test resizable chord block edges (shared boundary with neighbor, plus outer first/last edges)
            const auto& chords_vec = sess.harmony.chords;
            if (!live_sep_all && !chords_vec.empty()) {
                if (chord_edge_drag_kind_ != ChordEdgeKind::None) {
                    hov_edge_kind = chord_edge_drag_kind_;
                    hov_edge_idx  = chord_edge_drag_idx_;
                    if (hov_edge_kind == ChordEdgeKind::SharedBoundary &&
                        hov_edge_idx >= 0 && hov_edge_idx < static_cast<int>(chords_vec.size())) {
                        hov_edge_t = chords_vec[static_cast<size_t>(hov_edge_idx)].end_sec;
                    } else if (hov_edge_kind == ChordEdgeKind::FirstStart) {
                        hov_edge_t = chords_vec.front().start_sec;
                    } else if (hov_edge_kind == ChordEdgeKind::LastEnd) {
                        hov_edge_t = chords_vec.back().end_sec;
                    } else {
                        hov_edge_kind = ChordEdgeKind::None;
                    }
                } else if (in_ch_or_gtr && loop_drag_target_ == LoopDragTarget::None && !duck_dragging_) {
                    float best_d = 1e9f;
                    auto try_edge = [&](ChordEdgeKind kind, int idx, double et, float grab_px) {
                        const float ex = time_to_x(et);
                        if (ex < l0.x - 2.0f || ex > l1.x + 2.0f) return;
                        const float d = std::abs(mp.x - ex);
                        if (d <= grab_px && d < best_d) {
                            best_d        = d;
                            hov_edge_kind = kind;
                            hov_edge_idx  = idx;
                            hov_edge_t    = et;
                        }
                    };

                    auto it_e = std::lower_bound(
                        chords_vec.begin(), chords_vec.end(), view_t0 - 0.5,
                        [](const ChordEvent& c, double t) { return c.end_sec < t; });
                    for (; it_e != chords_vec.end() && it_e->start_sec <= view_t1 + 0.5; ++it_e) {
                        const int ci = static_cast<int>(std::distance(chords_vec.begin(), it_e));
                        const float cw_l = time_to_x(it_e->end_sec) - time_to_x(it_e->start_sec);
                        if (ci == 0) {
                            const float g0 = std::min(5.5f, std::max(2.0f, 0.25f * cw_l));
                            try_edge(ChordEdgeKind::FirstStart, 0, it_e->start_sec, g0);
                        }
                        if (ci + 1 < static_cast<int>(chords_vec.size())) {
                            const auto& nxt = chords_vec[static_cast<size_t>(ci + 1)];
                            if (std::abs(nxt.start_sec - it_e->end_sec) < 0.05) {
                                const float cw_r = time_to_x(nxt.end_sec) - time_to_x(nxt.start_sec);
                                const float gp   = std::min(6.0f, std::max(2.0f, 0.28f * std::min(cw_l, cw_r)));
                                try_edge(ChordEdgeKind::SharedBoundary, ci, it_e->end_sec, gp);
                            }
                        } else {
                            const float gn = std::min(5.5f, std::max(2.0f, 0.25f * cw_l));
                            try_edge(ChordEdgeKind::LastEnd, ci, it_e->end_sec, gn);
                        }
                    }
                }
            }

            const bool edge_active = (hov_edge_kind != ChordEdgeKind::None);
            const int cur_ch_idx   = live_sep_all ? -1 : find_chord_index_at(chords_vec, play_s);
            const int hov_ch_idx   = (!live_sep_all && in_ch_or_gtr && !edge_active)
                                         ? find_chord_index_at(chords_vec, hov_lane_t)
                                         : -1;
            const ImVec4 gold_lbl = detail::legible_gold(th);

            auto it_ch = std::lower_bound(
                chords_vec.begin(), chords_vec.end(), view_t0,
                [](const ChordEvent& c, double t) { return c.end_sec < t; });
            for (; it_ch != chords_vec.end() && it_ch->start_sec <= view_t1; ++it_ch) {
                const size_t ci = static_cast<size_t>(std::distance(chords_vec.begin(), it_ch));
                const auto& ch  = *it_ch;
                const float x0  = std::max(l0.x, time_to_x(ch.start_sec));
                const float x1  = std::min(l1.x, time_to_x(ch.end_sec));
                if (x1 <= x0 + 2.0f) continue;
                const float cw  = x1 - x0;
                const bool cur  = (static_cast<int>(ci) == cur_ch_idx);
                const bool edge_adj = edge_active && (
                    (hov_edge_kind == ChordEdgeKind::SharedBoundary &&
                     (static_cast<int>(ci) == hov_edge_idx || static_cast<int>(ci) == hov_edge_idx + 1)) ||
                    (hov_edge_kind == ChordEdgeKind::FirstStart && ci == 0) ||
                    (hov_edge_kind == ChordEdgeKind::LastEnd && static_cast<int>(ci) == hov_edge_idx));
                const bool hov  = (static_cast<int>(ci) == hov_ch_idx) || edge_adj;
                const ImVec4 base_c = cur ? th.accent : top_tint(ch);
                const ImVec4 bgc    = hov ? detail::hover_shift(base_c, th.is_light, edge_adj ? 0.08f : 0.11f) : base_c;
                const ImVec2 p0(x0 + 1.0f, cy0 + 1.0f);
                const ImVec2 p1(x1 - 1.0f, cy_lbl1 - 1.0f);
                dl->AddRectFilled(p0, p1, detail::to_u32(bgc, (cur || hov) ? 0.96f : 0.92f), 3.0f);
                dl->AddRect(p0, p1,
                            detail::to_u32(edge_adj ? gold_lbl : (hov ? th.text_primary : (cur ? gold_lbl : th.border)), 0.92f),
                            3.0f, (cur || hov) ? 1.6f : 1.0f);
                if (cw >= 14.0f) {
                    const std::string lbl = ch.label(transpose_i);
                    const ImU32 txt_col   = detail::to_u32(cur ? detail::contrast_ink(th.accent) : th.text_primary);
                    dl->PushClipRect(ImVec2(p0.x + 2.0f, p0.y), ImVec2(p1.x - 2.0f, p1.y), true);
                    dl->AddText(ImVec2(x0 + 5.0f, cy0 + 3.0f), txt_col, lbl.c_str());
                    if (cw >= 68.0f && ch.root_pc >= 0) {
                        const std::string rn = top_roman(ch);
                        const float rw = ImGui::CalcTextSize(rn.c_str()).x;
                        if (ImGui::CalcTextSize(lbl.c_str()).x + rw + 14.0f < cw) {
                            dl->AddText(ImVec2(p1.x - rw - 5.0f, cy0 + 3.0f),
                                        detail::to_u32(cur ? detail::contrast_ink(th.accent) : th.text_secondary, 0.85f),
                                        rn.c_str());
                        }
                    }
                    dl->PopClipRect();
                }

                // Guitar Chord Diagram directly beneath this chord label!
                if (gtr_h > 0.0f) {
                    const ImVec2 gp0(x0 + 1.0f, gy0 + 1.5f);
                    const ImVec2 gp1(x1 - 1.0f, gy1 - 1.5f);
                    const ImVec4 gbg = cur ? detail::mix_col(th.bg_header, th.accent, 0.24f)
                                           : (hov ? detail::hover_shift(th.bg_header, th.is_light, 0.07f) : th.bg_header);
                    dl->AddRectFilled(gp0, gp1, detail::to_u32(gbg, 0.94f), 3.0f);
                    dl->AddRect(gp0, gp1,
                                detail::to_u32(edge_adj ? gold_lbl : (hov ? th.text_primary : (cur ? gold_lbl : th.border_subtle)), (cur || hov) ? 0.96f : 0.78f),
                                3.0f, (cur || hov) ? 1.5f : 1.0f);

                    dl->PushClipRect(ImVec2(gp0.x + 1.5f, gp0.y + 1.0f), ImVec2(gp1.x - 1.5f, gp1.y - 1.0f), true);
                    const float in_w = gp1.x - gp0.x;
                    if (ch.root_pc < 0) {
                        if (in_w >= 18.0f) {
                            dl->AddText(ImVec2(gp0.x + (in_w - 8.0f) * 0.5f, gy0 + 25.0f), detail::to_u32(th.text_disabled), "N");
                        }
                    } else if (in_w >= 44.0f) {
                        const auto frets             = guitar_voicing_for_chord(ch, guitar_tr, gtr_tuning);
                        const std::string played_lbl = ch.label(shape_lbl_tr);
                        const bool show_shape_lbl    = (capo_fret > 0 || tuning_spec.shape_offset != 0);
                        if (show_shape_lbl && in_w >= 88.0f) {
                            // Show capo/detuned played shape name on left + crisp diagram right beside it
                            const float lw = std::min(in_w * 0.42f, ImGui::CalcTextSize(played_lbl.c_str()).x + 8.0f);
                            dl->AddText(ImVec2(gp0.x + 5.0f, gy0 + 24.0f), detail::to_u32(gold_lbl), played_lbl.c_str());
                            const float avail_dw = in_w - lw - 18.0f;
                            const float fw       = std::clamp(avail_dw, 30.0f, 54.0f);
                            const float fh       = 44.0f;
                            const float fx       = gp0.x + lw + std::max(2.0f, (avail_dw - fw) * 0.5f);
                            draw_guitar_chord_diagram(dl, ImVec2(fx, gy0 + 13.0f), fw, fh, frets, th, true, capo_fret > 0, &tuning_spec.string_names);
                        } else if (show_shape_lbl) {
                            // Compact stacked shape label + fretboard
                            dl->AddText(ImVec2(gp0.x + 4.0f, gy0 + 2.0f), detail::to_u32(gold_lbl), played_lbl.c_str());
                            const float fw = std::clamp(in_w - 18.0f, 28.0f, 46.0f);
                            const float fh = 34.0f;
                            const float fx = gp0.x + std::max(2.0f, (in_w - fw) * 0.5f - 4.0f);
                            draw_guitar_chord_diagram(dl, ImVec2(fx, gy0 + 26.0f), fw, fh, frets, th, true, capo_fret > 0, &tuning_spec.string_names);
                        } else {
                            // Concert/native tuning (capo 0): center roomy guitar diagram with margin for 2-digit fret labels
                            const float fw = std::clamp(in_w - 20.0f, 32.0f, 60.0f);
                            const float fh = 46.0f;
                            const float fx = gp0.x + std::max(2.0f, (in_w - fw) * 0.5f - 4.0f);
                            draw_guitar_chord_diagram(dl, ImVec2(fx, gy0 + 12.0f), fw, fh, frets, th, true, false, &tuning_spec.string_names);
                        }
                    } else if (in_w >= 14.0f) {
                        const std::string played_lbl = ch.label(shape_lbl_tr);
                        const bool show_shape_lbl    = (capo_fret > 0 || tuning_spec.shape_offset != 0);
                        dl->AddText(ImVec2(gp0.x + 3.0f, gy0 + 25.0f),
                                    detail::to_u32(show_shape_lbl ? gold_lbl : th.text_secondary),
                                    played_lbl.c_str());
                    }
                    dl->PopClipRect();
                }
            }

            // Highlight active / hovered chord edge resize handle across Chord + Guitar lanes
            if (edge_active) {
                const float ex = time_to_x(hov_edge_t);
                if (ex >= l0.x - 2.0f && ex <= l1.x + 2.0f) {
                    const bool dragging_now = (chord_edge_drag_kind_ != ChordEdgeKind::None);
                    const ImVec4 col        = dragging_now ? th.text_primary : gold_lbl;
                    dl->AddLine(ImVec2(ex, cy0 + 1.0f), ImVec2(ex, gy1 - 1.0f),
                                detail::to_u32(col, dragging_now ? 0.98f : 0.90f),
                                dragging_now ? 2.8f : 2.2f);
                    const float pill_cy = 0.5f * (cy0 + cy_lbl1);
                    dl->AddRectFilled(ImVec2(ex - 2.5f, pill_cy - 6.5f), ImVec2(ex + 2.5f, pill_cy + 6.5f),
                                      detail::to_u32(col, 0.96f), 2.0f);
                }
            }

            // Synthesized Sine/Triangle Chords waveform strip directly underneath chord blocks!
            if (ch_wf_h > 4.0f) {
                const float wy0  = cy_lbl1 + 0.5f;
                const float wy1  = cy1 - 1.0f;
                const float wmid = 0.5f * (wy0 + wy1);
                const float whlf = std::max(2.0f, 0.5f * (wy1 - wy0) - 1.5f);
                dl->AddRectFilled(ImVec2(l0.x, wy0), ImVec2(l1.x, wy1),
                                  detail::to_u32(th.bg_header, sess.chords_mixer.mute ? 0.50f : 0.72f));
                dl->AddLine(ImVec2(l0.x, wmid), ImVec2(l1.x, wmid), detail::to_u32(th.border_subtle, 0.35f), 1.0f);
                if (!chords_waveform_.empty() && chords_waveform_.sample_rate > 0 && chords_waveform_.samples_per_bucket > 0) {
                    const double b_per_sec = static_cast<double>(chords_waveform_.sample_rate) /
                                             static_cast<double>(chords_waveform_.samples_per_bucket);
                    const ImU32 wf_col = detail::to_u32(
                        sess.chords_mixer.mute ? detail::mix_col(th.text_secondary, th.accent, 0.42f) : th.accent,
                        sess.chords_mixer.mute ? 0.68f : 0.94f);
                    const int px_w     = std::max(1, static_cast<int>(l1.x - l0.x));
                    const int max_b    = static_cast<int>(chords_waveform_.max_val.size()) - 1;
                    const double inv_p = 1.0 / static_cast<double>(px_per_s);
                    for (int px = 0; px < px_w; px += 2) {
                        const double t_a = view_t0 + static_cast<double>(px) * inv_p;
                        const double t_b = t_a + 2.0 * inv_p;
                        if (t_b < 0.0 || t_a > dur) continue;
                        const int b0 = std::clamp(static_cast<int>(std::floor(t_a * b_per_sec)), 0, max_b);
                        const int b1 = std::clamp(static_cast<int>(std::ceil(t_b * b_per_sec)), b0, max_b);
                        float lo = 0.0f, hi = 0.0f;
                        sample_waveform_span(chords_waveform_, b0, b1, lo, hi);
                        const float pk  = std::max(std::abs(hi), std::abs(lo));
                        const float hpx = std::clamp(pk * 2.55f, 0.0f, 1.0f) * whlf;
                        if (hpx > 0.5f) {
                            const float x = l0.x + static_cast<float>(px);
                            dl->AddRectFilled(ImVec2(x, wmid - hpx), ImVec2(x + 1.8f, wmid + hpx), wf_col);
                        }
                    }
                }
            }
        }
        dl->AddLine(ImVec2(px_play, l0.y), ImVec2(px_play, l1.y), detail::to_u32(th.playhead), 1.6f);
        dl->PopClipRect();

        // Click / double-click / edge-resize / zoom interaction on Section, Chord & Guitar lanes
        ImGui::SetCursorScreenPos(l0);
        ImGui::InvisibleButton("##harmony_lanes_hit", ImVec2(wave_w, lanes_h),
                               ImGuiButtonFlags_MouseButtonLeft | ImGuiButtonFlags_MouseButtonRight | ImGuiButtonFlags_MouseButtonMiddle);
        if (ImGui::IsItemHovered() && chord_edge_drag_kind_ == ChordEdgeKind::None) {
            if (!live_sep_all) {
                ImGui::SetMouseCursor(hov_edge_kind != ChordEdgeKind::None ? ImGuiMouseCursor_ResizeEW : ImGuiMouseCursor_Hand);
            }
            if (std::abs(io.MouseWheel) > 0.0f) {
                const double anchor_t = x_to_time(mp.x);
                const float new_px = std::clamp(project_.ui.timeline_px_per_sec * std::pow(1.18f, io.MouseWheel), 3.0f, 600.0f);
                project_.ui.timeline_px_per_sec = new_px;
                const float nm = std::max(0.0f, static_cast<float>(dur) - (wave_w / new_px) * 0.98f);
                timeline_scroll_s_ = std::clamp(static_cast<float>(anchor_t - static_cast<double>(mp.x - r_min.x) / new_px), 0.0f, nm);
            }
            if (std::abs(io.MouseWheelH) > 0.0f) {
                timeline_scroll_s_ = std::clamp(timeline_scroll_s_ + io.MouseWheelH * (95.0f / px_per_s), 0.0f, max_scroll);
            }
            if (ImGui::IsMouseDragging(ImGuiMouseButton_Middle)) {
                timeline_scroll_s_ = std::clamp(timeline_scroll_s_ - io.MouseDelta.x / px_per_s, 0.0f, max_scroll);
            }
            if (!live_sep_all) {
            const double ct = std::clamp(x_to_time(mp.x), 0.0, dur);
            const bool in_sec = (sec_h > 0.0f && mp.y < l0.y + sec_h);
            const bool in_gtr = (gtr_h > 0.0f && mp.y >= l0.y + sec_h + ch_h);
            if (hov_edge_kind != ChordEdgeKind::None && !sess.harmony.chords.empty()) {
                if (hov_edge_kind == ChordEdgeKind::SharedBoundary &&
                    hov_edge_idx >= 0 && hov_edge_idx + 1 < static_cast<int>(sess.harmony.chords.size())) {
                    const auto& cl = sess.harmony.chords[static_cast<size_t>(hov_edge_idx)];
                    const auto& cr = sess.harmony.chords[static_cast<size_t>(hov_edge_idx + 1)];
                    ImGui::SetTooltip("Resize boundary: %s | %s — drag to adjust (Alt bypasses Snap)",
                                      cl.label(transpose_i).c_str(), cr.label(transpose_i).c_str());
                } else {
                    const auto& ce = (hov_edge_kind == ChordEdgeKind::FirstStart)
                                         ? sess.harmony.chords.front()
                                         : sess.harmony.chords.back();
                    ImGui::SetTooltip("Resize chord edge (%s) — drag to adjust (Alt bypasses Snap)",
                                      ce.label(transpose_i).c_str());
                }
                if (ImGui::IsMouseClicked(ImGuiMouseButton_Left)) {
                    chord_edge_drag_kind_  = hov_edge_kind;
                    chord_edge_drag_idx_   = hov_edge_idx;
                    chord_edge_drag_moved_ = false;
                    chord_edge_start_mx_   = mp.x;
                    chord_edge_orig_t_     = hov_edge_t;
                    chord_edge_before_ha_  = sess.harmony;
                } else if (ImGui::IsMouseClicked(ImGuiMouseButton_Right)) {
                    const int ci = find_chord_index_at(sess.harmony.chords, ct);
                    if (ci >= 0) {
                        chord_edit_idx_ = ci;
                        ImGui::OpenPopup("##ChordEditPop");
                    }
                }
            } else if (in_sec) {
                for (const auto& sec : sess.harmony.sections) {
                    if (ct >= sec.start_sec && ct < sec.end_sec) {
                        ImGui::SetTooltip("%s (click to jump, double-click to loop)", sec.label.c_str());
                        if (ImGui::IsMouseDoubleClicked(ImGuiMouseButton_Left)) {
                            project_.ui.loop_start_sec = sec.start_sec;
                            project_.ui.loop_end_sec   = sec.end_sec;
                            project_.ui.loop_enabled   = true;
                            audio_.set_loop(true, sec.start_sec, sec.end_sec);
                            audio_.seek_seconds(sec.start_sec);
                        } else if (ImGui::IsMouseClicked(ImGuiMouseButton_Left)) {
                            audio_.seek_seconds(sec.start_sec);
                        }
                        break;
                    }
                }
            } else {
                const int ci = find_chord_index_at(sess.harmony.chords, ct);
                if (ci >= 0) {
                    const auto& ch = sess.harmony.chords[static_cast<size_t>(ci)];
                    if (in_gtr && (capo_fret > 0 || tuning_spec.shape_offset != 0)) {
                        ImGui::SetTooltip("Guitar [%s]: %s shape (Capo %d -> sounds %s)\nDrag edges = resize | Click = seek | Double-click = loop | Right-click = edit",
                                          tuning_spec.short_name, ch.label(shape_lbl_tr).c_str(), capo_fret, ch.label(transpose_i).c_str());
                    } else if (in_gtr && gtr_tuning != GuitarTuning::Standard) {
                        ImGui::SetTooltip("Guitar [%s (%s)]: %s\nDrag edges = resize | Click = seek | Double-click = loop | Right-click = edit",
                                          tuning_spec.short_name, tuning_spec.notes_label, ch.label(transpose_i).c_str());
                    } else {
                        ImGui::SetTooltip("Chord: %s (drag edges = resize | click = seek | dbl-click = loop | right-click = edit)", ch.label(transpose_i).c_str());
                    }
                    if (ImGui::IsMouseDoubleClicked(ImGuiMouseButton_Left)) {
                        project_.ui.loop_start_sec = ch.start_sec;
                        project_.ui.loop_end_sec   = ch.end_sec;
                        project_.ui.loop_enabled   = true;
                        audio_.set_loop(true, ch.start_sec, ch.end_sec);
                        audio_.seek_seconds(ch.start_sec);
                    } else if (ImGui::IsMouseClicked(ImGuiMouseButton_Left)) {
                        audio_.seek_seconds(ch.start_sec);
                    } else if (ImGui::IsMouseClicked(ImGuiMouseButton_Right)) {
                        chord_edit_idx_ = ci;
                        ImGui::OpenPopup("##ChordEditPop");
                    }
                }
            }
            } // !live_sep_all
        }

        // Active chord block edge drag handling (mouse-delta based, Esc cancels, single Undo commit on release)
        if (chord_edge_drag_kind_ != ChordEdgeKind::None) {
            if (live_sep_all || ImGui::IsKeyPressed(ImGuiKey_Escape)) {
                sess.harmony           = chord_edge_before_ha_;
                chord_edge_drag_kind_  = ChordEdgeKind::None;
                chord_edge_drag_idx_   = -1;
                chord_edge_drag_moved_ = false;
            } else if (ImGui::IsMouseDown(ImGuiMouseButton_Left)) {
                ImGui::SetMouseCursor(ImGuiMouseCursor_ResizeEW);
                const float dx_px = mp.x - chord_edge_start_mx_;
                if (!chord_edge_drag_moved_ && std::abs(dx_px) >= 3.0f) chord_edge_drag_moved_ = true;
                if (chord_edge_drag_moved_) {
                    const double raw_t     = chord_edge_orig_t_ + static_cast<double>(dx_px) / px_per_s;
                    const double snapped_t = snap_time_to_grid(raw_t, bg, dur, io.KeyAlt);
                    resize_chord_edge(sess.harmony.chords, chord_edge_drag_kind_, chord_edge_drag_idx_, snapped_t, dur, 0.10);

                    double cur_t = snapped_t;
                    char tbuf[24];
                    if (chord_edge_drag_kind_ == ChordEdgeKind::SharedBoundary &&
                        chord_edge_drag_idx_ >= 0 &&
                        chord_edge_drag_idx_ + 1 < static_cast<int>(sess.harmony.chords.size())) {
                        const auto& cl = sess.harmony.chords[static_cast<size_t>(chord_edge_drag_idx_)];
                        const auto& cr = sess.harmony.chords[static_cast<size_t>(chord_edge_drag_idx_ + 1)];
                        cur_t = cl.end_sec;
                        format_short_clock(cur_t, tbuf, sizeof(tbuf));
                        ImGui::SetTooltip("%s  |  %s  (%s)%s",
                                          cl.label(transpose_i).c_str(), cr.label(transpose_i).c_str(),
                                          tbuf, io.KeyAlt ? "  [Free]" : "");
                    } else if (!sess.harmony.chords.empty()) {
                        const auto& ce = (chord_edge_drag_kind_ == ChordEdgeKind::FirstStart)
                                             ? sess.harmony.chords.front()
                                             : sess.harmony.chords.back();
                        cur_t = (chord_edge_drag_kind_ == ChordEdgeKind::FirstStart) ? ce.start_sec : ce.end_sec;
                        format_short_clock(cur_t, tbuf, sizeof(tbuf));
                        ImGui::SetTooltip("%s edge  (%s)%s",
                                          ce.label(transpose_i).c_str(), tbuf, io.KeyAlt ? "  [Free]" : "");
                    }
                }
            } else {
                const bool moved = chord_edge_drag_moved_;
                bool actually_changed = false;
                if (moved && sess.harmony.chords.size() == chord_edge_before_ha_.chords.size()) {
                    for (size_t i = 0; i < sess.harmony.chords.size(); ++i) {
                        if (std::abs(sess.harmony.chords[i].start_sec - chord_edge_before_ha_.chords[i].start_sec) > 1e-4 ||
                            std::abs(sess.harmony.chords[i].end_sec   - chord_edge_before_ha_.chords[i].end_sec)   > 1e-4) {
                            actually_changed = true;
                            break;
                        }
                    }
                }
                chord_edge_drag_kind_  = ChordEdgeKind::None;
                chord_edge_drag_idx_   = -1;
                chord_edge_drag_moved_ = false;
                if (actually_changed) {
                    capo_sugg_dirty_ = true;
                    simp_cache_sig_  = 0;
                    history_.record_applied(std::make_unique<HarmonyTransitionCommand>(
                        "Resize Chord Boundary", chord_edge_before_ha_, sess.harmony));
                    ensure_chords_synth_synced();
                    status_msg_ = "Resized chord block boundary.";
                }
            }
        }
        render_chord_edit_popup("##ChordEditPop");
    }

    // Scrollable stem rows (exact inner vertical budget -> zero overflow in ##StemTracksArea!)
    const float hscroll_h = (max_scroll > 0.01f) ? (18.0f + item_sp_y) : 0.0f;
    const float rows_h    = std::max(40.0f, area_av.y - ruler_h - lanes_h - 2.0f - hscroll_h);
    ImGui::SetCursorScreenPos(ImVec2(area_p0.x, r_max.y + lanes_h + 2.0f));
    // Disable default ImGui mouse-wheel scroll here so zooming waveforms NEVER bounces tracks vertically;
    // instead scroll tracks smoothly when wheeling over the left header column or holding Shift!
    ImGui::PushStyleVar(ImGuiStyleVar_ItemSpacing, ImVec2(ImGui::GetStyle().ItemSpacing.x, 0.0f));
    ImGui::BeginChild("##StemRowsScroll", ImVec2(0.0f, rows_h), ImGuiChildFlags_None, ImGuiWindowFlags_NoScrollWithMouse);
    if (ImGui::IsWindowHovered(ImGuiHoveredFlags_ChildWindows) && std::abs(io.MouseWheel) > 0.0f &&
        (mp.x < r_min.x || io.KeyShift)) {
        const float max_sy = ImGui::GetScrollMaxY();
        if (max_sy > 0.0f) {
            ImGui::SetScrollY(std::clamp(ImGui::GetScrollY() - io.MouseWheel * 44.0f, 0.0f, max_sy));
        }
    }

    const auto& active_stems = sess.active_stems();
    int visible_stems = 0;
    for (int s = 0; s < kNumStems; ++s) {
        const size_t idx  = static_cast<size_t>(s);
        const auto   sk   = static_cast<StemKind>(s);
        const bool stem_extracting =
            (live_sep_all && ((live_sep_target_mask_ & (1u << s)) != 0)) ||
            (live_sep_one && sk == live_single_target_stem_);
        const bool skipped = !stem_extracting && ((sess.extracted_stem_mask & (1u << s)) == 0);
        const bool empty   = skipped || (!stem_extracting && (active_stems[idx].empty() || sess.stem_rms_db[idx] < -58.0f));
        if (empty && !project_.ui.show_silent_stems) continue;
        ++visible_stems;
    }
    // Adaptively expand waveform rows (up to 76px) when few stems are visible so Studio fills the canvas cleanly!
    const float kRowH = (visible_stems > 0 && visible_stems <= 6)
                            ? std::clamp(std::floor(rows_h / static_cast<float>(visible_stems)), 54.0f, 76.0f)
                            : 54.0f;
    const float scroll_top = ImGui::GetWindowPos().y;
    const float scroll_bot = scroll_top + rows_h;

    for (int s = 0; s < kNumStems; ++s) {
        const size_t idx  = static_cast<size_t>(s);
        const auto   sk   = static_cast<StemKind>(s);
        const bool stem_extracting =
            (live_sep_all && ((live_sep_target_mask_ & (1u << s)) != 0)) ||
            (live_sep_one && sk == live_single_target_stem_);
        const bool skipped = !stem_extracting && ((sess.extracted_stem_mask & (1u << s)) == 0);
        const bool empty   = skipped || (!stem_extracting && (active_stems[idx].empty() || sess.stem_rms_db[idx] < -58.0f));
        if (empty && !project_.ui.show_silent_stems) continue;

        const bool selected = (project_.ui.selected_stem == sk);
        auto& mx            = sess.track_mixer[idx];
        const ImVec4 scol   = stem_color_vec4(sk, 1.0f);

        ImGui::PushID(s);
        const ImVec2 row_p0 = ImGui::GetCursorScreenPos();
        const ImVec2 row_p1(row_p0.x + header_w + wave_w, row_p0.y + kRowH);
        // Cull completely offscreen rows inside the vertical scroll view (unless actively dragging a duck region on this stem)
        if ((!duck_dragging_ || duck_drag_stem_ != s) &&
            (row_p1.y < scroll_top - kRowH || row_p0.y > scroll_bot + kRowH)) {
            ImGui::Dummy(ImVec2(header_w + wave_w, kRowH));
            ImGui::PopID();
            continue;
        }
        ImDrawList* rdl     = ImGui::GetWindowDrawList();
        const float hdr_y0  = row_p0.y + std::floor((kRowH - 2.0f - 44.0f) * 0.5f);

        // Compact full-width Row Header Card (260px — zero wasted right space!)
        const ImVec2 hdr_max(row_p0.x + header_w - 4.0f, row_p1.y - 2.0f);
        const bool hdr_hov = no_pop && mp.x >= row_p0.x && mp.x <= hdr_max.x && mp.y >= row_p0.y && mp.y <= hdr_max.y;
        const ImVec4 hdr_bg = selected ? th.bg_header_sel
                                       : (hdr_hov ? detail::hover_shift(th.bg_header, th.is_light, 0.05f) : th.bg_header);
        rdl->AddRectFilled(row_p0, hdr_max, detail::to_u32(hdr_bg), 4.0f);
        rdl->AddRectFilled(row_p0, ImVec2(row_p0.x + (hdr_hov ? 5.5f : 4.5f), hdr_max.y),
                           detail::to_u32(scol, skipped ? 0.45f : 1.0f), 2.0f);
        if (selected || hdr_hov) {
            rdl->AddRect(row_p0, hdr_max, detail::to_u32(scol, selected ? 0.92f : 0.45f), 4.0f, selected ? 1.6f : 1.0f);
        }

        // Top line inside header (spans full 260px cleanly): Stem name + [Extract button if skipped, else 10-LED VU meter + dB]
        ImGui::SetCursorScreenPos(ImVec2(row_p0.x + 8.0f, hdr_y0));
        ImGui::PushStyleColor(ImGuiCol_Button, ImVec4(0, 0, 0, 0));
        ImGui::PushStyleColor(ImGuiCol_ButtonHovered, detail::with_alpha(scol, 0.20f));
        ImGui::PushStyleColor(ImGuiCol_Text, skipped ? th.text_secondary : th.text_primary);
        ImGui::PushStyleVar(ImGuiStyleVar_FramePadding, ImVec2(4.0f, 2.0f));
        ImGui::PushStyleVar(ImGuiStyleVar_ButtonTextAlign, ImVec2(0.0f, 0.5f));
        if (ImGui::Button(kStemRouting[idx].display_name, ImVec2(skipped ? 136.0f : 112.0f, 20.0f))) {
            select_stem(sk);
        }
        ImGui::PopStyleVar(2);
        ImGui::PopStyleColor(3);
        if (ImGui::IsItemHovered()) {
            ImGui::SetTooltip("Select %s track", kStemRouting[idx].display_name);
        }

        if (stem_extracting) {
            // Live extraction bar + percentage badge while this stem's waveform fills in window-by-window!
            double done_sec = 0.0;
            for (const auto& r : live_stem_processed_ranges_[idx]) {
                done_sec += std::max(0.0, r.second - r.first);
            }
            const float stem_frac = std::clamp(static_cast<float>(done_sec / std::max(0.1, dur)), 0.0f, 1.0f);
            const ImVec2 mp0(row_p0.x + 124.0f, hdr_y0 + 5.0f);
            const ImVec2 mp1(row_p0.x + 212.0f, hdr_y0 + 14.0f);
            rdl->AddRectFilled(mp0, mp1, detail::to_u32(th.bg_canvas), 3.0f);
            if (stem_frac > 0.005f) {
                rdl->AddRectFilled(mp0, ImVec2(mp0.x + (mp1.x - mp0.x) * stem_frac, mp1.y),
                                   detail::to_u32(scol, 0.90f), 3.0f);
            } else {
                const float ph  = static_cast<float>(std::fmod(ImGui::GetTime() * 1.1, 1.0));
                const float rw  = 24.0f;
                const float rx0 = mp0.x + ph * (mp1.x - mp0.x - rw);
                rdl->AddRectFilled(ImVec2(rx0, mp0.y), ImVec2(rx0 + rw, mp1.y), detail::to_u32(scol, 0.72f), 3.0f);
            }
            rdl->AddRect(mp0, mp1, detail::to_u32(scol, 0.55f), 3.0f);
            char live_lbl[16];
            if (stem_frac > 0.01f) std::snprintf(live_lbl, sizeof(live_lbl), "%3.0f%%", stem_frac * 100.0f);
            else std::snprintf(live_lbl, sizeof(live_lbl), "LIVE");
            const float lw = ImGui::CalcTextSize(live_lbl).x;
            rdl->AddText(ImVec2(hdr_max.x - lw - 5.0f, hdr_y0 + 2.0f), detail::to_u32(scol), live_lbl);
        } else if (skipped) {
            // Track was skipped during analysis — show on-demand "Extract" button instead of VU meter with "-inf"!
            ImGui::SetCursorScreenPos(ImVec2(row_p0.x + 148.0f, hdr_y0));
            const ImVec4 ext_bg  = detail::mix_col(th.bg_button, th.cta_green, th.is_light ? 0.32f : 0.30f);
            const ImVec4 ext_hov = detail::mix_col(th.bg_button_hover, th.cta_green, th.is_light ? 0.48f : 0.46f);
            const ImVec4 ext_fg  = th.is_light ? detail::contrast_ink(ext_bg) : detail::lift(th.cta_green, 0.30f);
            ImGui::BeginDisabled(is_busy());
            ImGui::PushStyleColor(ImGuiCol_Button, ext_bg);
            ImGui::PushStyleColor(ImGuiCol_ButtonHovered, ext_hov);
            ImGui::PushStyleColor(ImGuiCol_ButtonActive, th.cta_green);
            ImGui::PushStyleColor(ImGuiCol_Text, ext_fg);
            ImGui::PushStyleVar(ImGuiStyleVar_FramePadding, ImVec2(6.0f, 2.0f));
            if (ImGui::Button("Extract##stem_ext", ImVec2(106.0f, 20.0f))) {
                start_extract_single_stem_async(sk);
            }
            ImGui::PopStyleVar();
            ImGui::PopStyleColor(4);
            ImGui::EndDisabled();
            if (ImGui::IsItemHovered(ImGuiHoveredFlags_AllowWhenDisabled)) {
                const auto algo_used = sess.used_separator_kind;
                constexpr uint16_t kHt6  = (1u << 0) | (1u << 1) | (1u << 2) | (1u << 3) | (1u << 5) | (1u << 8);
                constexpr uint16_t kHt4  = (1u << 0) | (1u << 1) | (1u << 2) | (1u << 3);
                constexpr uint16_t kRf2  = (1u << 2) | (1u << 8);
                constexpr uint16_t kSf4  = (1u << 0) | (1u << 1) | (1u << 2) | (1u << 8);
                constexpr uint16_t kSf3  = (1u << 0) | (1u << 1) | (1u << 2);
                const uint16_t sbit      = static_cast<uint16_t>(1u << s);
                SeparatorKind run_kind   = SeparatorKind::DeFormer12;
                if (pipeline_ && !is_busy()) {
                    run_kind = pipeline_->resolve_single_stem_backend(algo_used, sk);
                } else if (algo_used == SeparatorKind::StemFissionSmall) {
                    run_kind = (sbit & kSf4) ? SeparatorKind::StemFissionSmall
                                             : ((sbit & kHt6) ? SeparatorKind::HTDemucs6 : SeparatorKind::DeFormer12);
                } else if (algo_used == SeparatorKind::StemFissionLarge) {
                    run_kind = (sbit & kSf4) ? SeparatorKind::StemFissionLarge
                                             : ((sbit & kHt6) ? SeparatorKind::HTDemucs6 : SeparatorKind::DeFormer12);
                } else if (algo_used == SeparatorKind::StemFissionHybrid) {
                    run_kind = (sbit & kSf3) ? SeparatorKind::StemFissionSmall
                                             : ((sbit & kHt6) ? SeparatorKind::HTDemucs6 : SeparatorKind::DeFormer12);
                } else if (algo_used == SeparatorKind::DeFormer12) {
                    run_kind = SeparatorKind::DeFormer12;
                } else if (algo_used == SeparatorKind::Hybrid) {
                    run_kind = (sbit & kHt4) ? SeparatorKind::HTDemucs6 : SeparatorKind::DeFormer12;
                } else if (algo_used == SeparatorKind::RoFormerKaraoke) {
                    run_kind = (sbit & kRf2) ? SeparatorKind::RoFormerKaraoke
                                             : ((sbit & kHt6) ? SeparatorKind::HTDemucs6 : SeparatorKind::DeFormer12);
                } else if (algo_used == SeparatorKind::RoFormerHybrid) {
                    run_kind = (sk == StemKind::Vocals) ? SeparatorKind::RoFormerKaraoke
                                                        : ((sbit & kHt6) ? SeparatorKind::HTDemucs6 : SeparatorKind::DeFormer12);
                } else {
                    run_kind = (sbit & kHt6) ? SeparatorKind::HTDemucs6 : SeparatorKind::DeFormer12;
                }
                ImGui::SetTooltip("Extract %s only (%s) — drops all other outputs and keeps existing tracks untouched",
                                  kStemRouting[idx].display_name, separator_kind_display_name(run_kind));
            }
        } else {
            // 10-LED segmented live meter + right-aligned dB numeric readout filling right side of row 1
            const float live_lvl = audio_.is_playing()
                                       ? std::clamp(audio_.stem_meter_level(s) * 1.4f, 0.0f, 1.0f)
                                       : std::clamp((sess.stem_rms_db[idx] + 54.0f) / 48.0f, 0.0f, 1.0f);
            const float led_x0 = row_p0.x + 123.0f;
            const float led_y0 = hdr_y0 + 4.0f;
            for (int b = 0; b < 10; ++b) {
                const float thr = static_cast<float>(b + 1) / 10.5f;
                const bool lit  = !mx.mute && (live_lvl >= thr);
                const ImVec4 c  = (b >= 8) ? th.danger : (b >= 6 ? th.warning_gold : th.cta_green);
                rdl->AddRectFilled(ImVec2(led_x0 + b * 8.6f, led_y0), ImVec2(led_x0 + b * 8.6f + 6.4f, led_y0 + 10.0f),
                                   detail::to_u32(lit ? c : th.bg_canvas, lit ? 0.95f : 0.72f), 1.5f);
            }
            char db_lbl[16];
            if (mx.mute) std::snprintf(db_lbl, sizeof(db_lbl), "MUTE");
            else if (sess.stem_rms_db[idx] < -60.0f) std::snprintf(db_lbl, sizeof(db_lbl), "-inf");
            else std::snprintf(db_lbl, sizeof(db_lbl), "%.0fdB", sess.stem_rms_db[idx]);
            if (ui_fonts().mono) ImGui::PushFont(ui_fonts().mono);
            const float db_w = ImGui::CalcTextSize(db_lbl).x;
            rdl->AddText(ImVec2(hdr_max.x - db_w - 5.0f, hdr_y0 + 2.0f),
                         detail::to_u32(mx.mute ? detail::legible_text(th, th.danger) : th.text_disabled), db_lbl);
            if (ui_fonts().mono) ImGui::PopFont();
        }

        // Bottom line inside header (spans full 260px cleanly): M, S, Gain fader, Bipolar Pan slider, EQ button
        ImGui::BeginDisabled(skipped || stem_extracting);
        ImGui::SetCursorScreenPos(ImVec2(row_p0.x + 8.0f, hdr_y0 + 22.0f));
        ImGui::PushStyleVar(ImGuiStyleVar_FramePadding, ImVec2(2.0f, 2.0f));
        if (daw_widgets::styled_button("M", ImVec2(20.0f, 20.0f), th.danger, mx.mute)) {
            mx.mute = !mx.mute;
            audio_.sync_track_mixers(sess.track_mixer);
        }
        if (ImGui::IsItemHovered()) ImGui::SetTooltip("Mute %s", kStemRouting[idx].display_name);

        ImGui::SameLine(0.0f, 2.0f);
        if (daw_widgets::styled_button("S", ImVec2(20.0f, 20.0f), th.warning_gold, mx.solo)) {
            mx.solo = !mx.solo;
            audio_.sync_track_mixers(sess.track_mixer);
        }
        ImGui::PopStyleVar();
        if (ImGui::IsItemHovered()) ImGui::SetTooltip("Solo %s", kStemRouting[idx].display_name);

        ImGui::SameLine(0.0f, 4.0f);
        char g_lbl[16];
        std::snprintf(g_lbl, sizeof(g_lbl), "%.0f%%", mx.gain * 100.0f);
        if (daw_widgets::daw_fader("##g", &mx.gain, 0.0f, 2.0f, 1.0f, ImVec2(84.0f, 20.0f), scol, g_lbl, mx.mute, false)) {
            audio_.sync_track_mixers(sess.track_mixer);
        }
        if (ImGui::IsItemHovered()) ImGui::SetTooltip("Gain 0..200%% (drag to adjust, double-click to reset 100%%)");

        ImGui::SameLine(0.0f, 4.0f);
        if (daw_widgets::daw_pan_slider("##pan", &mx.pan, ImVec2(80.0f, 20.0f), th.accent, mx.mute, false)) {
            audio_.sync_track_mixers(sess.track_mixer);
        }
        if (ImGui::IsItemHovered()) ImGui::SetTooltip("Stereo Pan L..C..R (drag to adjust, double-click to center)");

        ImGui::SameLine(0.0f, 4.0f);
        ImGui::PushStyleVar(ImGuiStyleVar_FramePadding, ImVec2(2.0f, 2.0f));
        if (daw_widgets::styled_button("EQ", ImVec2(28.0f, 20.0f), th.accent_secondary, mx.eq.enabled)) {
            ImGui::OpenPopup("##EqPop");
        }
        ImGui::PopStyleVar();
        if (ImGui::IsItemHovered()) ImGui::SetTooltip("3-Band Studio EQ");
        if (ImGui::BeginPopup("##EqPop")) {
            ImGui::TextColored(scol, "%s — 3-Band EQ", kStemRouting[idx].display_name);
            bool chg = ImGui::Checkbox("Enable EQ", &mx.eq.enabled);
            bool band_chg = false;
            if (ImGui::SliderFloat("Low  (120 Hz)", &mx.eq.low_db, -12.0f, 12.0f, "%+.1f dB")) band_chg = true;
            if (ImGui::IsItemHovered() && ImGui::IsMouseDoubleClicked(ImGuiMouseButton_Left)) { mx.eq.low_db = 0.0f; band_chg = true; }
            if (ImGui::SliderFloat("Mid  (1.2 kHz)", &mx.eq.mid_db, -12.0f, 12.0f, "%+.1f dB")) band_chg = true;
            if (ImGui::IsItemHovered() && ImGui::IsMouseDoubleClicked(ImGuiMouseButton_Left)) { mx.eq.mid_db = 0.0f; band_chg = true; }
            if (ImGui::SliderFloat("High (6.5 kHz)", &mx.eq.high_db, -12.0f, 12.0f, "%+.1f dB")) band_chg = true;
            if (ImGui::IsItemHovered() && ImGui::IsMouseDoubleClicked(ImGuiMouseButton_Left)) { mx.eq.high_db = 0.0f; band_chg = true; }
            if (band_chg) {
                if (!mx.eq.enabled && (std::abs(mx.eq.low_db) > 0.05f || std::abs(mx.eq.mid_db) > 0.05f || std::abs(mx.eq.high_db) > 0.05f)) {
                    mx.eq.enabled = true;
                }
                chg = true;
            }
            if (ImGui::SmallButton("Flat")) { mx.eq.low_db = mx.eq.mid_db = mx.eq.high_db = 0.0f; chg = true; }
            if (chg) audio_.sync_track_mixers(sess.track_mixer);
            ImGui::EndPopup();
        }
        ImGui::EndDisabled();

        // Waveform lane canvas
        const ImVec2 w0(row_p0.x + header_w, row_p0.y);
        const ImVec2 w1(w0.x + wave_w, row_p1.y - 2.0f);
        const bool wf_hov_pre = no_pop && mp.x >= w0.x && mp.x <= w1.x && mp.y >= w0.y && mp.y <= w1.y;
        rdl->AddRectFilled(w0, w1, detail::to_u32(selected ? detail::hover_shift(th.bg_canvas, th.is_light, 0.025f)
                                                           : (wf_hov_pre ? detail::hover_shift(th.bg_canvas, th.is_light, 0.015f) : th.bg_canvas)), 3.0f);
        rdl->PushClipRect(w0, w1, true);

        // Subtle vertical Loop Region tint & boundary guides across all stem waveforms when Loop is enabled
        if (project_.ui.loop_enabled && lx1 > lx0 + 2.0f) {
            const float vl0 = std::max(w0.x, lx0);
            const float vl1 = std::min(w1.x, lx1);
            if (vl1 > vl0) {
                rdl->AddRectFilled(ImVec2(vl0, w0.y), ImVec2(vl1, w1.y),
                                   detail::to_u32(th.accent, th.is_light ? 0.06f : 0.07f));
            }
            if (lx0 >= w0.x && lx0 <= w1.x) {
                rdl->AddLine(ImVec2(lx0, w0.y), ImVec2(lx0, w1.y), detail::to_u32(th.accent, 0.40f), 1.0f);
            }
            if (lx1 >= w0.x && lx1 <= w1.x) {
                rdl->AddLine(ImVec2(lx1, w0.y), ImVec2(lx1, w1.y), detail::to_u32(th.accent, 0.40f), 1.0f);
            }
        }

        if (px_per_beat_s2 >= 6.0f && !bg.beats_sec.empty()) {
            auto it_bt = std::lower_bound(bg.beats_sec.begin(), bg.beats_sec.end(), view_t0 - 0.1);
            for (; it_bt != bg.beats_sec.end() && *it_bt <= view_t1 + 0.1; ++it_bt) {
                const float bx = time_to_x(*it_bt);
                rdl->AddLine(ImVec2(bx, w0.y), ImVec2(bx, w1.y), detail::to_u32(th.grid_beat, 0.22f), 1.0f);
            }
        }
        if (!bg.downbeats_sec.empty()) {
            auto it_db = std::lower_bound(bg.downbeats_sec.begin(), bg.downbeats_sec.end(), view_t0 - 0.5);
            for (; it_db != bg.downbeats_sec.end() && *it_db <= view_t1 + 0.5; ++it_db) {
                const float bx = time_to_x(*it_db);
                rdl->AddLine(ImVec2(bx, w0.y), ImVec2(bx, w1.y), detail::to_u32(th.grid_bar, 0.50f), 1.0f);
            }
        }

        if (stem_extracting) {
            draw_waveform_envelope_progressive(
                rdl, waveforms_[idx], &live_trimmed_mix_wf_, w0, w1, view_t0, px_per_s,
                detail::to_u32(scol, 0.94f),
                detail::to_u32(th.text_disabled, th.is_light ? 0.25f : 0.20f),
                live_stem_processed_ranges_[idx]);

            // Glowing active-window scanner band synchronized across all extracting stems!
            if (live_active_window_.second > live_active_window_.first + 0.01) {
                const float ax0 = std::max(w0.x, time_to_x(live_active_window_.first));
                const float ax1 = std::min(w1.x, time_to_x(live_active_window_.second));
                if (ax1 > ax0 + 1.0f) {
                    rdl->AddRectFilled(ImVec2(ax0, w0.y), ImVec2(ax1, w1.y),
                                       detail::to_u32(scol, th.is_light ? 0.16f : 0.20f));
                    const float phase  = static_cast<float>(std::fmod(ImGui::GetTime() * 0.9, 1.0));
                    const float beam_x = ax0 + phase * (ax1 - ax0);
                    rdl->AddLine(ImVec2(beam_x, w0.y), ImVec2(beam_x, w1.y), detail::to_u32(scol, 0.85f), 1.5f);
                    rdl->AddLine(ImVec2(ax0, w0.y), ImVec2(ax0, w1.y), detail::to_u32(scol, 0.70f), 1.2f);
                    rdl->AddLine(ImVec2(ax1, w0.y), ImVec2(ax1, w1.y), detail::to_u32(scol, 0.70f), 1.2f);
                }
            }
        } else if (skipped) {
            rdl->AddText(ImVec2(w0.x + 12.0f, w0.y + (kRowH - 18.0f) * 0.5f),
                         detail::to_u32(th.text_disabled, 0.85f),
                         "Skipped during analysis — click Extract to separate this stem");
        } else {
            draw_waveform_envelope(rdl, waveforms_[idx], w0, w1, view_t0, px_per_s,
                                   detail::to_u32(scol, mx.mute ? 0.28f : 0.90f));
        }

        // Draw Duck/Fade regions with crisp hover highlight (zero copy in unwarped common case!)
        std::vector<DuckRegion> warped_ducks_buf;
        const auto& draw_ducks = (sess.tempo_warp.enabled && !sess.warp_map.empty())
                                     ? (warped_ducks_buf = warp_duck_regions(sess.stem_duck_regions[idx], sess.warp_map, true))
                                     : sess.stem_duck_regions[idx];
        const DuckRegion* hov_duck = nullptr;
        for (const auto& dr : draw_ducks) {
            const float dx0 = std::max(w0.x, time_to_x(dr.start_sec));
            const float dx1 = std::min(w1.x, time_to_x(dr.end_sec));
            if (dx1 <= dx0) continue;
            const bool dhov = wf_hov_pre && mp.x >= dx0 && mp.x <= dx1;
            if (dhov) hov_duck = &dr;
            const ImVec4 dcol = (dr.gain_db <= -90.0f) ? th.danger : th.warning_gold;
            rdl->AddRectFilled(ImVec2(dx0, w0.y), ImVec2(dx1, w1.y), detail::to_u32(dcol, dhov ? 0.45f : 0.30f));
            draw_diagonal_hatch(rdl, ImVec2(dx0, w0.y), ImVec2(dx1, w1.y), detail::to_u32(dcol, dhov ? 0.78f : 0.55f), 10.0f);
            rdl->AddRect(ImVec2(dx0, w0.y), ImVec2(dx1, w1.y),
                         detail::to_u32(dhov ? th.text_primary : dcol, 0.92f), 0.0f, dhov ? 1.8f : 1.0f);
        }

        // Active live Duck paint preview + snapped guide cursor when Duck tool active
        if (duck_dragging_ && duck_drag_stem_ == s) {
            const float dx0 = time_to_x(std::min(duck_drag_t0_, duck_drag_t1_));
            const float dx1 = time_to_x(std::max(duck_drag_t0_, duck_drag_t1_));
            rdl->AddRectFilled(ImVec2(dx0, w0.y), ImVec2(dx1, w1.y), detail::to_u32(th.danger, 0.40f));
            rdl->AddRect(ImVec2(dx0, w0.y), ImVec2(dx1, w1.y), detail::to_u32(th.text_primary, 0.90f), 0.0f, 1.5f);
        } else if (!skipped && !stem_extracting && wf_hov_pre && timeline_tool_ == TimelineTool::Duck) {
            const double st = snap_time_to_grid(x_to_time(mp.x), bg, dur, io.KeyAlt);
            const float gx  = time_to_x(st);
            rdl->AddLine(ImVec2(gx, w0.y), ImVec2(gx, w1.y), detail::to_u32(th.danger, 0.75f), 1.4f);
        }

        // Playhead line
        if (!live_sep_all) {
            rdl->AddLine(ImVec2(px_play, w0.y), ImVec2(px_play, w1.y), detail::to_u32(th.playhead, 0.92f), 1.6f);
        }
        rdl->PopClipRect();

        // Waveform hitbox (zoom at cursor, horizontal scroll, middle-drag pan, seek, beat-snapped duck paint, right-click clear)
        ImGui::SetCursorScreenPos(w0);
        ImGui::InvisibleButton("##wf_hit", ImVec2(wave_w, kRowH - 2.0f),
                               ImGuiButtonFlags_MouseButtonLeft | ImGuiButtonFlags_MouseButtonRight | ImGuiButtonFlags_MouseButtonMiddle);
        if (ImGui::IsItemHovered()) {
            if (hov_duck && !duck_dragging_) {
                ImGui::SetTooltip("Duck Region (%s, %.0fms fade) — Right-click to remove",
                                  hov_duck->gain_db <= -90.0f ? "Muted" : "Ducked", hov_duck->fade_ms);
            } else if (!skipped && !stem_extracting && timeline_tool_ == TimelineTool::Duck) {
                ImGui::SetMouseCursor(ImGuiMouseCursor_ResizeEW);
            }
            if (ImGui::IsMouseDragging(ImGuiMouseButton_Middle)) {
                timeline_scroll_s_ = std::clamp(timeline_scroll_s_ - io.MouseDelta.x / px_per_s, 0.0f, max_scroll);
            }
            if (std::abs(io.MouseWheel) > 0.0f && !io.KeyShift) {
                const double anchor_t = x_to_time(mp.x);
                const float new_px = std::clamp(project_.ui.timeline_px_per_sec * std::pow(1.18f, io.MouseWheel), 3.0f, 600.0f);
                project_.ui.timeline_px_per_sec = new_px;
                const float nm = std::max(0.0f, static_cast<float>(dur) - (wave_w / new_px) * 0.98f);
                timeline_scroll_s_ = std::clamp(static_cast<float>(anchor_t - static_cast<double>(mp.x - r_min.x) / new_px), 0.0f, nm);
            }
            if (std::abs(io.MouseWheelH) > 0.0f) {
                timeline_scroll_s_ = std::clamp(timeline_scroll_s_ + io.MouseWheelH * (95.0f / px_per_s), 0.0f, max_scroll);
            }
            if (ImGui::IsMouseClicked(ImGuiMouseButton_Left)) {
                select_stem(sk);
                if (!live_sep_all) {
                    const double raw_t = std::clamp(x_to_time(mp.x), 0.0, dur);
                    if (!skipped && !stem_extracting && timeline_tool_ == TimelineTool::Duck) {
                        const double st = snap_time_to_grid(raw_t, bg, dur, io.KeyAlt);
                        duck_dragging_  = true;
                        duck_drag_stem_ = s;
                        duck_drag_t0_   = st;
                        duck_drag_t1_   = st;
                    } else {
                        audio_.seek_seconds(raw_t);
                    }
                }
            }
            if (!live_sep_all && !stem_extracting && ImGui::IsMouseClicked(ImGuiMouseButton_Right) && !sess.stem_duck_regions[idx].empty()) {
                const auto before = sess.stem_duck_regions[idx];
                const double ct   = std::clamp(x_to_time(mp.x), 0.0, dur);
                const double src_t = (sess.tempo_warp.enabled && !sess.warp_map.empty()) ? sess.warp_map.out_to_in(ct) : ct;
                auto& vec = sess.stem_duck_regions[idx];
                vec.erase(std::remove_if(vec.begin(), vec.end(), [&](const DuckRegion& r) {
                    return src_t >= r.start_sec - 0.05 && src_t <= r.end_sec + 0.05;
                }), vec.end());
                if (vec.size() != before.size()) {
                    history_.record_applied(std::make_unique<DuckRegionsCommand>(sk, "Remove Duck Region", before, vec));
                    apply_undo_redo_sync();
                }
            }
        }
        if (duck_dragging_ && duck_drag_stem_ == s) {
            if (ImGui::IsKeyPressed(ImGuiKey_Escape)) {
                duck_dragging_  = false;
                duck_drag_stem_ = -1;
            } else if (ImGui::IsMouseDown(ImGuiMouseButton_Left)) {
                duck_drag_t1_ = snap_time_to_grid(std::clamp(x_to_time(mp.x), 0.0, dur), bg, dur, io.KeyAlt);
            } else {
                const double a = std::min(duck_drag_t0_, duck_drag_t1_);
                const double b = std::max(duck_drag_t0_, duck_drag_t1_);
                if (b - a >= 0.04) {
                    const double sa = (sess.tempo_warp.enabled && !sess.warp_map.empty()) ? sess.warp_map.out_to_in(a) : a;
                    const double sb = (sess.tempo_warp.enabled && !sess.warp_map.empty()) ? sess.warp_map.out_to_in(b) : b;
                    const auto before = sess.stem_duck_regions[idx];
                    sess.stem_duck_regions[idx].push_back({sa, sb, duck_paint_gain_db_, duck_paint_fade_ms_});
                    normalize_duck_regions(sess.stem_duck_regions[idx], sess.duration_sec);
                    history_.record_applied(std::make_unique<DuckRegionsCommand>(
                        sk, "Paint Duck Region", before, sess.stem_duck_regions[idx]));
                    apply_undo_redo_sync();
                }
                duck_dragging_  = false;
                duck_drag_stem_ = -1;
            }
        }

        ImGui::SetCursorScreenPos(ImVec2(row_p0.x, row_p1.y));
        ImGui::Dummy(ImVec2(0.0f, 0.0f));
        ImGui::PopID();
    }

    ImGui::EndChild();
    ImGui::PopStyleVar();

    // Slim horizontal timeline scrollbar (only shown when zoomed in; fits inside reserved hscroll_h!)
    if (max_scroll > 0.01f) {
        ImGui::SetCursorScreenPos(ImVec2(r_min.x, r_max.y + lanes_h + 2.0f + rows_h + item_sp_y));
        ImGui::PushStyleVar(ImGuiStyleVar_FramePadding, ImVec2(4.0f, 1.5f));
        ImGui::SetNextItemWidth(wave_w);
        ImGui::SliderFloat("##tl_scroll", &timeline_scroll_s_, 0.0f, max_scroll, "");
        ImGui::PopStyleVar();
    }
    ImGui::EndChild();
    ImGui::PopStyleVar();
}

void WorkstationUI::render_export_modal() {
    if (open_export_modal_next_) {
        if (has_session_) {
            ImGui::OpenPopup("Export Audio & Chord Chart##StemExportModal");
        }
        open_export_modal_next_ = false;
    }

    const ImGuiViewport* vp = ImGui::GetMainViewport();
    ImGui::SetNextWindowPos(vp->GetCenter(), ImGuiCond_Appearing, ImVec2(0.5f, 0.5f));
    ImGui::SetNextWindowSize(ImVec2(std::min(750.0f, vp->WorkSize.x - 40.0f), 0.0f), ImGuiCond_Always);

    export_modal_open_ = false;
    if (!ImGui::BeginPopupModal("Export Audio & Chord Chart##StemExportModal", nullptr,
                                 ImGuiWindowFlags_AlwaysAutoResize | ImGuiWindowFlags_NoMove)) {
        return;
    }
    export_modal_open_ = true;

    if (!has_session_) {
        ImGui::CloseCurrentPopup();
        ImGui::EndPopup();
        export_modal_open_ = false;
        return;
    }

    const auto& th = current_daw_theme();
    auto& sess     = project_.session;

    const double total_dur = std::max(0.0, sess.active_duration_sec());
    const bool has_loop    = (project_.ui.loop_end_sec > project_.ui.loop_start_sec + 0.05) && (total_dur > 0.1);
    if (!has_loop && export_range_ == ExportRange::Loop) {
        export_range_ = ExportRange::WholeSong;
    }
    const double loop_t0  = has_loop ? std::clamp(project_.ui.loop_start_sec, 0.0, std::max(0.0, total_dur - 0.05)) : 0.0;
    const double loop_t1  = has_loop ? std::clamp(project_.ui.loop_end_sec, loop_t0 + 0.05, total_dur) : total_dur;
    const double loop_dur = std::max(0.0, loop_t1 - loop_t0);

    int active_tracks = 0, audible_tracks = 0, solo_count = 0, mute_count = 0;
    for (int s = 0; s < kNumStems; ++s) {
        const size_t idx = static_cast<size_t>(s);
        if (sess.active_stems()[idx].empty() || sess.stem_rms_db[idx] < -55.0f) continue;
        ++active_tracks;
        if (sess.track_mixer[idx].solo) ++solo_count;
        if (sess.track_mixer[idx].mute) ++mute_count;
    }
    for (int s = 0; s < kNumStems; ++s) {
        const size_t idx = static_cast<size_t>(s);
        if (sess.active_stems()[idx].empty() || sess.stem_rms_db[idx] < -55.0f) continue;
        const auto& mx = sess.track_mixer[idx];
        if (!mx.mute && (solo_count == 0 || mx.solo)) ++audible_tracks;
    }

    if (ImGui::BeginTable("##ExportModalCols", 2, ImGuiTableFlags_SizingStretchProp)) {
        ImGui::TableSetupColumn("Left", ImGuiTableColumnFlags_WidthStretch, 0.56f);
        ImGui::TableSetupColumn("Right", ImGuiTableColumnFlags_WidthStretch, 0.44f);
        ImGui::TableNextRow();
        ImGui::TableSetColumnIndex(0);

        ImGui::TextColored(th.accent, "1. Range & Mix Profile");
        ImGui::Spacing();

        char whole_lbl[48], loop_lbl[64];
        char clk_end[24], clk_l0[24], clk_l1[24];
        format_short_clock(total_dur, clk_end, sizeof(clk_end));
        format_short_clock(loop_t0, clk_l0, sizeof(clk_l0));
        format_short_clock(loop_t1, clk_l1, sizeof(clk_l1));
        std::snprintf(whole_lbl, sizeof(whole_lbl), "Whole (%s)", clk_end);
        if (has_loop) {
            std::snprintf(loop_lbl, sizeof(loop_lbl), "Loop (%s-%s)", clk_l0, clk_l1);
        } else {
            std::snprintf(loop_lbl, sizeof(loop_lbl), "Loop (unset)");
        }
        if (ImGui::RadioButton(whole_lbl, export_range_ == ExportRange::WholeSong)) {
            export_range_ = ExportRange::WholeSong;
        }
        ImGui::SameLine(0.0f, 10.0f);
        ImGui::BeginDisabled(!has_loop);
        if (ImGui::RadioButton(loop_lbl, export_range_ == ExportRange::Loop)) {
            export_range_ = ExportRange::Loop;
        }
        ImGui::EndDisabled();
        if (ImGui::IsItemHovered(ImGuiHoveredFlags_AllowWhenDisabled)) {
            if (has_loop) {
                ImGui::SetTooltip("Export ONLY the timeline Loop segment (%.1fs: %s to %s).", loop_dur, clk_l0, clk_l1);
            } else {
                ImGui::SetTooltip("Set Loop markers [L1..L2] on the timeline (drag L1/L2 or double-click a section) to export a loop.");
            }
        }

        ImGui::Spacing();
        if (ImGui::BeginTable("##ExportPresetGrid", 2, ImGuiTableFlags_SizingStretchSame)) {
            for (int i = 0; i <= static_cast<int>(ExportPreset::BatchStems); ++i) {
                if (i % 2 == 0) ImGui::TableNextRow();
                ImGui::TableSetColumnIndex(i % 2);
                const auto p = static_cast<ExportPreset>(i);
                if (ImGui::RadioButton(export_preset_label(p), export_preset_ == p)) {
                    export_preset_ = p;
                }
                if (p == ExportPreset::CustomMix && ImGui::IsItemHovered()) {
                    ImGui::SetTooltip("Exports exactly what you hear: respects Mute, Solo, Volume, Pan, 3-Band EQ & Duck regions.");
                }
            }
            ImGui::EndTable();
        }

        ImGui::TableSetColumnIndex(1);
        ImGui::TextColored(th.accent, "2. Format & Processing");
        ImGui::SameLine(0.0f, 10.0f);
        if (export_preset_ == ExportPreset::CustomMix) {
            ImGui::TextDisabled("%d/%d tracks%s%s",
                                audible_tracks, active_tracks,
                                solo_count > 0 ? " (Solo)" : "",
                                mute_count > 0 ? " (Muted)" : "");
        } else {
            ImGui::TextDisabled("Preset overrides Mute/Solo");
        }
        ImGui::Spacing();

        ImGui::SetNextItemWidth(-1.0f);
        if (ImGui::BeginCombo("##ExportFmtCombo", export_format_label(export_format_))) {
            static constexpr ExportFormat kFormatOrder[] = {
                ExportFormat::Wav24,
                ExportFormat::Wav16,
                ExportFormat::Wav32F,
                ExportFormat::Mp3_320,
                ExportFormat::Mp3_192,
                ExportFormat::Flac24,
                ExportFormat::Flac16,
            };
            const bool has_mp3 = mp3_encoder_available();
            for (ExportFormat f : kFormatOrder) {
                const bool mp3_disabled = export_format_is_mp3(f) && !has_mp3;
                ImGui::BeginDisabled(mp3_disabled);
                if (ImGui::Selectable(export_format_label(f), export_format_ == f)) {
                    export_format_ = f;
                }
                ImGui::EndDisabled();
                if (mp3_disabled && ImGui::IsItemHovered(ImGuiHoveredFlags_AllowWhenDisabled)) {
                    ImGui::SetTooltip("MP3 export requires libmp3lame, lame, or ffmpeg on this system.");
                }
            }
            ImGui::EndCombo();
        }

        ImGui::Spacing();
        ImGui::Checkbox("Bake Speed / Transpose / 3-Band EQ", &export_bake_fx_);
        if (export_preset_ == ExportPreset::BatchStems) {
            ImGui::Checkbox("Include silent stems", &export_include_silent_);
        }

        ImGui::Spacing();
        ImGui::TextDisabled("Timing: %s (%.1f BPM) | Spd %.0f%% | Key %+dst",
                            sess.tempo_warp.enabled ? "Warped" : "Original",
                            sess.active_beat_grid().median_bpm,
                            sess.master.speed * 100.0f,
                            static_cast<int>(std::lround(sess.master.transpose_semitones)));
        ImGui::TextDisabled("Output: %s", suggested_export_filename().c_str());

        ImGui::EndTable();
    }

    if (sess.harmony.analyzed && !sess.harmony.chords.empty()) {
        ImGui::Spacing();
        ImGui::Separator();
        ImGui::Spacing();
        const int tr      = static_cast<int>(std::lround(sess.master.transpose_semitones));
        const int capo    = std::clamp(project_.ui.guitar_capo_fret, 0, 11);
        const auto tuning = static_cast<GuitarTuning>(std::clamp(project_.ui.guitar_tuning, 0, kNumGuitarTunings - 1));
        ImGui::AlignTextToFramePadding();
        ImGui::TextColored(th.accent, "Chord Chart (.md)");
        ImGui::SameLine(0.0f, 10.0f);
        ImGui::TextDisabled("Key %s | %s%s",
                            sess.harmony.key.label(tr).c_str(),
                            guitar_tuning_spec(tuning).short_name,
                            capo > 0 ? (" | Capo " + std::to_string(capo)).c_str() : "");
        const float chord_btn_w = 172.0f;
        const float roman_w     = ImGui::GetFrameHeight() + ImGui::GetStyle().ItemInnerSpacing.x +
                                  ImGui::CalcTextSize("Roman numerals").x;
        const float right_group_x = ImGui::GetWindowWidth() - ImGui::GetStyle().WindowPadding.x - chord_btn_w - 12.0f - roman_w;
        if (right_group_x > ImGui::GetCursorPosX() + 12.0f) ImGui::SameLine(right_group_x);
        else ImGui::SameLine(0.0f, 12.0f);
        ImGui::Checkbox("Roman numerals", &export_chords_roman_);
        ImGui::SameLine(0.0f, 12.0f);
        if (ImGui::Button("Export Chords (.md)...", ImVec2(chord_btn_w, 26.0f))) {
            ImGui::CloseCurrentPopup();
            if (dialog_hooks_.export_chords_dialog) {
                dialog_hooks_.export_chords_dialog();
            } else {
                const std::string base = sess.source_path.empty()
                                             ? std::string("chords")
                                             : sanitize_song_backup_name(sess.source_path.stem().string());
                std::snprintf(path_input_buf_.data(), path_input_buf_.size(), "%s_chords.md", base.c_str());
                popup_mode_      = PathPopupMode::ExportChords;
                open_popup_next_ = true;
            }
        }
    }

    ImGui::Spacing();
    ImGui::Separator();
    ImGui::Spacing();

    const bool is_loop = (export_range_ == ExportRange::Loop && has_loop);
    if (export_preset_ == ExportPreset::BatchStems) {
        const char* stems_lbl = is_loop ? "Export Loop Stems Folder..." : "Export Individual Stems Folder...";
        if (daw_widgets::styled_button(stems_lbl, ImVec2(290.0f, 32.0f), th.cta_green, true)) {
            ImGui::CloseCurrentPopup();
            if (dialog_hooks_.export_stems_dialog) dialog_hooks_.export_stems_dialog();
            else { popup_mode_ = PathPopupMode::ExportStems; open_popup_next_ = true; }
        }
    } else {
        char btn_lbl[128];
        if (is_loop) {
            std::snprintf(btn_lbl, sizeof(btn_lbl), "Export Loop (%.1fs, %s)...",
                          loop_dur, export_format_extension(export_format_));
        } else {
            std::snprintf(btn_lbl, sizeof(btn_lbl), "Export %s (%s)...",
                          export_preset_label(export_preset_), export_format_extension(export_format_));
        }
        if (daw_widgets::styled_button(btn_lbl, ImVec2(320.0f, 32.0f), th.cta_green, true)) {
            ImGui::CloseCurrentPopup();
            if (dialog_hooks_.export_mix_dialog) {
                dialog_hooks_.export_mix_dialog();
            } else {
                std::snprintf(path_input_buf_.data(), path_input_buf_.size(), "%s", suggested_export_filename().c_str());
                popup_mode_      = PathPopupMode::ExportMix;
                open_popup_next_ = true;
            }
        }
    }

    ImGui::SameLine(ImGui::GetWindowWidth() - ImGui::GetStyle().WindowPadding.x - 92.0f);
    if (ImGui::Button("Close", ImVec2(92.0f, 32.0f)) || ImGui::IsKeyPressed(ImGuiKey_Escape)) {
        ImGui::CloseCurrentPopup();
    }

    ImGui::EndPopup();
}

void WorkstationUI::render_chords_options_popup(const char* popup_id) {
    if (!ImGui::BeginPopup(popup_id)) return;
    const auto& th = current_daw_theme();
    auto& sess     = project_.session;
    const int tr      = static_cast<int>(std::lround(sess.master.transpose_semitones));
    const int capo    = std::clamp(project_.ui.guitar_capo_fret, 0, 11);
    const auto tuning = static_cast<GuitarTuning>(std::clamp(project_.ui.guitar_tuning, 0, kNumGuitarTunings - 1));

    ImGui::TextColored(th.accent, "Harmony & Key Settings");
    ImGui::Separator();

    static const char* kTonics[12] = {"C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"};
    int tonic_i = std::clamp(sess.harmony.key.tonic_pc, 0, 11);
    ImGui::SetNextItemWidth(160.0f);
    if (ImGui::Combo("Key Tonic", &tonic_i, kTonics, 12)) {
        const auto before            = sess.harmony;
        sess.harmony.key.tonic_pc    = tonic_i;
        sess.harmony.key.user_edited = true;
        capo_sugg_dirty_             = true;
        history_.record_applied(std::make_unique<HarmonyTransitionCommand>("Override Key Tonic", before, sess.harmony));
    }

    static const char* kModes[8] = {
        "Major (Ionian)", "Minor (Aeolian)", "Dorian", "Mixolydian",
        "Phrygian", "Lydian", "Harmonic Minor", "Chromatic"};
    int mode_i = std::clamp(static_cast<int>(sess.harmony.key.mode), 0, 7);
    ImGui::SetNextItemWidth(160.0f);
    if (ImGui::Combo("Scale Mode", &mode_i, kModes, 8)) {
        const auto before            = sess.harmony;
        sess.harmony.key.mode        = static_cast<ScaleMode>(mode_i);
        sess.harmony.key.user_edited = true;
        capo_sugg_dirty_             = true;
        history_.record_applied(std::make_unique<HarmonyTransitionCommand>("Override Scale Mode", before, sess.harmony));
    }

    const double a4_hz = 440.0 * std::pow(2.0, static_cast<double>(sess.harmony.key.tuning_cents) / 1200.0);
    ImGui::TextDisabled("Tuning: A4 = %.1f Hz (%+.0f cents) | %zu chords",
                        a4_hz, sess.harmony.key.tuning_cents, sess.harmony.chords.size());
    ImGui::Separator();

    ImGui::BeginDisabled(is_busy());
    if (ImGui::Button("Re-Analyze Chords", ImVec2(148.0f, 24.0f))) {
        start_reanalyze_chords_async();
        ImGui::CloseCurrentPopup();
    }
    ImGui::EndDisabled();
    ImGui::SameLine(0.0f, 6.0f);
    if (ImGui::Button("Simplify All", ImVec2(106.0f, 24.0f))) {
        const auto before = sess.harmony;
        const int changed = simplify_all_chords_for_guitar(sess.harmony, tr, capo, tuning);
        if (changed > 0) {
            capo_sugg_dirty_ = true;
            history_.record_applied(std::make_unique<HarmonyTransitionCommand>("Simplify All Chords", before, sess.harmony));
            status_msg_ = "Simplified " + std::to_string(changed) + (changed == 1 ? " chord." : " chords.");
        } else {
            status_msg_ = "All chords already use simple guitar fingerings.";
        }
    }

    if (sess.harmony.analyzed && !sess.harmony.chords.empty()) {
        if (ImGui::Button("Export Chord Chart (.md)...", ImVec2(260.0f, 24.0f))) {
            ImGui::CloseCurrentPopup();
            if (dialog_hooks_.export_chords_dialog) {
                dialog_hooks_.export_chords_dialog();
            } else {
                const std::string base = sess.source_path.empty()
                                             ? std::string("chords")
                                             : sanitize_song_backup_name(sess.source_path.stem().string());
                std::snprintf(path_input_buf_.data(), path_input_buf_.size(), "%s_chords.md", base.c_str());
                popup_mode_      = PathPopupMode::ExportChords;
                open_popup_next_ = true;
            }
        }
    }

    ImGui::EndPopup();
}

void WorkstationUI::render_path_modal_popups() {
    if (open_popup_next_) {
        ImGui::OpenPopup("##StemPathModal");
        open_popup_next_ = false;
        path_focus_next_ = true;
    }
    const ImGuiViewport* vp = ImGui::GetMainViewport();
    ImGui::SetNextWindowPos(vp->GetCenter(), ImGuiCond_Appearing, ImVec2(0.5f, 0.5f));
    if (ImGui::BeginPopupModal("##StemPathModal", nullptr, ImGuiWindowFlags_AlwaysAutoResize | ImGuiWindowFlags_NoSavedSettings)) {
        const char* title = "Select Path";
        if (popup_mode_ == PathPopupMode::OpenAudio)    title = "Open Audio File";
        if (popup_mode_ == PathPopupMode::OpenProject)  title = "Open .stem Project";
        if (popup_mode_ == PathPopupMode::SaveProject)  title = "Save .stem Project";
        if (popup_mode_ == PathPopupMode::ExportMix)    title = "Export Mixdown File";
        if (popup_mode_ == PathPopupMode::ExportStems)  title = "Export Stems Directory";
        if (popup_mode_ == PathPopupMode::ExportChords) title = "Export Chord Chart (.md)";
        ImGui::TextUnformatted(title);
        if (path_focus_next_) {
            ImGui::SetKeyboardFocusHere();
            path_focus_next_ = false;
        }
        ImGui::SetNextItemWidth(440.0f);
        const bool submit_enter = ImGui::InputText("##path_in", path_input_buf_.data(), path_input_buf_.size(),
                                                   ImGuiInputTextFlags_EnterReturnsTrue);
        if (popup_mode_ == PathPopupMode::SaveProject) {
            ImGui::Checkbox("Embed stems into single .stem file", &save_embed_stems_);
        }
        ImGui::Spacing();
        const auto& pth = current_daw_theme();
        if (daw_widgets::styled_button("OK", ImVec2(100.0f, 28.0f), pth.accent, true) || submit_enter) {
            const std::filesystem::path p(path_input_buf_.data());
            if (!p.empty()) {
                if (popup_mode_ == PathPopupMode::OpenAudio)    start_open_audio_async(p);
                if (popup_mode_ == PathPopupMode::OpenProject)  start_load_project_file_async(p);
                if (popup_mode_ == PathPopupMode::SaveProject)  save_project_file(p, save_embed_stems_);
                if (popup_mode_ == PathPopupMode::ExportMix)    export_mixdown_file(p, export_preset_, export_format_);
                if (popup_mode_ == PathPopupMode::ExportStems)  export_stems_folder(p, export_format_, export_include_silent_);
                if (popup_mode_ == PathPopupMode::ExportChords) export_chord_chart_file(p, export_chords_roman_);
            }
            popup_mode_ = PathPopupMode::None;
            ImGui::CloseCurrentPopup();
        }
        ImGui::SameLine(ImGui::GetWindowWidth() - ImGui::GetStyle().WindowPadding.x - 100.0f);
        if (ImGui::Button("Cancel", ImVec2(100.0f, 28.0f)) || ImGui::IsKeyPressed(ImGuiKey_Escape)) {
            popup_mode_ = PathPopupMode::None;
            ImGui::CloseCurrentPopup();
        }
        ImGui::EndPopup();
    }
}

void WorkstationUI::render_chord_edit_popup(const char* popup_id) {
    if (!ImGui::BeginPopup(popup_id)) return;
    const auto& th = current_daw_theme();
    auto& sess     = project_.session;
    if (chord_edit_idx_ >= 0 && chord_edit_idx_ < static_cast<int>(sess.harmony.chords.size())) {
        auto& ch          = sess.harmony.chords[static_cast<size_t>(chord_edit_idx_)];
        const int tr      = static_cast<int>(std::lround(sess.master.transpose_semitones));
        const int capo    = std::clamp(project_.ui.guitar_capo_fret, 0, 11);
        const auto tuning = static_cast<GuitarTuning>(std::clamp(project_.ui.guitar_tuning, 0, kNumGuitarTunings - 1));
        const auto& tspec = guitar_tuning_spec(tuning);

        ImGui::TextColored(th.accent, "Edit Chord (%s)", ch.label(tr).c_str());
        ImGui::Separator();

        static const char* kRoots[13] = {"N","C","C#","D","D#","E","F","F#","G","G#","A","A#","B"};
        int r_idx = ch.root_pc + 1;
        if (ImGui::Combo("Root", &r_idx, kRoots, 13)) {
            const auto before = sess.harmony;
            ch.root_pc = r_idx - 1;
            ch.bass_pc = ch.root_pc;
            if (ch.root_pc < 0) ch.quality.clear();
            ch.user_edited = true;
            capo_sugg_dirty_ = true;
            simp_cache_sig_  = 0;
            history_.record_applied(std::make_unique<HarmonyTransitionCommand>("Edit Chord Root", before, sess.harmony));
        }

        static const char* kQuals[14] = {"", "m", "7", "maj7", "m7", "6", "m6", "sus4", "sus2", "dim", "dim7", "m7b5", "aug", "5"};
        ImGui::BeginDisabled(ch.root_pc < 0);
        if (ImGui::BeginCombo("Quality", ch.quality.empty() ? "Major" : ch.quality.c_str())) {
            for (const char* q : kQuals) {
                if (ImGui::Selectable(q[0] ? q : "Major", ch.quality == q)) {
                    const auto before = sess.harmony;
                    ch.quality = q; ch.user_edited = true;
                    capo_sugg_dirty_ = true;
                    simp_cache_sig_  = 0;
                    history_.record_applied(std::make_unique<HarmonyTransitionCommand>("Edit Chord Quality", before, sess.harmony));
                }
            }
            ImGui::EndCombo();
        }
        ImGui::EndDisabled();

        ImGui::Separator();
        const bool can_split    = (ch.end_sec - ch.start_sec >= 0.20);
        const bool can_redetect = !is_busy() && (!sess.active_trimmed_source().empty() || sess.extracted_stem_mask != 0);
        const bool can_delete   = (ch.root_pc >= 0);

        if (ImGui::MenuItem("Split in Half", nullptr, false, can_split)) {
            const auto before          = sess.harmony;
            const std::string orig_lbl = ch.label(tr);
            if (split_chord_in_half(sess.harmony.chords, chord_edit_idx_, &sess.active_beat_grid(), 0.10)) {
                capo_sugg_dirty_ = true;
                simp_cache_sig_  = 0;
                history_.record_applied(std::make_unique<HarmonyTransitionCommand>("Split Chord Block", before, sess.harmony));
                ensure_chords_synth_synced();
                status_msg_ = "Split " + orig_lbl + " block in half.";
            }
            // Vector insertion may reallocate `ch` reference; exit popup cleanly this frame.
            ImGui::EndPopup();
            return;
        }
        if (ImGui::MenuItem("Redetect Chord", nullptr, false, can_redetect)) {
            const auto before          = sess.harmony;
            const std::string prev_lbl = ch.label(tr);
            const int prev_root = (chord_edit_idx_ > 0)
                                      ? sess.harmony.chords[static_cast<size_t>(chord_edit_idx_ - 1)].root_pc
                                      : -1;
            const int next_root = (chord_edit_idx_ + 1 < static_cast<int>(sess.harmony.chords.size()))
                                      ? sess.harmony.chords[static_cast<size_t>(chord_edit_idx_ + 1)].root_pc
                                      : -1;
            const ChordEvent detected = redetect_chord_in_range(
                sess.active_stems(), sess.active_trimmed_source(), sess.harmony,
                ch.start_sec, ch.end_sec, prev_root, next_root);
            const bool changed = (detected.root_pc != ch.root_pc ||
                                  detected.quality != ch.quality ||
                                  detected.bass_pc != ch.bass_pc);
            ch = detected;
            capo_sugg_dirty_ = true;
            simp_cache_sig_  = 0;
            if (changed) {
                history_.record_applied(std::make_unique<HarmonyTransitionCommand>("Redetect Chord", before, sess.harmony));
                ensure_chords_synth_synced();
                status_msg_ = "Redetected chord: " + prev_lbl + " -> " + ch.label(tr);
            } else {
                status_msg_ = "Redetected chord: " + ch.label(tr) + " (unchanged)";
            }
        }
        if (ImGui::MenuItem("Delete (Set to N)", nullptr, false, can_delete)) {
            const auto before          = sess.harmony;
            const std::string prev_lbl = ch.label(tr);
            if (clear_chord_to_no_chord(sess.harmony.chords, chord_edit_idx_)) {
                capo_sugg_dirty_ = true;
                simp_cache_sig_  = 0;
                history_.record_applied(std::make_unique<HarmonyTransitionCommand>("Delete Chord (Set to N)", before, sess.harmony));
                ensure_chords_synth_synced();
                status_msg_ = "Cleared chord " + prev_lbl + " to N.";
            }
        }

        ImGui::Separator();
        if (ImGui::BeginMenu("Simplify")) {
            uint64_t sig = 14695981039346656037ULL;
            auto mix_u = [&](uint64_t v) { sig ^= v; sig *= 1099511628211ULL; };
            mix_u(static_cast<uint64_t>(chord_edit_idx_ + 1));
            mix_u(static_cast<uint64_t>(tr + 32));
            mix_u(static_cast<uint64_t>(capo + 1));
            mix_u(static_cast<uint64_t>(tuning));
            mix_u(static_cast<uint64_t>(sess.harmony.chords.size()));
            mix_u(static_cast<uint64_t>(sess.harmony.key.tonic_pc + 16));
            mix_u(static_cast<uint64_t>(sess.harmony.key.mode));
            for (const auto& c : sess.harmony.chords) {
                mix_u(static_cast<uint64_t>(c.root_pc + 16));
                mix_u(static_cast<uint64_t>(c.bass_pc + 16));
                for (char qch : c.quality) mix_u(static_cast<unsigned char>(qch));
            }
            if (sig == 0) sig = 1;
            if (sig != simp_cache_sig_) {
                simp_cache_sig_         = sig;
                simp_cache_one_changed_ = false;
                simp_cache_one_         = simplify_chord_for_guitar(ch, tr, capo, tuning, &sess.harmony.key, &simp_cache_one_changed_);
                HarmonicAnalysis preview_ha = sess.harmony;
                simp_cache_all_count_   = simplify_all_chords_for_guitar(preview_ha, tr, capo, tuning);
            }

            const bool one_changed    = simp_cache_one_changed_;
            const ChordEvent simp_one = simp_cache_one_;
            char one_lbl[96];
            if (one_changed) {
                std::snprintf(one_lbl, sizeof(one_lbl), "This One  (%s -> %s)",
                              ch.label(tr).c_str(), simp_one.label(tr).c_str());
            } else {
                std::snprintf(one_lbl, sizeof(one_lbl), "This One  (already simple)");
            }
            if (ImGui::MenuItem(one_lbl, nullptr, false, one_changed)) {
                const auto before = sess.harmony;
                const std::string from_lbl = ch.label(tr);
                const std::string to_lbl   = simp_one.label(tr);
                ch = simp_one;
                capo_sugg_dirty_ = true;
                simp_cache_sig_  = 0;
                history_.record_applied(std::make_unique<HarmonyTransitionCommand>("Simplify Chord", before, sess.harmony));
                status_msg_ = "Simplified chord " + from_lbl + " -> " + to_lbl + " (" + tspec.short_name + ")";
            }

            const int n_all = simp_cache_all_count_;
            char all_lbl[96];
            if (n_all > 0) {
                std::snprintf(all_lbl, sizeof(all_lbl), "All  (%d %s)", n_all, (n_all == 1) ? "chord" : "chords");
            } else {
                std::snprintf(all_lbl, sizeof(all_lbl), "All  (already simple)");
            }
            if (ImGui::MenuItem(all_lbl, nullptr, false, n_all > 0)) {
                const auto before = sess.harmony;
                const int changed = simplify_all_chords_for_guitar(sess.harmony, tr, capo, tuning);
                if (changed > 0) {
                    capo_sugg_dirty_ = true;
                    simp_cache_sig_  = 0;
                    history_.record_applied(std::make_unique<HarmonyTransitionCommand>("Simplify All Chords", before, sess.harmony));
                    status_msg_ = "Simplified " + std::to_string(changed) +
                                  ((changed == 1) ? " chord" : " chords") + " for " + tspec.short_name +
                                  (capo > 0 ? (" (Capo " + std::to_string(capo) + ")") : "");
                }
            }
            ImGui::EndMenu();
        }
    }
    ImGui::EndPopup();
}

void WorkstationUI::render_youtube_download_modal() {
    const auto& th = current_daw_theme();
    if (open_youtube_modal_next_) {
        ImGui::OpenPopup("YouTube Download##StemYouTubeModal");
        open_youtube_modal_next_ = false;
    }

    const ImGuiViewport* vp = ImGui::GetMainViewport();
    ImGui::SetNextWindowPos(
        ImVec2(vp->WorkPos.x + vp->WorkSize.x * 0.5f, vp->WorkPos.y + vp->WorkSize.y * 0.5f),
        ImGuiCond_Appearing, ImVec2(0.5f, 0.5f));

    ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding, ImVec2(18.0f, 16.0f));
    if (ImGui::BeginPopupModal("YouTube Download##StemYouTubeModal", nullptr,
                               ImGuiWindowFlags_AlwaysAutoResize | ImGuiWindowFlags_NoSavedSettings)) {
        ImDrawList* dl    = ImGui::GetWindowDrawList();
        const ImVec2 hdr0 = ImGui::GetCursorScreenPos();
        ui_icons::draw_icon(dl, Icon::YouTube, ImVec2(hdr0.x + 11.0f, hdr0.y + 10.0f), 9.5f, detail::to_u32(th.danger));
        ImGui::Dummy(ImVec2(26.0f, 20.0f));
        ImGui::SameLine(0.0f, 4.0f);
        ImGui::TextColored(th.text_primary, "Download Audio from YouTube");
        ImGui::TextDisabled("Paste or enter a YouTube link — audio is downloaded via yt-dlp and analyzed automatically.");

        if (!yt_dlp_status_.has_ffmpeg) {
            ImGui::Spacing();
            ImGui::TextColored(detail::legible_text(th, th.warning_gold), "Note: ffmpeg was not detected — install ffmpeg to convert audio to lossless FLAC.");
        }

        ImGui::Spacing();
        ImGui::TextUnformatted("YouTube Link:");

        if (yt_focus_input_next_) {
            ImGui::SetKeyboardFocusHere();
            yt_focus_input_next_ = false;
        }
        ImGui::SetNextItemWidth(410.0f);
        bool submit = ImGui::InputTextWithHint(
            "##yt_url_input",
            "https://www.youtube.com/watch?v=... or https://youtu.be/...",
            yt_url_buf_.data(), yt_url_buf_.size(),
            ImGuiInputTextFlags_EnterReturnsTrue);

        ImGui::SameLine(0.0f, 6.0f);
        if (daw_widgets::styled_button("Paste", ImVec2(76.0f, 0.0f), th.accent, true)) {
            const char* clip = ImGui::GetClipboardText();
            if (clip && clip[0] != '\0') {
                std::string clip_str(clip);
                std::string extracted = normalize_youtube_url(clip_str);
                if (extracted.empty()) {
                    // Fallback: copy trimmed single-line clipboard content so user can inspect/edit it
                    for (char& c : clip_str) {
                        if (c == '\r' || c == '\n' || c == '\t') c = ' ';
                    }
                    while (!clip_str.empty() && clip_str.front() == ' ') clip_str.erase(clip_str.begin());
                    while (!clip_str.empty() && clip_str.back() == ' ') clip_str.pop_back();
                    extracted = std::move(clip_str);
                }
                const size_t n = std::min(extracted.size(), yt_url_buf_.size() - 1);
                std::memcpy(yt_url_buf_.data(), extracted.data(), n);
                yt_url_buf_[n] = '\0';
                yt_modal_error_.clear();
            } else {
                yt_modal_error_ = "Clipboard is empty — copy a YouTube link first.";
            }
        }
        if (ImGui::IsItemHovered()) {
            ImGui::SetTooltip("Paste link directly from clipboard without using a keyboard");
        }

        ImGui::SameLine(0.0f, 4.0f);
        ImGui::BeginDisabled(yt_url_buf_[0] == '\0');
        if (ImGui::Button("Clear", ImVec2(54.0f, 0.0f))) {
            yt_url_buf_[0] = '\0';
            yt_modal_error_.clear();
        }
        ImGui::EndDisabled();

        if (!yt_modal_error_.empty()) {
            ImGui::Spacing();
            ImGui::PushTextWrapPos(ImGui::GetCursorPosX() + 545.0f);
            ImGui::TextColored(detail::legible_text(th, th.danger), "%s", yt_modal_error_.c_str());
            ImGui::PopTextWrapPos();
        }

        ImGui::Spacing();
        ImGui::Separator();
        ImGui::Spacing();

        const bool can_submit = (yt_url_buf_[0] != '\0') && yt_dlp_status_.available && !is_busy();
        ImGui::BeginDisabled(!can_submit);
        if (daw_widgets::styled_button("Download & Open", ImVec2(158.0f, 30.0f), th.cta_green, true) || (submit && can_submit)) {
            std::string err;
            const std::string norm = normalize_youtube_url(yt_url_buf_.data(), &err);
            if (!norm.empty()) {
                yt_modal_error_.clear();
                ImGui::CloseCurrentPopup();
                start_youtube_download_async(norm);
            } else {
                yt_modal_error_ = err.empty() ? "Please enter a valid YouTube link." : err;
            }
        }
        ImGui::EndDisabled();

        ImGui::SameLine(ImGui::GetWindowWidth() - ImGui::GetStyle().WindowPadding.x - 96.0f);
        if (ImGui::Button("Cancel", ImVec2(96.0f, 30.0f)) || ImGui::IsKeyPressed(ImGuiKey_Escape)) {
            yt_modal_error_.clear();
            ImGui::CloseCurrentPopup();
        }

        ImGui::EndPopup();
    }
    ImGui::PopStyleVar();
}

void WorkstationUI::render_open_recent_popup(const char* popup_id) {
    const auto& th = current_daw_theme();
    ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding, ImVec2(10.0f, 10.0f));
    if (ImGui::BeginPopup(popup_id)) {
        const std::string dir_hint = backup_root_dir_.empty() ? std::string("~/.stem") : backup_root_dir_.string();
        ImGui::TextColored(th.accent, "Open Recent (%zu)", recent_backups_.size());
        ImGui::SameLine();
        ImGui::TextDisabled("—  %s", dir_hint.c_str());
        ImGui::Separator();

        if (recent_backups_.empty()) {
            ImGui::Spacing();
            ImGui::TextDisabled("No previously processed songs found in %s.", dir_hint.c_str());
            ImGui::TextDisabled("Any song you open or separate is automatically backed up here.");
            ImGui::Spacing();
        } else {
            const int64_t now_epoch = static_cast<int64_t>(
                std::chrono::duration_cast<std::chrono::seconds>(
                    std::chrono::system_clock::now().time_since_epoch())
                    .count());
            auto format_age = [&](int64_t ts) -> std::string {
                if (ts <= 0) return "";
                const int64_t diff = std::max<int64_t>(0, now_epoch - ts);
                if (diff < 60) return "just now";
                if (diff < 3600) return std::to_string(diff / 60) + "m ago";
                if (diff < 86400) return std::to_string(diff / 3600) + "h ago";
                if (diff < 86400 * 7) return std::to_string(diff / 86400) + "d ago";
                std::time_t tt = static_cast<std::time_t>(ts);
                std::tm tmv{};
#ifdef _WIN32
                localtime_s(&tmv, &tt);
#else
                localtime_r(&tt, &tmv);
#endif
                char dbuf[24];
                std::strftime(dbuf, sizeof(dbuf), "%Y-%m-%d", &tmv);
                return dbuf;
            };

            constexpr float kListW = 440.0f;
            constexpr float kRowH  = 44.0f;
            const float list_h = std::min(
                360.0f,
                static_cast<float>(recent_backups_.size()) * (kRowH + ImGui::GetStyle().ItemSpacing.y) + 2.0f);
            ImGui::PushStyleColor(ImGuiCol_ChildBg, th.bg_canvas);
            ImGui::BeginChild("##RecentBackupsScroll", ImVec2(kListW, list_h), ImGuiChildFlags_None);
            ImDrawList* dl = ImGui::GetWindowDrawList();

            std::filesystem::path chosen_dir;
            for (size_t i = 0; i < recent_backups_.size(); ++i) {
                const auto& sum = recent_backups_[i];
                const bool is_cur = (!active_backup_dir_.empty() && sum.dir_path == active_backup_dir_);
                ImGui::PushID(static_cast<int>(i));

                const ImVec2 p0 = ImGui::GetCursorScreenPos();
                const float rw  = ImGui::GetContentRegionAvail().x;
                const ImVec2 p1(p0.x + rw, p0.y + kRowH);
                if (ImGui::InvisibleButton("##rec_row", ImVec2(rw, kRowH))) {
                    chosen_dir = sum.dir_path;
                }
                const bool hov = ImGui::IsItemHovered();
                const ImVec4 bg = is_cur ? th.bg_header_sel : (hov ? th.bg_button_hover : th.bg_panel);
                dl->AddRectFilled(p0, p1, detail::to_u32(bg), 4.0f);
                dl->AddRect(p0, p1, detail::to_u32(is_cur ? th.accent : (hov ? th.accent : th.border_subtle), is_cur ? 0.90f : 0.75f),
                            4.0f, (is_cur || hov) ? 1.4f : 1.0f);

                // Right-aligned Stage / Stems badge (Row 1)
                char badge[32];
                const bool is_studio = (sum.stage >= WorkflowStage::Studio && sum.stem_count > 0);
                if (is_studio) {
                    std::snprintf(badge, sizeof(badge), "%d stem%s", sum.stem_count, sum.stem_count == 1 ? "" : "s");
                } else {
                    std::snprintf(badge, sizeof(badge), "Beat Setup");
                }
                const ImVec2 bts  = ImGui::CalcTextSize(badge);
                const float bw    = bts.x + 12.0f;
                const float bh    = 17.0f;
                const ImVec2 bp0(p1.x - bw - 8.0f, p0.y + 4.0f);
                const ImVec2 bp1(p1.x - 8.0f, p0.y + 4.0f + bh);
                const ImVec4 bcol = is_studio ? th.cta_green : th.warning_gold;
                const ImVec4 bbg  = detail::mix_col(bg, bcol, th.is_light ? 0.22f : 0.26f);
                const ImVec4 bfg  = detail::legible_text(th, bcol);
                dl->AddRectFilled(bp0, bp1, detail::to_u32(bbg, 1.0f), 3.0f);
                dl->AddText(ImVec2(bp0.x + 6.0f, bp0.y + (bh - bts.y) * 0.5f), detail::to_u32(bfg), badge);

                // Song title (Row 1, clipped cleanly before badge)
                const float title_x0 = p0.x + (is_cur ? 20.0f : 10.0f);
                if (is_cur) {
                    dl->AddCircleFilled(ImVec2(p0.x + 11.0f, p0.y + 13.0f), 3.5f, detail::to_u32(th.accent));
                }
                dl->PushClipRect(ImVec2(title_x0, p0.y + 2.0f), ImVec2(bp0.x - 8.0f, p0.y + 23.0f), true);
                dl->AddText(ImVec2(title_x0, p0.y + 5.0f), detail::to_u32(is_cur ? th.accent : th.text_primary),
                            sum.song_name.c_str());
                dl->PopClipRect();

                // Row 2: Musical info (left) + Age (right)
                const std::string age = format_age(sum.updated_at_epoch);
                const float age_w     = age.empty() ? 0.0f : ImGui::CalcTextSize(age.c_str()).x;
                const float age_x     = p1.x - age_w - 8.0f;
                if (!age.empty()) {
                    dl->AddText(ImVec2(age_x, p0.y + 24.0f), detail::to_u32(th.text_disabled), age.c_str());
                }

                std::string meta;
                if (sum.duration_sec > 0.1) {
                    const int ds = static_cast<int>(std::llround(sum.duration_sec));
                    char dstr[16];
                    std::snprintf(dstr, sizeof(dstr), "%02d:%02d", ds / 60, ds % 60);
                    meta += dstr;
                }
                if (sum.bpm > 1.0) {
                    char bstr[32];
                    std::snprintf(bstr, sizeof(bstr), "%s%.1f BPM (%d/%d)",
                                  meta.empty() ? "" : "  |  ", sum.bpm, sum.beats_per_bar, sum.beat_unit);
                    meta += bstr;
                }
                if (!sum.key_label.empty()) {
                    if (!meta.empty()) meta += "  |  ";
                    meta += sum.key_label;
                }
                dl->PushClipRect(ImVec2(p0.x + 10.0f, p0.y + 22.0f), ImVec2(age_x - 8.0f, p1.y - 2.0f), true);
                dl->AddText(ImVec2(p0.x + 10.0f, p0.y + 24.0f), detail::to_u32(th.text_secondary), meta.c_str());
                dl->PopClipRect();

                if (hov) {
                    ImGui::SetMouseCursor(ImGuiMouseCursor_Hand);
                    ImGui::SetTooltip("%s\nClick to restore source audio, stems & edits from backup",
                                      sum.dir_path.string().c_str());
                }
                ImGui::PopID();
            }

            ImGui::EndChild();
            ImGui::PopStyleColor();

            if (!chosen_dir.empty()) {
                ImGui::CloseCurrentPopup();
                start_open_recent_backup_async(chosen_dir);
            }
        }
        ImGui::EndPopup();
    }
    ImGui::PopStyleVar();
}

void WorkstationUI::render_live_progress_strip() {
    if (!is_busy()) return;

    const auto& th        = current_daw_theme();
    const float overall_p = std::clamp(worker_progress_.load(std::memory_order_relaxed), 0.0f, 1.0f);
    const bool cancelling = is_cancelling();

    std::string job_title, headline, detail;
    {
        std::lock_guard<std::mutex> lk(worker_mutex_);
        job_title = worker_job_title_;
        headline  = worker_stage_msg_;
        detail    = worker_detail_msg_;
    }

    const double elapsed_s = std::max(
        0.0, std::chrono::duration<double>(std::chrono::steady_clock::now() - worker_start_tp_).count());
    const bool has_eta = (!cancelling && overall_p >= 0.06f && elapsed_s >= 1.5);
    double eta_s       = 0.0;
    if (has_eta) {
        const double rate = static_cast<double>(overall_p) / std::max(0.5, elapsed_s);
        eta_s             = (rate > 1e-5) ? std::max(0.0, (1.0 - static_cast<double>(overall_p)) / rate) : 0.0;
    }

    constexpr float kStripH = 32.0f;
    const ImVec4 bar_tint   = detail::mix_col(th.bg_header, cancelling ? th.danger : th.accent, th.is_light ? 0.10f : 0.14f);
    ImGui::PushStyleColor(ImGuiCol_ChildBg, bar_tint);
    ImGui::PushStyleColor(ImGuiCol_Border, detail::with_alpha(cancelling ? th.danger : th.accent, 0.55f));
    ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding, ImVec2(0.0f, 0.0f));
    ImGui::BeginChild("##LiveProgressBar", ImVec2(0.0f, kStripH), ImGuiChildFlags_Borders, kFixedPanelFlags);

    ImDrawList* dl      = ImGui::GetWindowDrawList();
    const ImVec2 win_p0 = ImGui::GetWindowPos();
    const float  win_w  = ImGui::GetWindowWidth();
    const float  cy     = win_p0.y + kStripH * 0.5f;
    const float  txt_h  = ImGui::GetTextLineHeight();
    const float  txt_y  = win_p0.y + (kStripH - txt_h) * 0.5f;
    const ImVec4 lead_c = cancelling ? th.danger : th.accent;

    // Left accent edge + smooth animated arc spinner
    dl->AddRectFilled(win_p0, ImVec2(win_p0.x + 3.5f, win_p0.y + kStripH), detail::to_u32(lead_c));
    const float  radius = 6.5f;
    const ImVec2 ctr(win_p0.x + 19.0f, cy);
    const float  t_anim = static_cast<float>(ImGui::GetTime());
    dl->AddCircle(ctr, radius, detail::to_u32(th.border, 0.65f), 20, 2.0f);
    dl->PathClear();
    dl->PathArcTo(ctr, radius, t_anim * 4.6f, t_anim * 4.6f + 2.15f, 18);
    dl->PathStroke(detail::to_u32(lead_c), 0, 2.4f);

    // Right-aligned Cancel button + sleek custom progress bar (measured right-to-left -> zero overflow!)
    const float cancel_w = 88.0f;
    const float cancel_h = 22.0f;
    const float cancel_x = win_p0.x + win_w - cancel_w - 8.0f;
    const float bar_w    = std::clamp(win_w * 0.24f, 175.0f, 250.0f);
    const float bar_h    = 20.0f;
    const float bar_x    = cancel_x - 10.0f - bar_w;
    const float bar_y    = win_p0.y + (kStripH - bar_h) * 0.5f;

    // Left clipped text: Headline  ·  Job/Detail
    const float text_x0  = win_p0.x + 34.0f;
    const float text_x1  = std::max(text_x0 + 40.0f, bar_x - 14.0f);
    const std::string lead_txt = cancelling ? std::string("Stopping...") : (headline.empty() ? std::string("Processing") : headline);
    dl->PushClipRect(ImVec2(text_x0, win_p0.y), ImVec2(text_x1, win_p0.y + kStripH), true);
    dl->AddText(ImVec2(text_x0, txt_y), detail::to_u32(detail::legible_text(th, lead_c)), lead_txt.c_str());
    const float lead_w = ImGui::CalcTextSize(lead_txt.c_str()).x;
    std::string sub_txt;
    if (!detail.empty()) {
        sub_txt = "  ·  " + detail;
    } else if (!job_title.empty()) {
        sub_txt = "  ·  " + job_title;
    }
    if (!sub_txt.empty()) {
        dl->AddText(ImVec2(text_x0 + lead_w, txt_y), detail::to_u32(th.text_secondary), sub_txt.c_str());
    }
    dl->PopClipRect();

    // Sleek custom progress bar with subtle animated sweep shimmer & centered mono % + ETA
    char ov_lbl[64];
    if (cancelling) {
        std::snprintf(ov_lbl, sizeof(ov_lbl), "CANCELLING...");
    } else if (has_eta) {
        std::snprintf(ov_lbl, sizeof(ov_lbl), "%.0f%%  ETA %02d:%02d",
                      overall_p * 100.0f, static_cast<int>(eta_s) / 60, static_cast<int>(eta_s) % 60);
    } else {
        std::snprintf(ov_lbl, sizeof(ov_lbl), "%.0f%%  (%02d:%02d)",
                      overall_p * 100.0f, static_cast<int>(elapsed_s) / 60, static_cast<int>(elapsed_s) % 60);
    }
    daw_widgets::draw_shimmer_progress_bar(dl, ImVec2(bar_x, bar_y), ImVec2(bar_x + bar_w, bar_y + bar_h),
                                           overall_p, lead_c, ov_lbl, cancelling, ui_fonts().mono);

    // Red Cancel button docked flush right
    ImGui::SetCursorScreenPos(ImVec2(cancel_x, win_p0.y + (kStripH - cancel_h) * 0.5f));
    ImGui::BeginDisabled(cancelling);
    ImGui::PushStyleVar(ImGuiStyleVar_FramePadding, ImVec2(6.0f, 2.0f));
    if (daw_widgets::styled_button(cancelling ? "Stopping..." : "Cancel", ImVec2(cancel_w, cancel_h), th.danger, true)) {
        cancel_active_job();
    }
    ImGui::PopStyleVar();
    ImGui::EndDisabled();
    if (ImGui::IsItemHovered(ImGuiHoveredFlags_AllowWhenDisabled)) {
        ImGui::SetTooltip("Cancel active processing (Esc)");
    }

    ImGui::EndChild();
    ImGui::PopStyleVar();
    ImGui::PopStyleColor(2);
}

bool WorkstationUI::needs_continuous_redraw() const {
    if (audio_.is_playing() || audio_.is_counting_in() || audio_.has_active_meters()) return true;
    if (is_busy() || is_any_timeline_drag_active()) return true;
    if (ImGui::GetCurrentContext() && ImGui::IsAnyMouseDown()) return true;
    return false;
}

void WorkstationUI::render_frame() {
    poll_worker_and_queued_actions();
    maybe_autosave_last_state();
    handle_global_shortcuts();

    {
        const auto now = std::chrono::steady_clock::now();
        if (std::chrono::duration_cast<std::chrono::milliseconds>(now - last_audio_gc_tp_).count() >= 1000) {
            last_audio_gc_tp_ = now;
            audio_.poll_gc_retired_on_ui_thread();
        }
    }

    if ((!is_settings_open() || settings_tab_ != SettingsTab::Appearance) && theme_preview_active_) {
        cancel_theme_preview();
    }

    // If yt-dlp wasn't present at launch, gently re-check every 15s so installing it enables the button live
    if (!yt_dlp_status_.available) {
        const auto now = std::chrono::steady_clock::now();
        if (std::chrono::duration<double>(now - last_yt_dlp_probe_tp_).count() >= 15.0) {
            refresh_yt_dlp_status();
        }
    }

    ImGuiViewport* viewport = ImGui::GetMainViewport();
    ImGui::SetNextWindowPos(viewport->WorkPos);
    ImGui::SetNextWindowSize(viewport->WorkSize);
    ImGui::SetNextWindowViewport(viewport->ID);

    constexpr ImGuiWindowFlags kRootFlags =
        ImGuiWindowFlags_NoTitleBar | ImGuiWindowFlags_NoCollapse | ImGuiWindowFlags_NoResize |
        ImGuiWindowFlags_NoMove | ImGuiWindowFlags_NoBringToFrontOnFocus | ImGuiWindowFlags_NoNavFocus |
        ImGuiWindowFlags_NoDocking | kFixedPanelFlags;

    ImGui::PushStyleVar(ImGuiStyleVar_WindowRounding, 0.0f);
    ImGui::PushStyleVar(ImGuiStyleVar_WindowBorderSize, 0.0f);
    ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding, ImVec2(6.0f, 6.0f));
    ImGui::Begin("##StemRoot", nullptr, kRootFlags);
    ImGui::PopStyleVar(3);

    render_top_toolbar();
    const bool settings_visible = is_settings_open();
    if (is_busy() && !(settings_visible && active_job_kind_ == ActiveJobKind::DownloadModels)) {
        render_live_progress_strip();
    }

    constexpr float kStatusH = 26.0f;
    const float body_h       = std::max(120.0f, ImGui::GetContentRegionAvail().y - kStatusH - ImGui::GetStyle().ItemSpacing.y);
    ImGui::PushStyleColor(ImGuiCol_ChildBg, ImVec4(0, 0, 0, 0));
    ImGui::BeginChild("##StemWorkspaceBody", ImVec2(0.0f, body_h), ImGuiChildFlags_None, kFixedPanelFlags);

    if (settings_visible) {
        render_settings_page();
    } else if (!has_session_) {
        render_empty_landing();
    } else if (view_stage_ == WorkflowStage::BeatSetup) {
        render_beat_setup_stage();
    } else {
        render_studio_stage();
    }

    ImGui::EndChild();
    ImGui::PopStyleColor();

    render_status_bar();
    render_export_modal();
    render_path_modal_popups();
    render_youtube_download_modal();

    ImGui::End();
}

} // namespace stem
