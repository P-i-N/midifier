#pragma once

#include "app/theme.hpp"
#include "imgui.h"

#include <algorithm>
#include <cmath>
#include <cstdio>

namespace midifier::daw_widgets {

// Sleek DAW horizontal fader (filled progress-bar style with crisp thumb needle & legible label).
// Supports click/drag anywhere along track, double-click to reset to `default_val`, and mousewheel nudge.
inline bool daw_fader(
    const char* id,
    float*      value,
    float       v_min,
    float       v_max,
    float       default_val,
    ImVec2      size,
    ImVec4      fill_col,
    const char* label_text = nullptr,
    bool        muted      = false) {
    const auto& th = current_daw_theme();
    const ImVec2 p0 = ImGui::GetCursorScreenPos();
    const ImVec2 p1(p0.x + size.x, p0.y + size.y);

    ImGui::InvisibleButton(id, size);
    const bool hov = ImGui::IsItemHovered();
    const bool act = ImGui::IsItemActive();

    bool changed = false;
    if (hov && ImGui::IsMouseDoubleClicked(ImGuiMouseButton_Left)) {
        *value  = std::clamp(default_val, v_min, v_max);
        changed = true;
    } else if (act && ImGui::IsMouseDown(ImGuiMouseButton_Left)) {
        const float t = std::clamp((ImGui::GetIO().MousePos.x - (p0.x + 3.0f)) / std::max(1.0f, size.x - 6.0f), 0.0f, 1.0f);
        const float nv = v_min + t * (v_max - v_min);
        if (std::abs(nv - *value) > 1e-4f) {
            *value  = nv;
            changed = true;
        }
    } else if (hov && std::abs(ImGui::GetIO().MouseWheel) > 0.0f) {
        const float step = (v_max - v_min) * 0.04f;
        const float nv   = std::clamp(*value + ImGui::GetIO().MouseWheel * step, v_min, v_max);
        if (std::abs(nv - *value) > 1e-4f) {
            *value  = nv;
            changed = true;
        }
    }

    const float norm = std::clamp((*value - v_min) / std::max(1e-6f, v_max - v_min), 0.0f, 1.0f);
    ImDrawList* dl   = ImGui::GetWindowDrawList();

    // Recessed track body
    const ImU32 bg_c = detail::to_u32(hov || act ? th.bg_input_hover : th.bg_input);
    const ImU32 bd_c = detail::to_u32(act ? fill_col : (hov ? th.border : th.border_subtle));
    dl->AddRectFilled(p0, p1, bg_c, 4.5f);

    // Subtle 100% unity tick mark if default_val is inside range
    if (default_val > v_min && default_val < v_max) {
        const float u_norm = (default_val - v_min) / (v_max - v_min);
        const float ux     = p0.x + 3.0f + u_norm * (size.x - 6.0f);
        dl->AddLine(ImVec2(ux, p0.y + 2.0f), ImVec2(ux, p1.y - 2.0f), detail::to_u32(th.border, 0.55f), 1.0f);
    }

    // Colored fill bar
    const ImVec4 eff_col = muted ? th.text_disabled : fill_col;
    const float  fill_x  = p0.x + 2.0f + norm * (size.x - 4.0f);
    if (fill_x > p0.x + 3.0f) {
        const float fill_a = muted ? 0.25f : (th.is_light ? 0.34f : 0.38f);
        dl->AddRectFilled(ImVec2(p0.x + 1.5f, p0.y + 1.5f), ImVec2(fill_x, p1.y - 1.5f),
                          detail::to_u32(eff_col, fill_a), 3.5f);
        // Bottom glowing accent rail (Bitwig/Ableton style)
        dl->AddRectFilled(ImVec2(p0.x + 2.0f, p1.y - 3.5f), ImVec2(fill_x, p1.y - 1.2f),
                          detail::to_u32(eff_col, muted ? 0.45f : 0.95f), 1.5f);
    }

    // Crisp thumb indicator: full vertical needle when unlabeled; sleek bottom-rail cap when labeled (never crosses text!)
    const float nx = std::clamp(fill_x, p0.x + 3.0f, p1.x - 3.0f);
    if (label_text && label_text[0] != '\0') {
        dl->AddRectFilled(ImVec2(nx - 2.0f, p1.y - 5.0f), ImVec2(nx + 2.0f, p1.y - 1.0f),
                          detail::to_u32(muted ? th.text_disabled : detail::lift(eff_col, 0.14f), 1.0f), 1.5f);
    } else {
        dl->AddRectFilled(ImVec2(nx - 1.5f, p0.y + 3.0f), ImVec2(nx + 1.5f, p1.y - 3.0f),
                          detail::to_u32(muted ? th.text_disabled : eff_col, 1.0f), 1.5f);
    }

    dl->AddRect(p0, p1, bd_c, 4.5f, 0, 1.0f);

    // Optional clean centered/padded text label
    if (label_text && label_text[0] != '\0') {
        const ImVec2 ts = ImGui::CalcTextSize(label_text);
        const ImVec2 tp(p0.x + (size.x - ts.x) * 0.5f, p0.y + (size.y - ts.y) * 0.5f - 0.5f);
        dl->AddText(tp, detail::to_u32(muted ? th.text_disabled : th.text_primary), label_text);
    }
    return changed;
}

// Mini LED-segmented studio RMS meter (8 rounded cells, color-graded green -> amber -> red)
inline void draw_segmented_rms_meter(
    ImDrawList* dl,
    ImVec2      p0,
    ImVec2      p1,
    float       rms_db,
    ImVec4      accent_tint) {
    const auto& th        = current_daw_theme();
    constexpr int kSegs   = 8;
    const float norm      = std::clamp((rms_db + 52.0f) / 48.0f, 0.0f, 1.0f);
    const int   lit_count = static_cast<int>(std::ceil(norm * static_cast<float>(kSegs) - 0.02f));
    const float gap       = 2.0f;
    const float seg_w     = std::max(2.0f, ((p1.x - p0.x) - gap * static_cast<float>(kSegs - 1)) / static_cast<float>(kSegs));

    for (int i = 0; i < kSegs; ++i) {
        const float x0 = p0.x + static_cast<float>(i) * (seg_w + gap);
        const float x1 = x0 + seg_w;
        ImU32 col      = detail::to_u32(th.bg_input, th.is_light ? 0.90f : 0.70f);
        if (i < lit_count) {
            if (i >= 7) col = detail::to_u32(th.danger, 0.95f);
            else if (i >= 5) col = detail::to_u32(th.warning_gold, 0.92f);
            else col = detail::to_u32(accent_tint, 0.92f);
        }
        dl->AddRectFilled(ImVec2(x0, p0.y), ImVec2(x1, p1.y), col, 1.5f);
    }
}

// Vector Midifier studio emblem: acoustic waveform morphing into glowing piano-roll MIDI bars!
inline void draw_midifier_emblem(ImDrawList* dl, ImVec2 center, float size) {
    const auto& th = current_daw_theme();
    const float r  = size * 0.5f;
    const ImVec2 p0(center.x - r, center.y - r);
    const ImVec2 p1(center.x + r, center.y + r);

    // Outer rounded hardware badge with subtle glow border
    dl->AddRectFilled(p0, p1, detail::to_u32(th.bg_lcd), r * 0.34f);
    dl->AddRect(p0, p1, detail::to_u32(th.accent, 0.75f), r * 0.34f, 0, 1.5f);

    // Left half: 4 stylized audio waveform bars (accent color)
    const float w_heights[4] = {0.26f, 0.56f, 0.76f, 0.42f};
    const float bar_w        = std::max(2.2f, size * 0.068f);
    const float bar_gap      = size * 0.045f;
    const float left_start   = center.x - r * 0.72f;
    for (int i = 0; i < 4; ++i) {
        const float bx = left_start + static_cast<float>(i) * (bar_w + bar_gap);
        const float bh = r * w_heights[i];
        const ImU32 c  = detail::to_u32(i % 2 == 0 ? th.accent : th.accent_secondary, 0.95f);
        dl->AddRectFilled(ImVec2(bx, center.y - bh), ImVec2(bx + bar_w, center.y + bh), c, bar_w * 0.5f);
    }

    // Subtle divider arrow chevron
    const float cx = center.x + r * 0.02f;
    dl->AddLine(ImVec2(cx - r * 0.06f, center.y - r * 0.16f), ImVec2(cx + r * 0.08f, center.y),
                detail::to_u32(th.text_disabled, 0.85f), 1.6f);
    dl->AddLine(ImVec2(cx + r * 0.08f, center.y), ImVec2(cx - r * 0.06f, center.y + r * 0.16f),
                detail::to_u32(th.text_disabled, 0.85f), 1.6f);

    // Right half: 3 stepped horizontal MIDI notes (piano roll motif)
    struct NoteBar { float x0, x1, y_off; ImVec4 col; };
    const NoteBar notes[3] = {
        {0.18f, 0.62f, -0.34f, th.cta_green},
        {0.34f, 0.74f,  0.00f, th.warning_gold},
        {0.20f, 0.54f,  0.34f, th.accent},
    };
    const float nh = std::max(3.0f, size * 0.085f);
    for (const auto& nb : notes) {
        dl->AddRectFilled(
            ImVec2(center.x + r * nb.x0, center.y + r * nb.y_off - nh * 0.5f),
            ImVec2(center.x + r * nb.x1, center.y + r * nb.y_off + nh * 0.5f),
            detail::to_u32(nb.col, 0.96f),
            nh * 0.45f);
    }
}

// Theme picker popup menu row with 3 visual color swatches + name + active checkmark
inline bool draw_theme_picker_row(const DawThemePalette& candidate, bool selected) {
    const auto& cur = current_daw_theme();
    const float row_h = 34.0f;
    const float row_w = 248.0f;
    const ImVec2 p0   = ImGui::GetCursorScreenPos();
    const ImVec2 p1(p0.x + row_w, p0.y + row_h);

    ImGui::PushID(static_cast<int>(candidate.id));
    const bool clicked = ImGui::InvisibleButton("##theme_row", ImVec2(row_w, row_h));
    const bool hov     = ImGui::IsItemHovered();
    ImGui::PopID();

    ImDrawList* dl = ImGui::GetWindowDrawList();
    if (selected || hov) {
        const ImVec4 bg = selected ? detail::with_alpha(cur.accent, cur.is_light ? 0.18f : 0.24f)
                                   : detail::with_alpha(cur.bg_button_hover, 0.65f);
        dl->AddRectFilled(p0, p1, detail::to_u32(bg), 5.0f);
        if (selected) {
            dl->AddRect(p0, p1, detail::to_u32(cur.accent, 0.80f), 5.0f, 0, 1.2f);
        }
    }

    // 3 overlapping studio swatch dots [surface, primary accent, secondary accent]
    const float cy = 0.5f * (p0.y + p1.y);
    for (int i = 0; i < 3; ++i) {
        const ImVec2 sc(p0.x + 14.0f + static_cast<float>(i) * 11.0f, cy);
        dl->AddCircleFilled(sc, 6.2f, detail::to_u32(candidate.swatches[static_cast<size_t>(i)]), 16);
        dl->AddCircle(sc, 6.2f, detail::to_u32(cur.border, 0.90f), 16, 1.0f);
    }

    // Name + concise style tag
    dl->AddText(ImVec2(p0.x + 52.0f, p0.y + 3.0f), detail::to_u32(cur.text_primary), candidate.name);
    dl->AddText(ImVec2(p0.x + 52.0f, p0.y + 18.0f), detail::to_u32(cur.text_disabled),
                candidate.is_light ? "Light Studio" : "Dark Studio");

    if (selected) {
        // Active dot on right edge
        dl->AddCircleFilled(ImVec2(p1.x - 14.0f, cy), 4.0f, detail::to_u32(cur.accent), 12);
    }

    return clicked;
}

} // namespace midifier::daw_widgets
