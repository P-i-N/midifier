#pragma once

#include "app/theme.hpp"
#include "imgui.h"

#include <algorithm>
#include <cmath>
#include <cstdio>

namespace stem::daw_widgets {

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
    const char* label_text  = nullptr,
    bool        muted       = false,
    bool        allow_wheel = true) {
    const auto& th = current_daw_theme();
    const ImVec2 p0 = ImGui::GetCursorScreenPos();
    const ImVec2 p1(p0.x + size.x, p0.y + size.y);

    ImGui::InvisibleButton(id, size);
    const bool hov = ImGui::IsItemHovered();
    const bool act = ImGui::IsItemActive();
    if (hov || act) {
        ImGui::SetMouseCursor(ImGuiMouseCursor_ResizeEW);
    }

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
    } else if (allow_wheel && hov && std::abs(ImGui::GetIO().MouseWheel) > 0.0f) {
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
    const ImVec4 bg_v = (hov || act) ? th.bg_input_hover : th.bg_input;
    const ImU32  bg_c = detail::to_u32(bg_v);
    const ImU32  bd_c = detail::to_u32(act ? fill_col : (hov ? detail::hover_shift(th.border, th.is_light, 0.14f) : th.border));
    dl->AddRectFilled(p0, p1, bg_c, 4.5f);

    // Subtle 100% unity tick mark if default_val is inside range
    if (default_val > v_min && default_val < v_max) {
        const float u_norm = (default_val - v_min) / (v_max - v_min);
        const float ux     = p0.x + 3.0f + u_norm * (size.x - 6.0f);
        dl->AddLine(ImVec2(ux, p0.y + 2.0f), ImVec2(ux, p1.y - 2.0f), detail::to_u32(th.border, 0.55f), 1.0f);
    }

    // Colored fill bar (balanced alpha keeps text razor-sharp even on pastel Catppuccin/Light accents!)
    const ImVec4 eff_col = muted ? th.text_disabled : fill_col;
    const float  fill_x  = p0.x + 2.0f + norm * (size.x - 4.0f);
    const bool   bright_fill = (!th.is_light && detail::luma(eff_col) > 0.68f);
    const float  fill_a  = muted ? 0.22f : (th.is_light ? 0.30f : (bright_fill ? 0.26f : 0.36f));
    if (fill_x > p0.x + 3.0f) {
        dl->AddRectFilled(ImVec2(p0.x + 1.5f, p0.y + 1.5f), ImVec2(fill_x, p1.y - 1.5f),
                          detail::to_u32(eff_col, fill_a), 3.5f);
        // Bottom glowing accent rail (Bitwig/Ableton style)
        dl->AddRectFilled(ImVec2(p0.x + 2.0f, p1.y - 3.5f), ImVec2(fill_x, p1.y - 1.2f),
                          detail::to_u32(eff_col, muted ? 0.45f : 0.95f), 1.5f);
    }

    // Crisp thumb indicator: full vertical needle when unlabeled; sleek bottom-rail cap when labeled
    const float nx = std::clamp(fill_x, p0.x + 3.0f, p1.x - 3.0f);
    if (label_text && label_text[0] != '\0') {
        dl->AddRectFilled(ImVec2(nx - 2.0f, p1.y - 5.0f), ImVec2(nx + 2.0f, p1.y - 1.0f),
                          detail::to_u32(muted ? th.text_disabled : detail::hover_shift(eff_col, th.is_light, 0.14f), 1.0f), 1.5f);
    } else {
        dl->AddRectFilled(ImVec2(nx - 1.5f, p0.y + 3.0f), ImVec2(nx + 1.5f, p1.y - 3.0f),
                          detail::to_u32(muted ? th.text_disabled : eff_col, 1.0f), 1.5f);
    }

    dl->AddRect(p0, p1, bd_c, 4.5f, 1.0f);

    // Optional clean centered text label (contrast-checked against blended bar surface)
    if (label_text && label_text[0] != '\0') {
        const ImVec2 ts = ImGui::CalcTextSize(label_text);
        const ImVec2 tp(p0.x + (size.x - ts.x) * 0.5f, p0.y + (size.y - ts.y) * 0.5f - 0.5f);
        const ImVec4 surf_col = (norm > 0.45f) ? detail::mix_col(bg_v, eff_col, fill_a) : bg_v;
        const ImVec4 txt_col  = muted ? th.text_disabled
                                      : (std::abs(detail::luma(surf_col) - detail::luma(th.text_primary)) < 0.34f
                                             ? detail::contrast_ink(surf_col)
                                             : th.text_primary);
        dl->AddText(tp, detail::to_u32(txt_col), label_text);
    }
    return changed;
}

// Bipolar studio Pan slider (-1.0 L .. 0.0 C .. +1.0 R) expanding from center tick; double-click resets to Center.
inline bool daw_pan_slider(
    const char* id,
    float*      value,
    ImVec2      size,
    ImVec4      accent_color,
    bool        muted       = false,
    bool        allow_wheel = true) {
    const auto& th  = current_daw_theme();
    const ImVec2 p0 = ImGui::GetCursorScreenPos();
    const ImVec2 p1(p0.x + size.x, p0.y + size.y);

    ImGui::InvisibleButton(id, size);
    const bool hovered = ImGui::IsItemHovered();
    const bool active  = ImGui::IsItemActive();
    if (hovered || active) {
        ImGui::SetMouseCursor(ImGuiMouseCursor_ResizeEW);
    }

    bool changed = false;
    if (hovered && ImGui::IsMouseDoubleClicked(ImGuiMouseButton_Left)) {
        *value  = 0.0f;
        changed = true;
    } else if (active && ImGui::IsMouseDown(ImGuiMouseButton_Left)) {
        const float mx  = ImGui::GetIO().MousePos.x;
        const float t   = std::clamp((mx - (p0.x + 3.0f)) / std::max(1.0f, size.x - 6.0f), 0.0f, 1.0f);
        float nv        = t * 2.0f - 1.0f;
        if (std::abs(nv) < 0.05f) nv = 0.0f; // Gentle magnetic center detent
        if (std::abs(nv - *value) > 1e-5f) {
            *value  = nv;
            changed = true;
        }
    } else if (allow_wheel && hovered && std::abs(ImGui::GetIO().MouseWheel) > 0.0f) {
        float nv = std::clamp(*value + ImGui::GetIO().MouseWheel * 0.08f, -1.0f, 1.0f);
        if (std::abs(nv) < 0.04f) nv = 0.0f;
        if (std::abs(nv - *value) > 1e-5f) {
            *value  = nv;
            changed = true;
        }
    }

    ImDrawList* dl = ImGui::GetWindowDrawList();
    const ImU32 bg_c = detail::to_u32(hovered ? th.bg_input_hover : th.bg_input, 1.0f);
    const ImU32 bd_c = detail::to_u32(active ? accent_color : (hovered ? detail::hover_shift(th.border, th.is_light, 0.14f) : th.border), 0.90f);
    dl->AddRectFilled(p0, p1, bg_c, 4.0f);

    const float cx = 0.5f * (p0.x + p1.x);
    const float vx = p0.x + 3.0f + (*value * 0.5f + 0.5f) * (size.x - 6.0f);
    const ImVec4 eff = muted ? th.text_disabled : accent_color;
    if (std::abs(*value) > 0.02f) {
        const float x0 = std::min(cx, vx);
        const float x1 = std::max(cx, vx);
        dl->AddRectFilled(ImVec2(x0, p0.y + 2.0f), ImVec2(x1, p1.y - 2.0f),
                          detail::to_u32(eff, muted ? 0.20f : (th.is_light ? 0.34f : 0.42f)), 2.0f);
    }
    // Center detent notches (top & bottom, keeping "C" text crystal-clear) + thumb when panned
    dl->AddLine(ImVec2(cx, p0.y + 1.5f), ImVec2(cx, p0.y + 4.5f), detail::to_u32(th.border, 0.90f), 1.2f);
    dl->AddLine(ImVec2(cx, p1.y - 4.5f), ImVec2(cx, p1.y - 1.5f), detail::to_u32(th.border, 0.90f), 1.2f);
    if (std::abs(*value) > 0.02f) {
        dl->AddRectFilled(ImVec2(vx - 1.5f, p0.y + 2.0f), ImVec2(vx + 1.5f, p1.y - 2.0f),
                          detail::to_u32(eff, 0.95f), 1.0f);
    }
    dl->AddRect(p0, p1, bd_c, 4.0f, 1.0f);

    char lbl[16];
    if (std::abs(*value) < 0.03f) std::snprintf(lbl, sizeof(lbl), "C");
    else if (*value < 0.0f) std::snprintf(lbl, sizeof(lbl), "L%.0f", -(*value) * 100.0f);
    else std::snprintf(lbl, sizeof(lbl), "R%.0f", (*value) * 100.0f);
    const ImVec2 ts = ImGui::CalcTextSize(lbl);
    dl->AddText(ImVec2(p0.x + (size.x - ts.x) * 0.5f, p0.y + (size.y - ts.y) * 0.5f - 0.5f),
                detail::to_u32(muted ? th.text_disabled : th.text_primary), lbl);
    return changed;
}

// Vector Stem studio emblem: single mixed waveform prism-splitting into 4 glowing color-coded stems!
inline void draw_stem_emblem(ImDrawList* dl, ImVec2 center, float size) {
    const auto& th = current_daw_theme();
    const float r  = size * 0.5f;
    const ImVec2 p0(center.x - r, center.y - r);
    const ImVec2 p1(center.x + r, center.y + r);

    // Outer rounded hardware badge with subtle accent border
    dl->AddRectFilled(p0, p1, detail::to_u32(th.bg_lcd), r * 0.34f);
    dl->AddRect(p0, p1, detail::to_u32(th.accent, 0.78f), r * 0.34f, 1.5f);

    // Left: incoming mixed stereo waveform bars (always high-contrast against dark LCD badge!)
    const ImVec4 bar_ink     = detail::contrast_ink(th.bg_lcd);
    const float w_heights[3] = {0.34f, 0.72f, 0.48f};
    const float bar_w        = std::max(2.4f, size * 0.072f);
    const float bar_gap      = size * 0.048f;
    const float left_start   = center.x - r * 0.70f;
    for (int i = 0; i < 3; ++i) {
        const float bx = left_start + static_cast<float>(i) * (bar_w + bar_gap);
        const float bh = r * w_heights[i];
        dl->AddRectFilled(ImVec2(bx, center.y - bh), ImVec2(bx + bar_w, center.y + bh),
                          detail::to_u32(bar_ink, 0.92f), bar_w * 0.5f);
    }

    // Center prism split node
    const float px = center.x - r * 0.06f;
    const ImVec2 prism[3] = {
        ImVec2(px - r * 0.08f, center.y - r * 0.24f),
        ImVec2(px + r * 0.14f, center.y),
        ImVec2(px - r * 0.08f, center.y + r * 0.24f),
    };
    dl->AddTriangleFilled(prism[0], prism[1], prism[2], detail::to_u32(th.accent, 0.85f));

    // Right: 4 diverging color-coded stem lanes (Vocals, Drums, Bass, Harmony)
    const ImVec4 lane_cols[4] = {th.accent, th.warning_gold, th.cta_green, th.accent_secondary};
    const float  lane_y[4]    = {-0.46f, -0.15f, 0.16f, 0.47f};
    const float  lane_w[4]    = {0.64f, 0.54f, 0.68f, 0.58f};
    const float  lh           = std::max(2.8f, size * 0.072f);
    for (int i = 0; i < 4; ++i) {
        const float y  = center.y + r * lane_y[i];
        const float x0 = center.x + r * 0.14f;
        const float x1 = x0 + r * lane_w[i];
        dl->AddLine(ImVec2(px + r * 0.10f, center.y), ImVec2(x0, y), detail::to_u32(lane_cols[i], 0.55f), 1.4f);
        dl->AddRectFilled(ImVec2(x0, y - lh * 0.5f), ImVec2(x1, y + lh * 0.5f),
                          detail::to_u32(lane_cols[i], 0.96f), lh * 0.48f);
    }
}

// Theme picker popup menu row with 3 visual color swatches + name + active/original indicator
inline bool draw_theme_picker_row(
    const DawThemePalette& candidate,
    bool                   selected,
    float                  row_w       = 224.0f,
    bool*                  out_hovered = nullptr,
    bool                   is_original = false) {
    const auto& cur   = current_daw_theme();
    const float row_h = 28.0f;
    const ImVec2 p0   = ImGui::GetCursorScreenPos();
    const ImVec2 p1(p0.x + row_w, p0.y + row_h);

    ImGui::PushID(static_cast<int>(candidate.id));
    const bool clicked = ImGui::InvisibleButton("##theme_row", ImVec2(row_w, row_h));
    const bool hov     = ImGui::IsItemHovered();
    if (out_hovered) *out_hovered = hov;
    if (hov) {
        ImGui::SetMouseCursor(ImGuiMouseCursor_Hand);
    }
    if (hov && candidate.subtitle && candidate.subtitle[0] != '\0') {
        ImGui::SetTooltip("%s\n%s\nClick to confirm — Esc or click outside to cancel", candidate.name, candidate.subtitle);
    }
    ImGui::PopID();

    ImDrawList* dl = ImGui::GetWindowDrawList();
    if (selected || hov) {
        const ImVec4 bg = selected ? detail::with_alpha(cur.accent, cur.is_light ? 0.18f : 0.24f)
                                   : detail::with_alpha(cur.bg_button_hover, 0.65f);
        dl->AddRectFilled(p0, p1, detail::to_u32(bg), 5.0f);
        if (selected) {
            dl->AddRect(p0, p1, detail::to_u32(cur.accent, 0.82f), 5.0f, 1.2f);
        }
    }

    // 3 overlapping studio swatch dots [surface, primary accent, secondary accent]
    const float cy = 0.5f * (p0.y + p1.y);
    for (int i = 0; i < 3; ++i) {
        const ImVec2 sc(p0.x + 13.0f + static_cast<float>(i) * 10.0f, cy);
        dl->AddCircleFilled(sc, 5.6f, detail::to_u32(candidate.swatches[static_cast<size_t>(i)]), 16);
        dl->AddCircle(sc, 5.6f, detail::to_u32(cur.border, 0.90f), 16, 1.0f);
    }

    const ImVec2 ts = ImGui::CalcTextSize(candidate.name);
    dl->PushClipRect(ImVec2(p0.x + 46.0f, p0.y), ImVec2(p1.x - 20.0f, p1.y), true);
    dl->AddText(ImVec2(p0.x + 48.0f, cy - ts.y * 0.5f), detail::to_u32(cur.text_primary), candidate.name);
    dl->PopClipRect();

    if (selected) {
        dl->AddCircleFilled(ImVec2(p1.x - 11.0f, cy), 3.8f, detail::to_u32(cur.accent), 12);
    } else if (is_original) {
        dl->AddCircle(ImVec2(p1.x - 11.0f, cy), 3.8f, detail::to_u32(cur.text_secondary, 0.85f), 12, 1.4f);
    }

    return clicked;
}

} // namespace stem::daw_widgets
