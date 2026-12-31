#pragma once

#include "app/theme.hpp"
#include "imgui.h"

#include <algorithm>
#include <cmath>

namespace stem::ui_icons {

enum class Icon {
    FolderOpen,
    Save,
    ExportMidi,
    Play,
    Pause,
    Stop,
    SkipStart,
    Loop,
    Metronome,
    Speaker,
    SpeakerMute,
    Headphones,
    Layers,      // Stem decomposition
    MusicNote,   // MIDI transcription
    PianoKeys,   // Piano roll toggle
    Sliders,     // Track settings / Inspector toggle
    Scissors,    // Silence region brush
    Cursor,      // Select / Seek mode
    Undo,
    Redo,
    Reset,
    ZoomIn,
    ZoomOut,
    Trash,
    Gear,
    Follow,
    Check,
    ChevronLeft,
    ChevronRight,
    Close,
    Palette,
    YouTube,
    History,
    Sparkles,
};

inline void draw_icon(ImDrawList* dl, Icon icon, ImVec2 center, float radius, ImU32 col) {
    const float r = std::max(4.0f, radius);
    const float x = center.x;
    const float y = center.y;
    const float t = std::max(1.4f, r * 0.20f);

    switch (icon) {
        case Icon::FolderOpen: {
            dl->AddRect(ImVec2(x - r * 0.85f, y - r * 0.40f), ImVec2(x + r * 0.85f, y + r * 0.68f), col, 1.8f, t);
            dl->AddLine(ImVec2(x - r * 0.85f, y - r * 0.40f), ImVec2(x - r * 0.85f, y - r * 0.68f), col, t);
            dl->AddLine(ImVec2(x - r * 0.85f, y - r * 0.68f), ImVec2(x - r * 0.12f, y - r * 0.68f), col, t);
            dl->AddLine(ImVec2(x - r * 0.12f, y - r * 0.68f), ImVec2(x + r * 0.08f, y - r * 0.40f), col, t);
            break;
        }
        case Icon::Save: {
            dl->AddRect(ImVec2(x - r * 0.72f, y - r * 0.75f), ImVec2(x + r * 0.72f, y + r * 0.75f), col, 1.5f, t);
            dl->AddRectFilled(ImVec2(x - r * 0.42f, y - r * 0.75f), ImVec2(x + r * 0.32f, y - r * 0.18f), col, 1.0f);
            dl->AddRect(ImVec2(x - r * 0.45f, y + r * 0.10f), ImVec2(x + r * 0.45f, y + r * 0.72f), col, 1.0f, t * 0.85f);
            break;
        }
        case Icon::ExportMidi: {
            // Upward/outward arrow from tray
            dl->AddLine(ImVec2(x - r * 0.75f, y + r * 0.30f), ImVec2(x - r * 0.75f, y + r * 0.72f), col, t);
            dl->AddLine(ImVec2(x - r * 0.75f, y + r * 0.72f), ImVec2(x + r * 0.75f, y + r * 0.72f), col, t);
            dl->AddLine(ImVec2(x + r * 0.75f, y + r * 0.72f), ImVec2(x + r * 0.75f, y + r * 0.30f), col, t);
            dl->AddLine(ImVec2(x, y + r * 0.35f), ImVec2(x, y - r * 0.72f), col, t);
            dl->AddLine(ImVec2(x - r * 0.42f, y - r * 0.30f), ImVec2(x, y - r * 0.72f), col, t);
            dl->AddLine(ImVec2(x + r * 0.42f, y - r * 0.30f), ImVec2(x, y - r * 0.72f), col, t);
            break;
        }
        case Icon::Play: {
            dl->AddTriangleFilled(
                ImVec2(x - r * 0.48f, y - r * 0.68f),
                ImVec2(x + r * 0.74f, y),
                ImVec2(x - r * 0.48f, y + r * 0.68f),
                col);
            break;
        }
        case Icon::Pause: {
            dl->AddRectFilled(ImVec2(x - r * 0.56f, y - r * 0.66f), ImVec2(x - r * 0.14f, y + r * 0.66f), col, 1.0f);
            dl->AddRectFilled(ImVec2(x + r * 0.14f, y - r * 0.66f), ImVec2(x + r * 0.56f, y + r * 0.66f), col, 1.0f);
            break;
        }
        case Icon::Stop: {
            dl->AddRectFilled(ImVec2(x - r * 0.56f, y - r * 0.56f), ImVec2(x + r * 0.56f, y + r * 0.56f), col, 1.5f);
            break;
        }
        case Icon::SkipStart: {
            dl->AddRectFilled(ImVec2(x - r * 0.66f, y - r * 0.62f), ImVec2(x - r * 0.40f, y + r * 0.62f), col, 0.8f);
            dl->AddTriangleFilled(
                ImVec2(x + r * 0.62f, y - r * 0.62f),
                ImVec2(x - r * 0.30f, y),
                ImVec2(x + r * 0.62f, y + r * 0.62f),
                col);
            break;
        }
        case Icon::Loop: {
            dl->AddRect(ImVec2(x - r * 0.72f, y - r * 0.45f), ImVec2(x + r * 0.72f, y + r * 0.45f), col, r * 0.35f, t);
            dl->AddTriangleFilled(
                ImVec2(x + r * 0.15f, y - r * 0.78f),
                ImVec2(x + r * 0.58f, y - r * 0.45f),
                ImVec2(x + r * 0.15f, y - r * 0.12f),
                col);
            dl->AddTriangleFilled(
                ImVec2(x - r * 0.15f, y + r * 0.78f),
                ImVec2(x - r * 0.58f, y + r * 0.45f),
                ImVec2(x - r * 0.15f, y + r * 0.12f),
                col);
            break;
        }
        case Icon::Metronome: {
            // Classic trapezoid + tilted pendulum arm
            dl->AddLine(ImVec2(x - r * 0.64f, y + r * 0.72f), ImVec2(x - r * 0.28f, y - r * 0.72f), col, t);
            dl->AddLine(ImVec2(x - r * 0.28f, y - r * 0.72f), ImVec2(x + r * 0.28f, y - r * 0.72f), col, t);
            dl->AddLine(ImVec2(x + r * 0.28f, y - r * 0.72f), ImVec2(x + r * 0.64f, y + r * 0.72f), col, t);
            dl->AddLine(ImVec2(x - r * 0.64f, y + r * 0.72f), ImVec2(x + r * 0.64f, y + r * 0.72f), col, t);
            dl->AddLine(ImVec2(x, y + r * 0.48f), ImVec2(x + r * 0.55f, y - r * 0.52f), col, t);
            dl->AddCircleFilled(ImVec2(x + r * 0.32f, y - r * 0.10f), r * 0.18f, col);
            break;
        }
        case Icon::Speaker:
        case Icon::SpeakerMute: {
            dl->AddRectFilled(ImVec2(x - r * 0.78f, y - r * 0.28f), ImVec2(x - r * 0.36f, y + r * 0.28f), col);
            dl->AddTriangleFilled(
                ImVec2(x - r * 0.40f, y - r * 0.26f),
                ImVec2(x + r * 0.10f, y - r * 0.68f),
                ImVec2(x + r * 0.10f, y + r * 0.68f),
                col);
            dl->AddTriangleFilled(
                ImVec2(x - r * 0.40f, y - r * 0.26f),
                ImVec2(x + r * 0.10f, y + r * 0.68f),
                ImVec2(x - r * 0.40f, y + r * 0.26f),
                col);
            if (icon == Icon::Speaker) {
                dl->PathClear();
                dl->PathArcTo(ImVec2(x + r * 0.10f, y), r * 0.42f, -0.75f, 0.75f, 8);
                dl->PathStroke(col, 0, t * 0.85f);
                dl->PathClear();
                dl->PathArcTo(ImVec2(x + r * 0.10f, y), r * 0.74f, -0.80f, 0.80f, 10);
                dl->PathStroke(col, 0, t * 0.85f);
            } else {
                dl->AddLine(ImVec2(x + r * 0.30f, y - r * 0.35f), ImVec2(x + r * 0.82f, y + r * 0.35f), col, t);
                dl->AddLine(ImVec2(x + r * 0.82f, y - r * 0.35f), ImVec2(x + r * 0.30f, y + r * 0.35f), col, t);
            }
            break;
        }
        case Icon::Headphones: {
            dl->PathClear();
            dl->PathArcTo(ImVec2(x, y + r * 0.08f), r * 0.66f, 3.14159f, 6.28318f, 14);
            dl->PathStroke(col, 0, t);
            dl->AddRectFilled(ImVec2(x - r * 0.78f, y + r * 0.02f), ImVec2(x - r * 0.42f, y + r * 0.68f), col, 2.0f);
            dl->AddRectFilled(ImVec2(x + r * 0.42f, y + r * 0.02f), ImVec2(x + r * 0.78f, y + r * 0.68f), col, 2.0f);
            break;
        }
        case Icon::Layers: {
            // 3 stacked horizontal stem layers
            for (int k = -1; k <= 1; ++k) {
                const float ly = y + static_cast<float>(k) * r * 0.48f;
                dl->AddLine(ImVec2(x - r * 0.72f, ly), ImVec2(x + r * 0.72f, ly), col, t * 1.15f);
                dl->AddCircleFilled(ImVec2(x - r * 0.38f + static_cast<float>(k + 1) * r * 0.34f, ly), r * 0.17f, col);
            }
            break;
        }
        case Icon::MusicNote: {
            // Eighth-note beamed pair
            dl->AddCircleFilled(ImVec2(x - r * 0.44f, y + r * 0.46f), r * 0.25f, col);
            dl->AddCircleFilled(ImVec2(x + r * 0.40f, y + r * 0.30f), r * 0.25f, col);
            dl->AddLine(ImVec2(x - r * 0.22f, y + r * 0.42f), ImVec2(x - r * 0.22f, y - r * 0.56f), col, t);
            dl->AddLine(ImVec2(x + r * 0.62f, y + r * 0.26f), ImVec2(x + r * 0.62f, y - r * 0.72f), col, t);
            dl->AddLine(ImVec2(x - r * 0.22f, y - r * 0.56f), ImVec2(x + r * 0.62f, y - r * 0.72f), col, t * 1.4f);
            break;
        }
        case Icon::PianoKeys: {
            dl->AddRect(ImVec2(x - r * 0.80f, y - r * 0.62f), ImVec2(x + r * 0.80f, y + r * 0.62f), col, 1.5f, t);
            dl->AddLine(ImVec2(x - r * 0.26f, y - r * 0.62f), ImVec2(x - r * 0.26f, y + r * 0.62f), col, t * 0.7f);
            dl->AddLine(ImVec2(x + r * 0.26f, y - r * 0.62f), ImVec2(x + r * 0.26f, y + r * 0.62f), col, t * 0.7f);
            dl->AddRectFilled(ImVec2(x - r * 0.46f, y - r * 0.62f), ImVec2(x - r * 0.08f, y + r * 0.05f), col);
            dl->AddRectFilled(ImVec2(x + r * 0.08f, y - r * 0.62f), ImVec2(x + r * 0.46f, y + r * 0.05f), col);
            break;
        }
        case Icon::Sliders: {
            const float xs[3] = {x - r * 0.52f, x, x + r * 0.52f};
            const float ky[3] = {y - r * 0.22f, y + r * 0.26f, y - r * 0.10f};
            for (int i = 0; i < 3; ++i) {
                dl->AddLine(ImVec2(xs[i], y - r * 0.70f), ImVec2(xs[i], y + r * 0.70f), col, t * 0.85f);
                dl->AddCircleFilled(ImVec2(xs[i], ky[i]), r * 0.20f, col);
            }
            break;
        }
        case Icon::Scissors: {
            // Silence/cut scissors icon
            dl->AddCircle(ImVec2(x - r * 0.46f, y - r * 0.42f), r * 0.26f, col, 10, t * 0.9f);
            dl->AddCircle(ImVec2(x - r * 0.46f, y + r * 0.42f), r * 0.26f, col, 10, t * 0.9f);
            dl->AddLine(ImVec2(x - r * 0.22f, y - r * 0.26f), ImVec2(x + r * 0.76f, y + r * 0.46f), col, t);
            dl->AddLine(ImVec2(x - r * 0.22f, y + r * 0.26f), ImVec2(x + r * 0.76f, y - r * 0.46f), col, t);
            break;
        }
        case Icon::Cursor: {
            dl->AddTriangleFilled(
                ImVec2(x - r * 0.46f, y - r * 0.72f),
                ImVec2(x - r * 0.46f, y + r * 0.52f),
                ImVec2(x + r * 0.48f, y + r * 0.06f),
                col);
            dl->AddLine(ImVec2(x - r * 0.05f, y + r * 0.16f), ImVec2(x + r * 0.28f, y + r * 0.74f), col, t * 1.1f);
            break;
        }
        case Icon::Undo: {
            dl->PathClear();
            dl->PathArcTo(ImVec2(x + r * 0.05f, y + r * 0.15f), r * 0.52f, -1.65f, 1.35f, 12);
            dl->PathStroke(col, 0, t);
            dl->AddTriangleFilled(
                ImVec2(x - r * 0.62f, y - r * 0.35f),
                ImVec2(x - r * 0.08f, y - r * 0.72f),
                ImVec2(x - r * 0.08f, y - r * 0.02f),
                col);
            break;
        }
        case Icon::Redo: {
            dl->PathClear();
            dl->PathArcTo(ImVec2(x - r * 0.05f, y + r * 0.15f), r * 0.52f, 1.80f, 4.80f, 12);
            dl->PathStroke(col, 0, t);
            dl->AddTriangleFilled(
                ImVec2(x + r * 0.62f, y - r * 0.35f),
                ImVec2(x + r * 0.08f, y - r * 0.72f),
                ImVec2(x + r * 0.08f, y - r * 0.02f),
                col);
            break;
        }
        case Icon::Reset: {
            dl->PathClear();
            dl->PathArcTo(ImVec2(x, y), r * 0.56f, 0.55f, 5.45f, 16);
            dl->PathStroke(col, 0, t);
            dl->AddTriangleFilled(
                ImVec2(x + r * 0.68f, y - r * 0.64f),
                ImVec2(x + r * 0.68f, y - r * 0.08f),
                ImVec2(x + r * 0.16f, y - r * 0.36f),
                col);
            break;
        }
        case Icon::ZoomIn:
        case Icon::ZoomOut: {
            dl->AddCircle(ImVec2(x - r * 0.14f, y - r * 0.14f), r * 0.52f, col, 14, t);
            dl->AddLine(ImVec2(x + r * 0.26f, y + r * 0.26f), ImVec2(x + r * 0.74f, y + r * 0.74f), col, t * 1.15f);
            dl->AddLine(ImVec2(x - r * 0.38f, y - r * 0.14f), ImVec2(x + r * 0.10f, y - r * 0.14f), col, t * 0.9f);
            if (icon == Icon::ZoomIn) {
                dl->AddLine(ImVec2(x - r * 0.14f, y - r * 0.38f), ImVec2(x - r * 0.14f, y + r * 0.10f), col, t * 0.9f);
            }
            break;
        }
        case Icon::Trash: {
            dl->AddLine(ImVec2(x - r * 0.68f, y - r * 0.45f), ImVec2(x + r * 0.68f, y - r * 0.45f), col, t);
            dl->AddLine(ImVec2(x - r * 0.24f, y - r * 0.68f), ImVec2(x + r * 0.24f, y - r * 0.68f), col, t);
            dl->AddRect(ImVec2(x - r * 0.48f, y - r * 0.45f), ImVec2(x + r * 0.48f, y + r * 0.70f), col, 1.2f, t);
            dl->AddLine(ImVec2(x - r * 0.16f, y - r * 0.20f), ImVec2(x - r * 0.16f, y + r * 0.46f), col, t * 0.8f);
            dl->AddLine(ImVec2(x + r * 0.16f, y - r * 0.20f), ImVec2(x + r * 0.16f, y + r * 0.46f), col, t * 0.8f);
            break;
        }
        case Icon::Gear: {
            dl->AddCircle(ImVec2(x, y), r * 0.42f, col, 12, t);
            for (int k = 0; k < 6; ++k) {
                const float a = static_cast<float>(k) * (3.14159265f / 3.0f);
                dl->AddLine(
                    ImVec2(x + std::cos(a) * r * 0.45f, y + std::sin(a) * r * 0.45f),
                    ImVec2(x + std::cos(a) * r * 0.78f, y + std::sin(a) * r * 0.78f),
                    col,
                    t * 1.1f);
            }
            break;
        }
        case Icon::Follow: {
            // Playhead line with right arrow
            dl->AddLine(ImVec2(x - r * 0.50f, y - r * 0.65f), ImVec2(x - r * 0.50f, y + r * 0.65f), col, t);
            dl->AddLine(ImVec2(x - r * 0.15f, y), ImVec2(x + r * 0.64f, y), col, t);
            dl->AddTriangleFilled(
                ImVec2(x + r * 0.25f, y - r * 0.36f),
                ImVec2(x + r * 0.72f, y),
                ImVec2(x + r * 0.25f, y + r * 0.36f),
                col);
            break;
        }
        case Icon::Check: {
            dl->AddLine(ImVec2(x - r * 0.62f, y + r * 0.04f), ImVec2(x - r * 0.14f, y + r * 0.52f), col, t * 1.15f);
            dl->AddLine(ImVec2(x - r * 0.14f, y + r * 0.52f), ImVec2(x + r * 0.68f, y - r * 0.48f), col, t * 1.15f);
            break;
        }
        case Icon::ChevronLeft: {
            dl->AddLine(ImVec2(x + r * 0.28f, y - r * 0.56f), ImVec2(x - r * 0.34f, y), col, t * 1.1f);
            dl->AddLine(ImVec2(x - r * 0.34f, y), ImVec2(x + r * 0.28f, y + r * 0.56f), col, t * 1.1f);
            break;
        }
        case Icon::ChevronRight: {
            dl->AddLine(ImVec2(x - r * 0.28f, y - r * 0.56f), ImVec2(x + r * 0.34f, y), col, t * 1.1f);
            dl->AddLine(ImVec2(x + r * 0.34f, y), ImVec2(x - r * 0.28f, y + r * 0.56f), col, t * 1.1f);
            break;
        }
        case Icon::Close: {
            dl->AddLine(ImVec2(x - r * 0.52f, y - r * 0.52f), ImVec2(x + r * 0.52f, y + r * 0.52f), col, t);
            dl->AddLine(ImVec2(x + r * 0.52f, y - r * 0.52f), ImVec2(x - r * 0.52f, y + r * 0.52f), col, t);
            break;
        }
        case Icon::Palette: {
            // Artist / DAW color swatch ring with 3 dots
            dl->AddCircle(ImVec2(x, y), r * 0.72f, col, 16, t * 0.95f);
            dl->AddCircleFilled(ImVec2(x - r * 0.28f, y - r * 0.24f), r * 0.17f, col);
            dl->AddCircleFilled(ImVec2(x + r * 0.28f, y - r * 0.22f), r * 0.17f, col);
            dl->AddCircleFilled(ImVec2(x - r * 0.04f, y + r * 0.30f), r * 0.17f, col);
            break;
        }
        case Icon::YouTube: {
            // Crisp rounded video screen with centered play triangle
            dl->AddRect(ImVec2(x - r * 0.88f, y - r * 0.62f), ImVec2(x + r * 0.88f, y + r * 0.62f),
                        col, r * 0.30f, ImDrawFlags_None, t);
            dl->AddTriangleFilled(
                ImVec2(x - r * 0.22f, y - r * 0.32f),
                ImVec2(x + r * 0.38f, y),
                ImVec2(x - r * 0.22f, y + r * 0.32f),
                col);
            break;
        }
        case Icon::History: {
            // Classic clock + counter-clockwise arrow arc ("Open Recent")
            const float cr = r * 0.72f;
            dl->PathClear();
            dl->PathArcTo(ImVec2(x, y), cr, -2.20f, 2.35f, 18);
            dl->PathStroke(col, 0, t);
            // Arrowhead at top-left end of arc (~225 deg)
            const float ax = x + cr * std::cos(-2.20f);
            const float ay = y + cr * std::sin(-2.20f);
            dl->AddLine(ImVec2(ax, ay), ImVec2(ax - r * 0.30f, ay + r * 0.08f), col, t);
            dl->AddLine(ImVec2(ax, ay), ImVec2(ax + r * 0.06f, ay - r * 0.32f), col, t);
            // Clock hands
            dl->AddLine(ImVec2(x, y), ImVec2(x, y - r * 0.44f), col, t);
            dl->AddLine(ImVec2(x, y), ImVec2(x + r * 0.34f, y + r * 0.20f), col, t);
            break;
        }
        case Icon::Sparkles: {
            // 4-point star + small accent sparkle (AI Band & Cover)
            const float cx = x - r * 0.12f;
            const float cy = y + r * 0.06f;
            const float s1 = r * 0.72f;
            const float s2 = r * 0.22f;
            ImVec2 pts[8] = {
                {cx, cy - s1}, {cx + s2, cy - s2},
                {cx + s1, cy}, {cx + s2, cy + s2},
                {cx, cy + s1}, {cx - s2, cy + s2},
                {cx - s1, cy}, {cx - s2, cy - s2},
            };
            dl->AddConvexPolyFilled(pts, 8, col);
            const float sx = x + r * 0.54f;
            const float sy = y - r * 0.52f;
            const float sr = r * 0.26f;
            dl->AddLine(ImVec2(sx - sr, sy), ImVec2(sx + sr, sy), col, std::max(1.2f, t * 0.85f));
            dl->AddLine(ImVec2(sx, sy - sr), ImVec2(sx, sy + sr), col, std::max(1.2f, t * 0.85f));
            break;
        }
    }
}

inline bool icon_button(
    const char* id,
    Icon        icon,
    const char* tooltip     = nullptr,
    bool        active      = false,
    ImVec4      active_col  = ImVec4(-1.0f, 0.0f, 0.0f, 1.0f),
    ImVec2      size        = ImVec2(30.0f, 26.0f)) {
    const auto& th = current_daw_theme();
    if (active_col.x < 0.0f) active_col = th.accent;

    if (active) {
        const ImVec4 hov = detail::hover_shift(active_col, th.is_light, 0.08f);
        const ImVec4 act = detail::hover_shift(active_col, th.is_light, 0.13f);
        ImGui::PushStyleColor(ImGuiCol_Button, active_col);
        ImGui::PushStyleColor(ImGuiCol_ButtonHovered, hov);
        ImGui::PushStyleColor(ImGuiCol_ButtonActive, act);
    }
    const bool clicked = ImGui::Button(id, size);
    const ImVec2 p0    = ImGui::GetItemRectMin();
    const ImVec2 p1    = ImGui::GetItemRectMax();
    const ImVec2 c(0.5f * (p0.x + p1.x), 0.5f * (p0.y + p1.y));
    const float r = std::min(p1.x - p0.x, p1.y - p0.y) * 0.34f;
    const ImVec4 ink_v = active ? detail::contrast_ink(active_col) : th.text_primary;
    const ImU32 ic     = ImGui::GetColorU32(ink_v);
    draw_icon(ImGui::GetWindowDrawList(), icon, c, r, ic);
    if (active) {
        ImGui::PopStyleColor(3);
    }
    if (tooltip && ImGui::IsItemHovered(ImGuiHoveredFlags_AllowWhenDisabled)) {
        ImGui::SetTooltip("%s", tooltip);
    }
    return clicked;
}

inline bool icon_text_button(
    const char* id,
    Icon        icon,
    const char* label,
    const char* tooltip    = nullptr,
    bool        accent     = false,
    ImVec4      accent_col = ImVec4(-1.0f, 0.0f, 0.0f, 1.0f),
    float       height     = 28.0f,
    float       fixed_w    = 0.0f,
    ImVec4      icon_col_override = ImVec4(-1.0f, 0.0f, 0.0f, 1.0f)) {
    const auto& th = current_daw_theme();
    if (accent_col.x < 0.0f) accent_col = th.accent;

    const float text_w    = ImGui::CalcTextSize(label).x;
    const float icon_w    = 15.0f;
    const float gap       = 6.0f;
    const float pad_x     = 11.0f;
    const float content_w = icon_w + gap + text_w;
    const float w         = (fixed_w > 0.0f) ? fixed_w : (pad_x + content_w + pad_x);

    if (accent) {
        const ImVec4 hov = detail::hover_shift(accent_col, th.is_light, 0.08f);
        const ImVec4 act = detail::hover_shift(accent_col, th.is_light, 0.13f);
        ImGui::PushStyleColor(ImGuiCol_Button, accent_col);
        ImGui::PushStyleColor(ImGuiCol_ButtonHovered, hov);
        ImGui::PushStyleColor(ImGuiCol_ButtonActive, act);
    }
    const bool clicked = ImGui::Button(id, ImVec2(w, height));
    const ImVec2 p0    = ImGui::GetItemRectMin();
    const ImVec2 p1    = ImGui::GetItemRectMax();
    const float cy     = 0.5f * (p0.y + p1.y);
    const float start_x = p0.x + std::max(6.0f, ((p1.x - p0.x) - content_w) * 0.5f);
    const ImVec4 ink_v  = accent ? detail::contrast_ink(accent_col) : th.text_primary;
    const ImVec4 ic_v   = (icon_col_override.x >= 0.0f && !accent) ? icon_col_override : ink_v;
    const ImU32 fg      = ImGui::GetColorU32(ink_v);
    const ImU32 ic      = ImGui::GetColorU32(ic_v);
    draw_icon(ImGui::GetWindowDrawList(), icon, ImVec2(start_x + icon_w * 0.5f, cy), 6.8f, ic);
    const float th_px = ImGui::GetTextLineHeight();
    ImGui::GetWindowDrawList()->AddText(ImVec2(start_x + icon_w + gap, cy - th_px * 0.5f), fg, label);
    if (accent) {
        ImGui::PopStyleColor(3);
    }
    if (tooltip && ImGui::IsItemHovered(ImGuiHoveredFlags_AllowWhenDisabled)) {
        ImGui::SetTooltip("%s", tooltip);
    }
    return clicked;
}

} // namespace stem::ui_icons
