#pragma once

#include "core/types.hpp"

#include "imgui.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <string>

namespace stem {

enum class DawThemeId : int {
    MidnightStudio = 0, // Sleek obsidian dark + cyan/emerald studio (Logic / Studio One inspired)
    BitwigCarbon   = 1, // Matte charcoal + signature Bitwig burnt-orange hardware accents
    AbletonDark    = 2, // Neutral cool graphite + Ableton amber-gold & sky-blue
    NordicFrost    = 3, // Crisp warm alabaster daylight studio (OP-1 Field / Ableton Light inspired)
    SynthwaveNeon  = 4, // Deep midnight plum + electric cyan & magenta synth console
    TapeWarmth     = 5, // Warm walnut-charcoal analog desk + vintage VU amber & sage
    ImpulseTracker = 6, // Classic Impulse Tracker 2.14: warm stone-taupe bevels, CRT black wells, phosphor green & DOS cyan
};

inline constexpr int kNumDawThemes = 7;

struct DawThemePalette {
    DawThemeId  id;
    const char* slug;
    const char* name;
    const char* subtitle;
    bool        is_light;

    // Core surface hierarchy (Base -> Panel -> Surface -> Elevated)
    ImVec4 bg_root;
    ImVec4 bg_panel;
    ImVec4 bg_canvas;
    ImVec4 bg_canvas_alt;    // Alternating row / black-key row shade
    ImVec4 bg_header;        // Idle track header card
    ImVec4 bg_header_sel;    // Selected track header card
    ImVec4 bg_ruler;         // Timeline ruler strip
    ImVec4 bg_lcd;           // Recessed hardware transport LCD display
    ImVec4 bg_popup;
    ImVec4 bg_input;
    ImVec4 bg_input_hover;
    ImVec4 bg_input_active;
    ImVec4 bg_button;
    ImVec4 bg_button_hover;
    ImVec4 bg_button_active;
    ImVec4 border;
    ImVec4 border_subtle;

    // Typography
    ImVec4 text_primary;
    ImVec4 text_secondary;
    ImVec4 text_disabled;

    // Semantic studio accents
    ImVec4 accent;           // Primary selection / active tab / slider fill
    ImVec4 accent_secondary; // Secondary highlight (e.g. MIDI CTA / LCD bars)
    ImVec4 cta_green;        // Decompose / Play / START
    ImVec4 danger;           // Mute / Silence / END / Cancel
    ImVec4 warning_gold;     // Solo / Metronome / Bar Pivot
    ImVec4 playhead;         // Playhead vertical needle & cap

    // Timeline / Waveform / Piano Roll specifics
    ImVec4 grid_beat;
    ImVec4 grid_bar;
    ImVec4 grid_octave;
    ImVec4 grid_row;
    ImVec4 waveform_main;
    ImVec4 trim_veil;
    ImVec4 trim_hatch;
    ImVec4 shadow_bar;
    ImVec4 loop_fill_on;
    ImVec4 loop_fill_off;
    ImVec4 loop_l_on;
    ImVec4 loop_r_on;
    ImVec4 key_white;
    ImVec4 key_black;
    ImVec4 key_white_text;
    ImVec4 key_black_text;
    ImVec4 note_border;
    ImVec4 splitter_idle;
    ImVec4 overlay_backdrop;

    // Swatch preview colors shown in the theme picker [bg, accent, secondary]
    std::array<ImVec4, 3> swatches;
};

namespace detail {

inline constexpr ImVec4 rgb(int r, int g, int b, float a = 1.0f) {
    return ImVec4(static_cast<float>(r) / 255.0f, static_cast<float>(g) / 255.0f, static_cast<float>(b) / 255.0f, a);
}

inline ImU32 to_u32(const ImVec4& c, float alpha_mul = 1.0f) {
    ImVec4 out = c;
    out.w      = std::clamp(c.w * alpha_mul, 0.0f, 1.0f);
    return ImGui::ColorConvertFloat4ToU32(out);
}

inline ImVec4 with_alpha(const ImVec4& c, float a) {
    return ImVec4(c.x, c.y, c.z, std::clamp(a, 0.0f, 1.0f));
}

inline ImVec4 lift(const ImVec4& c, float delta) {
    return ImVec4(
        std::clamp(c.x + delta, 0.0f, 1.0f),
        std::clamp(c.y + delta, 0.0f, 1.0f),
        std::clamp(c.z + delta, 0.0f, 1.0f),
        c.w);
}

inline ImVec4 mix_col(const ImVec4& a, const ImVec4& b, float t) {
    const float u = std::clamp(t, 0.0f, 1.0f);
    return ImVec4(
        a.x + (b.x - a.x) * u,
        a.y + (b.y - a.y) * u,
        a.z + (b.z - a.z) * u,
        a.w + (b.w - a.w) * u);
}

inline float luma(const ImVec4& c) {
    return 0.299f * c.x + 0.587f * c.y + 0.114f * c.z;
}

inline ImVec4 contrast_ink(const ImVec4& bg) {
    return (luma(bg) > 0.56f) ? rgb(18, 22, 30, 1.0f) : rgb(246, 249, 255, 1.0f);
}

} // namespace detail

inline const std::array<DawThemePalette, kNumDawThemes>& daw_theme_catalog() {
    using detail::rgb;
    static const std::array<DawThemePalette, kNumDawThemes> kThemes = {{
        // 0. Midnight Studio — Sleek obsidian dark (Logic Pro / Studio One inspired)
        {
            DawThemeId::MidnightStudio,
            "midnight_studio",
            "Midnight Studio",
            "Obsidian dark with crisp cyan & emerald accents",
            false,
            rgb(15, 18, 25),            // bg_root
            rgb(21, 25, 34),            // bg_panel
            rgb(13, 16, 22),            // bg_canvas
            rgb(9, 11, 16, 0.78f),      // bg_canvas_alt
            rgb(24, 29, 39),            // bg_header
            rgb(33, 44, 62),            // bg_header_sel
            rgb(19, 23, 32),            // bg_ruler
            rgb(10, 13, 19),            // bg_lcd
            rgb(26, 31, 43, 0.98f),     // bg_popup
            rgb(30, 36, 48),            // bg_input
            rgb(40, 48, 64),            // bg_input_hover
            rgb(48, 60, 82),            // bg_input_active
            rgb(34, 41, 55),            // bg_button
            rgb(47, 57, 76),            // bg_button_hover
            rgb(56, 128, 196),          // bg_button_active
            rgb(52, 62, 82, 0.85f),     // border
            rgb(38, 45, 60, 0.75f),     // border_subtle
            rgb(234, 240, 248),         // text_primary
            rgb(168, 182, 204),         // text_secondary
            rgb(112, 126, 150),         // text_disabled
            rgb(56, 178, 242),          // accent
            rgb(84, 152, 250),          // accent_secondary
            rgb(38, 176, 122),          // cta_green
            rgb(226, 78, 86),           // danger
            rgb(245, 190, 66),          // warning_gold
            rgb(255, 214, 74),          // playhead
            rgb(58, 68, 88, 0.42f),     // grid_beat
            rgb(112, 132, 166, 0.68f),  // grid_bar
            rgb(76, 90, 116, 0.65f),    // grid_octave
            rgb(38, 45, 59, 0.45f),     // grid_row
            rgb(76, 186, 244),          // waveform_main
            rgb(7, 9, 14, 0.74f),       // trim_veil
            rgb(78, 92, 118, 0.34f),    // trim_hatch
            rgb(86, 186, 240),          // shadow_bar
            rgb(52, 190, 146, 0.70f),   // loop_fill_on
            rgb(88, 102, 126, 0.38f),   // loop_fill_off
            rgb(72, 226, 156),          // loop_l_on
            rgb(248, 164, 72),          // loop_r_on
            rgb(214, 221, 232),         // key_white
            rgb(30, 34, 44),            // key_black
            rgb(22, 26, 34),            // key_white_text
            rgb(222, 229, 242),         // key_black_text
            rgb(12, 15, 21, 0.85f),     // note_border
            rgb(58, 68, 88, 0.80f),     // splitter_idle
            rgb(6, 8, 13, 0.54f),       // overlay_backdrop
            {rgb(15, 18, 25), rgb(56, 178, 242), rgb(38, 176, 122)},
        },

        // 1. Bitwig Carbon — Matte carbon grey + signature Bitwig burnt-orange
        {
            DawThemeId::BitwigCarbon,
            "bitwig_carbon",
            "Bitwig Carbon",
            "Matte studio carbon with signature burnt-orange accents",
            false,
            rgb(26, 26, 29),            // bg_root
            rgb(36, 36, 40),            // bg_panel
            rgb(20, 20, 23),            // bg_canvas
            rgb(15, 15, 18, 0.78f),     // bg_canvas_alt
            rgb(42, 42, 46),            // bg_header
            rgb(58, 49, 44),            // bg_header_sel
            rgb(32, 32, 36),            // bg_ruler
            rgb(16, 16, 18),            // bg_lcd
            rgb(44, 44, 49, 0.98f),     // bg_popup
            rgb(48, 48, 53),            // bg_input
            rgb(60, 60, 66),            // bg_input_hover
            rgb(76, 62, 54),            // bg_input_active
            rgb(52, 52, 57),            // bg_button
            rgb(68, 68, 74),            // bg_button_hover
            rgb(236, 104, 28),          // bg_button_active
            rgb(72, 72, 78, 0.88f),     // border
            rgb(54, 54, 60, 0.75f),     // border_subtle
            rgb(238, 238, 242),         // text_primary
            rgb(184, 184, 192),         // text_secondary
            rgb(124, 124, 134),         // text_disabled
            rgb(255, 108, 28),          // accent (Bitwig Orange)
            rgb(245, 164, 56),          // accent_secondary
            rgb(54, 182, 118),          // cta_green
            rgb(232, 76, 76),           // danger
            rgb(250, 192, 64),          // warning_gold
            rgb(255, 136, 46),          // playhead
            rgb(76, 76, 84, 0.44f),     // grid_beat
            rgb(138, 138, 148, 0.66f),  // grid_bar
            rgb(96, 96, 106, 0.68f),    // grid_octave
            rgb(50, 50, 56, 0.45f),     // grid_row
            rgb(255, 132, 56),          // waveform_main
            rgb(10, 10, 12, 0.74f),     // trim_veil
            rgb(96, 96, 106, 0.34f),    // trim_hatch
            rgb(112, 194, 236),         // shadow_bar
            rgb(242, 118, 42, 0.68f),   // loop_fill_on
            rgb(104, 104, 114, 0.40f),  // loop_fill_off
            rgb(84, 218, 144),          // loop_l_on
            rgb(255, 128, 48),          // loop_r_on
            rgb(220, 220, 224),         // key_white
            rgb(34, 34, 38),            // key_black
            rgb(24, 24, 28),            // key_white_text
            rgb(228, 228, 232),         // key_black_text
            rgb(16, 16, 18, 0.85f),     // note_border
            rgb(78, 78, 86, 0.82f),     // splitter_idle
            rgb(8, 8, 10, 0.56f),       // overlay_backdrop
            {rgb(36, 36, 40), rgb(255, 108, 28), rgb(54, 182, 118)},
        },

        // 2. Ableton Dark — Cool neutral graphite + iconic amber-gold & sky-cyan
        {
            DawThemeId::AbletonDark,
            "ableton_dark",
            "Ableton Graphite",
            "Neutral flat graphite with amber-gold & sky-cyan states",
            false,
            rgb(34, 35, 38),            // bg_root
            rgb(44, 46, 50),            // bg_panel
            rgb(26, 27, 30),            // bg_canvas
            rgb(21, 22, 25, 0.80f),     // bg_canvas_alt
            rgb(50, 52, 57),            // bg_header
            rgb(64, 68, 78),            // bg_header_sel
            rgb(38, 40, 44),            // bg_ruler
            rgb(22, 23, 26),            // bg_lcd
            rgb(52, 54, 60, 0.98f),     // bg_popup
            rgb(58, 60, 66),            // bg_input
            rgb(70, 73, 80),            // bg_input_hover
            rgb(84, 88, 96),            // bg_input_active
            rgb(60, 62, 68),            // bg_button
            rgb(76, 79, 86),            // bg_button_hover
            rgb(232, 178, 46),          // bg_button_active
            rgb(84, 87, 94, 0.85f),     // border
            rgb(62, 64, 70, 0.78f),     // border_subtle
            rgb(235, 237, 240),         // text_primary
            rgb(186, 190, 198),         // text_secondary
            rgb(134, 138, 148),         // text_disabled
            rgb(245, 186, 48),          // accent (Ableton Amber)
            rgb(94, 194, 242),          // accent_secondary (Ableton Cyan)
            rgb(66, 188, 134),          // cta_green
            rgb(228, 86, 86),           // danger
            rgb(245, 186, 48),          // warning_gold
            rgb(245, 196, 62),          // playhead
            rgb(80, 84, 92, 0.45f),     // grid_beat
            rgb(144, 148, 158, 0.65f),  // grid_bar
            rgb(96, 100, 110, 0.65f),   // grid_octave
            rgb(54, 56, 62, 0.48f),     // grid_row
            rgb(96, 196, 244),          // waveform_main
            rgb(14, 15, 18, 0.72f),     // trim_veil
            rgb(104, 108, 118, 0.34f),  // trim_hatch
            rgb(96, 196, 244),          // shadow_bar
            rgb(236, 178, 52, 0.64f),   // loop_fill_on
            rgb(106, 110, 118, 0.42f),  // loop_fill_off
            rgb(96, 214, 156),          // loop_l_on
            rgb(245, 186, 48),          // loop_r_on
            rgb(222, 224, 228),         // key_white
            rgb(38, 40, 44),            // key_black
            rgb(26, 28, 32),            // key_white_text
            rgb(230, 232, 236),         // key_black_text
            rgb(18, 19, 22, 0.85f),     // note_border
            rgb(88, 91, 98, 0.82f),     // splitter_idle
            rgb(12, 13, 16, 0.54f),     // overlay_backdrop
            {rgb(44, 46, 50), rgb(245, 186, 48), rgb(94, 194, 242)},
        },

        // 3. Nordic Frost (Light) — Warm alabaster daylight console (OP-1 Field / Ableton Light)
        {
            DawThemeId::NordicFrost,
            "nordic_frost",
            "Nordic Frost (Light)",
            "Warm alabaster daylight desk with high-contrast studio ink",
            true,
            rgb(228, 232, 238),         // bg_root
            rgb(244, 246, 249),         // bg_panel
            rgb(250, 251, 253),         // bg_canvas
            rgb(236, 240, 246, 0.90f),  // bg_canvas_alt
            rgb(242, 245, 249),         // bg_header
            rgb(222, 234, 250),         // bg_header_sel
            rgb(234, 238, 244),         // bg_ruler
            rgb(26, 32, 44),            // bg_lcd (crisp dark OLED contrast inset!)
            rgb(252, 253, 255, 0.99f),  // bg_popup
            rgb(232, 236, 242),         // bg_input
            rgb(220, 226, 236),         // bg_input_hover
            rgb(206, 218, 236),         // bg_input_active
            rgb(230, 234, 241),         // bg_button
            rgb(214, 222, 234),         // bg_button_hover
            rgb(37, 99, 235),           // bg_button_active
            rgb(186, 194, 208, 0.92f),  // border
            rgb(206, 213, 224, 0.85f),  // border_subtle
            rgb(24, 30, 42),            // text_primary
            rgb(72, 82, 100),           // text_secondary
            rgb(112, 122, 140),         // text_disabled
            rgb(37, 110, 235),          // accent (Cobalt Studio Blue)
            rgb(14, 146, 196),          // accent_secondary
            rgb(16, 152, 102),          // cta_green
            rgb(214, 58, 66),           // danger
            rgb(218, 134, 18),          // warning_gold
            rgb(234, 88, 12),           // playhead (OP-1 Tangerine)
            rgb(196, 204, 218, 0.65f),  // grid_beat
            rgb(138, 150, 172, 0.78f),  // grid_bar
            rgb(164, 174, 192, 0.75f),  // grid_octave
            rgb(212, 218, 228, 0.72f),  // grid_row
            rgb(36, 122, 216),          // waveform_main
            rgb(192, 200, 214, 0.62f),  // trim_veil
            rgb(136, 148, 168, 0.38f),  // trim_hatch
            rgb(38, 126, 212),          // shadow_bar
            rgb(22, 168, 118, 0.58f),   // loop_fill_on
            rgb(172, 182, 198, 0.48f),  // loop_fill_off
            rgb(16, 156, 104),          // loop_l_on
            rgb(234, 114, 24),          // loop_r_on
            rgb(252, 253, 255),         // key_white
            rgb(44, 50, 62),            // key_black
            rgb(32, 38, 50),            // key_white_text
            rgb(238, 242, 248),         // key_black_text
            rgb(255, 255, 255, 0.85f),  // note_border
            rgb(174, 184, 200, 0.90f),  // splitter_idle
            rgb(24, 30, 42, 0.35f),     // overlay_backdrop
            {rgb(244, 246, 249), rgb(37, 110, 235), rgb(234, 88, 12)},
        },

        // 4. Synthwave Neon — Deep midnight plum + electric magenta & cyan
        {
            DawThemeId::SynthwaveNeon,
            "synthwave_neon",
            "Synthwave Neon",
            "Midnight plum synth deck with electric cyan & magenta",
            false,
            rgb(17, 13, 29),            // bg_root
            rgb(25, 20, 42),            // bg_panel
            rgb(14, 11, 24),            // bg_canvas
            rgb(10, 8, 19, 0.82f),      // bg_canvas_alt
            rgb(29, 23, 49),            // bg_header
            rgb(46, 32, 74),            // bg_header_sel
            rgb(22, 17, 38),            // bg_ruler
            rgb(12, 9, 22),             // bg_lcd
            rgb(32, 25, 54, 0.98f),     // bg_popup
            rgb(38, 30, 64),            // bg_input
            rgb(52, 40, 84),            // bg_input_hover
            rgb(68, 48, 104),           // bg_input_active
            rgb(42, 33, 70),            // bg_button
            rgb(58, 45, 94),            // bg_button_hover
            rgb(232, 62, 148),          // bg_button_active
            rgb(76, 58, 118, 0.85f),    // border
            rgb(52, 40, 84, 0.78f),     // border_subtle
            rgb(242, 238, 255),         // text_primary
            rgb(186, 174, 218),         // text_secondary
            rgb(126, 114, 162),         // text_disabled
            rgb(244, 68, 152),          // accent (Hot Magenta)
            rgb(36, 214, 236),          // accent_secondary (Neon Cyan)
            rgb(42, 204, 148),          // cta_green
            rgb(244, 76, 102),          // danger
            rgb(252, 206, 72),          // warning_gold
            rgb(253, 224, 71),          // playhead (Laser Gold)
            rgb(72, 56, 112, 0.45f),    // grid_beat
            rgb(138, 108, 204, 0.68f),  // grid_bar
            rgb(96, 72, 148, 0.68f),    // grid_octave
            rgb(46, 36, 76, 0.48f),     // grid_row
            rgb(38, 212, 238),          // waveform_main
            rgb(8, 6, 16, 0.76f),       // trim_veil
            rgb(112, 82, 174, 0.34f),   // trim_hatch
            rgb(46, 216, 240),          // shadow_bar
            rgb(244, 68, 152, 0.65f),   // loop_fill_on
            rgb(102, 84, 146, 0.42f),   // loop_fill_off
            rgb(38, 224, 210),          // loop_l_on
            rgb(244, 78, 156),          // loop_r_on
            rgb(220, 214, 238),         // key_white
            rgb(32, 26, 52),            // key_black
            rgb(24, 18, 40),            // key_white_text
            rgb(232, 226, 250),         // key_black_text
            rgb(12, 9, 22, 0.88f),      // note_border
            rgb(82, 62, 128, 0.82f),    // splitter_idle
            rgb(7, 5, 14, 0.58f),       // overlay_backdrop
            {rgb(25, 20, 42), rgb(244, 68, 152), rgb(36, 214, 236)},
        },

        // 5. Tape Warmth — Analog walnut-charcoal mastering console + vintage VU amber
        {
            DawThemeId::TapeWarmth,
            "tape_warmth",
            "Tape Warmth",
            "Analog charcoal console with vintage VU amber & sage",
            false,
            rgb(23, 20, 17),            // bg_root
            rgb(33, 29, 24),            // bg_panel
            rgb(19, 16, 14),            // bg_canvas
            rgb(14, 12, 10, 0.80f),     // bg_canvas_alt
            rgb(38, 33, 28),            // bg_header
            rgb(54, 45, 35),            // bg_header_sel
            rgb(30, 26, 22),            // bg_ruler
            rgb(15, 13, 11),            // bg_lcd
            rgb(42, 37, 31, 0.98f),     // bg_popup
            rgb(46, 40, 34),            // bg_input
            rgb(58, 51, 43),            // bg_input_hover
            rgb(72, 61, 48),            // bg_input_active
            rgb(48, 42, 35),            // bg_button
            rgb(64, 56, 47),            // bg_button_hover
            rgb(218, 148, 52),          // bg_button_active
            rgb(78, 69, 58, 0.86f),     // border
            rgb(56, 49, 41, 0.78f),     // border_subtle
            rgb(240, 234, 224),         // text_primary
            rgb(192, 182, 166),         // text_secondary
            rgb(134, 124, 110),         // text_disabled
            rgb(232, 162, 62),          // accent (Vintage VU Amber)
            rgb(94, 186, 152),          // accent_secondary (Console Sage)
            rgb(74, 176, 122),          // cta_green
            rgb(216, 84, 72),           // danger
            rgb(238, 178, 72),          // warning_gold
            rgb(246, 198, 86),          // playhead
            rgb(78, 68, 56, 0.45f),     // grid_beat
            rgb(146, 130, 108, 0.68f),  // grid_bar
            rgb(98, 86, 72, 0.68f),     // grid_octave
            rgb(52, 45, 38, 0.48f),     // grid_row
            rgb(232, 166, 76),          // waveform_main
            rgb(10, 8, 7, 0.75f),       // trim_veil
            rgb(106, 94, 78, 0.34f),    // trim_hatch
            rgb(112, 194, 172),         // shadow_bar
            rgb(224, 158, 66, 0.64f),   // loop_fill_on
            rgb(108, 96, 82, 0.42f),    // loop_fill_off
            rgb(96, 198, 142),          // loop_l_on
            rgb(236, 146, 64),          // loop_r_on
            rgb(228, 220, 206),         // key_white
            rgb(38, 33, 28),            // key_black
            rgb(28, 24, 19),            // key_white_text
            rgb(236, 228, 214),         // key_black_text
            rgb(14, 12, 10, 0.85f),     // note_border
            rgb(84, 74, 62, 0.82f),     // splitter_idle
            rgb(10, 8, 6, 0.56f),       // overlay_backdrop
            {rgb(33, 29, 24), rgb(232, 162, 62), rgb(74, 176, 122)},
        },

        // 6. Impulse Tracker — Iconic IT 2.14 warm stone-taupe chrome + CRT black wells + phosphor green & DOS cyan
        {
            DawThemeId::ImpulseTracker,
            "impulse_tracker",
            "Impulse Tracker",
            "Classic IT 2.14 stone-taupe bevels, CRT black wells & phosphor green",
            false,
            rgb(38, 35, 29),            // bg_root (deep warm IT taupe-slate)
            rgb(58, 53, 45),            // bg_panel (iconic IT stone-taupe panel)
            rgb(8, 10, 8),              // bg_canvas (true CRT pure-black pattern/sample well!)
            rgb(18, 24, 17, 0.88f),     // bg_canvas_alt (subtle IT 4-row dark green highlight)
            rgb(68, 62, 52),            // bg_header (classic IT channel header)
            rgb(86, 78, 65),            // bg_header_sel (selected stone-taupe channel)
            rgb(46, 42, 35),            // bg_ruler
            rgb(0, 0, 0),               // bg_lcd (pure DOS black OLED/CRT box)
            rgb(62, 57, 48, 0.99f),     // bg_popup
            rgb(26, 25, 21),            // bg_input (recessed dark DOS field)
            rgb(38, 36, 30),            // bg_input_hover
            rgb(48, 46, 38),            // bg_input_active
            rgb(84, 77, 65),            // bg_button (raised classic IT taupe button)
            rgb(104, 95, 81),           // bg_button_hover
            rgb(68, 216, 112),          // bg_button_active (IT phosphor green)
            rgb(132, 122, 104, 0.90f),  // border (classic IT stone 3D bevel)
            rgb(94, 86, 73, 0.85f),     // border_subtle
            rgb(242, 236, 218),         // text_primary (crisp warm DOS cream)
            rgb(202, 193, 170),         // text_secondary
            rgb(148, 139, 120),         // text_disabled
            rgb(68, 224, 112),          // accent (IT Phosphor Green #44E070)
            rgb(68, 214, 234),          // accent_secondary (IT Instrument Cyan #44D6EA)
            rgb(56, 206, 102),          // cta_green
            rgb(228, 74, 70),           // danger (classic DOS red)
            rgb(246, 202, 68),          // warning_gold (IT cursor/highlight gold)
            rgb(252, 228, 92),          // playhead (bright tracker playback row bar)
            rgb(44, 62, 46, 0.58f),     // grid_beat (subtle CRT green grid)
            rgb(84, 134, 94, 0.82f),    // grid_bar (crisp IT pattern bar divider)
            rgb(72, 104, 78, 0.72f),    // grid_octave
            rgb(30, 42, 32, 0.56f),     // grid_row
            rgb(68, 232, 116),          // waveform_main (classic IT sample editor green!)
            rgb(4, 6, 4, 0.78f),        // trim_veil
            rgb(84, 112, 86, 0.38f),    // trim_hatch
            rgb(68, 214, 234),          // shadow_bar (DOS cyan)
            rgb(64, 208, 110, 0.65f),   // loop_fill_on
            rgb(96, 88, 74, 0.45f),     // loop_fill_off
            rgb(72, 234, 122),          // loop_l_on
            rgb(246, 202, 68),          // loop_r_on
            rgb(222, 214, 196),         // key_white (warm vintage ivory)
            rgb(26, 24, 20),            // key_black
            rgb(20, 18, 14),            // key_white_text
            rgb(232, 226, 208),         // key_black_text
            rgb(0, 0, 0, 0.90f),        // note_border
            rgb(112, 104, 88, 0.88f),   // splitter_idle
            rgb(4, 5, 4, 0.60f),        // overlay_backdrop
            {rgb(58, 53, 45), rgb(68, 224, 112), rgb(68, 214, 234)},
        },
    }};
    return kThemes;
}

inline DawThemeId& current_daw_theme_id_mut() {
    static DawThemeId g_id = DawThemeId::MidnightStudio;
    return g_id;
}

inline DawThemeId current_daw_theme_id() {
    return current_daw_theme_id_mut();
}

inline const DawThemePalette& current_daw_theme() {
    const int idx = std::clamp(static_cast<int>(current_daw_theme_id()), 0, kNumDawThemes - 1);
    return daw_theme_catalog()[static_cast<size_t>(idx)];
}

inline DawThemeId daw_theme_from_slug(const std::string& slug) {
    for (const auto& t : daw_theme_catalog()) {
        if (slug == t.slug) return t.id;
    }
    return DawThemeId::MidnightStudio;
}

inline std::filesystem::path ui_prefs_file_path() {
#ifdef _WIN32
    if (const char* appdata = std::getenv("APPDATA")) {
        return std::filesystem::path(appdata) / "stem" / "ui_prefs.cfg";
    }
#else
    if (const char* xdg = std::getenv("XDG_CONFIG_HOME")) {
        return std::filesystem::path(xdg) / "stem" / "ui_prefs.cfg";
    }
    if (const char* home = std::getenv("HOME")) {
        return std::filesystem::path(home) / ".config" / "stem" / "ui_prefs.cfg";
    }
#endif
    return {};
}

inline void save_ui_theme_preference(DawThemeId id) {
    try {
        const auto p = ui_prefs_file_path();
        if (p.empty()) return;
        std::filesystem::create_directories(p.parent_path());
        std::ofstream ofs(p, std::ios::trunc);
        if (ofs) {
            ofs << "theme=" << daw_theme_catalog()[static_cast<size_t>(id)].slug << "\n";
        }
    } catch (...) {
    }
}

inline DawThemeId load_ui_theme_preference() {
    try {
        const auto p = ui_prefs_file_path();
        if (!p.empty() && std::filesystem::is_regular_file(p)) {
            std::ifstream ifs(p);
            std::string line;
            while (std::getline(ifs, line)) {
                if (line.rfind("theme=", 0) == 0) {
                    return daw_theme_from_slug(line.substr(6));
                }
            }
        }
    } catch (...) {
    }
    return DawThemeId::MidnightStudio;
}

inline void apply_daw_theme(DawThemeId id, bool persist = false) {
    const int idx = std::clamp(static_cast<int>(id), 0, kNumDawThemes - 1);
    current_daw_theme_id_mut() = static_cast<DawThemeId>(idx);
    const auto& th             = daw_theme_catalog()[static_cast<size_t>(idx)];

    ImGuiStyle& style = ImGui::GetStyle();
    if (th.is_light) {
        ImGui::StyleColorsLight(&style);
    } else {
        ImGui::StyleColorsDark(&style);
    }

    const bool is_tracker = (th.id == DawThemeId::ImpulseTracker);
    style.WindowRounding    = is_tracker ? 2.0f : 7.0f;
    style.ChildRounding     = is_tracker ? 2.0f : 6.0f;
    style.FrameRounding     = is_tracker ? 1.5f : 5.0f;
    style.PopupRounding     = is_tracker ? 2.0f : 7.0f;
    style.ScrollbarRounding = is_tracker ? 2.0f : 7.0f;
    style.GrabRounding      = is_tracker ? 1.0f : 4.0f;
    style.TabRounding       = is_tracker ? 2.0f : 5.0f;
    style.FramePadding      = ImVec2(8.0f, 4.5f);
    style.ItemSpacing       = ImVec2(6.0f, 5.0f);
    style.WindowBorderSize  = 1.0f;
    style.ChildBorderSize   = 1.0f;
    style.PopupBorderSize   = 1.0f;
    style.FrameBorderSize   = (th.is_light || is_tracker) ? 1.0f : 0.0f;
    style.ScrollbarSize     = 11.0f;

    ImVec4* c = style.Colors;
    c[ImGuiCol_Text]                 = th.text_primary;
    c[ImGuiCol_TextDisabled]         = th.text_disabled;
    c[ImGuiCol_WindowBg]             = th.bg_root;
    c[ImGuiCol_ChildBg]              = th.bg_panel;
    c[ImGuiCol_PopupBg]              = th.bg_popup;
    c[ImGuiCol_Border]               = th.border;
    c[ImGuiCol_BorderShadow]         = ImVec4(0, 0, 0, 0);
    c[ImGuiCol_FrameBg]              = th.bg_input;
    c[ImGuiCol_FrameBgHovered]       = th.bg_input_hover;
    c[ImGuiCol_FrameBgActive]        = th.bg_input_active;
    c[ImGuiCol_TitleBg]              = th.bg_panel;
    c[ImGuiCol_TitleBgActive]        = th.bg_header_sel;
    c[ImGuiCol_TitleBgCollapsed]     = th.bg_panel;
    c[ImGuiCol_MenuBarBg]            = th.bg_panel;
    c[ImGuiCol_ScrollbarBg]          = detail::with_alpha(th.bg_canvas, 0.50f);
    c[ImGuiCol_ScrollbarGrab]        = detail::with_alpha(th.border, 0.85f);
    c[ImGuiCol_ScrollbarGrabHovered] = th.accent;
    c[ImGuiCol_ScrollbarGrabActive]  = th.accent;
    c[ImGuiCol_CheckMark]            = th.accent;
    c[ImGuiCol_SliderGrab]           = th.accent;
    c[ImGuiCol_SliderGrabActive]     = detail::lift(th.accent, th.is_light ? -0.08f : 0.12f);
    c[ImGuiCol_Button]               = th.bg_button;
    c[ImGuiCol_ButtonHovered]        = th.bg_button_hover;
    c[ImGuiCol_ButtonActive]         = th.bg_button_active;
    c[ImGuiCol_Header]               = detail::with_alpha(th.accent, th.is_light ? 0.22f : 0.28f);
    c[ImGuiCol_HeaderHovered]        = detail::with_alpha(th.accent, th.is_light ? 0.34f : 0.42f);
    c[ImGuiCol_HeaderActive]         = detail::with_alpha(th.accent, th.is_light ? 0.48f : 0.58f);
    c[ImGuiCol_Separator]            = th.border_subtle;
    c[ImGuiCol_SeparatorHovered]     = th.accent;
    c[ImGuiCol_SeparatorActive]      = th.accent;
    c[ImGuiCol_PlotHistogram]        = th.accent;
    c[ImGuiCol_PlotHistogramHovered] = th.accent_secondary;
    c[ImGuiCol_TextSelectedBg]       = detail::with_alpha(th.accent, 0.32f);
    c[ImGuiCol_NavHighlight]         = th.accent;

    if (persist) {
        save_ui_theme_preference(static_cast<DawThemeId>(idx));
    }
}

// Theme-harmonized 12-stem studio palette (deepened slightly on Light themes for crisp legibility)
inline ImVec4 themed_stem_color_vec4(StemKind stem, float alpha = 1.0f) {
    static constexpr std::array<ImU32, kNumStems> kDarkStems = {{
        IM_COL32(246, 112,  66, 255), // 0 Drums       - Coral Orange
        IM_COL32(238, 174,  52, 255), // 1 Bass        - Warm Amber
        IM_COL32(240,  94, 162, 255), // 2 Vocals      - Rose Magenta
        IM_COL32( 66, 190, 246, 255), // 3 Piano       - Sky Cyan
        IM_COL32(218, 194,  78, 255), // 4 AcGuitar    - Honey Gold
        IM_COL32(238,  80,  92, 255), // 5 EGuitar     - Crimson
        IM_COL32( 70, 212, 146, 255), // 6 Wind        - Emerald
        IM_COL32(178, 122, 248, 255), // 7 PitchedPerc - Violet
        IM_COL32( 96, 144, 252, 255), // 8 Keys        - Electric Blue
        IM_COL32(244, 150,  68, 255), // 9 Sitar       - Saffron
        IM_COL32(146, 160, 180, 255), // 10 Sfx        - Cool Slate
        IM_COL32( 62, 210, 198, 255), // 11 Strings    - Mint Teal
    }};
    static constexpr std::array<ImU32, kNumStems> kLightStems = {{
        IM_COL32(216,  82,  36, 255), // 0 Drums       - Burnt Coral
        IM_COL32(194, 124,  16, 255), // 1 Bass        - Deep Ochre
        IM_COL32(204,  52, 122, 255), // 2 Vocals      - Berry Rose
        IM_COL32( 22, 134, 198, 255), // 3 Piano       - Cerulean
        IM_COL32(168, 138,  26, 255), // 4 AcGuitar    - Antique Gold
        IM_COL32(202,  46,  60, 255), // 5 EGuitar     - Ruby
        IM_COL32( 24, 154,  98, 255), // 6 Wind        - Forest Emerald
        IM_COL32(128,  72, 206, 255), // 7 PitchedPerc - Royal Violet
        IM_COL32( 48,  98, 214, 255), // 8 Keys        - Cobalt
        IM_COL32(204, 108,  26, 255), // 9 Sitar       - Copper
        IM_COL32(104, 116, 136, 255), // 10 Sfx        - Slate
        IM_COL32( 18, 152, 142, 255), // 11 Strings    - Deep Teal
    }};
    const auto& pal = current_daw_theme().is_light ? kLightStems : kDarkStems;
    ImVec4 c        = ImGui::ColorConvertU32ToFloat4(pal[static_cast<size_t>(stem)]);
    c.w             = std::clamp(alpha, 0.0f, 1.0f);
    return c;
}

// Optional multi-weight font handles populated by main_gui.cpp (safe nullptr fallback in headless tests)
struct UiFontSet {
    ImFont* regular = nullptr;
    ImFont* mono    = nullptr;
    ImFont* title   = nullptr;
};

inline UiFontSet& ui_fonts() {
    static UiFontSet g_fonts;
    return g_fonts;
}

} // namespace stem
