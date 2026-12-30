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
    MidnightStudio  = 0,  // Sleek obsidian dark + cyan/emerald studio (Logic / Studio One inspired)
    BitwigCarbon    = 1,  // Matte charcoal + signature Bitwig burnt-orange hardware accents
    AbletonDark     = 2,  // Neutral cool graphite + Ableton amber-gold & sky-blue
    NordicFrost     = 3,  // Crisp warm alabaster daylight studio (OP-1 Field / Ableton Light inspired)
    SynthwaveNeon   = 4,  // Deep midnight plum + electric cyan & magenta synth console
    TapeWarmth      = 5,  // Warm walnut-charcoal analog desk + vintage VU amber & sage
    ImpulseTracker  = 6,  // Classic Impulse Tracker 2.14: warm stone-taupe bevels, CRT black wells, phosphor green & DOS cyan
    CatppuccinMocha = 7,  // Velvety dark indigo-slate with sapphire blue, mauve & peach accents
    GruvboxDark     = 8,  // Warm retro dark espresso with golden yellow, aqua & terracotta accents
    NordNight       = 9,  // Arctic polar slate dark with frost cyan & aurora emerald accents
    ObsidianOLED    = 10, // True pitch-black OLED mastering console with electric emerald & ice cyan
    AbletonLight    = 11, // Soft matte silver-grey daylight DAW desk with warm amber & sky blue
    CatppuccinLatte = 12, // Silky lavender-cream light desk with vibrant sapphire & mauve accents
    SolarizedLight  = 13, // Warm parchment daylight studio with classic solarized blue & teal
    PaperStudio     = 14, // Architectural warm white & Braun/OP-1 vermilion daylight console
    RosePineDawn    = 15, // Warm blush-ivory light theme with dusty rose & pine teal
    GruvboxLight    = 16, // Vintage cream paper & warm terracotta-olive studio desk
    MintStudio      = 17, // Fresh airy sage-white daylight desk with emerald-teal accents
};

inline constexpr int kNumDawThemes = 18;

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

// Theme-aware hover/selection shift: brightens on dark themes, darkens on light themes so highlights never wash out to white!
inline ImVec4 hover_shift(const ImVec4& c, bool is_light, float amount) {
    return lift(c, is_light ? -amount : amount);
}

// High-contrast gold text color for Capo / fret labels on Light themes
inline ImVec4 legible_gold(const DawThemePalette& th) {
    return th.is_light ? mix_col(th.warning_gold, th.text_primary, 0.34f) : th.warning_gold;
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
            "Nordic Frost",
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

        // 7. Catppuccin Mocha — Velvety dark indigo-slate with sapphire blue, mauve & peach
        {
            DawThemeId::CatppuccinMocha,
            "catppuccin_mocha",
            "Catppuccin Mocha",
            "Velvety mocha slate with sapphire blue, mauve & pastel mint",
            false,
            rgb(17, 17, 27),            // bg_root (Crust)
            rgb(30, 30, 46),            // bg_panel (Base)
            rgb(24, 24, 37),            // bg_canvas (Mantle)
            rgb(17, 17, 27, 0.80f),     // bg_canvas_alt
            rgb(36, 36, 54),            // bg_header
            rgb(49, 50, 68),            // bg_header_sel (Surface0)
            rgb(27, 27, 41),            // bg_ruler
            rgb(15, 15, 24),            // bg_lcd
            rgb(38, 39, 58, 0.98f),     // bg_popup
            rgb(44, 45, 64),            // bg_input
            rgb(56, 58, 80),            // bg_input_hover
            rgb(69, 71, 96),            // bg_input_active
            rgb(49, 50, 68),            // bg_button
            rgb(66, 68, 90),            // bg_button_hover
            rgb(137, 180, 250),         // bg_button_active
            rgb(80, 84, 110, 0.85f),    // border
            rgb(54, 56, 76, 0.78f),     // border_subtle
            rgb(205, 214, 244),         // text_primary
            rgb(166, 173, 200),         // text_secondary
            rgb(116, 122, 148),         // text_disabled
            rgb(137, 180, 250),         // accent (Sapphire Blue)
            rgb(203, 166, 247),         // accent_secondary (Mauve)
            rgb(148, 226, 166),         // cta_green (Pastel Green)
            rgb(243, 139, 168),         // danger (Rose Red)
            rgb(249, 226, 175),         // warning_gold (Warm Yellow)
            rgb(250, 179, 135),         // playhead (Peach)
            rgb(69, 71, 90, 0.45f),     // grid_beat
            rgb(127, 132, 156, 0.68f),  // grid_bar
            rgb(88, 91, 112, 0.68f),    // grid_octave
            rgb(46, 47, 64, 0.48f),     // grid_row
            rgb(137, 180, 250),         // waveform_main
            rgb(10, 10, 18, 0.74f),     // trim_veil
            rgb(108, 112, 134, 0.34f),  // trim_hatch
            rgb(148, 226, 213),         // shadow_bar (Teal)
            rgb(137, 180, 250, 0.64f),  // loop_fill_on
            rgb(88, 91, 112, 0.40f),    // loop_fill_off
            rgb(166, 227, 161),         // loop_l_on
            rgb(250, 179, 135),         // loop_r_on
            rgb(214, 220, 244),         // key_white
            rgb(30, 30, 46),            // key_black
            rgb(24, 24, 37),            // key_white_text
            rgb(205, 214, 244),         // key_black_text
            rgb(17, 17, 27, 0.88f),     // note_border
            rgb(88, 91, 112, 0.82f),    // splitter_idle
            rgb(10, 10, 18, 0.56f),     // overlay_backdrop
            {rgb(30, 30, 46), rgb(137, 180, 250), rgb(203, 166, 247)},
        },

        // 8. Gruvbox Studio — Warm retro dark espresso + amber gold & aqua
        {
            DawThemeId::GruvboxDark,
            "gruvbox_dark",
            "Gruvbox Studio",
            "Warm retro espresso dark with golden amber & aqua accents",
            false,
            rgb(29, 32, 33),            // bg_root (bg0_h)
            rgb(40, 40, 40),            // bg_panel (bg0)
            rgb(24, 26, 26),            // bg_canvas
            rgb(19, 21, 21, 0.82f),     // bg_canvas_alt
            rgb(50, 48, 47),            // bg_header (bg1)
            rgb(68, 62, 56),            // bg_header_sel
            rgb(36, 35, 34),            // bg_ruler
            rgb(20, 22, 22),            // bg_lcd
            rgb(54, 51, 49, 0.98f),     // bg_popup
            rgb(60, 56, 54),            // bg_input (bg2)
            rgb(76, 70, 66),            // bg_input_hover
            rgb(92, 82, 74),            // bg_input_active
            rgb(64, 59, 56),            // bg_button
            rgb(80, 73, 69),            // bg_button_hover (bg3)
            rgb(250, 189, 47),          // bg_button_active
            rgb(102, 92, 84, 0.86f),    // border (bg4)
            rgb(72, 66, 62, 0.78f),     // border_subtle
            rgb(235, 219, 178),         // text_primary (fg1)
            rgb(189, 174, 147),         // text_secondary (fg3)
            rgb(146, 131, 116),         // text_disabled (gray)
            rgb(250, 189, 47),          // accent (Gruvbox Yellow)
            rgb(131, 165, 152),         // accent_secondary (Gruvbox Blue-Aqua)
            rgb(142, 192, 124),         // cta_green (Gruvbox Aqua-Green)
            rgb(251, 73, 52),           // danger (Gruvbox Red)
            rgb(254, 128, 25),          // warning_gold (Gruvbox Orange)
            rgb(250, 189, 47),          // playhead
            rgb(86, 78, 72, 0.45f),     // grid_beat
            rgb(146, 131, 116, 0.70f),  // grid_bar
            rgb(106, 96, 86, 0.68f),    // grid_octave
            rgb(56, 52, 48, 0.48f),     // grid_row
            rgb(142, 192, 124),         // waveform_main
            rgb(14, 16, 16, 0.76f),     // trim_veil
            rgb(124, 111, 100, 0.34f),  // trim_hatch
            rgb(131, 165, 152),         // shadow_bar
            rgb(250, 189, 47, 0.64f),   // loop_fill_on
            rgb(112, 102, 94, 0.42f),   // loop_fill_off
            rgb(184, 187, 38),          // loop_l_on
            rgb(254, 128, 25),          // loop_r_on
            rgb(235, 219, 178),         // key_white
            rgb(40, 40, 40),            // key_black
            rgb(29, 32, 33),            // key_white_text
            rgb(235, 219, 178),         // key_black_text
            rgb(20, 22, 22, 0.88f),     // note_border
            rgb(102, 92, 84, 0.84f),    // splitter_idle
            rgb(12, 14, 14, 0.58f),     // overlay_backdrop
            {rgb(40, 40, 40), rgb(250, 189, 47), rgb(142, 192, 124)},
        },

        // 9. Arctic Nord — Polar slate dark with frost cyan & aurora green
        {
            DawThemeId::NordNight,
            "nord_night",
            "Arctic Nord",
            "Polar blue-slate studio with frost cyan & aurora green",
            false,
            rgb(31, 36, 45),            // bg_root
            rgb(46, 52, 64),            // bg_panel (Nord0)
            rgb(36, 41, 51),            // bg_canvas
            rgb(28, 33, 42, 0.82f),     // bg_canvas_alt
            rgb(53, 60, 74),            // bg_header (Nord1)
            rgb(67, 76, 94),            // bg_header_sel (Nord2)
            rgb(41, 47, 58),            // bg_ruler
            rgb(25, 29, 37),            // bg_lcd
            rgb(55, 62, 77, 0.98f),     // bg_popup
            rgb(59, 66, 82),            // bg_input
            rgb(72, 81, 100),           // bg_input_hover
            rgb(82, 94, 116),           // bg_input_active
            rgb(63, 71, 88),            // bg_button
            rgb(76, 86, 106),           // bg_button_hover (Nord3)
            rgb(136, 192, 208),         // bg_button_active
            rgb(88, 100, 122, 0.85f),   // border
            rgb(64, 73, 90, 0.78f),     // border_subtle
            rgb(236, 239, 244),         // text_primary (Nord6)
            rgb(206, 214, 228),         // text_secondary
            rgb(132, 146, 170),         // text_disabled
            rgb(136, 192, 208),         // accent (Nord8 Frost Cyan)
            rgb(129, 161, 193),         // accent_secondary (Nord9)
            rgb(143, 188, 139),         // cta_green (Nord14 Aurora Green)
            rgb(212, 104, 114),         // danger (Nord11)
            rgb(235, 203, 139),         // warning_gold (Nord13)
            rgb(235, 203, 139),         // playhead
            rgb(76, 86, 106, 0.46f),    // grid_beat
            rgb(129, 161, 193, 0.65f),  // grid_bar
            rgb(94, 108, 132, 0.68f),   // grid_octave
            rgb(54, 61, 76, 0.48f),     // grid_row
            rgb(136, 192, 208),         // waveform_main
            rgb(18, 22, 28, 0.74f),     // trim_veil
            rgb(104, 118, 144, 0.34f),  // trim_hatch
            rgb(143, 188, 187),         // shadow_bar (Nord7)
            rgb(136, 192, 208, 0.64f),  // loop_fill_on
            rgb(92, 104, 126, 0.40f),   // loop_fill_off
            rgb(163, 190, 140),         // loop_l_on
            rgb(208, 135, 112),         // loop_r_on (Nord12)
            rgb(229, 233, 240),         // key_white
            rgb(42, 48, 60),            // key_black
            rgb(36, 41, 51),            // key_white_text
            rgb(236, 239, 244),         // key_black_text
            rgb(24, 28, 36, 0.86f),     // note_border
            rgb(88, 100, 122, 0.82f),   // splitter_idle
            rgb(16, 20, 26, 0.56f),     // overlay_backdrop
            {rgb(46, 52, 64), rgb(136, 192, 208), rgb(143, 188, 139)},
        },

        // 10. OLED Pitch Black — True pure-black OLED deck with electric emerald & ice cyan
        {
            DawThemeId::ObsidianOLED,
            "oled_black",
            "OLED Pitch Black",
            "True pure-black OLED mastering console with emerald & cyan",
            false,
            rgb(0, 0, 0),               // bg_root (True OLED Black)
            rgb(10, 12, 16),            // bg_panel
            rgb(3, 4, 6),               // bg_canvas
            rgb(0, 0, 0, 0.88f),        // bg_canvas_alt
            rgb(15, 18, 24),            // bg_header
            rgb(18, 36, 38),            // bg_header_sel
            rgb(8, 10, 14),             // bg_ruler
            rgb(0, 0, 0),               // bg_lcd
            rgb(16, 20, 26, 0.99f),     // bg_popup
            rgb(20, 24, 32),            // bg_input
            rgb(30, 36, 48),            // bg_input_hover
            rgb(36, 52, 64),            // bg_input_active
            rgb(22, 26, 35),            // bg_button
            rgb(34, 41, 54),            // bg_button_hover
            rgb(20, 224, 154),          // bg_button_active
            rgb(44, 52, 68, 0.90f),     // border
            rgb(28, 34, 46, 0.82f),     // border_subtle
            rgb(242, 246, 252),         // text_primary
            rgb(164, 178, 198),         // text_secondary
            rgb(104, 118, 140),         // text_disabled
            rgb(20, 224, 154),          // accent (Electric Emerald)
            rgb(56, 189, 248),          // accent_secondary (Ice Cyan)
            rgb(16, 214, 138),          // cta_green
            rgb(244, 63, 94),           // danger (Vivid Crimson)
            rgb(250, 204, 21),          // warning_gold
            rgb(56, 189, 248),          // playhead
            rgb(38, 46, 62, 0.48f),     // grid_beat
            rgb(76, 94, 124, 0.72f),    // grid_bar
            rgb(54, 68, 92, 0.70f),     // grid_octave
            rgb(24, 30, 40, 0.50f),     // grid_row
            rgb(24, 228, 160),          // waveform_main
            rgb(0, 0, 0, 0.82f),        // trim_veil
            rgb(64, 78, 102, 0.36f),    // trim_hatch
            rgb(56, 189, 248),          // shadow_bar
            rgb(20, 224, 154, 0.66f),   // loop_fill_on
            rgb(64, 76, 96, 0.42f),     // loop_fill_off
            rgb(20, 224, 154),          // loop_l_on
            rgb(56, 189, 248),          // loop_r_on
            rgb(220, 226, 236),         // key_white
            rgb(14, 17, 23),            // key_black
            rgb(12, 15, 20),            // key_white_text
            rgb(228, 234, 244),         // key_black_text
            rgb(0, 0, 0, 0.92f),        // note_border
            rgb(48, 58, 76, 0.86f),     // splitter_idle
            rgb(0, 0, 0, 0.64f),        // overlay_backdrop
            {rgb(6, 8, 12), rgb(20, 224, 154), rgb(56, 189, 248)},
        },

        // 11. Ableton Silver (Light) — Neutral matte silver-grey daylight DAW desk (zero glare!)
        {
            DawThemeId::AbletonLight,
            "ableton_light",
            "Ableton Silver",
            "Matte neutral silver-grey daylight desk with warm amber & blue",
            true,
            rgb(198, 202, 208),         // bg_root
            rgb(219, 222, 227),         // bg_panel
            rgb(232, 235, 239),         // bg_canvas
            rgb(214, 218, 224, 0.92f),  // bg_canvas_alt
            rgb(211, 215, 221),         // bg_header
            rgb(196, 212, 232),         // bg_header_sel
            rgb(206, 210, 217),         // bg_ruler
            rgb(34, 37, 42),            // bg_lcd (crisp dark OLED inset)
            rgb(234, 237, 241, 0.99f),  // bg_popup
            rgb(205, 209, 216),         // bg_input
            rgb(194, 199, 208),         // bg_input_hover
            rgb(182, 192, 208),         // bg_input_active
            rgb(203, 207, 214),         // bg_button
            rgb(188, 194, 204),         // bg_button_hover
            rgb(214, 126, 18),          // bg_button_active
            rgb(156, 162, 172, 0.94f),  // border
            rgb(178, 184, 194, 0.88f),  // border_subtle
            rgb(26, 30, 36),            // text_primary
            rgb(68, 74, 86),            // text_secondary
            rgb(104, 110, 122),         // text_disabled
            rgb(214, 122, 12),          // accent (Ableton Amber)
            rgb(12, 124, 188),          // accent_secondary (Sky Cobalt)
            rgb(22, 134, 78),           // cta_green
            rgb(206, 46, 52),           // danger
            rgb(196, 116, 10),          // warning_gold
            rgb(218, 82, 24),           // playhead
            rgb(176, 182, 192, 0.72f),  // grid_beat
            rgb(120, 128, 142, 0.82f),  // grid_bar
            rgb(144, 152, 166, 0.78f),  // grid_octave
            rgb(192, 198, 208, 0.76f),  // grid_row
            rgb(26, 118, 186),          // waveform_main
            rgb(168, 174, 184, 0.64f),  // trim_veil
            rgb(118, 126, 140, 0.40f),  // trim_hatch
            rgb(24, 124, 192),          // shadow_bar
            rgb(214, 132, 24, 0.56f),   // loop_fill_on
            rgb(152, 158, 170, 0.50f),  // loop_fill_off
            rgb(22, 142, 86),           // loop_l_on
            rgb(214, 122, 12),          // loop_r_on
            rgb(244, 246, 249),         // key_white
            rgb(44, 48, 56),            // key_black
            rgb(30, 34, 42),            // key_white_text
            rgb(234, 238, 244),         // key_black_text
            rgb(255, 255, 255, 0.82f),  // note_border
            rgb(152, 158, 170, 0.92f),  // splitter_idle
            rgb(24, 28, 36, 0.38f),     // overlay_backdrop
            {rgb(219, 222, 227), rgb(214, 122, 12), rgb(12, 124, 188)},
        },

        // 12. Catppuccin Latte (Light) — Silky lavender-cream light desk with sapphire & mauve
        {
            DawThemeId::CatppuccinLatte,
            "catppuccin_latte",
            "Catppuccin Latte",
            "Silky lavender-cream light studio with sapphire & mauve",
            true,
            rgb(220, 224, 232),         // bg_root (Crust)
            rgb(239, 241, 245),         // bg_panel (Base)
            rgb(248, 249, 252),         // bg_canvas
            rgb(230, 233, 239, 0.90f),  // bg_canvas_alt (Mantle)
            rgb(233, 236, 242),         // bg_header
            rgb(214, 224, 248),         // bg_header_sel
            rgb(226, 230, 238),         // bg_ruler
            rgb(30, 30, 46),            // bg_lcd (Mocha OLED inset!)
            rgb(248, 249, 253, 0.99f),  // bg_popup
            rgb(224, 228, 237),         // bg_input
            rgb(211, 217, 230),         // bg_input_hover
            rgb(198, 209, 234),         // bg_input_active
            rgb(222, 226, 236),         // bg_button
            rgb(206, 213, 228),         // bg_button_hover
            rgb(30, 102, 245),          // bg_button_active
            rgb(176, 182, 200, 0.92f),  // border
            rgb(198, 204, 219, 0.86f),  // border_subtle
            rgb(44, 47, 70),            // text_primary
            rgb(88, 92, 118),           // text_secondary
            rgb(126, 130, 152),         // text_disabled
            rgb(30, 102, 245),          // accent (Latte Blue)
            rgb(136, 57, 239),          // accent_secondary (Latte Mauve)
            rgb(42, 148, 52),           // cta_green (Latte Green)
            rgb(210, 15, 57),           // danger (Latte Red)
            rgb(214, 132, 18),          // warning_gold (Latte Yellow)
            rgb(244, 96, 16),           // playhead (Latte Peach)
            rgb(190, 196, 214, 0.68f),  // grid_beat
            rgb(134, 142, 168, 0.78f),  // grid_bar
            rgb(158, 166, 190, 0.75f),  // grid_octave
            rgb(208, 213, 226, 0.72f),  // grid_row
            rgb(30, 102, 245),          // waveform_main
            rgb(186, 192, 210, 0.62f),  // trim_veil
            rgb(132, 140, 164, 0.38f),  // trim_hatch
            rgb(23, 146, 153),          // shadow_bar (Latte Teal)
            rgb(30, 102, 245, 0.56f),   // loop_fill_on
            rgb(166, 174, 196, 0.48f),  // loop_fill_off
            rgb(42, 148, 52),           // loop_l_on
            rgb(244, 96, 16),           // loop_r_on
            rgb(250, 251, 255),         // key_white
            rgb(46, 48, 68),            // key_black
            rgb(44, 47, 70),            // key_white_text
            rgb(239, 241, 245),         // key_black_text
            rgb(255, 255, 255, 0.85f),  // note_border
            rgb(168, 175, 196, 0.90f),  // splitter_idle
            rgb(30, 32, 48, 0.36f),     // overlay_backdrop
            {rgb(239, 241, 245), rgb(30, 102, 245), rgb(136, 57, 239)},
        },

        // 13. Solarized Daylight (Light) — Classic warm cream parchment + solarized blue & teal
        {
            DawThemeId::SolarizedLight,
            "solarized_light",
            "Solarized Daylight",
            "Warm parchment cream desk with solarized blue & cyan-teal",
            true,
            rgb(226, 219, 196),         // bg_root
            rgb(238, 232, 213),         // bg_panel (Base2)
            rgb(253, 246, 227),         // bg_canvas (Base3)
            rgb(236, 230, 210, 0.90f),  // bg_canvas_alt
            rgb(233, 226, 205),         // bg_header
            rgb(212, 226, 218),         // bg_header_sel
            rgb(228, 221, 199),         // bg_ruler
            rgb(0, 43, 54),             // bg_lcd (Solarized Base03 OLED!)
            rgb(251, 245, 226, 0.99f),  // bg_popup
            rgb(226, 219, 197),         // bg_input
            rgb(214, 206, 182),         // bg_input_hover
            rgb(198, 210, 202),         // bg_input_active
            rgb(224, 217, 194),         // bg_button
            rgb(210, 202, 178),         // bg_button_hover
            rgb(38, 139, 210),          // bg_button_active
            rgb(176, 170, 150, 0.92f),  // border
            rgb(200, 194, 174, 0.86f),  // border_subtle
            rgb(7, 54, 66),             // text_primary (Base02)
            rgb(78, 98, 106),           // text_secondary (Base01)
            rgb(122, 138, 142),         // text_disabled
            rgb(38, 139, 210),          // accent (Solarized Blue)
            rgb(42, 161, 152),          // accent_secondary (Solarized Cyan)
            rgb(106, 140, 0),           // cta_green (Solarized Olive Green)
            rgb(220, 50, 47),           // danger (Solarized Red)
            rgb(181, 137, 0),           // warning_gold (Solarized Yellow)
            rgb(203, 75, 22),           // playhead (Solarized Orange)
            rgb(196, 190, 170, 0.70f),  // grid_beat
            rgb(138, 148, 146, 0.80f),  // grid_bar
            rgb(162, 168, 158, 0.78f),  // grid_octave
            rgb(214, 208, 188, 0.74f),  // grid_row
            rgb(42, 161, 152),          // waveform_main
            rgb(194, 188, 166, 0.62f),  // trim_veil
            rgb(138, 146, 144, 0.38f),  // trim_hatch
            rgb(42, 161, 152),          // shadow_bar
            rgb(42, 161, 152, 0.56f),   // loop_fill_on
            rgb(168, 166, 152, 0.48f),  // loop_fill_off
            rgb(112, 148, 0),           // loop_l_on
            rgb(203, 75, 22),           // loop_r_on
            rgb(253, 246, 227),         // key_white
            rgb(7, 54, 66),             // key_black
            rgb(7, 54, 66),             // key_white_text
            rgb(238, 232, 213),         // key_black_text
            rgb(253, 246, 227, 0.85f),  // note_border
            rgb(172, 166, 146, 0.90f),  // splitter_idle
            rgb(7, 40, 48, 0.36f),      // overlay_backdrop
            {rgb(238, 232, 213), rgb(38, 139, 210), rgb(42, 161, 152)},
        },

        // 14. Paper Studio (Light) — Braun / Teenage Engineering crisp warm white & vermilion
        {
            DawThemeId::PaperStudio,
            "paper_studio",
            "Paper Studio",
            "Crisp architectural warm white with Braun vermilion & emerald",
            true,
            rgb(230, 228, 222),         // bg_root
            rgb(245, 244, 240),         // bg_panel
            rgb(255, 255, 254),         // bg_canvas
            rgb(241, 240, 235, 0.90f),  // bg_canvas_alt
            rgb(239, 237, 231),         // bg_header
            rgb(252, 228, 218),         // bg_header_sel
            rgb(234, 232, 226),         // bg_ruler
            rgb(24, 25, 27),            // bg_lcd
            rgb(254, 254, 252, 0.99f),  // bg_popup
            rgb(232, 230, 224),         // bg_input
            rgb(220, 218, 211),         // bg_input_hover
            rgb(246, 218, 206),         // bg_input_active
            rgb(232, 230, 224),         // bg_button
            rgb(218, 215, 208),         // bg_button_hover
            rgb(217, 74, 39),           // bg_button_active
            rgb(186, 183, 175, 0.92f),  // border
            rgb(208, 205, 198, 0.86f),  // border_subtle
            rgb(24, 24, 24),            // text_primary
            rgb(82, 79, 73),            // text_secondary
            rgb(126, 122, 114),         // text_disabled
            rgb(217, 74, 39),           // accent (Braun Vermilion)
            rgb(32, 108, 218),          // accent_secondary
            rgb(20, 142, 92),           // cta_green
            rgb(204, 41, 54),           // danger
            rgb(198, 126, 12),          // warning_gold
            rgb(217, 74, 39),           // playhead
            rgb(202, 199, 192, 0.68f),  // grid_beat
            rgb(142, 138, 130, 0.80f),  // grid_bar
            rgb(168, 164, 156, 0.76f),  // grid_octave
            rgb(218, 215, 208, 0.74f),  // grid_row
            rgb(217, 74, 39),           // waveform_main
            rgb(196, 193, 186, 0.62f),  // trim_veil
            rgb(142, 138, 130, 0.38f),  // trim_hatch
            rgb(32, 108, 218),          // shadow_bar
            rgb(217, 74, 39, 0.56f),    // loop_fill_on
            rgb(174, 170, 162, 0.48f),  // loop_fill_off
            rgb(20, 142, 92),           // loop_l_on
            rgb(217, 74, 39),           // loop_r_on
            rgb(255, 255, 254),         // key_white
            rgb(34, 34, 36),            // key_black
            rgb(26, 26, 26),            // key_white_text
            rgb(245, 244, 240),         // key_black_text
            rgb(255, 255, 255, 0.88f),  // note_border
            rgb(176, 173, 165, 0.90f),  // splitter_idle
            rgb(24, 24, 24, 0.35f),     // overlay_backdrop
            {rgb(245, 244, 240), rgb(217, 74, 39), rgb(20, 142, 92)},
        },

        // 15. Rosé Pine Dawn (Light) — Warm blush-ivory with dusty rose & pine teal
        {
            DawThemeId::RosePineDawn,
            "rose_pine_dawn",
            "Rose Pine Dawn",
            "Warm blush-ivory daylight palette with dusty rose & pine teal",
            true,
            rgb(235, 226, 218),         // bg_root
            rgb(250, 244, 237),         // bg_panel (Base)
            rgb(255, 251, 247),         // bg_canvas
            rgb(242, 233, 225, 0.90f),  // bg_canvas_alt (Overlay)
            rgb(244, 236, 228),         // bg_header
            rgb(234, 220, 226),         // bg_header_sel
            rgb(239, 230, 222),         // bg_ruler
            rgb(25, 23, 36),            // bg_lcd (Rose Pine dark inset!)
            rgb(254, 250, 245, 0.99f),  // bg_popup
            rgb(236, 227, 219),         // bg_input
            rgb(225, 214, 206),         // bg_input_hover
            rgb(232, 210, 218),         // bg_input_active
            rgb(235, 226, 218),         // bg_button
            rgb(223, 212, 204),         // bg_button_hover
            rgb(180, 99, 122),          // bg_button_active
            rgb(196, 184, 178, 0.92f),  // border
            rgb(216, 205, 198, 0.86f),  // border_subtle
            rgb(58, 52, 78),            // text_primary
            rgb(104, 98, 126),          // text_secondary
            rgb(142, 136, 158),         // text_disabled
            rgb(180, 99, 122),          // accent (Dusty Rose / Love)
            rgb(40, 105, 131),          // accent_secondary (Pine Teal)
            rgb(56, 136, 108),          // cta_green
            rgb(186, 60, 88),           // danger
            rgb(212, 136, 36),          // warning_gold (Gold)
            rgb(198, 92, 108),          // playhead
            rgb(208, 196, 190, 0.68f),  // grid_beat
            rgb(148, 138, 152, 0.78f),  // grid_bar
            rgb(174, 164, 172, 0.75f),  // grid_octave
            rgb(222, 212, 206, 0.74f),  // grid_row
            rgb(40, 105, 131),          // waveform_main
            rgb(204, 192, 186, 0.62f),  // trim_veil
            rgb(152, 140, 150, 0.38f),  // trim_hatch
            rgb(40, 105, 131),          // shadow_bar
            rgb(180, 99, 122, 0.56f),   // loop_fill_on
            rgb(182, 170, 168, 0.48f),  // loop_fill_off
            rgb(56, 136, 108),          // loop_l_on
            rgb(212, 136, 36),          // loop_r_on
            rgb(255, 251, 247),         // key_white
            rgb(48, 44, 66),            // key_black
            rgb(58, 52, 78),            // key_white_text
            rgb(250, 244, 237),         // key_black_text
            rgb(255, 251, 247, 0.85f),  // note_border
            rgb(186, 174, 170, 0.90f),  // splitter_idle
            rgb(34, 30, 48, 0.36f),     // overlay_backdrop
            {rgb(250, 244, 237), rgb(180, 99, 122), rgb(40, 105, 131)},
        },

        // 16. Gruvbox Paper (Light) — Vintage cream paper with terracotta & olive
        {
            DawThemeId::GruvboxLight,
            "gruvbox_light",
            "Gruvbox Paper",
            "Vintage cream-sand paper desk with terracotta & deep teal",
            true,
            rgb(224, 210, 172),         // bg_root
            rgb(242, 229, 188),         // bg_panel (bg0_s)
            rgb(251, 241, 199),         // bg_canvas (bg0)
            rgb(235, 219, 178, 0.90f),  // bg_canvas_alt (bg1)
            rgb(235, 219, 178),         // bg_header
            rgb(228, 206, 158),         // bg_header_sel
            rgb(229, 214, 174),         // bg_ruler
            rgb(40, 40, 40),            // bg_lcd (Gruvbox dark inset!)
            rgb(249, 239, 198, 0.99f),  // bg_popup
            rgb(226, 210, 168),         // bg_input
            rgb(213, 196, 154),         // bg_input_hover
            rgb(222, 196, 148),         // bg_input_active
            rgb(226, 210, 168),         // bg_button
            rgb(213, 196, 154),         // bg_button_hover
            rgb(175, 58, 3),            // bg_button_active
            rgb(176, 160, 126, 0.92f),  // border
            rgb(202, 188, 150, 0.86f),  // border_subtle
            rgb(40, 40, 40),            // text_primary
            rgb(80, 73, 69),            // text_secondary
            rgb(124, 111, 100),         // text_disabled
            rgb(175, 58, 3),            // accent (Terracotta Orange)
            rgb(7, 102, 120),           // accent_secondary (Deep Teal)
            rgb(104, 122, 10),          // cta_green (Olive Green)
            rgb(157, 0, 6),             // danger (Deep Red)
            rgb(181, 118, 20),          // warning_gold (Amber)
            rgb(175, 58, 3),            // playhead
            rgb(198, 184, 148, 0.70f),  // grid_beat
            rgb(142, 128, 106, 0.82f),  // grid_bar
            rgb(168, 154, 126, 0.78f),  // grid_octave
            rgb(216, 202, 164, 0.74f),  // grid_row
            rgb(7, 102, 120),           // waveform_main
            rgb(196, 182, 144, 0.64f),  // trim_veil
            rgb(140, 126, 102, 0.40f),  // trim_hatch
            rgb(7, 102, 120),           // shadow_bar
            rgb(175, 58, 3, 0.56f),     // loop_fill_on
            rgb(168, 154, 128, 0.48f),  // loop_fill_off
            rgb(104, 122, 10),          // loop_l_on
            rgb(175, 58, 3),            // loop_r_on
            rgb(251, 241, 199),         // key_white
            rgb(50, 48, 47),            // key_black
            rgb(40, 40, 40),            // key_white_text
            rgb(235, 219, 178),         // key_black_text
            rgb(251, 241, 199, 0.85f),  // note_border
            rgb(172, 156, 124, 0.90f),  // splitter_idle
            rgb(34, 30, 26, 0.36f),     // overlay_backdrop
            {rgb(242, 229, 188), rgb(175, 58, 3), rgb(7, 102, 120)},
        },

        // 17. Mint Daylight (Light) — Fresh airy sage-white desk with emerald-teal
        {
            DawThemeId::MintStudio,
            "mint_studio",
            "Mint Daylight",
            "Airy sage-white studio with crisp emerald-teal & coral",
            true,
            rgb(218, 232, 226),         // bg_root
            rgb(239, 247, 243),         // bg_panel
            rgb(249, 253, 251),         // bg_canvas
            rgb(230, 242, 236, 0.90f),  // bg_canvas_alt
            rgb(230, 241, 236),         // bg_header
            rgb(204, 232, 223),         // bg_header_sel
            rgb(224, 236, 231),         // bg_ruler
            rgb(16, 36, 32),            // bg_lcd (Deep Forest OLED!)
            rgb(249, 253, 251, 0.99f),  // bg_popup
            rgb(222, 235, 229),         // bg_input
            rgb(208, 226, 218),         // bg_input_hover
            rgb(192, 222, 212),         // bg_input_active
            rgb(220, 234, 228),         // bg_button
            rgb(204, 224, 216),         // bg_button_hover
            rgb(13, 148, 136),          // bg_button_active
            rgb(168, 192, 184, 0.92f),  // border
            rgb(194, 214, 206, 0.86f),  // border_subtle
            rgb(20, 42, 36),            // text_primary
            rgb(64, 96, 86),            // text_secondary
            rgb(108, 138, 128),         // text_disabled
            rgb(13, 148, 136),          // accent (Emerald Teal)
            rgb(2, 132, 199),           // accent_secondary (Ocean Blue)
            rgb(21, 138, 72),           // cta_green
            rgb(214, 52, 60),           // danger
            rgb(196, 128, 12),          // warning_gold
            rgb(234, 88, 12),           // playhead (Warm Coral)
            rgb(186, 208, 199, 0.68f),  // grid_beat
            rgb(122, 154, 144, 0.78f),  // grid_bar
            rgb(148, 178, 168, 0.76f),  // grid_octave
            rgb(206, 224, 216, 0.72f),  // grid_row
            rgb(13, 148, 136),          // waveform_main
            rgb(182, 204, 196, 0.62f),  // trim_veil
            rgb(124, 152, 142, 0.38f),  // trim_hatch
            rgb(2, 132, 199),           // shadow_bar
            rgb(13, 148, 136, 0.56f),   // loop_fill_on
            rgb(160, 186, 176, 0.48f),  // loop_fill_off
            rgb(21, 138, 72),           // loop_l_on
            rgb(234, 88, 12),           // loop_r_on
            rgb(249, 253, 251),         // key_white
            rgb(30, 50, 44),            // key_black
            rgb(20, 42, 36),            // key_white_text
            rgb(239, 247, 243),         // key_black_text
            rgb(255, 255, 255, 0.85f),  // note_border
            rgb(162, 188, 178, 0.90f),  // splitter_idle
            rgb(16, 36, 32, 0.35f),     // overlay_backdrop
            {rgb(239, 247, 243), rgb(13, 148, 136), rgb(234, 88, 12)},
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
    style.FrameBorderSize   = 1.0f;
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
