#pragma once

#include <array>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <map>
#include <optional>
#include <set>
#include <string>
#include <vector>

namespace midifier {

enum class WorkflowStage : int {
    Empty       = 0,
    BeatSetup   = 1,
    StemsReady  = 2,
    Transcribed = 3,
};

struct TimeRange {
    double start_sec = 0.0;
    double end_sec   = 0.0;

    double duration() const { return end_sec > start_sec ? (end_sec - start_sec) : 0.0; }
};

enum class StemKind : int {
    Drums       = 0,
    Bass        = 1,
    Vocals      = 2,
    Piano       = 3,
    AcGuitar    = 4,
    EGuitar     = 5,
    Wind        = 6,
    PitchedPerc = 7,
    Keys        = 8,
    Sitar       = 9,
    Sfx         = 10,
    Strings     = 11,
};

inline constexpr int kNumStems = 12;

struct StemRoutingSpec {
    StemKind    stem;
    const char* slug;
    const char* display_name;
    const char* default_backend; // "adtof", "basic_pitch", "none"
    int         midi_channel;    // 0..15 (9 == GM Channel 10 Drums)
    int         gm_program;      // 0..127
    bool        pitch_bend_default;
    int         pitch_bend_range_semitones;
    bool        mono_priority_default;
    const char* bleed_group;     // "" if none
};

inline constexpr std::array<StemRoutingSpec, kNumStems> kStemRouting = {{
    {StemKind::Drums,       "drums",        "Drums",              "adtof",       9,  0,   false, 2, false, ""},
    {StemKind::Bass,        "bass",         "Bass",               "basic_pitch", 1,  33,  true,  2, true,  ""},
    {StemKind::Vocals,      "vocals",       "Vocals",             "basic_pitch", 2,  52,  true,  2, true,  "sustained_melody"},
    {StemKind::Piano,       "piano",        "Piano",              "basic_pitch", 0,  0,   false, 2, false, "piano_keys"},
    {StemKind::AcGuitar,    "ac_guitar",    "Acoustic Guitar",    "basic_pitch", 3,  25,  true,  2, false, "guitars"},
    {StemKind::EGuitar,     "e_guitar",     "Electric Guitar",    "basic_pitch", 4,  29,  true,  2, false, "guitars"},
    {StemKind::Wind,        "wind",         "Wind & Brass",       "basic_pitch", 5,  65,  true,  2, false, "sustained_melody"},
    {StemKind::PitchedPerc, "pitched_perc", "Pitched Percussion", "basic_pitch", 6,  11,  false, 2, false, ""},
    {StemKind::Keys,        "keys",         "Keys & Synth",       "basic_pitch", 7,  4,   false, 2, false, "piano_keys"},
    {StemKind::Sitar,       "sitar",        "Sitar",              "basic_pitch", 8,  104, true,  2, false, ""},
    {StemKind::Sfx,         "sfx",          "SFX",                "none",        11, 122, false, 2, false, ""},
    {StemKind::Strings,     "strings",      "Strings",            "basic_pitch", 10, 48,  true,  2, false, "sustained_melody"},
}};

inline const StemRoutingSpec& stem_spec(StemKind s) {
    return kStemRouting[static_cast<size_t>(s)];
}

enum class AmtModelKind : int {
    Auto       = 0, // Smart default per track (SOME Vocal for Vocals, MuScriptor for polyphonic/drums, BasicPitch fallback)
    MuScriptor = 1, // MuScriptor-Large (1.4B) multi-instrument Transformer
    BasicPitch = 2, // Spotify Basic Pitch (HCQT Conv2D — sensitive to quiet strings/pads & continuous bends)
    SomeVocal  = 3, // OpenVPI SOME Conformer (dedicated singing voice & monophonic expressive melody)
    Adtof      = 4, // ADTOF Conv+BiGRU (dedicated 5-class drum kit)
};

inline constexpr int kNumAmtModels = 5;

inline const char* amt_model_slug(AmtModelKind kind) {
    switch (kind) {
        case AmtModelKind::Auto:       return "auto";
        case AmtModelKind::MuScriptor: return "muscriptor";
        case AmtModelKind::BasicPitch: return "basic_pitch";
        case AmtModelKind::SomeVocal:  return "some_vocal";
        case AmtModelKind::Adtof:      return "adtof";
    }
    return "auto";
}

inline const char* amt_model_display_name(AmtModelKind kind) {
    switch (kind) {
        case AmtModelKind::Auto:       return "Auto";
        case AmtModelKind::MuScriptor: return "MuScriptor-Large";
        case AmtModelKind::BasicPitch: return "Basic Pitch";
        case AmtModelKind::SomeVocal:  return "SOME Vocal";
        case AmtModelKind::Adtof:      return "ADTOF Drums";
    }
    return "Auto";
}

inline const char* amt_model_short_label(AmtModelKind kind) {
    switch (kind) {
        case AmtModelKind::Auto:       return "Auto";
        case AmtModelKind::MuScriptor: return "MuScr";
        case AmtModelKind::BasicPitch: return "BasicP";
        case AmtModelKind::SomeVocal:  return "SOME";
        case AmtModelKind::Adtof:      return "ADTOF";
    }
    return "Auto";
}

inline AmtModelKind amt_model_from_slug(const std::string& slug) {
    if (slug == "muscriptor") return AmtModelKind::MuScriptor;
    if (slug == "basic_pitch" || slug == "basicpitch" || slug == "bp") return AmtModelKind::BasicPitch;
    if (slug == "some_vocal" || slug == "some" || slug == "vocal") return AmtModelKind::SomeVocal;
    if (slug == "adtof" || slug == "drums") return AmtModelKind::Adtof;
    return AmtModelKind::Auto;
}

inline bool amt_model_supports_stem(AmtModelKind kind, StemKind stem) {
    if (stem == StemKind::Sfx) return false;
    switch (kind) {
        case AmtModelKind::Auto:       return true;
        case AmtModelKind::MuScriptor: return true;
        case AmtModelKind::BasicPitch: return stem != StemKind::Drums;
        case AmtModelKind::SomeVocal:  return stem != StemKind::Drums;
        case AmtModelKind::Adtof:      return stem == StemKind::Drums;
    }
    return false;
}

struct StereoBuffer {
    int                sample_rate = 44100;
    std::vector<float> left;
    std::vector<float> right;

    size_t num_frames() const { return left.size(); }
    bool   empty() const { return left.empty(); }
    double duration_sec() const {
        return sample_rate > 0 ? static_cast<double>(left.size()) / static_cast<double>(sample_rate) : 0.0;
    }
};

struct NoteEvent {
    int    pitch       = 60; // 0..127
    double onset_sec   = 0.0;
    double offset_sec  = 0.0;
    int    velocity    = 96; // 1..127
    float  confidence  = 1.0f;
    int    raw_note_id = -1;
    bool   user_locked = false;

    double duration_sec() const { return offset_sec > onset_sec ? (offset_sec - onset_sec) : 0.0; }
};

struct PitchBendPoint {
    double time_sec  = 0.0;
    float  semitones = 0.0f;
};

struct SustainEvent {
    double time_sec = 0.0;
    int    value    = 0; // 0..127
};

struct RawTrackTranscription {
    StemKind                    stem = StemKind::Piano;
    std::string                 backend_id;
    std::vector<NoteEvent>      notes;
    std::vector<PitchBendPoint> pitch_bends;
    std::vector<SustainEvent>   sustains;

    double             frame_rate_hz = 0.0;
    int                n_frames      = 0;
    int                onset_cols    = 0;
    int                frame_cols    = 0;
    int                contour_cols  = 0;
    std::vector<float> onset_posterior;   // row-major [n_frames, onset_cols]
    std::vector<float> frame_posterior;   // row-major [n_frames, frame_cols]
    std::vector<float> contour_posterior; // row-major [n_frames, contour_cols]
};

struct TrackCleanupParams {
    float       energy_gate_db       = -45.0f;
    float       onset_threshold      = 0.50f;
    float       frame_threshold      = 0.30f;
    float       min_duration_ms      = 40.0f;
    int         min_velocity         = 18;
    float       gap_heal_ms          = 25.0f;
    bool        debleed_enabled      = true;
    float       debleed_margin_db    = 12.0f;
    std::string quantize_subdivision = "1/16"; // "off","1/4","1/8","1/16","1/8T","1/16T","auto"
    float       quantize_strength    = 1.0f;
    std::optional<bool> pitch_bend_enabled;
    std::optional<bool> mono_priority;
};

struct UserEditOverlay {
    std::map<int, NoteEvent>                    locked_notes;
    std::set<int>                               deleted_raw_ids;
    int                                         next_user_id = -1000;
    std::optional<std::vector<PitchBendPoint>>  pitch_bends_override;

    NoteEvent add_drawn_note(int pitch, double onset_s, double offset_s, int velocity = 96) {
        const int uid = next_user_id--;
        NoteEvent n{pitch, onset_s, offset_s, velocity, 1.0f, uid, true};
        locked_notes[uid] = n;
        return n;
    }

    void modify_note(NoteEvent n) {
        n.user_locked = true;
        locked_notes[n.raw_note_id] = n;
        deleted_raw_ids.erase(n.raw_note_id);
    }

    void delete_note(int raw_id) {
        locked_notes.erase(raw_id);
        if (raw_id >= 0) {
            deleted_raw_ids.insert(raw_id);
        }
    }

    bool empty() const {
        return locked_notes.empty() && deleted_raw_ids.empty() && !pitch_bends_override.has_value();
    }

    void clear() {
        locked_notes.clear();
        deleted_raw_ids.clear();
        pitch_bends_override.reset();
    }
};

struct TrackMixerState {
    bool  audio_mute = false;
    bool  audio_solo = false;
    float audio_gain = 1.0f;
    bool  midi_mute  = false;
    bool  midi_solo  = false;
    float midi_gain  = 1.0f;
};

struct TempoSegment {
    double time_sec = 0.0;
    double bpm      = 120.0;
};

struct BarPivot {
    double time_sec      = 0.0;
    double bpm           = 120.0;
    int    beats_per_bar = 4;
    int    beat_unit     = 4;
};

struct BeatGrid {
    std::vector<double>       beats_sec;
    std::vector<double>       downbeats_sec;
    std::vector<BarPivot>     bar_pivots;    // User-editable pivots, each carrying its own BPM & metrum
    int                       beats_per_bar = 4;
    int                       beat_unit     = 4;
    double                    median_bpm    = 120.0;
    std::vector<TempoSegment> tempo_segments;
};

struct MidiTrackData {
    StemKind                    stem                      = StemKind::Piano;
    std::string                 name;
    int                         midi_channel              = 0;
    int                         gm_program                = 0;
    std::vector<NoteEvent>      notes;
    std::vector<PitchBendPoint> pitch_bends;
    std::vector<SustainEvent>   sustains;
    int                         pitch_bend_range_semitones = 2;
    float                       rms_db                    = -120.0f;
    bool                        gated                     = false;
};

} // namespace midifier
