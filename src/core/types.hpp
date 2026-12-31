#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <map>
#include <optional>
#include <string>
#include <vector>

namespace stem {

// ============================================================================
// Workflow Stages & Separator Backends
// ============================================================================

enum class WorkflowStage : int {
    Empty     = 0,
    BeatSetup = 1, // Stage 1: Beat Pivots/Shadows, Sections, Trim & Tempo Warp
    Studio    = 2, // Stage 2: Stems, Mixer, Duck Regions, Chords, Guitar Capo & Export
};

enum class SeparatorKind : int {
    HTDemucs6         = 0, // Fast 6-stem Hybrid Transformer Demucs
    Hybrid            = 1, // HTDemucs 6s pre-pass -> selective DeFormer-S on active guitar/other windows
    DeFormer12        = 2, // Detailed 12-stem latent De-Mix Transformer (DeFormer-S)
    RoFormerKaraoke   = 3, // Ultra-clean 2-stem Karaoke (Mel-Band RoFormer: Vocals + Instrumental)
    RoFormerHybrid    = 4, // Mel-Band RoFormer Vocals + HTDemucs 6s on clean Instrumental residual
    StemFissionSmall  = 5, // Meta FAIR Stem Fission v1-Small Q8_0 (4-stem Fast SOTA, >2x real-time)
    StemFissionLarge  = 6, // Meta FAIR Stem Fission v1-Large Q8_0 (4-stem Studio SOTA + lossless Other)
    StemFissionHybrid = 7, // Stem Fission (Vocals/Drums/Bass/Other) + HTDemucs 6s on Other (6-stem SOTA)
};

inline constexpr int kNumSeparatorKinds = 8;

inline const char* separator_kind_slug(SeparatorKind k) {
    switch (k) {
        case SeparatorKind::HTDemucs6:         return "htdemucs";
        case SeparatorKind::Hybrid:            return "hybrid";
        case SeparatorKind::DeFormer12:        return "deformer";
        case SeparatorKind::RoFormerKaraoke:   return "roformer";
        case SeparatorKind::RoFormerHybrid:    return "roformer_hybrid";
        case SeparatorKind::StemFissionSmall:  return "fission_small";
        case SeparatorKind::StemFissionLarge:  return "fission_large";
        case SeparatorKind::StemFissionHybrid: return "fission_hybrid";
    }
    return "htdemucs";
}

inline const char* separator_kind_short_name(SeparatorKind k) {
    switch (k) {
        case SeparatorKind::HTDemucs6:         return "HTDemucs 6s";
        case SeparatorKind::Hybrid:            return "Hybrid";
        case SeparatorKind::DeFormer12:        return "DeFormer 12s";
        case SeparatorKind::RoFormerKaraoke:   return "RoFormer";
        case SeparatorKind::RoFormerHybrid:    return "RoF+HTD";
        case SeparatorKind::StemFissionSmall:  return "Fission S";
        case SeparatorKind::StemFissionLarge:  return "Fission L";
        case SeparatorKind::StemFissionHybrid: return "Fiss+HTD";
    }
    return "HTDemucs 6s";
}

inline const char* separator_kind_display_name(SeparatorKind k) {
    switch (k) {
        case SeparatorKind::HTDemucs6:         return "HTDemucs 6s (Fast Band)";
        case SeparatorKind::Hybrid:            return "Hybrid (HTDemucs + DeFormer)";
        case SeparatorKind::DeFormer12:        return "DeFormer-S (12-Stem Full)";
        case SeparatorKind::RoFormerKaraoke:   return "Mel-Band RoFormer (Ultra Karaoke)";
        case SeparatorKind::RoFormerHybrid:    return "RoFormer + HTDemucs (Clean Band)";
        case SeparatorKind::StemFissionSmall:  return "Stem Fission Small (4s Fast SOTA)";
        case SeparatorKind::StemFissionLarge:  return "Stem Fission Large (4s Optional / Slow)";
        case SeparatorKind::StemFissionHybrid: return "Stem Fission + HTDemucs (6s SOTA)";
    }
    return "HTDemucs 6s";
}

// ============================================================================
// Stem Taxonomy (12 Musical Channels)
// ============================================================================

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
    bool        is_harmonic; // Included in chord/key chroma analysis
};

inline constexpr std::array<StemRoutingSpec, kNumStems> kStemRouting = {{
    {StemKind::Drums,       "drums",        "Drums",              false},
    {StemKind::Bass,        "bass",         "Bass",               false},
    {StemKind::Vocals,      "vocals",       "Vocals",             false},
    {StemKind::Piano,       "piano",        "Piano",              true },
    {StemKind::AcGuitar,    "ac_guitar",    "Acoustic Guitar",    true },
    {StemKind::EGuitar,     "e_guitar",     "Electric Guitar",    true },
    {StemKind::Wind,        "wind",         "Wind & Brass",       true },
    {StemKind::PitchedPerc, "pitched_perc", "Pitched Percussion", true },
    {StemKind::Keys,        "keys",         "Keys & Synth",       true },
    {StemKind::Sitar,       "sitar",        "Sitar",              true },
    {StemKind::Sfx,         "sfx",          "SFX / Other",        false},
    {StemKind::Strings,     "strings",      "Strings",            true },
}};

inline const StemRoutingSpec& stem_spec(StemKind s) {
    return kStemRouting[static_cast<size_t>(s)];
}

// ============================================================================
// Audio Buffers & Non-Destructive Duck / Fade Regions
// ============================================================================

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

struct DuckRegion {
    double start_sec = 0.0;
    double end_sec   = 0.0;
    float  gain_db   = -96.0f; // <= -90 dB = full mute; e.g. -18 dB = vocal guide duck
    float  fade_ms   = 35.0f;  // Smooth raised-cosine crossfade at both edges

    double duration() const { return end_sec > start_sec ? (end_sec - start_sec) : 0.0; }
    float  linear_gain() const {
        if (gain_db <= -90.0f) return 0.0f;
        return std::pow(10.0f, std::clamp(gain_db, -90.0f, 12.0f) / 20.0f);
    }
};

// ============================================================================
// Studio Mixer, 3-Band EQ, Tempo Warp & Export Config
// ============================================================================

struct StemEqState {
    bool  enabled = false;
    float low_db  = 0.0f; // 120 Hz Low Shelf (-12 .. +12 dB)
    float mid_db  = 0.0f; // 1.2 kHz Peaking  (-12 .. +12 dB)
    float high_db = 0.0f; // 6.5 kHz High Shelf (-12 .. +12 dB)
};

struct StemMixerState {
    bool        mute = false;
    bool        solo = false;
    float       gain = 1.0f;  // 0.0 .. 2.0 (1.0 = 0 dB)
    float       pan  = 0.0f;  // -1.0 (L) .. 0.0 (C) .. +1.0 (R)
    StemEqState eq;
};

struct TempoWarpConfig {
    bool   enabled    = false;
    double target_bpm = 120.0;
};

struct MasterPlaybackState {
    float speed                    = 1.0f;  // 0.50 .. 1.50
    float transpose_semitones      = 0.0f;  // -12.0 .. +12.0
    float fine_cents               = 0.0f;  // -50.0 .. +50.0
    bool  preserve_formants        = true;
    bool  ab_original_mix          = false; // True = audition original full mix (loudness-matched)
    int   count_in_bars            = 0;     // 0, 1, or 2 bars metronome count-in before Play/Loop
    bool  loop_trainer_enabled     = false;
    float loop_trainer_start_speed = 0.70f;
    float loop_trainer_step        = 0.05f;
    int   loop_trainer_repeats     = 2;
    float master_gain              = 0.90f;
    bool  limiter_enabled          = true;
};

enum class ExportFormat : int {
    Wav16   = 0,
    Wav24   = 1,
    Wav32F  = 2,
    Flac16  = 3,
    Flac24  = 4,
    Mp3_320 = 5,
    Mp3_192 = 6,
};

inline const char* export_format_label(ExportFormat fmt) {
    switch (fmt) {
        case ExportFormat::Wav16:   return "WAV 16-bit PCM";
        case ExportFormat::Wav24:   return "WAV 24-bit PCM";
        case ExportFormat::Wav32F:  return "WAV 32-bit Float";
        case ExportFormat::Flac16:  return "FLAC 16-bit Lossless";
        case ExportFormat::Flac24:  return "FLAC 24-bit Lossless";
        case ExportFormat::Mp3_320: return "MP3 320 kbps (High Quality)";
        case ExportFormat::Mp3_192: return "MP3 192 kbps (Compact)";
    }
    return "WAV 24-bit PCM";
}

inline const char* export_format_extension(ExportFormat fmt) {
    switch (fmt) {
        case ExportFormat::Wav16:
        case ExportFormat::Wav24:
        case ExportFormat::Wav32F:  return ".wav";
        case ExportFormat::Flac16:
        case ExportFormat::Flac24:  return ".flac";
        case ExportFormat::Mp3_320:
        case ExportFormat::Mp3_192: return ".mp3";
    }
    return ".wav";
}

inline bool export_format_is_mp3(ExportFormat fmt) {
    return fmt == ExportFormat::Mp3_320 || fmt == ExportFormat::Mp3_192;
}

enum class ExportRange : int {
    WholeSong = 0, // Export the entire active song
    Loop      = 1, // Export only the active Loop region [L1..L2]
};

enum class ExportPreset : int {
    CustomMix  = 0, // Current mixer Mute/Solo/Gain/Pan/EQ/Duck/Pitch state
    Karaoke    = 1, // Mute Vocals, keep all accompaniment
    Acapella   = 2, // Solo Vocals
    NoGuitar   = 3, // Mute Acoustic + Electric Guitars
    NoDrums    = 4, // Mute Drums
    NoBass     = 5, // Mute Bass
    NoPiano    = 6, // Mute Piano + Keys
    BatchStems = 7, // Export each active stem as an individual file
};

inline const char* export_preset_label(ExportPreset p) {
    switch (p) {
        case ExportPreset::CustomMix:  return "Custom Studio Mix";
        case ExportPreset::Karaoke:    return "Karaoke (No Vocals)";
        case ExportPreset::Acapella:   return "Acapella (Vocals Only)";
        case ExportPreset::NoGuitar:   return "Guitar Minus One";
        case ExportPreset::NoDrums:    return "Drumless Backing Track";
        case ExportPreset::NoBass:     return "Bass Minus One";
        case ExportPreset::NoPiano:    return "Piano / Keys Minus One";
        case ExportPreset::BatchStems: return "Batch Individual Stems";
    }
    return "Custom Studio Mix";
}

// ============================================================================
// Beat Grid, Bar Pivots & Tempo Map
// ============================================================================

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
    std::vector<BarPivot>     bar_pivots;
    int                       beats_per_bar = 4;
    int                       beat_unit     = 4;
    double                    median_bpm    = 120.0;
    std::vector<TempoSegment> tempo_segments;
};

// ============================================================================
// M2: Harmonic Analysis (Chords, Key, Scale/Mode, Song Sections)
// ============================================================================

inline const char* pitch_class_name(int pc, bool prefer_flats = false) {
    static constexpr std::array<const char*, 12> kSharps = {
        "C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"
    };
    static constexpr std::array<const char*, 12> kFlats = {
        "C", "Db", "D", "Eb", "E", "F", "Gb", "G", "Ab", "A", "Bb", "B"
    };
    const int norm = ((pc % 12) + 12) % 12;
    return prefer_flats ? kFlats[static_cast<size_t>(norm)] : kSharps[static_cast<size_t>(norm)];
}

enum class ScaleMode : int {
    Ionian        = 0, // Major
    Aeolian       = 1, // Natural Minor
    Dorian        = 2,
    Mixolydian    = 3,
    Phrygian      = 4,
    Lydian        = 5,
    HarmonicMinor = 6,
    Chromatic     = 7,
};

inline constexpr int kNumScaleModes = 8;

inline const char* scale_mode_name(ScaleMode m) {
    switch (m) {
        case ScaleMode::Ionian:        return "Major";
        case ScaleMode::Aeolian:       return "Minor";
        case ScaleMode::Dorian:        return "Dorian";
        case ScaleMode::Mixolydian:    return "Mixolydian";
        case ScaleMode::Phrygian:      return "Phrygian";
        case ScaleMode::Lydian:        return "Lydian";
        case ScaleMode::HarmonicMinor: return "Harmonic Minor";
        case ScaleMode::Chromatic:     return "Chromatic";
    }
    return "Major";
}

inline uint16_t scale_mode_pitch_mask(int tonic_pc, ScaleMode mode) {
    static constexpr std::array<uint16_t, 8> kRelMasks = {
        0b101010110101, // Ionian:        0,2,4,5,7,9,11
        0b010110101101, // Aeolian:       0,2,3,5,7,8,10
        0b011010101101, // Dorian:        0,2,3,5,7,9,10
        0b011010110101, // Mixolydian:    0,2,4,5,7,9,10
        0b010110101011, // Phrygian:      0,1,3,5,7,8,10
        0b101011010101, // Lydian:        0,2,4,6,7,9,11
        0b100110101101, // HarmonicMinor: 0,2,3,5,7,8,11
        0b111111111111, // Chromatic
    };
    const uint16_t rel = kRelMasks[static_cast<size_t>(std::clamp(static_cast<int>(mode), 0, 7))];
    const int t = ((tonic_pc % 12) + 12) % 12;
    uint16_t mask = 0;
    for (int i = 0; i < 12; ++i) {
        if (rel & (1u << i)) {
            mask |= static_cast<uint16_t>(1u << ((i + t) % 12));
        }
    }
    return mask;
}

struct ChordEvent {
    double      start_sec   = 0.0;
    double      end_sec     = 0.0;
    int         root_pc     = -1; // -1 = N (No Chord), 0..11 = C..B
    std::string quality;          // "", "m", "7", "maj7", "m7", "sus2", "sus4", "dim", "dim7", "m7b5", "aug", "6", "m6", "add9", "5"
    int         bass_pc     = -1; // -1 or == root_pc for root position; otherwise slash chord e.g. C/E
    float       confidence  = 1.0f;
    bool        user_edited = false;

    std::string label(int transpose_semi = 0, bool prefer_flats = false) const {
        if (root_pc < 0) return "N";
        const int r = ((root_pc + transpose_semi) % 12 + 12) % 12;
        std::string out = std::string(pitch_class_name(r, prefer_flats)) + quality;
        if (bass_pc >= 0 && ((bass_pc % 12 + 12) % 12) != ((root_pc % 12 + 12) % 12)) {
            const int b = ((bass_pc + transpose_semi) % 12 + 12) % 12;
            out += "/";
            out += pitch_class_name(b, prefer_flats);
        }
        return out;
    }
};

struct KeyScaleResult {
    int       tonic_pc     = 0;
    ScaleMode mode         = ScaleMode::Ionian;
    float     confidence   = 0.0f;
    float     tuning_cents = 0.0f; // Deviation from A=440 Hz (-50..+50 cents)
    bool      user_edited  = false;

    std::string label(int transpose_semi = 0) const {
        const int t = ((tonic_pc + transpose_semi) % 12 + 12) % 12;
        return std::string(pitch_class_name(t)) + " " + scale_mode_name(mode);
    }
};

struct SongSection {
    double      start_sec   = 0.0;
    double      end_sec     = 0.0;
    std::string label; // "Intro", "Verse 1", "Chorus 1", "Bridge", "Solo", "Outro"
    int         color_idx   = 0;
    bool        user_edited = false;
};

enum class ChordSynthWave : int {
    SineTriangle = 0, // Warm 55% Sine + 45% Triangle blend (clearest harmonic blueprint!)
    Sine         = 1, // Pure smooth Sine waves
    Triangle     = 2, // Bright woody Triangle waves
};

inline const char* chord_synth_wave_short(ChordSynthWave w) {
    switch (w) {
        case ChordSynthWave::SineTriangle: return "S+T";
        case ChordSynthWave::Sine:         return "Sin";
        case ChordSynthWave::Triangle:     return "Tri";
    }
    return "S+T";
}

inline const char* chord_synth_wave_label(ChordSynthWave w) {
    switch (w) {
        case ChordSynthWave::SineTriangle: return "Sine + Triangle";
        case ChordSynthWave::Sine:         return "Pure Sine";
        case ChordSynthWave::Triangle:     return "Triangle";
    }
    return "Sine + Triangle";
}

struct ChordTrackMixerState {
    bool           mute     = true;  // Muted by default!
    bool           solo     = false;
    float          gain     = 0.75f; // 0.0 .. 1.5
    ChordSynthWave waveform = ChordSynthWave::SineTriangle;
};

struct HarmonicAnalysis {
    bool                     analyzed = false;
    KeyScaleResult           key;
    std::vector<ChordEvent>  chords;
    std::vector<SongSection> sections;
};

} // namespace stem
