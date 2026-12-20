#include "core/midi_io.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <map>
#include <stdexcept>
#include <tuple>
#include <vector>

namespace midifier {

namespace {

class TempoClock {
public:
    TempoClock(const std::vector<TempoSegment>& segments, int tpqn) : tpqn_(tpqn) {
        std::vector<TempoSegment> ordered = segments;
        if (ordered.empty()) {
            ordered.push_back({0.0, 120.0});
        }
        std::sort(ordered.begin(), ordered.end(), [](const auto& a, const auto& b) {
            return a.time_sec < b.time_sec;
        });
        if (ordered.front().time_sec > 0.0) {
            ordered.insert(ordered.begin(), TempoSegment{0.0, ordered.front().bpm});
        }

        double acc_ticks = 0.0;
        for (size_t i = 0; i < ordered.size(); ++i) {
            if (i > 0) {
                const double dt = std::max(0.0, ordered[i].time_sec - times_.back());
                acc_ticks += dt * (bpms_.back() / 60.0) * static_cast<double>(tpqn_);
            }
            times_.push_back(ordered[i].time_sec);
            ticks_.push_back(acc_ticks);
            bpms_.push_back(std::clamp(ordered[i].bpm, 20.0, 360.0));
        }
    }

    uint32_t sec_to_tick(double time_sec) const {
        const double t = std::max(0.0, time_sec);
        size_t idx = 0;
        while (idx + 1 < times_.size() && times_[idx + 1] <= t) {
            ++idx;
        }
        const double dt     = t - times_[idx];
        const double tick_f = ticks_[idx] + dt * (bpms_[idx] / 60.0) * static_cast<double>(tpqn_);
        return static_cast<uint32_t>(std::max<int64_t>(0, std::llround(tick_f)));
    }

private:
    int                 tpqn_;
    std::vector<double> times_;
    std::vector<double> ticks_;
    std::vector<double> bpms_;
};

void append_be16(std::vector<uint8_t>& buf, uint16_t v) {
    buf.push_back(static_cast<uint8_t>((v >> 8) & 0xFF));
    buf.push_back(static_cast<uint8_t>(v & 0xFF));
}

void append_be32(std::vector<uint8_t>& buf, uint32_t v) {
    buf.push_back(static_cast<uint8_t>((v >> 24) & 0xFF));
    buf.push_back(static_cast<uint8_t>((v >> 16) & 0xFF));
    buf.push_back(static_cast<uint8_t>((v >> 8) & 0xFF));
    buf.push_back(static_cast<uint8_t>(v & 0xFF));
}

void append_vlq(std::vector<uint8_t>& buf, uint32_t value) {
    uint8_t bytes[5]{};
    int count = 0;
    bytes[count++] = static_cast<uint8_t>(value & 0x7F);
    while ((value >>= 7) != 0) {
        bytes[count++] = static_cast<uint8_t>((value & 0x7F) | 0x80);
    }
    for (int i = count - 1; i >= 0; --i) {
        buf.push_back(bytes[i]);
    }
}

struct ScheduledEvent {
    uint32_t             tick     = 0;
    int                  priority = 0;
    std::vector<uint8_t> payload;
};

std::vector<uint8_t> make_track_name_meta(const std::string& name) {
    std::vector<uint8_t> p = {0xFF, 0x03};
    append_vlq(p, static_cast<uint32_t>(name.size()));
    p.insert(p.end(), name.begin(), name.end());
    return p;
}

std::vector<uint8_t> serialize_track(std::vector<ScheduledEvent>& events) {
    std::sort(events.begin(), events.end(), [](const ScheduledEvent& a, const ScheduledEvent& b) {
        if (a.tick != b.tick) return a.tick < b.tick;
        return a.priority < b.priority;
    });

    std::vector<uint8_t> trk_data;
    uint32_t prev_tick = 0;
    for (const auto& ev : events) {
        const uint32_t delta = ev.tick >= prev_tick ? (ev.tick - prev_tick) : 0;
        append_vlq(trk_data, delta);
        trk_data.insert(trk_data.end(), ev.payload.begin(), ev.payload.end());
        prev_tick = std::max(prev_tick, ev.tick);
    }
    // End of track meta event: delta=0, FF 2F 00
    trk_data.insert(trk_data.end(), {0x00, 0xFF, 0x2F, 0x00});

    std::vector<uint8_t> chunk = {'M', 'T', 'r', 'k'};
    append_be32(chunk, static_cast<uint32_t>(trk_data.size()));
    chunk.insert(chunk.end(), trk_data.begin(), trk_data.end());
    return chunk;
}

} // namespace

void write_smf_type1(
    const std::filesystem::path&      output_path,
    const BeatGrid&                   beat_grid,
    const std::vector<MidiTrackData>& tracks,
    int                               tpqn,
    bool                              include_empty_tracks) {
    if (output_path.has_parent_path()) {
        std::filesystem::create_directories(output_path.parent_path());
    }

    const TempoClock clock(beat_grid.tempo_segments, tpqn);
    std::vector<std::vector<uint8_t>> track_chunks;

    // Track 0: Conductor Track
    {
        std::vector<ScheduledEvent> evs;
        evs.push_back({0, 0, make_track_name_meta("midifier Tempo Map")});

        // Time signature meta event FF 58 04 nn dd cc bb
        uint8_t denom_pow = 2; // 2^2 = 4
        int d = std::max(1, beat_grid.beat_unit);
        uint8_t p = 0;
        while ((1 << p) < d && p < 7) ++p;
        denom_pow = p;
        evs.push_back({0, 1, {0xFF, 0x58, 0x04, static_cast<uint8_t>(std::max(1, beat_grid.beats_per_bar)), denom_pow, 24, 8}});

        std::vector<TempoSegment> segs = beat_grid.tempo_segments;
        if (segs.empty()) {
            segs.push_back({0.0, beat_grid.median_bpm});
        }
        for (const auto& seg : segs) {
            const double bpm   = std::clamp(seg.bpm, 20.0, 360.0);
            const uint32_t usp = static_cast<uint32_t>(std::llround(60000000.0 / bpm));
            evs.push_back({
                clock.sec_to_tick(seg.time_sec),
                2,
                {0xFF, 0x51, 0x03,
                 static_cast<uint8_t>((usp >> 16) & 0xFF),
                 static_cast<uint8_t>((usp >> 8) & 0xFF),
                 static_cast<uint8_t>(usp & 0xFF)},
            });
        }
        track_chunks.push_back(serialize_track(evs));
    }

    // Tracks 1..N: Instrument Tracks
    for (const auto& trk : tracks) {
        if (trk.gated || (trk.notes.empty() && !include_empty_tracks)) {
            continue;
        }

        std::vector<ScheduledEvent> evs;
        const uint8_t ch = static_cast<uint8_t>(trk.midi_channel & 0x0F);
        evs.push_back({0, 0, make_track_name_meta(trk.name)});

        if (ch != 9) {
            evs.push_back({0, 1, {static_cast<uint8_t>(0xC0 | ch), static_cast<uint8_t>(trk.gm_program & 0x7F)}});
        }

        if (!trk.pitch_bends.empty() && ch != 9) {
            const uint8_t rng = static_cast<uint8_t>(std::clamp(trk.pitch_bend_range_semitones, 1, 24));
            const uint8_t cc_status = static_cast<uint8_t>(0xB0 | ch);
            evs.push_back({0, 2, {cc_status, 101, 0}});
            evs.push_back({0, 3, {cc_status, 100, 0}});
            evs.push_back({0, 4, {cc_status, 6, rng}});
            evs.push_back({0, 5, {cc_status, 38, 0}});
            evs.push_back({0, 6, {cc_status, 101, 127}});
            evs.push_back({0, 7, {cc_status, 100, 127}});

            for (const auto& pb : trk.pitch_bends) {
                const uint32_t pb_tick = clock.sec_to_tick(pb.time_sec);
                const double norm      = std::clamp(static_cast<double>(pb.semitones) / static_cast<double>(rng), -1.0, 1.0);
                const int centered     = std::clamp(8192 + static_cast<int>(std::llround(norm * 8191.0)), 0, 16383);
                evs.push_back({
                    pb_tick,
                    15,
                    {static_cast<uint8_t>(0xE0 | ch),
                     static_cast<uint8_t>(centered & 0x7F),
                     static_cast<uint8_t>((centered >> 7) & 0x7F)},
                });
            }
        }

        for (const auto& sus : trk.sustains) {
            evs.push_back({
                clock.sec_to_tick(sus.time_sec),
                12,
                {static_cast<uint8_t>(0xB0 | ch), 64, static_cast<uint8_t>(std::clamp(sus.value, 0, 127))},
            });
        }

        // Prevent overlapping same-pitch notes on the same MIDI channel
        std::vector<NoteEvent> sorted_notes = trk.notes;
        std::sort(sorted_notes.begin(), sorted_notes.end(), [](const NoteEvent& a, const NoteEvent& b) {
            if (a.onset_sec != b.onset_sec) return a.onset_sec < b.onset_sec;
            return a.pitch < b.pitch;
        });

        struct TickInterval {
            uint32_t on_tick;
            uint32_t off_tick;
            uint8_t  vel;
        };
        std::map<int, std::vector<TickInterval>> by_pitch;
        for (const auto& n : sorted_notes) {
            const uint32_t on_t  = clock.sec_to_tick(n.onset_sec);
            const uint32_t off_t = std::max(on_t + 12u, clock.sec_to_tick(n.offset_sec));
            const int      pitch = std::clamp(n.pitch, 0, 127);
            const uint8_t  vel   = static_cast<uint8_t>(std::clamp(n.velocity, 1, 127));

            auto& vec = by_pitch[pitch];
            if (!vec.empty() && on_t < vec.back().off_tick) {
                if (on_t <= vec.back().on_tick) {
                    vec.back().off_tick = std::max(vec.back().off_tick, off_t);
                    vec.back().vel      = std::max(vec.back().vel, vel);
                    continue;
                }
                vec.back().off_tick = on_t;
            }
            vec.push_back({on_t, off_t, vel});
        }

        for (const auto& [pitch, intervals] : by_pitch) {
            const uint8_t p_u8 = static_cast<uint8_t>(pitch);
            for (const auto& iv : intervals) {
                // Note-off priority 10 < Note-on priority 20 so contiguous re-strikes never cut off!
                evs.push_back({iv.on_tick, 20, {static_cast<uint8_t>(0x90 | ch), p_u8, iv.vel}});
                evs.push_back({iv.off_tick, 10, {static_cast<uint8_t>(0x80 | ch), p_u8, 0}});
            }
        }

        track_chunks.push_back(serialize_track(evs));
    }

    // Assemble MThd + MTrk chunks
    std::vector<uint8_t> file_bytes = {'M', 'T', 'h', 'd'};
    append_be32(file_bytes, 6);
    append_be16(file_bytes, 1); // SMF Type 1
    append_be16(file_bytes, static_cast<uint16_t>(track_chunks.size()));
    append_be16(file_bytes, static_cast<uint16_t>(tpqn));
    for (const auto& chunk : track_chunks) {
        file_bytes.insert(file_bytes.end(), chunk.begin(), chunk.end());
    }

    std::ofstream ofs(output_path, std::ios::binary);
    if (!ofs) {
        throw std::runtime_error("Failed to write MIDI file: " + output_path.string());
    }
    ofs.write(reinterpret_cast<const char*>(file_bytes.data()), static_cast<std::streamsize>(file_bytes.size()));
}

} // namespace midifier
