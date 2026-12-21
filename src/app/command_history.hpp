#pragma once

#include "core/pipeline.hpp"

#include <cstddef>
#include <memory>
#include <string>
#include <vector>

namespace stem {

class IEditCommand {
public:
    virtual ~IEditCommand() = default;
    virtual std::string description() const = 0;
    virtual void        apply(StemSession& session) = 0;
    virtual void        undo(StemSession& session)  = 0;
};

// Stage 1: BeatGrid & Trim undo/redo snapshot
struct BeatSetupSnapshot {
    BeatGrid source_beat_grid;
    double   song_start_sec = 0.0;
    double   song_end_sec   = 0.0;
};

class BeatGridTransitionCommand final : public IEditCommand {
public:
    BeatGridTransitionCommand(std::string label, BeatSetupSnapshot before, BeatSetupSnapshot after);
    std::string description() const override { return label_; }
    void        apply(StemSession& session) override;
    void        undo(StemSession& session) override;

private:
    std::string       label_;
    BeatSetupSnapshot before_;
    BeatSetupSnapshot after_;
};

// Stage 2: Per-stem Duck/Fade regions undo/redo
class DuckRegionsCommand final : public IEditCommand {
public:
    DuckRegionsCommand(StemKind stem, std::string label, std::vector<DuckRegion> before, std::vector<DuckRegion> after);
    std::string description() const override { return label_; }
    void        apply(StemSession& session) override;
    void        undo(StemSession& session) override;

private:
    StemKind                stem_;
    std::string             label_;
    std::vector<DuckRegion> before_;
    std::vector<DuckRegion> after_;
};

// M2: Chords / Key / Sections undo/redo
class HarmonyTransitionCommand final : public IEditCommand {
public:
    HarmonyTransitionCommand(std::string label, HarmonicAnalysis before, HarmonicAnalysis after);
    std::string description() const override { return label_; }
    void        apply(StemSession& session) override;
    void        undo(StemSession& session) override;

private:
    std::string      label_;
    HarmonicAnalysis before_;
    HarmonicAnalysis after_;
};

// M3: Melodyne Pitch Blobs / Auto-Tune undo/redo
class PitchTrackTransitionCommand final : public IEditCommand {
public:
    PitchTrackTransitionCommand(StemKind stem, std::string label, StemPitchTrack before, StemPitchTrack after);
    std::string description() const override { return label_; }
    StemKind    stem() const { return stem_; }
    void        apply(StemSession& session) override;
    void        undo(StemSession& session) override;

private:
    StemKind       stem_;
    std::string    label_;
    StemPitchTrack before_;
    StemPitchTrack after_;
};

class CommandHistory {
public:
    explicit CommandHistory(size_t max_depth = 256) : max_depth_(max_depth) {}

    void execute(std::unique_ptr<IEditCommand> cmd, StemSession& session);
    void record_applied(std::unique_ptr<IEditCommand> cmd);

    bool can_undo() const { return !undo_stack_.empty(); }
    bool can_redo() const { return !redo_stack_.empty(); }

    std::string undo_label() const;
    std::string redo_label() const;

    bool undo(StemSession& session);
    bool redo(StemSession& session);
    void clear();

    size_t undo_count() const { return undo_stack_.size(); }
    size_t redo_count() const { return redo_stack_.size(); }

private:
    void push_undo(std::unique_ptr<IEditCommand> cmd);

    size_t                                     max_depth_ = 256;
    std::vector<std::unique_ptr<IEditCommand>> undo_stack_;
    std::vector<std::unique_ptr<IEditCommand>> redo_stack_;
};

} // namespace stem
