#pragma once

#include "core/pipeline.hpp"

#include <cstddef>
#include <map>
#include <memory>
#include <set>
#include <string>
#include <vector>

namespace midifier {

class IEditCommand {
public:
    virtual ~IEditCommand() = default;
    virtual std::string description() const = 0;
    virtual StemKind    stem() const        = 0;
    virtual void        apply(PipelineSession& session) = 0;
    virtual void        undo(PipelineSession& session)  = 0;
};

class OverlayTransitionCommand final : public IEditCommand {
public:
    OverlayTransitionCommand(
        StemKind        stem,
        std::string     label,
        UserEditOverlay before,
        UserEditOverlay after);

    std::string description() const override { return label_; }
    StemKind    stem() const override { return stem_; }
    void        apply(PipelineSession& session) override;
    void        undo(PipelineSession& session) override;

private:
    StemKind        stem_;
    std::string     label_;
    UserEditOverlay before_;
    UserEditOverlay after_;
};

// Undoable Stage 1 BeatGrid & Trim command (Move/Add/Remove/Promote Pivots, BPM, Metrum, Start/End)
struct BeatSetupSnapshot {
    BeatGrid source_beat_grid;
    double   song_start_sec = 0.0;
    double   song_end_sec   = 0.0;
};

class BeatGridTransitionCommand final : public IEditCommand {
public:
    BeatGridTransitionCommand(
        std::string       label,
        BeatSetupSnapshot before,
        BeatSetupSnapshot after);

    std::string description() const override { return label_; }
    StemKind    stem() const override { return StemKind::Drums; }
    void        apply(PipelineSession& session) override;
    void        undo(PipelineSession& session) override;

private:
    std::string       label_;
    BeatSetupSnapshot before_;
    BeatSetupSnapshot after_;
};

class CommandHistory {
public:
    explicit CommandHistory(size_t max_depth = 256) : max_depth_(max_depth) {}

    void execute(std::unique_ptr<IEditCommand> cmd, PipelineSession& session);
    void record_applied(std::unique_ptr<IEditCommand> cmd);

    bool can_undo() const { return !undo_stack_.empty(); }
    bool can_redo() const { return !redo_stack_.empty(); }

    std::string undo_label() const;
    std::string redo_label() const;

    bool undo(PipelineSession& session);
    bool redo(PipelineSession& session);
    void clear();

    size_t undo_count() const { return undo_stack_.size(); }
    size_t redo_count() const { return redo_stack_.size(); }

private:
    void push_undo(std::unique_ptr<IEditCommand> cmd);

    size_t                                     max_depth_ = 256;
    std::vector<std::unique_ptr<IEditCommand>> undo_stack_;
    std::vector<std::unique_ptr<IEditCommand>> redo_stack_;
};

// Semantic command builders operating non-destructively on Layer 1 UserEditOverlay
std::unique_ptr<IEditCommand> make_draw_note_cmd(
    const PipelineSession& session,
    StemKind               stem,
    int                    pitch,
    double                 onset_sec,
    double                 offset_sec,
    int                    velocity       = 96,
    int*                   out_created_id = nullptr);

std::unique_ptr<IEditCommand> make_delete_notes_cmd(
    const PipelineSession& session,
    StemKind               stem,
    const std::set<int>&   note_ids);

std::unique_ptr<IEditCommand> make_edit_velocity_cmd(
    const PipelineSession&    session,
    StemKind                  stem,
    const std::map<int, int>& note_velocities);

std::unique_ptr<IEditCommand> make_split_note_cmd(
    const PipelineSession& session,
    StemKind               stem,
    int                    target_note_id,
    double                 split_time_sec,
    std::pair<int, int>*   out_split_ids = nullptr);

std::unique_ptr<IEditCommand> make_glue_notes_cmd(
    const PipelineSession& session,
    StemKind               stem,
    const std::set<int>&   note_ids,
    int*                   out_glued_id = nullptr);

std::unique_ptr<IEditCommand> make_edit_pitch_bends_cmd(
    const PipelineSession&                 session,
    StemKind                               stem,
    const std::vector<PitchBendPoint>&     new_bends,
    const std::string&                     label = "Edit Pitch Bend");

std::unique_ptr<IEditCommand> make_reset_track_edits_cmd(
    const PipelineSession& session,
    StemKind               stem);

} // namespace midifier
