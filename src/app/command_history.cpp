#include "app/command_history.hpp"
#include "core/postprocess.hpp"

#include <algorithm>
#include <cmath>

namespace midifier {

namespace {

const NoteEvent* find_resolved_note(const PipelineSession& session, StemKind stem, int raw_id) {
    const auto idx = static_cast<size_t>(stem);
    if (idx < session.tracks.size()) {
        for (const auto& n : session.tracks[idx].notes) {
            if (n.raw_note_id == raw_id) return &n;
        }
    }
    const auto it = session.overlays[idx].locked_notes.find(raw_id);
    if (it != session.overlays[idx].locked_notes.end()) {
        return &it->second;
    }
    return nullptr;
}

} // namespace

OverlayTransitionCommand::OverlayTransitionCommand(
    StemKind        stem,
    std::string     label,
    UserEditOverlay before,
    UserEditOverlay after)
    : stem_(stem), label_(std::move(label)), before_(std::move(before)), after_(std::move(after)) {}

void OverlayTransitionCommand::apply(PipelineSession& session) {
    session.overlays[static_cast<size_t>(stem_)] = after_;
    session.recompute_tracks();
}

void OverlayTransitionCommand::undo(PipelineSession& session) {
    session.overlays[static_cast<size_t>(stem_)] = before_;
    session.recompute_tracks();
}

BeatGridTransitionCommand::BeatGridTransitionCommand(
    std::string       label,
    BeatSetupSnapshot before,
    BeatSetupSnapshot after)
    : label_(std::move(label)), before_(std::move(before)), after_(std::move(after)) {}

void BeatGridTransitionCommand::apply(PipelineSession& session) {
    session.source_beat_grid = after_.source_beat_grid;
    session.song_start_sec   = after_.song_start_sec;
    session.song_end_sec     = after_.song_end_sec;
    session.beat_grid =
        slice_beat_grid(session.source_beat_grid, session.song_start_sec, session.song_end_sec, session.dynamic_tempo);
    if (session.workflow_stage == WorkflowStage::Transcribed) {
        session.recompute_tracks();
    }
}

void BeatGridTransitionCommand::undo(PipelineSession& session) {
    session.source_beat_grid = before_.source_beat_grid;
    session.song_start_sec   = before_.song_start_sec;
    session.song_end_sec     = before_.song_end_sec;
    session.beat_grid =
        slice_beat_grid(session.source_beat_grid, session.song_start_sec, session.song_end_sec, session.dynamic_tempo);
    if (session.workflow_stage == WorkflowStage::Transcribed) {
        session.recompute_tracks();
    }
}

void CommandHistory::push_undo(std::unique_ptr<IEditCommand> cmd) {
    if (!cmd) return;
    if (undo_stack_.size() >= max_depth_) {
        undo_stack_.erase(undo_stack_.begin());
    }
    undo_stack_.push_back(std::move(cmd));
    redo_stack_.clear();
}

void CommandHistory::execute(std::unique_ptr<IEditCommand> cmd, PipelineSession& session) {
    if (!cmd) return;
    cmd->apply(session);
    push_undo(std::move(cmd));
}

void CommandHistory::record_applied(std::unique_ptr<IEditCommand> cmd) {
    push_undo(std::move(cmd));
}

std::string CommandHistory::undo_label() const {
    return undo_stack_.empty() ? std::string{} : undo_stack_.back()->description();
}

std::string CommandHistory::redo_label() const {
    return redo_stack_.empty() ? std::string{} : redo_stack_.back()->description();
}

bool CommandHistory::undo(PipelineSession& session) {
    if (undo_stack_.empty()) return false;
    auto cmd = std::move(undo_stack_.back());
    undo_stack_.pop_back();
    cmd->undo(session);
    redo_stack_.push_back(std::move(cmd));
    return true;
}

bool CommandHistory::redo(PipelineSession& session) {
    if (redo_stack_.empty()) return false;
    auto cmd = std::move(redo_stack_.back());
    redo_stack_.pop_back();
    cmd->apply(session);
    undo_stack_.push_back(std::move(cmd));
    return true;
}

void CommandHistory::clear() {
    undo_stack_.clear();
    redo_stack_.clear();
}

std::unique_ptr<IEditCommand> make_draw_note_cmd(
    const PipelineSession& session,
    StemKind               stem,
    int                    pitch,
    double                 onset_sec,
    double                 offset_sec,
    int                    velocity,
    int*                   out_created_id) {
    const auto idx       = static_cast<size_t>(stem);
    UserEditOverlay prev = session.overlays[idx];
    UserEditOverlay next = prev;
    const double t0      = std::max(0.0, onset_sec);
    const double t1      = std::max(t0 + 0.02, offset_sec);
    const NoteEvent created = next.add_drawn_note(
        std::clamp(pitch, 0, 127), t0, t1, std::clamp(velocity, 1, 127));
    if (out_created_id) *out_created_id = created.raw_note_id;
    return std::make_unique<OverlayTransitionCommand>(stem, "Draw Note", std::move(prev), std::move(next));
}

std::unique_ptr<IEditCommand> make_delete_notes_cmd(
    const PipelineSession& session,
    StemKind               stem,
    const std::set<int>&   note_ids) {
    if (note_ids.empty()) return nullptr;
    const auto idx       = static_cast<size_t>(stem);
    UserEditOverlay prev = session.overlays[idx];
    UserEditOverlay next = prev;
    for (int id : note_ids) {
        next.delete_note(id);
    }
    const std::string lbl = note_ids.size() == 1 ? "Delete Note" : "Delete Notes";
    return std::make_unique<OverlayTransitionCommand>(stem, lbl, std::move(prev), std::move(next));
}

std::unique_ptr<IEditCommand> make_edit_velocity_cmd(
    const PipelineSession&    session,
    StemKind                  stem,
    const std::map<int, int>& note_velocities) {
    if (note_velocities.empty()) return nullptr;
    const auto idx       = static_cast<size_t>(stem);
    UserEditOverlay prev = session.overlays[idx];
    UserEditOverlay next = prev;
    bool changed         = false;
    for (const auto& [id, vel] : note_velocities) {
        const NoteEvent* cur = find_resolved_note(session, stem, id);
        if (!cur) continue;
        NoteEvent mod = *cur;
        mod.velocity  = std::clamp(vel, 1, 127);
        next.modify_note(mod);
        changed = true;
    }
    if (!changed) return nullptr;
    return std::make_unique<OverlayTransitionCommand>(stem, "Edit Velocity", std::move(prev), std::move(next));
}

std::unique_ptr<IEditCommand> make_split_note_cmd(
    const PipelineSession& session,
    StemKind               stem,
    int                    target_note_id,
    double                 split_time_sec,
    std::pair<int, int>*   out_split_ids) {
    const NoteEvent* cur = find_resolved_note(session, stem, target_note_id);
    if (!cur) return nullptr;
    if (split_time_sec <= cur->onset_sec + 0.015 || split_time_sec >= cur->offset_sec - 0.015) {
        return nullptr;
    }

    const auto idx       = static_cast<size_t>(stem);
    UserEditOverlay prev = session.overlays[idx];
    UserEditOverlay next = prev;

    NoteEvent left   = *cur;
    left.offset_sec  = split_time_sec;
    next.modify_note(left);

    const NoteEvent right = next.add_drawn_note(cur->pitch, split_time_sec, cur->offset_sec, cur->velocity);
    if (out_split_ids) *out_split_ids = {left.raw_note_id, right.raw_note_id};
    return std::make_unique<OverlayTransitionCommand>(stem, "Split Note", std::move(prev), std::move(next));
}

std::unique_ptr<IEditCommand> make_glue_notes_cmd(
    const PipelineSession& session,
    StemKind               stem,
    const std::set<int>&   note_ids,
    int*                   out_glued_id) {
    if (note_ids.size() < 2) return nullptr;
    std::vector<NoteEvent> found;
    for (int id : note_ids) {
        const NoteEvent* cur = find_resolved_note(session, stem, id);
        if (cur) found.push_back(*cur);
    }
    if (found.size() < 2) return nullptr;

    std::sort(found.begin(), found.end(), [](const NoteEvent& a, const NoteEvent& b) {
        return a.onset_sec < b.onset_sec;
    });

    const auto idx       = static_cast<size_t>(stem);
    UserEditOverlay prev = session.overlays[idx];
    UserEditOverlay next = prev;

    NoteEvent merged  = found.front();
    double max_offset = merged.offset_sec;
    int max_vel       = merged.velocity;
    for (size_t i = 1; i < found.size(); ++i) {
        max_offset = std::max(max_offset, found[i].offset_sec);
        max_vel    = std::max(max_vel, found[i].velocity);
        next.delete_note(found[i].raw_note_id);
    }
    merged.offset_sec = max_offset;
    merged.velocity   = max_vel;
    next.modify_note(merged);
    if (out_glued_id) *out_glued_id = merged.raw_note_id;
    return std::make_unique<OverlayTransitionCommand>(stem, "Glue Notes", std::move(prev), std::move(next));
}

std::unique_ptr<IEditCommand> make_edit_pitch_bends_cmd(
    const PipelineSession&             session,
    StemKind                           stem,
    const std::vector<PitchBendPoint>& new_bends,
    const std::string&                 label) {
    const auto idx       = static_cast<size_t>(stem);
    UserEditOverlay prev = session.overlays[idx];
    UserEditOverlay next = prev;
    next.pitch_bends_override = new_bends;
    return std::make_unique<OverlayTransitionCommand>(stem, label, std::move(prev), std::move(next));
}

std::unique_ptr<IEditCommand> make_reset_track_edits_cmd(
    const PipelineSession& session,
    StemKind               stem) {
    const auto idx       = static_cast<size_t>(stem);
    UserEditOverlay prev = session.overlays[idx];
    if (prev.empty()) return nullptr;
    UserEditOverlay next;
    return std::make_unique<OverlayTransitionCommand>(stem, "Reset Manual Edits", std::move(prev), std::move(next));
}

} // namespace midifier
