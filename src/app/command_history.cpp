#include "app/command_history.hpp"
#include "core/beat_grid.hpp"

#include <utility>

namespace stem {

BeatGridTransitionCommand::BeatGridTransitionCommand(
    std::string       label,
    BeatSetupSnapshot before,
    BeatSetupSnapshot after)
    : label_(std::move(label)), before_(std::move(before)), after_(std::move(after)) {}

void BeatGridTransitionCommand::apply(StemSession& session) {
    session.source_beat_grid = after_.source_beat_grid;
    session.song_start_sec   = after_.song_start_sec;
    session.song_end_sec     = after_.song_end_sec;
    session.beat_grid        = slice_beat_grid(session.source_beat_grid, session.song_start_sec, session.song_end_sec, session.dynamic_tempo);
}

void BeatGridTransitionCommand::undo(StemSession& session) {
    session.source_beat_grid = before_.source_beat_grid;
    session.song_start_sec   = before_.song_start_sec;
    session.song_end_sec     = before_.song_end_sec;
    session.beat_grid        = slice_beat_grid(session.source_beat_grid, session.song_start_sec, session.song_end_sec, session.dynamic_tempo);
}

DuckRegionsCommand::DuckRegionsCommand(
    StemKind                stem,
    std::string             label,
    std::vector<DuckRegion> before,
    std::vector<DuckRegion> after)
    : stem_(stem), label_(std::move(label)), before_(std::move(before)), after_(std::move(after)) {}

void DuckRegionsCommand::apply(StemSession& session) {
    session.stem_duck_regions[static_cast<size_t>(stem_)] = after_;
}

void DuckRegionsCommand::undo(StemSession& session) {
    session.stem_duck_regions[static_cast<size_t>(stem_)] = before_;
}

HarmonyTransitionCommand::HarmonyTransitionCommand(
    std::string      label,
    HarmonicAnalysis before,
    HarmonicAnalysis after)
    : label_(std::move(label)), before_(std::move(before)), after_(std::move(after)) {}

void HarmonyTransitionCommand::apply(StemSession& session) {
    session.harmony = after_;
}

void HarmonyTransitionCommand::undo(StemSession& session) {
    session.harmony = before_;
}

PitchTrackTransitionCommand::PitchTrackTransitionCommand(
    StemKind       stem,
    std::string    label,
    StemPitchTrack before,
    StemPitchTrack after)
    : stem_(stem), label_(std::move(label)), before_(std::move(before)), after_(std::move(after)) {}

void PitchTrackTransitionCommand::apply(StemSession& session) {
    session.pitch_tracks[static_cast<size_t>(stem_)] = after_;
}

void PitchTrackTransitionCommand::undo(StemSession& session) {
    session.pitch_tracks[static_cast<size_t>(stem_)] = before_;
}

void CommandHistory::push_undo(std::unique_ptr<IEditCommand> cmd) {
    if (undo_stack_.size() >= max_depth_) {
        undo_stack_.erase(undo_stack_.begin());
    }
    undo_stack_.push_back(std::move(cmd));
}

void CommandHistory::execute(std::unique_ptr<IEditCommand> cmd, StemSession& session) {
    if (!cmd) return;
    cmd->apply(session);
    push_undo(std::move(cmd));
    redo_stack_.clear();
}

void CommandHistory::record_applied(std::unique_ptr<IEditCommand> cmd) {
    if (!cmd) return;
    push_undo(std::move(cmd));
    redo_stack_.clear();
}

std::string CommandHistory::undo_label() const {
    return undo_stack_.empty() ? std::string{} : undo_stack_.back()->description();
}

std::string CommandHistory::redo_label() const {
    return redo_stack_.empty() ? std::string{} : redo_stack_.back()->description();
}

bool CommandHistory::undo(StemSession& session) {
    if (undo_stack_.empty()) return false;
    auto cmd = std::move(undo_stack_.back());
    undo_stack_.pop_back();
    cmd->undo(session);
    redo_stack_.push_back(std::move(cmd));
    return true;
}

bool CommandHistory::redo(StemSession& session) {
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

} // namespace stem
