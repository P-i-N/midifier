#pragma once

#include <atomic>
#include <filesystem>
#include <functional>
#include <string>

namespace stem {

struct YtDlpStatus {
    bool                  available           = false;
    bool                  has_ffmpeg          = false;
    bool                  yt_dlp_in_container = false; // true for distrobox-exported wrapper (uses container's ffmpeg)
    std::filesystem::path yt_dlp_path;
    std::filesystem::path ffmpeg_path;
};

struct YouTubeDownloadProgress {
    float       fraction = 0.0f; // 0..1 within download+extract phase
    std::string stage;           // Short stage headline
    std::string detail;          // Live status detail line
};

// Locate yt-dlp (and optional ffmpeg) on PATH and common user/system bin directories.
YtDlpStatus detect_yt_dlp(const std::filesystem::path& explicit_yt_dlp = {});

// Sanitize & validate a user-entered or clipboard-pasted URL for yt-dlp.
// Trims whitespace/quotes, extracts an http(s) URL from multi-line share text, adds https:// for bare
// youtube.com / youtu.be links, and rejects flag injection ('-...') or non-http(s) schemes.
// Returns empty string (and fills error_out) if invalid.
std::string normalize_youtube_url(const std::string& raw_input, std::string* error_out = nullptr);

// Multi-line help tooltip text shown when yt-dlp is not available on the system.
std::string yt_dlp_install_help_text();

// Download audio from `raw_url` into `output_dir` using `yt-dlp` (converting to FLAC when ffmpeg is available).
// Throws PipelineCancelledException if `cancel_flag` is signaled, or std::runtime_error on failure.
std::filesystem::path download_youtube_audio(
    const std::string&                                       raw_url,
    const std::filesystem::path&                             output_dir,
    const YtDlpStatus&                                       tool_status,
    const std::atomic<bool>*                                 cancel_flag = nullptr,
    const std::function<void(const YouTubeDownloadProgress&)>& progress_cb = nullptr);

} // namespace stem
