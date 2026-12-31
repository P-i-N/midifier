#include "core/youtube_dl.hpp"
#include "core/pipeline.hpp"

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <thread>
#include <vector>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#else
#include <cerrno>
#include <fcntl.h>
#include <poll.h>
#include <signal.h>
#include <sys/wait.h>
#include <unistd.h>
#endif

namespace stem {

namespace {

bool is_executable_file(const std::filesystem::path& p) {
    if (p.empty()) return false;
    std::error_code ec;
    if (!std::filesystem::is_regular_file(p, ec) || ec) return false;
#ifdef _WIN32
    return true;
#else
    return ::access(p.c_str(), X_OK) == 0;
#endif
}

std::vector<std::filesystem::path> candidate_search_dirs() {
    std::vector<std::filesystem::path> dirs;
    auto push_unique = [&](const std::filesystem::path& d) {
        if (d.empty()) return;
        for (const auto& ex : dirs) {
            if (ex == d) return;
        }
        dirs.push_back(d);
    };

    if (const char* path_env = std::getenv("PATH"); path_env && path_env[0]) {
#ifdef _WIN32
        constexpr char kSep = ';';
#else
        constexpr char kSep = ':';
#endif
        std::string s(path_env);
        size_t pos = 0;
        while (pos <= s.size()) {
            const size_t next = s.find(kSep, pos);
            const std::string part = (next == std::string::npos) ? s.substr(pos) : s.substr(pos, next - pos);
            if (!part.empty()) push_unique(std::filesystem::path(part));
            if (next == std::string::npos) break;
            pos = next + 1;
        }
    }

#ifdef _WIN32
    if (const char* userprof = std::getenv("USERPROFILE"); userprof && userprof[0]) {
        const std::filesystem::path h(userprof);
        push_unique(h / ".local" / "bin");
        push_unique(h / "scoop" / "shims");
    }
    if (const char* localapp = std::getenv("LOCALAPPDATA"); localapp && localapp[0]) {
        push_unique(std::filesystem::path(localapp) / "Microsoft" / "WinGet" / "Links");
    }
#else
    if (const char* home = std::getenv("HOME"); home && home[0]) {
        const std::filesystem::path h(home);
        push_unique(h / ".local" / "bin");
        push_unique(h / "bin");
    }
    push_unique("/usr/local/bin");
    push_unique("/usr/bin");
    push_unique("/opt/homebrew/bin");
#endif
    return dirs;
}

std::filesystem::path find_executable(const std::string& name) {
    const auto dirs = candidate_search_dirs();
    for (const auto& dir : dirs) {
#ifdef _WIN32
        const auto p_exe = dir / (name + ".exe");
        if (is_executable_file(p_exe)) return p_exe;
#endif
        const auto p = dir / name;
        if (is_executable_file(p)) return p;
    }
    return {};
}

std::string trim_copy(std::string s) {
    auto is_ws = [](unsigned char c) { return std::isspace(c) != 0; };
    while (!s.empty() && is_ws(static_cast<unsigned char>(s.front()))) s.erase(s.begin());
    while (!s.empty() && is_ws(static_cast<unsigned char>(s.back()))) s.pop_back();
    return s;
}

std::string to_lower_ascii(std::string s) {
    for (char& c : s) {
        c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    }
    return s;
}

bool parse_download_pct(const std::string& line, float& out_pct) {
    // Matches yt-dlp progress lines like "[download]  42.5% of   4.21MiB at  2.15MiB/s ETA 00:01"
    if (line.find("[download]") == std::string::npos) return false;
    const size_t pct_pos = line.find('%');
    if (pct_pos == std::string::npos || pct_pos == 0) return false;
    size_t start = pct_pos;
    while (start > 0) {
        const char ch = line[start - 1];
        if ((ch >= '0' && ch <= '9') || ch == '.') {
            --start;
        } else {
            break;
        }
    }
    if (start == pct_pos) return false;
    try {
        const float v = std::stof(line.substr(start, pct_pos - start));
        if (v >= 0.0f && v <= 100.0f) {
            out_pct = v;
            return true;
        }
    } catch (...) {
    }
    return false;
}

bool is_miniaudio_supported_ext(const std::filesystem::path& p) {
    const std::string ext = to_lower_ascii(p.extension().string());
    return ext == ".wav" || ext == ".flac" || ext == ".mp3";
}

bool is_distrobox_wrapper(const std::filesystem::path& p) {
    std::ifstream ifs(p, std::ios::binary);
    if (!ifs) return false;
    char hdr[320] = {};
    ifs.read(hdr, sizeof(hdr) - 1);
    const std::string s(hdr, static_cast<size_t>(ifs.gcount()));
    return s.find("# distrobox_binary") != std::string::npos ||
           s.find("distrobox-enter") != std::string::npos;
}

} // namespace

YtDlpStatus detect_yt_dlp(const std::filesystem::path& explicit_yt_dlp) {
    YtDlpStatus st;
    if (!explicit_yt_dlp.empty()) {
        if (is_executable_file(explicit_yt_dlp)) {
            st.yt_dlp_path = explicit_yt_dlp;
            st.available   = true;
        }
    } else {
        st.yt_dlp_path = find_executable("yt-dlp");
        st.available   = !st.yt_dlp_path.empty();
    }

    st.yt_dlp_in_container = st.available && is_distrobox_wrapper(st.yt_dlp_path);
    st.ffmpeg_path         = find_executable("ffmpeg");
    if (st.ffmpeg_path.empty()) {
        st.ffmpeg_path = find_executable("avconv");
    }
    // Distrobox-exported yt-dlp runs inside its container where ffmpeg typically lives independently of the host.
    st.has_ffmpeg = !st.ffmpeg_path.empty() || st.yt_dlp_in_container;
    return st;
}

std::string normalize_youtube_url(const std::string& raw_input, std::string* error_out) {
    auto fail = [&](const std::string& msg) -> std::string {
        if (error_out) *error_out = msg;
        return {};
    };

    if (raw_input.empty()) {
        return fail("Please enter or paste a YouTube link.");
    }

    // Extract the most URL-like token if the user pasted multi-line share text (e.g. "Title\nhttps://youtu.be/...")
    std::string candidate;
    std::istringstream iss(raw_input);
    std::string tok;
    std::vector<std::string> tokens;
    while (iss >> tok) {
        while (!tok.empty() && (tok.front() == '"' || tok.front() == '\'' || tok.front() == '<' || tok.front() == '(')) {
            tok.erase(tok.begin());
        }
        while (!tok.empty() && (tok.back() == '"' || tok.back() == '\'' || tok.back() == '>' || tok.back() == ')' || tok.back() == ',')) {
            tok.pop_back();
        }
        if (!tok.empty()) tokens.push_back(tok);
    }
    if (tokens.empty()) {
        return fail("Please enter or paste a YouTube link.");
    }

    for (const auto& t : tokens) {
        const std::string tl = to_lower_ascii(t);
        if (tl.rfind("https://", 0) == 0 || tl.rfind("http://", 0) == 0 ||
            tl.find("youtube.com/") != std::string::npos || tl.find("youtu.be/") != std::string::npos) {
            candidate = t;
            break;
        }
    }
    if (candidate.empty()) {
        candidate = tokens.front();
    }

    candidate = trim_copy(candidate);
    if (candidate.empty()) {
        return fail("Please enter or paste a YouTube link.");
    }
    if (candidate.front() == '-') {
        return fail("Invalid URL: link cannot start with '-'.");
    }
    for (unsigned char c : candidate) {
        if (c < 0x20 || c == 0x7F || std::isspace(c)) {
            return fail("Invalid URL: link contains whitespace or control characters.");
        }
    }

    const std::string lower = to_lower_ascii(candidate);
    if (lower.rfind("http://", 0) != 0 && lower.rfind("https://", 0) != 0) {
        // Reject explicit non-http schemes like file://, javascript:, data:, etc.
        const size_t colon = lower.find(':');
        const size_t slash = lower.find('/');
        if (colon != std::string::npos && (slash == std::string::npos || colon < slash)) {
            return fail("Only http:// and https:// YouTube links are supported.");
        }
        if (lower.rfind("www.youtube.com/", 0) == 0 ||
            lower.rfind("youtube.com/", 0) == 0 ||
            lower.rfind("m.youtube.com/", 0) == 0 ||
            lower.rfind("music.youtube.com/", 0) == 0 ||
            lower.rfind("youtu.be/", 0) == 0) {
            candidate = "https://" + candidate;
        } else {
            return fail("Please enter a valid YouTube link (e.g. https://youtu.be/... or https://www.youtube.com/watch?v=...).");
        }
    }

    // Verify non-empty host containing a dot
    const size_t scheme_end = candidate.find("://");
    if (scheme_end == std::string::npos) {
        return fail("Please enter a valid URL starting with https://.");
    }
    const size_t host_start = scheme_end + 3;
    const size_t host_end   = candidate.find_first_of("/?#", host_start);
    const std::string host  = (host_end == std::string::npos)
                                  ? candidate.substr(host_start)
                                  : candidate.substr(host_start, host_end - host_start);
    if (host.empty() || host.find('.') == std::string::npos) {
        return fail("URL is missing a valid domain name (e.g. youtube.com or youtu.be).");
    }
    if (error_out) error_out->clear();
    return candidate;
}

std::string yt_dlp_install_help_text() {
    return "YouTube Download is disabled because 'yt-dlp' was not found.\n\n"
           "How to enable:\n"
           "  SteamOS / Linux (no root):  download yt-dlp into ~/.local/bin/yt-dlp (chmod +x)\n"
           "                              or run: pipx install yt-dlp\n"
           "  Arch / Manjaro:             sudo pacman -S yt-dlp ffmpeg\n"
           "  Ubuntu / Debian:            sudo apt install yt-dlp ffmpeg\n"
           "  macOS:                      brew install yt-dlp ffmpeg\n\n"
           "Note: 'ffmpeg' is also recommended to convert YouTube audio to lossless FLAC.\n"
           "Stem automatically detects yt-dlp once installed.";
}

std::filesystem::path download_youtube_audio(
    const std::string&                                       raw_url,
    const std::filesystem::path&                             output_dir,
    const YtDlpStatus&                                       tool_status,
    const std::atomic<bool>*                                 cancel_flag,
    const std::function<void(const YouTubeDownloadProgress&)>& progress_cb) {
    if (!tool_status.available || tool_status.yt_dlp_path.empty()) {
        throw std::runtime_error("yt-dlp is not available. Please install yt-dlp (and ffmpeg) on PATH or ~/.local/bin.");
    }
    std::string url_err;
    const std::string url = normalize_youtube_url(raw_url, &url_err);
    if (url.empty()) {
        throw std::runtime_error(url_err.empty() ? "Invalid YouTube URL." : url_err);
    }
    if (cancel_flag && cancel_flag->load(std::memory_order_acquire)) {
        throw PipelineCancelledException();
    }

    std::error_code ec;
    std::filesystem::create_directories(output_dir, ec);
    if (ec) {
        throw std::runtime_error("Failed to create YouTube download folder: " + output_dir.string() + " (" + ec.message() + ")");
    }

    if (progress_cb) {
        progress_cb({0.02f, "Starting yt-dlp", "Connecting to YouTube..."});
    }

    const std::string out_template = (output_dir / "%(title).100B [%(id)s].%(ext)s").string();

    std::vector<std::string> args;
    args.push_back(tool_status.yt_dlp_path.string());
    args.push_back("--no-playlist");
    args.push_back("--no-simulate");
    args.push_back("--newline");
    args.push_back("--no-colors");
    args.push_back("--no-part");
    args.push_back("--force-overwrites");
    args.push_back("--windows-filenames");
    if (tool_status.yt_dlp_in_container) {
        // Container-exported yt-dlp resolves its own ffmpeg inside the container (do not pass host --ffmpeg-location)
        args.push_back("-x");
        args.push_back("--audio-format");
        args.push_back("flac");
        args.push_back("--audio-quality");
        args.push_back("0");
    } else if (tool_status.has_ffmpeg && !tool_status.ffmpeg_path.empty()) {
        args.push_back("--ffmpeg-location");
        args.push_back(tool_status.ffmpeg_path.parent_path().string());
        args.push_back("-x");
        args.push_back("--audio-format");
        args.push_back("flac");
        args.push_back("--audio-quality");
        args.push_back("0");
    } else {
        args.push_back("-f");
        args.push_back("bestaudio[ext=mp3]/bestaudio[ext=flac]/bestaudio[ext=wav]/bestaudio");
    }
    args.push_back("-o");
    args.push_back(out_template);
    args.push_back("--print");
    args.push_back("after_move:STEM_FILE:%(filepath)s");
    args.push_back("--");
    args.push_back(url);

    std::string pending_buf;
    std::string final_file_str;
    std::string last_error_line;
    std::string last_nonempty_line;
    bool cancelled = false;
    float cur_frac = 0.03f;

    auto handle_line = [&](std::string line) {
        while (!line.empty() && (line.back() == '\r' || line.back() == '\n')) line.pop_back();
        const std::string trimmed = trim_copy(line);
        if (trimmed.empty()) return;

        static constexpr const char* kMarker = "STEM_FILE:";
        if (trimmed.rfind(kMarker, 0) == 0) {
            final_file_str = trim_copy(trimmed.substr(std::strlen(kMarker)));
            return;
        }

        last_nonempty_line = trimmed;
        if (trimmed.rfind("ERROR:", 0) == 0) {
            last_error_line = trimmed;
        }

        if (!progress_cb) return;

        float pct = 0.0f;
        if (parse_download_pct(trimmed, pct)) {
            cur_frac = std::max(cur_frac, 0.06f + 0.74f * (pct / 100.0f));
            progress_cb({cur_frac, "Downloading Audio", trimmed});
        } else if (trimmed.find("[ExtractAudio]") != std::string::npos ||
                   trimmed.find("[Fixup") != std::string::npos) {
            cur_frac = std::max(cur_frac, 0.85f);
            progress_cb({cur_frac, "Extracting Audio", "Converting audio to lossless FLAC..."});
        } else if (trimmed.find("[youtube]") != std::string::npos ||
                   trimmed.find("[info]") != std::string::npos) {
            cur_frac = std::max(cur_frac, 0.05f);
            progress_cb({cur_frac, "Fetching Video Info", trimmed});
        } else if (trimmed.find("Destination:") != std::string::npos) {
            cur_frac = std::max(cur_frac, 0.08f);
            progress_cb({cur_frac, "Downloading Audio", trimmed});
        }
    };

    int exit_code = -1;

#ifdef _WIN32
    auto quote_win = [](const std::string& arg) -> std::string {
        if (arg.empty()) return "\"\"";
        if (arg.find_first_of(" \t\n\v\"") == std::string::npos) return arg;
        std::string out = "\"";
        size_t bs = 0;
        for (char c : arg) {
            if (c == '\\') ++bs;
            else if (c == '"') { out.append(bs * 2 + 1, '\\'); out.push_back('"'); bs = 0; }
            else { out.append(bs, '\\'); out.push_back(c); bs = 0; }
        }
        out.append(bs * 2, '\\');
        out.push_back('"');
        return out;
    };
    std::string cmdline;
    for (size_t i = 0; i < args.size(); ++i) {
        if (i > 0) cmdline.push_back(' ');
        cmdline += quote_win(args[i]);
    }
    std::vector<char> cmd_buf(cmdline.begin(), cmdline.end());
    cmd_buf.push_back('\0');

    SECURITY_ATTRIBUTES sa{};
    sa.nLength        = sizeof(sa);
    sa.bInheritHandle = TRUE;
    HANDLE h_read = nullptr, h_write = nullptr;
    if (!CreatePipe(&h_read, &h_write, &sa, 0)) {
        throw std::runtime_error("Failed to create pipe for yt-dlp.");
    }
    SetHandleInformation(h_read, HANDLE_FLAG_INHERIT, 0);

    STARTUPINFOA si{};
    si.cb         = sizeof(si);
    si.dwFlags    = STARTF_USESTDHANDLES;
    si.hStdOutput = h_write;
    si.hStdError  = h_write;
    si.hStdInput  = GetStdHandle(STD_INPUT_HANDLE);

    PROCESS_INFORMATION pi{};
    const BOOL ok = CreateProcessA(
        tool_status.yt_dlp_path.string().c_str(), cmd_buf.data(), nullptr, nullptr, TRUE,
        CREATE_NO_WINDOW | CREATE_NEW_PROCESS_GROUP, nullptr, nullptr, &si, &pi);
    CloseHandle(h_write);
    if (!ok) {
        CloseHandle(h_read);
        throw std::runtime_error("Failed to launch yt-dlp (Win32 error " + std::to_string(GetLastError()) + ")");
    }

    char chunk[1024];
    auto feed_chunk = [&](const char* data, DWORD n) {
        pending_buf.append(data, static_cast<size_t>(n));
        size_t nl = 0;
        while ((nl = pending_buf.find('\n')) != std::string::npos) {
            handle_line(pending_buf.substr(0, nl));
            pending_buf.erase(0, nl + 1);
        }
    };

    for (;;) {
        if (cancel_flag && cancel_flag->load(std::memory_order_acquire)) {
            cancelled = true;
            TerminateProcess(pi.hProcess, 1);
            WaitForSingleObject(pi.hProcess, 2000);
            break;
        }
        DWORD avail = 0;
        if (PeekNamedPipe(h_read, nullptr, 0, nullptr, &avail, nullptr) && avail > 0) {
            DWORD got = 0;
            const DWORD want = std::min<DWORD>(avail, static_cast<DWORD>(sizeof(chunk)));
            if (ReadFile(h_read, chunk, want, &got, nullptr) && got > 0) {
                feed_chunk(chunk, got);
                continue;
            }
        }
        if (WaitForSingleObject(pi.hProcess, 40) == WAIT_OBJECT_0) {
            while (PeekNamedPipe(h_read, nullptr, 0, nullptr, &avail, nullptr) && avail > 0) {
                DWORD got = 0;
                const DWORD want = std::min<DWORD>(avail, static_cast<DWORD>(sizeof(chunk)));
                if (ReadFile(h_read, chunk, want, &got, nullptr) && got > 0) {
                    feed_chunk(chunk, got);
                } else {
                    break;
                }
            }
            break;
        }
    }
    if (!pending_buf.empty() && !cancelled) handle_line(pending_buf);
    DWORD win_ec = 1;
    if (GetExitCodeProcess(pi.hProcess, &win_ec)) exit_code = static_cast<int>(win_ec);
    CloseHandle(h_read);
    CloseHandle(pi.hThread);
    CloseHandle(pi.hProcess);
    if (cancelled) throw PipelineCancelledException();
#else
    int pipefd[2] = {-1, -1};
    if (::pipe(pipefd) != 0) {
        throw std::runtime_error(std::string("Failed to create pipe for yt-dlp: ") + std::strerror(errno));
    }

    const pid_t pid = ::fork();
    if (pid < 0) {
        ::close(pipefd[0]);
        ::close(pipefd[1]);
        throw std::runtime_error(std::string("Failed to launch yt-dlp: ") + std::strerror(errno));
    }

    if (pid == 0) {
        // Child process: isolate process group so cancellation stops both yt-dlp and any spawned ffmpeg child.
        ::setpgid(0, 0);
        ::close(pipefd[0]);
        ::dup2(pipefd[1], STDOUT_FILENO);
        ::dup2(pipefd[1], STDERR_FILENO);
        ::close(pipefd[1]);

        // Redirect stdin from /dev/null so yt-dlp never blocks waiting for interactive input.
        const int devnull = ::open("/dev/null", O_RDONLY);
        if (devnull >= 0) {
            ::dup2(devnull, STDIN_FILENO);
            ::close(devnull);
        }

        std::vector<char*> argv;
        argv.reserve(args.size() + 1);
        for (auto& a : args) argv.push_back(a.data());
        argv.push_back(nullptr);

        ::execv(tool_status.yt_dlp_path.c_str(), argv.data());
        _exit(127);
    }

    // Parent process
    ::close(pipefd[1]);
    ::setpgid(pid, pid); // Best-effort race guard

    const int flags = ::fcntl(pipefd[0], F_GETFL, 0);
    if (flags >= 0) ::fcntl(pipefd[0], F_SETFL, flags | O_NONBLOCK);

    bool pipe_eof = false;
    char chunk[1024];
    while (!pipe_eof) {
        if (cancel_flag && cancel_flag->load(std::memory_order_acquire)) {
            cancelled = true;
            break;
        }
        struct pollfd pfd{};
        pfd.fd     = pipefd[0];
        pfd.events = POLLIN | POLLHUP | POLLERR;
        const int pr = ::poll(&pfd, 1, 50);
        if (pr < 0) {
            if (errno == EINTR) continue;
            break;
        }
        if (pr == 0) continue;

        while (true) {
            const ssize_t n = ::read(pipefd[0], chunk, sizeof(chunk));
            if (n > 0) {
                pending_buf.append(chunk, static_cast<size_t>(n));
                size_t nl = 0;
                while ((nl = pending_buf.find('\n')) != std::string::npos) {
                    handle_line(pending_buf.substr(0, nl));
                    pending_buf.erase(0, nl + 1);
                }
            } else if (n == 0) {
                pipe_eof = true;
                break;
            } else {
                if (errno == EAGAIN || errno == EWOULDBLOCK) break;
                if (errno == EINTR) continue;
                pipe_eof = true;
                break;
            }
        }
    }

    if (!pending_buf.empty() && !cancelled) {
        handle_line(pending_buf);
    }
    ::close(pipefd[0]);

    int wstatus = 0;
    if (cancelled) {
        ::kill(-pid, SIGTERM);
        bool reaped = false;
        for (int i = 0; i < 15; ++i) {
            if (::waitpid(pid, &wstatus, WNOHANG) == pid) {
                reaped = true;
                break;
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(20));
        }
        if (!reaped) {
            ::kill(-pid, SIGKILL);
            ::waitpid(pid, &wstatus, 0);
        }
        throw PipelineCancelledException();
    }

    while (::waitpid(pid, &wstatus, 0) < 0) {
        if (errno != EINTR) break;
    }

    exit_code = WIFEXITED(wstatus) ? WEXITSTATUS(wstatus) : -1;
#endif

    if (exit_code != 0) {
        const std::string detail = !last_error_line.empty() ? last_error_line : last_nonempty_line;
        throw std::runtime_error(detail.empty()
                                     ? ("yt-dlp exited with code " + std::to_string(exit_code))
                                     : ("YouTube download failed: " + detail));
    }

    if (final_file_str.empty()) {
        throw std::runtime_error("yt-dlp completed without reporting an output audio file.");
    }
    const std::filesystem::path final_path(final_file_str);
    if (!std::filesystem::is_regular_file(final_path, ec) || ec) {
        throw std::runtime_error("Downloaded audio file not found on disk: " + final_path.string());
    }
    if (!is_miniaudio_supported_ext(final_path)) {
        throw std::runtime_error("Downloaded audio format '" + final_path.extension().string() +
                                 "' requires ffmpeg to convert to FLAC/WAV. Please install ffmpeg.");
    }

    if (progress_cb) {
        progress_cb({1.0f, "Download Complete", final_path.filename().string()});
    }
    return final_path;
}

} // namespace stem
