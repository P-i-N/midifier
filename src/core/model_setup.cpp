#include "core/model_setup.hpp"
#include "core/pipeline.hpp"
#include "core/project.hpp"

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
#include <limits.h>
#include <poll.h>
#include <signal.h>
#include <sys/wait.h>
#include <unistd.h>
#ifdef __APPLE__
#include <mach-o/dyld.h>
#endif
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

bool is_writable_dir(const std::filesystem::path& dir) {
    if (dir.empty()) return false;
    std::error_code ec;
    if (!std::filesystem::is_directory(dir, ec) || ec) return false;
#ifdef _WIN32
    return true;
#else
    return ::access(dir.c_str(), W_OK) == 0;
#endif
}

std::string trim_copy(std::string s) {
    auto is_ws = [](unsigned char c) { return std::isspace(c) != 0; };
    while (!s.empty() && is_ws(static_cast<unsigned char>(s.front()))) s.erase(s.begin());
    while (!s.empty() && is_ws(static_cast<unsigned char>(s.back()))) s.pop_back();
    return s;
}

std::vector<std::filesystem::path> candidate_bin_dirs() {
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
        push_unique(h / ".cargo" / "bin");
        push_unique(h / "scoop" / "shims");
    }
    if (const char* localapp = std::getenv("LOCALAPPDATA"); localapp && localapp[0]) {
        const std::filesystem::path la(localapp);
        push_unique(la / "Microsoft" / "WinGet" / "Links");
    }
#else
    if (const char* home = std::getenv("HOME"); home && home[0]) {
        const std::filesystem::path h(home);
        push_unique(h / ".local" / "bin");
        push_unique(h / ".cargo" / "bin");
        push_unique(h / "bin");
    }
    push_unique("/usr/local/bin");
    push_unique("/usr/bin");
    push_unique("/opt/homebrew/bin");
#endif
    return dirs;
}

std::vector<std::filesystem::path> find_all_executables(const std::vector<std::string>& names) {
    std::vector<std::filesystem::path> out;
    auto push_unique = [&](const std::filesystem::path& p) {
        std::error_code ec;
        auto canon = std::filesystem::weakly_canonical(p, ec);
        if (ec) canon = p;
        for (const auto& ex : out) {
            std::error_code ec2;
            auto exc = std::filesystem::weakly_canonical(ex, ec2);
            if (ec2) exc = ex;
            if (exc == canon) return;
        }
        out.push_back(p);
    };

    const auto dirs = candidate_bin_dirs();
    for (const auto& name : names) {
        for (const auto& dir : dirs) {
#ifdef _WIN32
            const auto p_exe = dir / (name + ".exe");
            if (is_executable_file(p_exe)) push_unique(p_exe);
#endif
            const auto p = dir / name;
            if (is_executable_file(p)) push_unique(p);
        }
    }
    return out;
}

struct ProbeResult {
    int         exit_code = -1;
    std::string output;
};

#ifdef _WIN32
std::string quote_win_arg(const std::string& arg) {
    if (arg.empty()) return "\"\"";
    if (arg.find_first_of(" \t\n\v\"") == std::string::npos) return arg;
    std::string out = "\"";
    size_t backslashes = 0;
    for (char c : arg) {
        if (c == '\\') {
            ++backslashes;
        } else if (c == '"') {
            out.append(backslashes * 2 + 1, '\\');
            out.push_back('"');
            backslashes = 0;
        } else {
            out.append(backslashes, '\\');
            out.push_back(c);
            backslashes = 0;
        }
    }
    out.append(backslashes * 2, '\\');
    out.push_back('"');
    return out;
}

std::string build_win_cmdline(const std::vector<std::string>& argv) {
    std::string cmd;
    for (size_t i = 0; i < argv.size(); ++i) {
        if (i > 0) cmd.push_back(' ');
        cmd += quote_win_arg(argv[i]);
    }
    return cmd;
}

ProbeResult run_quick_probe(const std::vector<std::string>& argv, int timeout_ms = 4000) {
    ProbeResult res;
    if (argv.empty()) return res;

    SECURITY_ATTRIBUTES sa{};
    sa.nLength        = sizeof(sa);
    sa.bInheritHandle = TRUE;
    HANDLE h_read = nullptr, h_write = nullptr;
    if (!CreatePipe(&h_read, &h_write, &sa, 0)) return res;
    SetHandleInformation(h_read, HANDLE_FLAG_INHERIT, 0);

    STARTUPINFOA si{};
    si.cb         = sizeof(si);
    si.dwFlags    = STARTF_USESTDHANDLES;
    si.hStdOutput = h_write;
    si.hStdError  = h_write;
    si.hStdInput  = GetStdHandle(STD_INPUT_HANDLE);

    std::string cmdline = build_win_cmdline(argv);
    std::vector<char> cmd_buf(cmdline.begin(), cmdline.end());
    cmd_buf.push_back('\0');

    PROCESS_INFORMATION pi{};
    const BOOL ok = CreateProcessA(
        argv[0].c_str(), cmd_buf.data(), nullptr, nullptr, TRUE,
        CREATE_NO_WINDOW, nullptr, nullptr, &si, &pi);
    CloseHandle(h_write);
    if (!ok) {
        CloseHandle(h_read);
        return res;
    }

    const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(timeout_ms);
    char buf[1024];
    for (;;) {
        DWORD avail = 0;
        if (PeekNamedPipe(h_read, nullptr, 0, nullptr, &avail, nullptr) && avail > 0) {
            DWORD got = 0;
            const DWORD want = std::min<DWORD>(avail, static_cast<DWORD>(sizeof(buf)));
            if (ReadFile(h_read, buf, want, &got, nullptr) && got > 0) {
                if (res.output.size() < 4096) res.output.append(buf, static_cast<size_t>(got));
                continue;
            }
        }
        if (WaitForSingleObject(pi.hProcess, 15) == WAIT_OBJECT_0) {
            while (PeekNamedPipe(h_read, nullptr, 0, nullptr, &avail, nullptr) && avail > 0) {
                DWORD got = 0;
                const DWORD want = std::min<DWORD>(avail, static_cast<DWORD>(sizeof(buf)));
                if (ReadFile(h_read, buf, want, &got, nullptr) && got > 0) {
                    if (res.output.size() < 4096) res.output.append(buf, static_cast<size_t>(got));
                } else {
                    break;
                }
            }
            break;
        }
        if (std::chrono::steady_clock::now() >= deadline) {
            TerminateProcess(pi.hProcess, 1);
            WaitForSingleObject(pi.hProcess, 500);
            break;
        }
    }

    DWORD ec_win = 1;
    if (GetExitCodeProcess(pi.hProcess, &ec_win) && ec_win != STILL_ACTIVE) {
        res.exit_code = static_cast<int>(ec_win);
    }
    CloseHandle(h_read);
    CloseHandle(pi.hThread);
    CloseHandle(pi.hProcess);
    return res;
}
#else
ProbeResult run_quick_probe(const std::vector<std::string>& argv, int timeout_ms = 4000) {
    ProbeResult res;
    if (argv.empty()) return res;

    int pipefd[2] = {-1, -1};
    if (::pipe(pipefd) != 0) return res;

    const pid_t pid = ::fork();
    if (pid < 0) {
        ::close(pipefd[0]);
        ::close(pipefd[1]);
        return res;
    }
    if (pid == 0) {
        ::dup2(pipefd[1], STDOUT_FILENO);
        ::dup2(pipefd[1], STDERR_FILENO);
        ::close(pipefd[0]);
        ::close(pipefd[1]);
        std::vector<char*> c_argv;
        c_argv.reserve(argv.size() + 1);
        for (const auto& a : argv) c_argv.push_back(const_cast<char*>(a.c_str()));
        c_argv.push_back(nullptr);
        ::execv(argv[0].c_str(), c_argv.data());
        ::_exit(127);
    }

    ::close(pipefd[1]);
    const int flags = ::fcntl(pipefd[0], F_GETFL, 0);
    if (flags >= 0) ::fcntl(pipefd[0], F_SETFL, flags | O_NONBLOCK);

    const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(timeout_ms);
    char buf[1024];
    bool eof = false;
    while (!eof) {
        const auto now = std::chrono::steady_clock::now();
        if (now >= deadline) {
            ::kill(pid, SIGKILL);
            break;
        }
        const int rem_ms = static_cast<int>(std::chrono::duration_cast<std::chrono::milliseconds>(deadline - now).count());
        struct pollfd pfd{};
        pfd.fd     = pipefd[0];
        pfd.events = POLLIN;
        const int pr = ::poll(&pfd, 1, std::clamp(rem_ms, 10, 100));
        if (pr > 0) {
            for (;;) {
                const ssize_t n = ::read(pipefd[0], buf, sizeof(buf));
                if (n > 0) {
                    if (res.output.size() < 4096) res.output.append(buf, static_cast<size_t>(n));
                } else if (n == 0) {
                    eof = true;
                    break;
                } else {
                    if (errno == EAGAIN || errno == EWOULDBLOCK) break;
                    eof = true;
                    break;
                }
            }
        }
    }
    ::close(pipefd[0]);

    int status = 0;
    while (::waitpid(pid, &status, 0) < 0 && errno == EINTR) {}
    if (WIFEXITED(status)) {
        res.exit_code = WEXITSTATUS(status);
    }
    return res;
}
#endif

bool parse_py_version(const std::string& line, int& major, int& minor, std::string& version_str) {
    // Expected format: "PYVER=3.13.2"
    const size_t pos = line.find("PYVER=");
    if (pos == std::string::npos) return false;
    const size_t start = pos + 6;
    size_t end         = start;
    while (end < line.size() && (std::isdigit(static_cast<unsigned char>(line[end])) || line[end] == '.')) {
        ++end;
    }
    const std::string v = line.substr(start, end - start);
    int ma = 0, mi = 0, pa = 0;
    if (std::sscanf(v.c_str(), "%d.%d.%d", &ma, &mi, &pa) >= 2) {
        major       = ma;
        minor       = mi;
        version_str = "Python " + v;
        return true;
    }
    return false;
}

PythonRuntimeStatus probe_python_binary(const std::filesystem::path& py_path) {
    PythonRuntimeStatus st;
    if (!is_executable_file(py_path)) return st;

    static constexpr const char* kProbeCode =
        "import sys\n"
        "print(f'PYVER={sys.version_info[0]}.{sys.version_info[1]}.{sys.version_info[2]}')\n"
        "try:\n"
        "    import numpy\n"
        "    print('NUMPY_OK=1')\n"
        "except Exception:\n"
        "    print('NUMPY_OK=0')\n";
    const ProbeResult pr = run_quick_probe({py_path.string(), "-c", kProbeCode}, 4000);
    if (pr.exit_code != 0) return st;

    int major = 0, minor = 0;
    std::string ver;
    if (!parse_py_version(pr.output, major, minor, ver)) return st;

    st.executable_path = py_path;
    st.version_text    = ver;
    if (major < 3 || (major == 3 && minor < 10)) {
        st.available     = false;
        st.has_numpy     = false;
        st.error_message = "Found " + ver + " at " + py_path.string() +
                           ", but Python 3.10 or newer is required to run download_models.py.";
        return st;
    }

    st.available = true;
    st.has_numpy = (pr.output.find("NUMPY_OK=1") != std::string::npos);
    if (!st.has_numpy) {
        st.error_message =
            "Found " + ver + " (" + py_path.string() +
            "), but the required 'numpy' Python package is not installed.\n"
            "Install NumPy (e.g. `pip install numpy` or `sudo pacman -S python-numpy` / `sudo apt install python3-numpy`), "
            "or install `uv`, then retry.";
    }
    return st;
}

PythonRuntimeStatus probe_uv_binary(const std::filesystem::path& uv_path) {
    PythonRuntimeStatus st;
    if (!is_executable_file(uv_path)) return st;
    const ProbeResult pr = run_quick_probe({uv_path.string(), "--version"}, 3000);
    if (pr.exit_code == 0 && pr.output.find("uv") != std::string::npos) {
        st.available       = true;
        st.has_numpy       = true;
        st.using_uv        = true;
        st.executable_path = uv_path;
        st.version_text    = trim_copy(pr.output.substr(0, pr.output.find('\n')));
    }
    return st;
}

bool parse_step_header(const std::string& line, int& out_idx, int& out_total, std::string& out_name) {
    // Matches "[2/4] Meta HTDemucs 6-Stem"
    if (line.size() < 6 || line[0] != '[') return false;
    const size_t slash = line.find('/', 1);
    const size_t close = line.find(']', 1);
    if (slash == std::string::npos || close == std::string::npos || slash >= close) return false;
    try {
        const int idx = std::stoi(line.substr(1, slash - 1));
        const int tot = std::stoi(line.substr(slash + 1, close - slash - 1));
        if (idx >= 1 && tot >= idx && tot <= 16) {
            out_idx   = idx;
            out_total = tot;
            out_name  = trim_copy(line.substr(close + 1));
            return true;
        }
    } catch (...) {
    }
    return false;
}

bool parse_percent_value(const std::string& line, float& out_pct) {
    const size_t pct_pos = line.find('%');
    if (pct_pos == std::string::npos || pct_pos == 0) return false;
    size_t start = pct_pos;
    while (start > 0) {
        const char c = line[start - 1];
        if ((c >= '0' && c <= '9') || c == '.') --start;
        else break;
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

} // namespace

std::filesystem::path current_executable_dir() {
#ifdef _WIN32
    wchar_t buf[MAX_PATH];
    const DWORD n = GetModuleFileNameW(nullptr, buf, MAX_PATH);
    if (n > 0 && n < MAX_PATH) {
        return std::filesystem::path(buf).parent_path();
    }
#elif defined(__APPLE__)
    char buf[PATH_MAX];
    uint32_t sz = sizeof(buf);
    if (_NSGetExecutablePath(buf, &sz) == 0) {
        std::error_code ec;
        auto p = std::filesystem::weakly_canonical(buf, ec);
        return (!ec ? p : std::filesystem::path(buf)).parent_path();
    }
#else
    char buf[PATH_MAX];
    const ssize_t n = ::readlink("/proc/self/exe", buf, sizeof(buf) - 1);
    if (n > 0) {
        buf[n] = '\0';
        return std::filesystem::path(buf).parent_path();
    }
#endif
    std::error_code ec;
    return std::filesystem::current_path(ec);
}

std::filesystem::path default_models_install_dir(const std::filesystem::path& models_dir_override) {
    if (!models_dir_override.empty()) {
        std::error_code ec;
        auto abs_p = std::filesystem::absolute(models_dir_override, ec);
        return !ec ? abs_p : models_dir_override;
    }
    if (const char* env_dir = std::getenv("STEM_MODELS_DIR"); env_dir && env_dir[0]) {
        return std::filesystem::path(env_dir);
    }

    const auto exe_dir = current_executable_dir();
    if (!exe_dir.empty()) {
        // In a source checkout (`<repo>/build/stem`), install to `<repo>/models` if writable;
        // otherwise install right beside the binary (`<exe_dir>/models`) when writable.
        if (exe_dir.has_parent_path() &&
            std::filesystem::is_regular_file(exe_dir.parent_path() / "CMakeLists.txt") &&
            is_writable_dir(exe_dir.parent_path())) {
            return exe_dir.parent_path() / "models";
        }
        if (is_writable_dir(exe_dir)) {
            return exe_dir / "models";
        }
    }

    const auto bk_dir = default_song_backup_dir();
    if (!bk_dir.empty()) {
        return bk_dir / "models";
    }
    return std::filesystem::current_path() / "models";
}

std::filesystem::path find_model_downloader_script(const std::filesystem::path& explicit_script) {
    if (!explicit_script.empty()) {
        if (std::filesystem::is_regular_file(explicit_script)) {
            std::error_code ec;
            auto p = std::filesystem::weakly_canonical(explicit_script, ec);
            return !ec ? p : explicit_script;
        }
        return {};
    }

    std::vector<std::filesystem::path> candidates;
    const auto exe_dir = current_executable_dir();
    if (!exe_dir.empty()) {
        // 1. Primary location: right next to the final binary!
        candidates.push_back(exe_dir / "download_models.py");
        if (exe_dir.has_parent_path()) {
            candidates.push_back(exe_dir.parent_path() / "scripts" / "download_models.py");
        }
    }
    std::error_code ec;
    const auto cwd = std::filesystem::current_path(ec);
    if (!ec && !cwd.empty()) {
        candidates.push_back(cwd / "download_models.py");
        candidates.push_back(cwd / "scripts" / "download_models.py");
    }

    for (const auto& c : candidates) {
        if (std::filesystem::is_regular_file(c, ec) && !ec) {
            auto p = std::filesystem::weakly_canonical(c, ec);
            return !ec ? p : c;
        }
    }
    return {};
}

PythonRuntimeStatus detect_python_for_models(
    const std::filesystem::path& explicit_python,
    bool                         allow_system_search) {
    if (!explicit_python.empty() || !allow_system_search) {
        if (!explicit_python.empty()) {
            // Allow testing explicit uv or python binaries directly
            const std::string fname = explicit_python.filename().string();
            if (fname == "uv" || fname == "uv.exe") {
                auto uv_st = probe_uv_binary(explicit_python);
                if (uv_st.ready()) return uv_st;
            }
            auto py_st = probe_python_binary(explicit_python);
            if (!py_st.executable_path.empty()) return py_st;
        }
        PythonRuntimeStatus missing;
        missing.available     = false;
        missing.has_numpy     = false;
        missing.error_message =
            "Python 3.10+ was not found on this system.\n"
            "Stem needs Python 3.10+ with NumPy (or `uv`) once to download and convert the required AI model weights.\n"
            "Please install Python 3 + NumPy (e.g. `sudo pacman -S python python-numpy` or `sudo apt install python3 python3-numpy`), "
            "then click Retry or run download_models.py manually.";
        return missing;
    }

    std::vector<std::filesystem::path> py_candidates;
    const auto exe_dir = current_executable_dir();
    if (!exe_dir.empty()) {
#ifdef _WIN32
        py_candidates.push_back(exe_dir / ".venv" / "Scripts" / "python.exe");
        if (exe_dir.has_parent_path()) {
            py_candidates.push_back(exe_dir.parent_path() / "python" / ".venv" / "Scripts" / "python.exe");
        }
#else
        py_candidates.push_back(exe_dir / ".venv" / "bin" / "python3");
        py_candidates.push_back(exe_dir / ".venv" / "bin" / "python");
        if (exe_dir.has_parent_path()) {
            py_candidates.push_back(exe_dir.parent_path() / "python" / ".venv" / "bin" / "python");
        }
#endif
    }
    for (const auto& p : find_all_executables({"python3", "python"})) {
        py_candidates.push_back(p);
    }

    PythonRuntimeStatus best_partial;
    for (const auto& cand : py_candidates) {
        auto st = probe_python_binary(cand);
        if (st.ready()) return st;
        if (st.available && !best_partial.available) {
            best_partial = std::move(st);
        } else if (!st.error_message.empty() && best_partial.error_message.empty()) {
            best_partial = std::move(st);
        }
    }

    // Fallback: `uv run download_models.py` automatically handles Python + NumPy via PEP 723 metadata!
    for (const auto& uv_p : find_all_executables({"uv"})) {
        auto uv_st = probe_uv_binary(uv_p);
        if (uv_st.ready()) return uv_st;
    }

    if (!best_partial.error_message.empty()) {
        return best_partial;
    }

    PythonRuntimeStatus missing;
    missing.available     = false;
    missing.has_numpy     = false;
    missing.error_message =
        "Python 3.10+ was not found on this system.\n"
        "Stem needs Python 3.10+ with NumPy (or `uv`) once to download and convert the required AI model weights.\n"
        "Please install Python 3 + NumPy (e.g. `sudo pacman -S python python-numpy` or `sudo apt install python3 python3-numpy`), "
        "then click Retry or run download_models.py manually.";
    return missing;
}

ModelSetupStatus inspect_model_setup(
    const std::filesystem::path& models_dir_override,
    const std::filesystem::path& explicit_python,
    const std::filesystem::path& explicit_script,
    bool                         allow_system_python) {
    ModelSetupStatus st;
    st.downloader_script_path = find_model_downloader_script(explicit_script);

    if (!models_dir_override.empty()) {
        if (std::filesystem::is_regular_file(models_dir_override / "manifest.json")) {
            std::error_code ec;
            auto canon = std::filesystem::weakly_canonical(models_dir_override, ec);
            st.models_ready        = true;
            st.resolved_models_dir = !ec ? canon : models_dir_override;
            st.target_models_dir   = st.resolved_models_dir;
            return st;
        }
        st.models_ready      = false;
        st.target_models_dir = default_models_install_dir(models_dir_override);
    } else {
        try {
            st.resolved_models_dir = discover_models_dir({});
            st.target_models_dir   = st.resolved_models_dir;
            st.models_ready        = true;
            return st;
        } catch (...) {
            st.models_ready      = false;
            st.target_models_dir = default_models_install_dir({});
        }
    }

    // Models are missing — inspect Python & download_models.py availability so the caller can auto-run or report error.
    st.python = detect_python_for_models(explicit_python, allow_system_python);
    if (st.downloader_script_path.empty()) {
        st.error_message =
            "Required AI models were not found, and `download_models.py` is missing next to the Stem executable (" +
            current_executable_dir().string() + ").\n"
            "Place `download_models.py` next to the binary or pass `--models-dir <dir>`.";
    } else if (!st.python.ready()) {
        st.error_message = st.python.error_message;
    }
    return st;
}

std::filesystem::path run_model_downloader_script(
    const ModelSetupStatus&                                  setup,
    const std::atomic<bool>*                                 cancel_flag,
    const std::function<void(const ModelDownloadProgress&)>& progress_cb,
    bool                                                     clean_cache,
    const std::string&                                       models_subset) {
    if (setup.downloader_script_path.empty() || !std::filesystem::is_regular_file(setup.downloader_script_path)) {
        throw std::runtime_error("Model downloader script not found: " + setup.downloader_script_path.string());
    }
    if (!setup.python.ready()) {
        throw std::runtime_error(setup.python.error_message.empty()
                                     ? std::string("Python 3.10+ with NumPy is not available.")
                                     : setup.python.error_message);
    }
    if (setup.target_models_dir.empty()) {
        throw std::runtime_error("Target models directory is empty.");
    }

    std::error_code ec;
    std::filesystem::create_directories(setup.target_models_dir, ec);

    std::vector<std::string> argv;
    if (setup.python.using_uv) {
        argv = {
            setup.python.executable_path.string(),
            "run",
            setup.downloader_script_path.string(),
            "--output",
            setup.target_models_dir.string(),
        };
    } else {
        argv = {
            setup.python.executable_path.string(),
            "-u",
            setup.downloader_script_path.string(),
            "--output",
            setup.target_models_dir.string(),
        };
    }
    if (!models_subset.empty()) {
        argv.push_back("--models");
        argv.push_back(models_subset);
    }
    if (clean_cache) {
        argv.push_back("--clean-cache");
    }

    auto emit = [&](float frac, int m_idx, int m_tot, const std::string& stage,
                    const std::string& detail, const std::string& raw = {}) {
        if (progress_cb) {
            progress_cb(ModelDownloadProgress{std::clamp(frac, 0.0f, 1.0f), m_idx, m_tot, stage, detail, raw});
        }
    };

    emit(0.01f, 0, 4, "Downloading Required Models",
         "Starting " + setup.downloader_script_path.filename().string() + " (" + setup.python.version_text + ")...");

    int         cur_idx   = 0;
    int         cur_total = 4;
    std::string cur_model = "AI Models";
    float       cur_frac  = 0.02f;
    std::string partial;
    std::vector<std::string> tail_lines;

    auto handle_line = [&](const std::string& raw_line) {
        const std::string line = trim_copy(raw_line);
        if (line.empty()) return;
        if (tail_lines.size() >= 16) tail_lines.erase(tail_lines.begin());
        tail_lines.push_back(line);

        int idx = 0, tot = 0;
        std::string mname;
        float pct = 0.0f;
        if (parse_step_header(line, idx, tot, mname)) {
            cur_idx   = idx;
            cur_total = tot;
            cur_model = mname.empty() ? ("Model " + std::to_string(idx)) : mname;
            cur_frac  = static_cast<float>(cur_idx - 1) / static_cast<float>(std::max(1, cur_total));
            emit(std::max(0.02f, cur_frac), cur_idx, cur_total,
                 "Downloading Models (" + std::to_string(cur_idx) + "/" + std::to_string(cur_total) + ")",
                 cur_model, line);
        } else if (parse_percent_value(line, pct)) {
            const float step_span = 1.0f / static_cast<float>(std::max(1, cur_total));
            const float base      = (cur_idx > 0) ? static_cast<float>(cur_idx - 1) * step_span : 0.0f;
            cur_frac              = std::clamp(base + step_span * 0.78f * (pct / 100.0f), 0.02f, 0.99f);
            emit(cur_frac, cur_idx, cur_total,
                 cur_idx > 0 ? ("Downloading Models (" + std::to_string(cur_idx) + "/" + std::to_string(cur_total) + ")")
                             : "Downloading Required Models",
                 cur_model + " — " + line, line);
        } else if (line.find("[gguf]") != std::string::npos) {
            const float step_span = 1.0f / static_cast<float>(std::max(1, cur_total));
            const float base      = (cur_idx > 0) ? static_cast<float>(cur_idx - 1) * step_span : 0.0f;
            cur_frac              = std::clamp(base + step_span * 0.85f, cur_frac, 0.99f);
            emit(cur_frac, cur_idx, cur_total,
                 cur_idx > 0 ? ("Converting Model (" + std::to_string(cur_idx) + "/" + std::to_string(cur_total) + ")")
                             : "Converting Model to GGUF",
                 cur_model + " — converting weights to offline GGUF...", line);
        } else if (line.find("[done]") != std::string::npos || line.find("[ok]") != std::string::npos) {
            const float step_span = 1.0f / static_cast<float>(std::max(1, cur_total));
            cur_frac              = (cur_idx > 0) ? std::clamp(static_cast<float>(cur_idx) * step_span, cur_frac, 0.99f) : cur_frac;
            emit(cur_frac, cur_idx, cur_total,
                 cur_idx > 0 ? ("Preparing Models (" + std::to_string(cur_idx) + "/" + std::to_string(cur_total) + ")")
                             : "Preparing Models",
                 line, line);
        } else {
            emit(cur_frac, cur_idx, cur_total,
                 cur_idx > 0 ? ("Downloading Models (" + std::to_string(cur_idx) + "/" + std::to_string(cur_total) + ")")
                             : "Downloading Required Models",
                 line, line);
        }
    };

    bool cancelled = false;
    int  exit_code = -1;

#ifdef _WIN32
    SECURITY_ATTRIBUTES sa{};
    sa.nLength        = sizeof(sa);
    sa.bInheritHandle = TRUE;
    HANDLE h_read = nullptr, h_write = nullptr;
    if (!CreatePipe(&h_read, &h_write, &sa, 0)) {
        throw std::runtime_error("Failed to create pipe for download_models.py");
    }
    SetHandleInformation(h_read, HANDLE_FLAG_INHERIT, 0);

    STARTUPINFOA si{};
    si.cb         = sizeof(si);
    si.dwFlags    = STARTF_USESTDHANDLES;
    si.hStdOutput = h_write;
    si.hStdError  = h_write;
    si.hStdInput  = GetStdHandle(STD_INPUT_HANDLE);

    SetEnvironmentVariableA("PYTHONUNBUFFERED", "1");
    std::string cmdline = build_win_cmdline(argv);
    std::vector<char> cmd_buf(cmdline.begin(), cmdline.end());
    cmd_buf.push_back('\0');

    PROCESS_INFORMATION pi{};
    const BOOL ok = CreateProcessA(
        argv[0].c_str(), cmd_buf.data(), nullptr, nullptr, TRUE,
        CREATE_NO_WINDOW | CREATE_NEW_PROCESS_GROUP, nullptr, nullptr, &si, &pi);
    CloseHandle(h_write);
    if (!ok) {
        CloseHandle(h_read);
        throw std::runtime_error("Failed to launch download_models.py (Win32 error " + std::to_string(GetLastError()) + ")");
    }

    char rbuf[2048];
    auto drain_chunk = [&](const char* data, DWORD n) {
        for (DWORD i = 0; i < n; ++i) {
            const char ch = data[i];
            if (ch == '\n' || ch == '\r') {
                if (!partial.empty()) {
                    handle_line(partial);
                    partial.clear();
                }
            } else {
                partial.push_back(ch);
            }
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
            const DWORD want = std::min<DWORD>(avail, static_cast<DWORD>(sizeof(rbuf)));
            if (ReadFile(h_read, rbuf, want, &got, nullptr) && got > 0) {
                drain_chunk(rbuf, got);
                continue;
            }
        }
        if (WaitForSingleObject(pi.hProcess, 40) == WAIT_OBJECT_0) {
            while (PeekNamedPipe(h_read, nullptr, 0, nullptr, &avail, nullptr) && avail > 0) {
                DWORD got = 0;
                const DWORD want = std::min<DWORD>(avail, static_cast<DWORD>(sizeof(rbuf)));
                if (ReadFile(h_read, rbuf, want, &got, nullptr) && got > 0) {
                    drain_chunk(rbuf, got);
                } else {
                    break;
                }
            }
            break;
        }
    }
    if (!partial.empty() && !cancelled) handle_line(partial);
    DWORD win_ec = 1;
    if (GetExitCodeProcess(pi.hProcess, &win_ec)) exit_code = static_cast<int>(win_ec);
    CloseHandle(h_read);
    CloseHandle(pi.hThread);
    CloseHandle(pi.hProcess);
    if (cancelled) throw PipelineCancelledException();
#else
    int pipefd[2] = {-1, -1};
    if (::pipe(pipefd) != 0) {
        throw std::runtime_error("Failed to create pipe for download_models.py");
    }

    const pid_t pid = ::fork();
    if (pid < 0) {
        ::close(pipefd[0]);
        ::close(pipefd[1]);
        throw std::runtime_error("Failed to fork process for download_models.py");
    }

    if (pid == 0) {
        ::setpgid(0, 0);
        ::setenv("PYTHONUNBUFFERED", "1", 1);
        ::dup2(pipefd[1], STDOUT_FILENO);
        ::dup2(pipefd[1], STDERR_FILENO);
        ::close(pipefd[0]);
        ::close(pipefd[1]);

        std::vector<char*> c_argv;
        c_argv.reserve(argv.size() + 1);
        for (const auto& a : argv) c_argv.push_back(const_cast<char*>(a.c_str()));
        c_argv.push_back(nullptr);
        ::execv(argv[0].c_str(), c_argv.data());
        ::_exit(127);
    }

    ::close(pipefd[1]);
    const int fl = ::fcntl(pipefd[0], F_GETFL, 0);
    if (fl >= 0) ::fcntl(pipefd[0], F_SETFL, fl | O_NONBLOCK);

    bool eof = false;
    char rbuf[2048];
    while (!eof) {
        if (cancel_flag && cancel_flag->load(std::memory_order_acquire)) {
            cancelled = true;
            ::kill(-pid, SIGTERM);
            ::kill(pid, SIGTERM);
            for (int w = 0; w < 20; ++w) {
                int st = 0;
                if (::waitpid(pid, &st, WNOHANG) == pid) {
                    ::close(pipefd[0]);
                    throw PipelineCancelledException();
                }
                std::this_thread::sleep_for(std::chrono::milliseconds(25));
            }
            ::kill(-pid, SIGKILL);
            ::kill(pid, SIGKILL);
            break;
        }

        struct pollfd pfd{};
        pfd.fd     = pipefd[0];
        pfd.events = POLLIN;
        const int pr = ::poll(&pfd, 1, 50);
        if (pr > 0) {
            for (;;) {
                const ssize_t n = ::read(pipefd[0], rbuf, sizeof(rbuf));
                if (n > 0) {
                    for (ssize_t i = 0; i < n; ++i) {
                        const char ch = rbuf[i];
                        if (ch == '\n' || ch == '\r') {
                            if (!partial.empty()) {
                                handle_line(partial);
                                partial.clear();
                            }
                        } else {
                            partial.push_back(ch);
                        }
                    }
                } else if (n == 0) {
                    eof = true;
                    break;
                } else {
                    if (errno == EAGAIN || errno == EWOULDBLOCK) break;
                    eof = true;
                    break;
                }
            }
        } else if (pr < 0 && errno != EINTR) {
            break;
        }
    }
    if (!partial.empty() && !cancelled) handle_line(partial);
    ::close(pipefd[0]);

    int wstatus = 0;
    while (::waitpid(pid, &wstatus, 0) < 0 && errno == EINTR) {}
    if (cancelled) {
        throw PipelineCancelledException();
    }
    exit_code = WIFEXITED(wstatus) ? WEXITSTATUS(wstatus) : -1;
#endif

    if (exit_code != 0) {
        std::ostringstream oss;
        oss << "download_models.py failed (exit code " << exit_code << ")";
        if (!tail_lines.empty()) {
            oss << ": " << tail_lines.back();
        }
        throw std::runtime_error(oss.str());
    }

    if (!std::filesystem::is_regular_file(setup.target_models_dir / "manifest.json")) {
        throw std::runtime_error("download_models.py completed, but manifest.json was not created in " +
                                 setup.target_models_dir.string());
    }

    emit(1.0f, cur_total, cur_total, "Models Ready",
         "All required AI models installed in " + setup.target_models_dir.string());
    return setup.target_models_dir;
}

} // namespace stem
