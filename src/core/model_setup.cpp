#include "core/model_setup.hpp"
#include "core/models.hpp"
#include "core/pipeline.hpp"
#include "core/project.hpp"
#include "ggml-vulkan.h"
#include "nlohmann/json.hpp"

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <thread>
#include <unordered_set>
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

// ============================================================================
// Auto-Generated Stdlib-Only Python Helper (Zero NumPy, Zero PyTorch, Zero pip)
// ============================================================================
// Written to a temporary directory on demand and deleted automatically on exit.
// Supports two subcommands:
//   download <url> <dest>     — resumable HTTP(S)/file:// download with live progress
//   unpack   <ckpt> <out_dir> — zero-RAM PyTorch ZIP/pickle index + storage stream unpacker
constexpr const char* kEmbeddedModelHelperPy = R"STEM_PY_HELPER(#!/usr/bin/env python3
import codecs
import collections
import fractions
import io
import json
import os
import pickle
import shutil
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
import zipfile
from pathlib import Path

_STORAGE_DTYPES = {
    "FloatStorage": "f32",
    "DoubleStorage": "f64",
    "HalfStorage": "f16",
    "BFloat16Storage": "bf16",
    "LongStorage": "i64",
    "IntStorage": "i32",
    "ShortStorage": "i16",
    "CharStorage": "i8",
    "ByteStorage": "u8",
    "BoolStorage": "bool",
}


class _StorageRef:
    __slots__ = ("key", "dtype", "numel")
    def __init__(self, key, dtype, numel):
        self.key = key
        self.dtype = dtype
        self.numel = numel


class _TensorRef:
    __slots__ = ("storage", "dtype", "offset", "shape", "stride")
    def __init__(self, storage, dtype, offset, shape, stride):
        self.storage = storage
        self.dtype = dtype
        self.offset = offset
        self.shape = shape
        self.stride = stride


class _StubObject:
    def __init__(self, *args, **kwargs):
        pass
    def __setstate__(self, state):
        pass


def _json_safe(obj, depth=0):
    if depth > 8:
        return str(obj)
    if obj is None or isinstance(obj, (bool, int, float, str)):
        return obj
    if isinstance(obj, fractions.Fraction):
        return float(obj)
    if isinstance(obj, (list, tuple)):
        return [_json_safe(x, depth + 1) for x in obj]
    if isinstance(obj, dict):
        out = {}
        for k, v in obj.items():
            if isinstance(v, _TensorRef):
                continue
            out[str(k)] = _json_safe(v, depth + 1)
        return out
    return str(obj)


def cmd_download(url, dest_str):
    dest = Path(dest_str)
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.is_file() and dest.stat().st_size > 0:
        sz = dest.stat().st_size
        print(f"DL_PCT=100.0|{sz}|{sz}|0|0", flush=True)
        print(f"DL_DONE={sz}", flush=True)
        return

    parsed = urllib.parse.urlparse(url)
    if parsed.scheme == "file":
        raw_path = urllib.request.url2pathname(parsed.path)
        if parsed.netloc and parsed.netloc.lower() != "localhost":
            if parsed.netloc.endswith(":") and len(parsed.netloc) == 2:
                raw_path = parsed.netloc + raw_path
            else:
                raw_path = f"//{parsed.netloc}{raw_path}"
        src = Path(raw_path)
        if not src.is_file():
            raise RuntimeError(f"Local file URL not found: {src}")
        total = src.stat().st_size
        tmp = dest.with_suffix(dest.suffix + ".part")
        copied = 0
        t0 = time.monotonic()
        with src.open("rb") as fin, tmp.open("wb") as fout:
            while True:
                buf = fin.read(1024 * 1024)
                if not buf:
                    break
                fout.write(buf)
                copied += len(buf)
                pct = (100.0 * copied / total) if total > 0 else 100.0
                spd = copied / max(1e-3, time.monotonic() - t0)
                print(f"DL_PCT={pct:.2f}|{copied}|{total}|{int(spd)}|0", flush=True)
        tmp.replace(dest)
        print(f"DL_DONE={copied}", flush=True)
        return

    part = dest.with_suffix(dest.suffix + ".part")
    headers_base = {"User-Agent": "stem-model-manager/3.0"}
    hf_token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGINGFACE_HUB_TOKEN")
    if hf_token and "huggingface.co" in url:
        headers_base["Authorization"] = f"Bearer {hf_token.strip()}"

    last_err = None
    for attempt in range(1, 4):
        existing = part.stat().st_size if part.is_file() else 0
        headers = dict(headers_base)
        if existing > 0:
            headers["Range"] = f"bytes={existing}-"
        req = urllib.request.Request(url, headers=headers)
        try:
            with urllib.request.urlopen(req, timeout=180) as resp:
                status = getattr(resp, "status", 200)
                if existing > 0 and status == 206:
                    mode = "ab"
                else:
                    existing = 0
                    mode = "wb"
                clen = resp.headers.get("Content-Length")
                total = (existing + int(clen)) if (clen and clen.isdigit()) else 0
                downloaded = existing
                t0 = time.monotonic()
                t_last = 0.0
                with part.open(mode) as fout:
                    while True:
                        chunk = resp.read(256 * 1024)
                        if not chunk:
                            break
                        fout.write(chunk)
                        downloaded += len(chunk)
                        now = time.monotonic()
                        if now - t_last >= 0.15 or (total > 0 and downloaded >= total):
                            elapsed = max(1e-3, now - t0)
                            speed = max(0.0, (downloaded - existing) / elapsed)
                            if total > 0:
                                pct = min(100.0, 100.0 * downloaded / total)
                                eta = (total - downloaded) / max(speed, 1.0)
                            else:
                                pct = 0.0
                                eta = -1.0
                            print(f"DL_PCT={pct:.2f}|{downloaded}|{total}|{int(speed)}|{eta:.1f}", flush=True)
                            t_last = now
                if total > 0 and downloaded < total:
                    raise urllib.error.ContentTooShortError(f"Incomplete download: {downloaded}/{total}", None)
            part.replace(dest)
            print(f"DL_DONE={dest.stat().st_size}", flush=True)
            return
        except urllib.error.HTTPError as exc:
            last_err = exc
            if exc.code == 416 and part.is_file():
                try:
                    part.unlink()
                except OSError:
                    pass
                print("LOG=Resetting stale partial download (HTTP 416)...", flush=True)
                continue
            print(f"LOG=Retry {attempt}/3 after HTTP {exc.code}: {exc}", flush=True)
            if attempt < 3:
                time.sleep(2.0 * attempt)
        except (urllib.error.URLError, TimeoutError, OSError, urllib.error.ContentTooShortError) as exc:
            last_err = exc
            print(f"LOG=Retry {attempt}/3 after error: {exc}", flush=True)
            if attempt < 3:
                time.sleep(2.0 * attempt)
    raise RuntimeError(f"Download failed for {url}: {last_err}")


def cmd_unpack(ckpt_str, out_dir_str):
    ckpt_path = Path(ckpt_str)
    out_dir = Path(out_dir_str)
    data_dir = out_dir / "data"
    data_dir.mkdir(parents=True, exist_ok=True)

    if not zipfile.is_zipfile(ckpt_path):
        raise RuntimeError(f"Unsupported non-ZIP checkpoint format: {ckpt_path.name}")

    with zipfile.ZipFile(ckpt_path, "r") as zf:
        names = zf.namelist()
        pkl_name = next((n for n in names if n.endswith("/data.pkl") or n == "data.pkl"), None)
        if pkl_name is None:
            raise RuntimeError(f"Invalid PyTorch ZIP archive (missing data.pkl): {ckpt_path.name}")
        prefix = pkl_name.rsplit("data.pkl", 1)[0]

        def _rebuild_tensor(st, offset, size, stride, *rest):
            return _TensorRef(
                st.key,
                st.dtype,
                int(offset),
                [int(d) for d in size],
                [int(s) for s in stride],
            )

        def _rebuild_parameter(data, *rest):
            return data

        class _SafeTorchUnpickler(pickle.Unpickler):
            def persistent_load(self, pid):
                if isinstance(pid, tuple) and len(pid) >= 5 and pid[0] == "storage":
                    _, st_cls, key, _loc, numel = pid[:5]
                    st_name = getattr(st_cls, "__name__", str(st_cls))
                    if st_name not in _STORAGE_DTYPES:
                        raise RuntimeError(f"Unsupported PyTorch storage type: {st_name}")
                    return _StorageRef(str(key), _STORAGE_DTYPES[st_name], int(numel))
                return pid

            def find_class(self, module, name):
                if module == "torch._utils" and name in ("_rebuild_tensor", "_rebuild_tensor_v2", "_rebuild_tensor_v3"):
                    return _rebuild_tensor
                if module == "torch._utils" and name in ("_rebuild_parameter", "_rebuild_parameter_with_state"):
                    return _rebuild_parameter
                if module == "torch" and name in _STORAGE_DTYPES:
                    return type(name, (), {})
                if module == "collections" and name == "OrderedDict":
                    return collections.OrderedDict
                if module == "fractions" and name == "Fraction":
                    return fractions.Fraction
                if module == "builtins" and name in ("set", "frozenset", "slice", "complex", "bytearray", "range", "dict", "list", "tuple"):
                    return getattr(__builtins__, name) if hasattr(__builtins__, name) else __builtins__[name]
                if module == "codecs" and name == "encode":
                    return codecs.encode
                return type(name, (_StubObject,), {})

        root = _SafeTorchUnpickler(io.BytesIO(zf.read(pkl_name))).load()
        if not isinstance(root, dict):
            raise RuntimeError(f"Unsupported checkpoint root type: {type(root)}")

        config_obj = {}
        kwargs_obj = {}
        if isinstance(root.get("kwargs"), dict):
            kwargs_obj = _json_safe(root["kwargs"])
        if isinstance(root.get("model_weights"), dict) and isinstance(root.get("model_info"), dict):
            config_obj = _json_safe(root["model_info"])
        elif isinstance(root.get("config"), dict):
            config_obj = _json_safe(root["config"])
        elif isinstance(root.get("hyper_parameters"), dict):
            config_obj = _json_safe(root["hyper_parameters"])
        elif isinstance(root.get("model_info"), dict):
            config_obj = _json_safe(root["model_info"])

        if isinstance(root.get("kwargs"), dict) and isinstance(root.get("state"), dict):
            sd = root["state"]
        elif isinstance(root.get("model"), dict):
            sd = root["model"]
        elif isinstance(root.get("model_weights"), dict):
            sd = root["model_weights"]
        elif isinstance(root.get("state_dict"), dict):
            sd = root["state_dict"]
        else:
            sd = root

        tensors_meta = {}
        needed_keys = []
        seen_keys = set()
        for k, v in sd.items():
            if isinstance(v, _TensorRef):
                tensors_meta[str(k)] = {
                    "storage": v.storage,
                    "dtype": v.dtype,
                    "offset": v.offset,
                    "shape": v.shape,
                    "stride": v.stride,
                }
                if v.storage not in seen_keys:
                    seen_keys.add(v.storage)
                    needed_keys.append(v.storage)

        if not tensors_meta:
            raise RuntimeError(f"Checkpoint contains no recognizable tensors: {ckpt_path.name}")

        total_keys = max(1, len(needed_keys))
        for idx, skey in enumerate(needed_keys, start=1):
            member = f"{prefix}data/{skey}"
            dst_file = data_dir / skey
            with zf.open(member, "r") as zin, dst_file.open("wb") as zout:
                shutil.copyfileobj(zin, zout, 1024 * 1024)
            if idx % 32 == 0 or idx == len(needed_keys):
                pct = 100.0 * idx / total_keys
                print(f"UNPACK_PCT={pct:.1f}|{idx}|{len(needed_keys)}", flush=True)

        index_tmp = out_dir / "index.json.tmp"
        index_tmp.write_text(
            json.dumps({"config": config_obj, "kwargs": kwargs_obj, "tensors": tensors_meta}),
            encoding="utf-8",
        )
        index_tmp.replace(out_dir / "index.json")
        print(f"UNPACK_DONE={len(tensors_meta)}", flush=True)


def main():
    if len(sys.argv) < 4:
        sys.stderr.write("Usage: helper.py <download|unpack> <src> <dst>\n")
        sys.exit(2)
    cmd, src, dst = sys.argv[1], sys.argv[2], sys.argv[3]
    if cmd == "download":
        cmd_download(src, dst)
    elif cmd == "unpack":
        cmd_unpack(src, dst)
    else:
        sys.stderr.write(f"Unknown command: {cmd}\n")
        sys.exit(2)


if __name__ == "__main__":
    main()
)STEM_PY_HELPER";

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
    const auto probe = dir / (".stem_wprobe_" + std::to_string(GetCurrentProcessId()));
    HANDLE h         = CreateFileW(probe.c_str(), GENERIC_WRITE, 0, nullptr, CREATE_ALWAYS,
                                   FILE_ATTRIBUTE_TEMPORARY | FILE_FLAG_DELETE_ON_CLOSE, nullptr);
    if (h == INVALID_HANDLE_VALUE) return false;
    CloseHandle(h);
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
            const size_t next      = s.find(kSep, pos);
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
        const std::filesystem::path la(localapp);
        push_unique(la / "Microsoft" / "WinGet" / "Links");
        std::error_code ec;
        const auto py_root = la / "Programs" / "Python";
        if (std::filesystem::is_directory(py_root, ec) && !ec) {
            for (const auto& ent : std::filesystem::directory_iterator(py_root, ec)) {
                if (ent.is_directory()) push_unique(ent.path());
            }
        }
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
    std::string out    = "\"";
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
            DWORD got        = 0;
            const DWORD want = std::min<DWORD>(avail, static_cast<DWORD>(sizeof(buf)));
            if (ReadFile(h_read, buf, want, &got, nullptr) && got > 0) {
                if (res.output.size() < 4096) res.output.append(buf, static_cast<size_t>(got));
                continue;
            }
        }
        if (WaitForSingleObject(pi.hProcess, 15) == WAIT_OBJECT_0) {
            while (PeekNamedPipe(h_read, nullptr, 0, nullptr, &avail, nullptr) && avail > 0) {
                DWORD got        = 0;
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

    // Pre-build execv argv BEFORE fork() so child only invokes async-signal-safe syscalls.
    std::vector<char*> c_argv;
    c_argv.reserve(argv.size() + 1);
    for (const auto& a : argv) c_argv.push_back(const_cast<char*>(a.c_str()));
    c_argv.push_back(nullptr);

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

// Streaming subprocess launcher with instant cancellation support (cross-platform Linux/macOS/Windows)
int run_streaming_subprocess(
    const std::vector<std::string>&               argv,
    const std::atomic<bool>*                      cancel_flag,
    const std::function<void(const std::string&)>& on_line) {
    bool        cancelled = false;
    int         exit_code = -1;
    std::string partial;

    auto feed_bytes = [&](const char* data, size_t n) {
        for (size_t i = 0; i < n; ++i) {
            const char ch = data[i];
            if (ch == '\n' || ch == '\r') {
                if (!partial.empty()) {
                    if (on_line) on_line(partial);
                    partial.clear();
                }
            } else {
                partial.push_back(ch);
            }
        }
    };

#ifdef _WIN32
    SECURITY_ATTRIBUTES sa{};
    sa.nLength        = sizeof(sa);
    sa.bInheritHandle = TRUE;
    HANDLE h_read = nullptr, h_write = nullptr;
    if (!CreatePipe(&h_read, &h_write, &sa, 0)) {
        throw std::runtime_error("Failed to create pipe for Python helper");
    }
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
        CREATE_NO_WINDOW | CREATE_NEW_PROCESS_GROUP, nullptr, nullptr, &si, &pi);
    CloseHandle(h_write);
    if (!ok) {
        CloseHandle(h_read);
        throw std::runtime_error("Failed to launch Python helper (Win32 error " + std::to_string(GetLastError()) + ")");
    }

    char rbuf[2048];
    for (;;) {
        if (cancel_flag && cancel_flag->load(std::memory_order_acquire)) {
            cancelled = true;
            TerminateProcess(pi.hProcess, 1);
            WaitForSingleObject(pi.hProcess, 2000);
            break;
        }
        DWORD avail = 0;
        if (PeekNamedPipe(h_read, nullptr, 0, nullptr, &avail, nullptr) && avail > 0) {
            DWORD got        = 0;
            const DWORD want = std::min<DWORD>(avail, static_cast<DWORD>(sizeof(rbuf)));
            if (ReadFile(h_read, rbuf, want, &got, nullptr) && got > 0) {
                feed_bytes(rbuf, static_cast<size_t>(got));
                continue;
            }
        }
        if (WaitForSingleObject(pi.hProcess, 35) == WAIT_OBJECT_0) {
            while (PeekNamedPipe(h_read, nullptr, 0, nullptr, &avail, nullptr) && avail > 0) {
                DWORD got        = 0;
                const DWORD want = std::min<DWORD>(avail, static_cast<DWORD>(sizeof(rbuf)));
                if (ReadFile(h_read, rbuf, want, &got, nullptr) && got > 0) {
                    feed_bytes(rbuf, static_cast<size_t>(got));
                } else {
                    break;
                }
            }
            break;
        }
    }
    if (!partial.empty() && !cancelled && on_line) on_line(partial);
    DWORD win_ec = 1;
    if (GetExitCodeProcess(pi.hProcess, &win_ec)) exit_code = static_cast<int>(win_ec);
    CloseHandle(h_read);
    CloseHandle(pi.hThread);
    CloseHandle(pi.hProcess);
    if (cancelled) throw PipelineCancelledException();
#else
    int pipefd[2] = {-1, -1};
    if (::pipe(pipefd) != 0) {
        throw std::runtime_error("Failed to create pipe for Python helper");
    }

    // Pre-build execv argv BEFORE fork() so child stays strictly async-signal-safe.
    std::vector<char*> c_argv;
    c_argv.reserve(argv.size() + 1);
    for (const auto& a : argv) c_argv.push_back(const_cast<char*>(a.c_str()));
    c_argv.push_back(nullptr);

    const pid_t pid = ::fork();
    if (pid < 0) {
        ::close(pipefd[0]);
        ::close(pipefd[1]);
        throw std::runtime_error("Failed to fork process for Python helper");
    }
    if (pid == 0) {
        ::setpgid(0, 0);
        ::dup2(pipefd[1], STDOUT_FILENO);
        ::dup2(pipefd[1], STDERR_FILENO);
        ::close(pipefd[0]);
        ::close(pipefd[1]);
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
                    feed_bytes(rbuf, static_cast<size_t>(n));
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
    if (!partial.empty() && !cancelled && on_line) on_line(partial);
    ::close(pipefd[0]);

    int wstatus = 0;
    while (::waitpid(pid, &wstatus, 0) < 0 && errno == EINTR) {}
    if (cancelled) throw PipelineCancelledException();
    exit_code = WIFEXITED(wstatus) ? WEXITSTATUS(wstatus) : -1;
#endif
    return exit_code;
}

bool parse_py_version(const std::string& line, int& major, int& minor, std::string& version_str) {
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
        "import sys, urllib.request, zipfile, pickle, json\n"
        "print(f'PYVER={sys.version_info[0]}.{sys.version_info[1]}.{sys.version_info[2]}')\n"
        "print('STDLIB_OK=1')\n";
    const ProbeResult pr = run_quick_probe({py_path.string(), "-c", kProbeCode}, 4000);
    if (pr.exit_code != 0) return st;

    int major = 0, minor = 0;
    std::string ver;
    if (!parse_py_version(pr.output, major, minor, ver)) return st;

    st.executable_path = py_path;
    st.version_text    = ver;
    if (major < 3 || (major == 3 && minor < 8)) {
        st.available     = false;
        st.error_message = "Found " + ver + " at " + py_path.string() +
                           ", but Python 3.8 or newer is required to download & unpack AI models.";
        return st;
    }
    if (pr.output.find("STDLIB_OK=1") == std::string::npos) {
        st.available     = false;
        st.error_message = "Found " + ver + ", but required standard-library modules (urllib/zipfile/pickle) failed to import.";
        return st;
    }

    st.available = true;
    return st;
}

// Writes the embedded stdlib-only Python helper to a unique temp file and removes it in destructor.
struct ScopedTempHelperScript {
    std::filesystem::path script_path;

    explicit ScopedTempHelperScript(const std::filesystem::path& dir) {
        std::error_code ec;
        std::filesystem::create_directories(dir, ec);
        const auto stamp = std::chrono::steady_clock::now().time_since_epoch().count();
        script_path      = dir / ("stem_model_helper_" + std::to_string(stamp) + ".py");
        std::ofstream ofs(script_path, std::ios::binary | std::ios::trunc);
        if (!ofs) {
            throw std::runtime_error("Failed writing temporary Python helper: " + script_path.string());
        }
        ofs << kEmbeddedModelHelperPy;
        if (!ofs.good()) {
            throw std::runtime_error("I/O error writing temporary Python helper: " + script_path.string());
        }
    }

    ~ScopedTempHelperScript() {
        std::error_code ec;
        if (!script_path.empty()) std::filesystem::remove(script_path, ec);
    }
};

std::filesystem::path find_existing_models_dir_soft(const std::filesystem::path& override_dir) {
    if (!override_dir.empty()) {
        std::error_code ec;
        auto abs_p = std::filesystem::absolute(override_dir, ec);
        return !ec ? abs_p : override_dir;
    }
    try {
        return discover_models_dir({});
    } catch (...) {
        return default_models_install_dir({});
    }
}

bool parse_dl_pct_line(
    const std::string& line,
    double&            out_pct,
    uint64_t&          out_done,
    uint64_t&          out_total,
    uint64_t&          out_speed,
    double&            out_eta) {
    if (line.rfind("DL_PCT=", 0) != 0) return false;
    const std::string body = line.substr(7);
    double pct = 0.0, eta = -1.0;
    unsigned long long done = 0, tot = 0, spd = 0;
    if (std::sscanf(body.c_str(), "%lf|%llu|%llu|%llu|%lf", &pct, &done, &tot, &spd, &eta) >= 4) {
        out_pct   = std::clamp(pct, 0.0, 100.0);
        out_done  = static_cast<uint64_t>(done);
        out_total = static_cast<uint64_t>(tot);
        out_speed = static_cast<uint64_t>(spd);
        out_eta   = eta;
        return true;
    }
    return false;
}

bool parse_unpack_pct_line(const std::string& line, double& out_pct) {
    if (line.rfind("UNPACK_PCT=", 0) != 0) return false;
    double pct = 0.0;
    if (std::sscanf(line.c_str() + 11, "%lf", &pct) == 1) {
        out_pct = std::clamp(pct, 0.0, 100.0);
        return true;
    }
    return false;
}

} // namespace

// ============================================================================
// ModelSetupStatus Helpers
// ============================================================================

const InstalledModelState* ModelSetupStatus::find_model(const std::string& id) const {
    for (const auto& m : models) {
        if (m.spec.id == id) return &m;
    }
    return nullptr;
}

std::vector<ModelInstallRequest> ModelSetupStatus::missing_required_requests() const {
    std::vector<ModelInstallRequest> reqs;
    for (const auto& m : models) {
        if (m.spec.required && !m.installed) {
            reqs.push_back({m.spec.id, m.spec.default_quant});
        }
    }
    return reqs;
}

// ============================================================================
// Environment & Prerequisite Detection
// ============================================================================

std::string format_bytes_human(uint64_t bytes) {
    char buf[64];
    if (bytes < 1024ull) {
        std::snprintf(buf, sizeof(buf), "%llu B", static_cast<unsigned long long>(bytes));
    } else if (bytes < 1024ull * 1024ull) {
        std::snprintf(buf, sizeof(buf), "%.1f KiB", static_cast<double>(bytes) / 1024.0);
    } else if (bytes < 1024ull * 1024ull * 1024ull) {
        std::snprintf(buf, sizeof(buf), "%.1f MiB", static_cast<double>(bytes) / (1024.0 * 1024.0));
    } else {
        std::snprintf(buf, sizeof(buf), "%.2f GiB", static_cast<double>(bytes) / (1024.0 * 1024.0 * 1024.0));
    }
    return buf;
}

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

VulkanRuntimeStatus detect_vulkan_runtime(int preferred_device) {
    VulkanRuntimeStatus vk;
    try {
        const int n = ggml_backend_vk_get_device_count();
        vk.device_count = n;
        if (n > 0) {
            const int idx = (preferred_device >= 0 && preferred_device < n) ? preferred_device : 0;
            char desc[256]{};
            ggml_backend_vk_get_device_description(idx, desc, sizeof(desc));
            size_t free_b = 0, total_b = 0;
            ggml_backend_vk_get_device_memory(idx, &free_b, &total_b);
            vk.available        = true;
            vk.device_name      = desc[0] ? std::string(desc) : ("Vulkan GPU #" + std::to_string(idx));
            vk.vram_free_bytes  = free_b;
            vk.vram_total_bytes = total_b;
        } else {
            vk.available     = false;
            vk.error_message = "No Vulkan GPU detected (Stem can still fall back to CPU with --cpu, or install Vulkan GPU drivers).";
        }
    } catch (const std::exception& ex) {
        vk.available     = false;
        vk.error_message = ex.what();
    }
    return vk;
}

PythonRuntimeStatus detect_python_for_models(
    const std::filesystem::path& explicit_python,
    bool                         allow_system_search) {
    const std::string missing_help =
        "Python 3.8+ was not found on this system.\n"
        "Stem uses standard Python 3 (built-in library only — no pip or NumPy required) to download & unpack AI models.\n"
#ifdef _WIN32
        "Install Python 3 from python.org or run `winget install Python.Python.3.12`, then click Re-check.";
#elif defined(__APPLE__)
        "Install Python 3 via `brew install python3` or python.org, then click Re-check.";
#else
        "Install Python 3 (e.g. `sudo pacman -S python` or `sudo apt install python3`), then click Re-check.";
#endif

    if (!explicit_python.empty() || !allow_system_search) {
        if (!explicit_python.empty()) {
            auto py_st = probe_python_binary(explicit_python);
            if (!py_st.executable_path.empty()) return py_st;
        }
        PythonRuntimeStatus missing;
        missing.available     = false;
        missing.error_message = missing_help;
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
        if (!st.error_message.empty() && best_partial.error_message.empty()) {
            best_partial = std::move(st);
        }
    }

    if (!best_partial.error_message.empty()) return best_partial;

    PythonRuntimeStatus missing;
    missing.available     = false;
    missing.error_message = missing_help;
    return missing;
}

ModelSetupStatus inspect_model_setup(
    const std::filesystem::path& models_dir_override,
    const std::filesystem::path& explicit_python,
    const std::filesystem::path& explicit_catalog,
    bool                         allow_system_python) {
    ModelSetupStatus st;
    st.target_models_dir = find_existing_models_dir_soft(models_dir_override);
    st.vulkan            = detect_vulkan_runtime(0);
    st.python            = detect_python_for_models(explicit_python, allow_system_python);
    st.yt_dlp            = detect_yt_dlp();

    const auto catalog = load_model_catalog(explicit_catalog, st.target_models_dir, &st.catalog_path);

    // Load manifest.json if present
    nlohmann::json manifest_files = nlohmann::json::object();
    const auto manifest_path      = st.target_models_dir / "manifest.json";
    if (std::filesystem::is_regular_file(manifest_path)) {
        try {
            std::ifstream ifs(manifest_path, std::ios::binary);
            if (ifs) {
                const auto mj = nlohmann::json::parse(ifs);
                if (mj.is_object() && mj.contains("files") && mj["files"].is_object()) {
                    manifest_files = mj["files"];
                }
            }
        } catch (...) {
        }
    }

    std::error_code ec;
    for (const auto& entry : catalog) {
        InstalledModelState ms;
        ms.spec = entry;

        // 1. Check manifest.json entry for this role first
        if (manifest_files.contains(entry.manifest_role) &&
            manifest_files[entry.manifest_role].is_object() &&
            manifest_files[entry.manifest_role].contains("path")) {
            const auto rel = manifest_files[entry.manifest_role]["path"].get<std::string>();
            const auto p   = st.target_models_dir / rel;
            if (std::filesystem::is_regular_file(p, ec) && !ec) {
                const uint64_t sz = std::filesystem::file_size(p, ec);
                if (!ec && sz > 0) {
                    ms.installed      = true;
                    ms.in_manifest    = true;
                    ms.installed_path = p;
                    ms.size_bytes     = sz;
                }
            }
        }

        // 2. Otherwise probe known filenames matching `gguf_template` across supported quants
        if (!ms.installed) {
            std::vector<std::string> quants = entry.supported_quants;
            if (std::find(quants.begin(), quants.end(), entry.default_quant) == quants.end()) {
                quants.insert(quants.begin(), entry.default_quant);
            }
            for (const auto& q : quants) {
                const auto p = st.target_models_dir / entry.gguf_filename_for_quant(q);
                ec.clear();
                if (std::filesystem::is_regular_file(p, ec) && !ec) {
                    const uint64_t sz = std::filesystem::file_size(p, ec);
                    if (!ec && sz > 0) {
                        ms.installed      = true;
                        ms.installed_path = p;
                        ms.size_bytes     = sz;
                        break;
                    }
                }
            }
        }

        if (ms.installed) {
            ms.installed_quant = inspect_gguf_quant_label(ms.installed_path);
            st.total_installed_bytes += ms.size_bytes;
        }

        if (entry.required) {
            ++st.required_total_count;
            if (ms.installed) ++st.required_installed_count;
        } else {
            ++st.optional_total_count;
            if (ms.installed) ++st.optional_installed_count;
        }

        st.models.push_back(std::move(ms));
    }

    st.models_ready = (st.required_total_count > 0 && st.required_installed_count == st.required_total_count);
    if (st.models_ready) {
        st.resolved_models_dir = st.target_models_dir;
    } else if (!st.python.ready()) {
        st.error_message = st.python.error_message;
    }
    return st;
}

// ============================================================================
// Stdlib-Only Python Unpacker & End-to-End C++ Model Installer / Deleter
// ============================================================================

void unpack_pytorch_checkpoint_with_python(
    const PythonRuntimeStatus&                     python,
    const std::filesystem::path&                   checkpoint_path,
    const std::filesystem::path&                   unpack_dir,
    const std::atomic<bool>*                       cancel_flag,
    const std::function<void(const std::string&)>& log_cb) {
    if (!python.ready()) {
        throw std::runtime_error(python.error_message.empty()
                                     ? std::string("Python 3.8+ is required to unpack PyTorch checkpoints.")
                                     : python.error_message);
    }

    std::error_code ec;
    std::filesystem::create_directories(unpack_dir, ec);
    ScopedTempHelperScript helper(unpack_dir.parent_path().empty() ? std::filesystem::temp_directory_path(ec) : unpack_dir.parent_path());

    std::vector<std::string> tail;
    const int rc = run_streaming_subprocess(
        {python.executable_path.string(), "-u", helper.script_path.string(),
         "unpack", checkpoint_path.string(), unpack_dir.string()},
        cancel_flag,
        [&](const std::string& raw) {
            const std::string line = trim_copy(raw);
            if (line.empty()) return;
            if (tail.size() >= 12) tail.erase(tail.begin());
            tail.push_back(line);
            if (log_cb) log_cb(line);
        });
    if (rc != 0) {
        std::ostringstream oss;
        oss << "Failed unpacking " << checkpoint_path.filename().string() << " (exit " << rc << ")";
        if (!tail.empty()) oss << ": " << tail.back();
        throw std::runtime_error(oss.str());
    }
    if (!std::filesystem::is_regular_file(unpack_dir / "index.json")) {
        throw std::runtime_error("Unpack completed without creating index.json for " + checkpoint_path.filename().string());
    }
}

std::filesystem::path install_catalog_models(
    const ModelSetupStatus&                                  setup,
    const std::vector<ModelInstallRequest>&                  requests_in,
    const std::atomic<bool>*                                 cancel_flag,
    const std::function<void(const ModelDownloadProgress&)>& progress_cb,
    bool                                                     clean_cache) {
    if (!setup.python.ready()) {
        throw std::runtime_error(setup.python.error_message.empty()
                                     ? std::string("Python 3.8+ is not available.")
                                     : setup.python.error_message);
    }
    if (setup.target_models_dir.empty()) {
        throw std::runtime_error("Target models directory is empty.");
    }

    auto requests = requests_in.empty() ? setup.missing_required_requests() : requests_in;
    if (requests.empty()) {
        return setup.target_models_dir;
    }

    // Resolve requested catalog entries
    std::vector<std::pair<ModelCatalogEntry, std::string>> jobs;
    for (const auto& req : requests) {
        const auto* ms = setup.find_model(req.model_id);
        if (!ms) {
            throw std::runtime_error("Unknown model id in catalog: " + req.model_id);
        }
        std::string q = req.quant.empty() ? ms->spec.default_quant : req.quant;
        if (!ms->spec.supports_quant(q)) {
            q = ms->spec.default_quant;
        }
        jobs.emplace_back(ms->spec, q);
    }

    std::error_code ec;
    std::filesystem::create_directories(setup.target_models_dir, ec);
    const auto staging_root = setup.target_models_dir / ".staging";
    const auto cache_dir    = staging_root / "downloads";
    const auto unpack_root  = staging_root / "unpacked";
    std::filesystem::create_directories(cache_dir, ec);
    std::filesystem::create_directories(unpack_root, ec);

    ScopedTempHelperScript helper(staging_root);

    const int total_jobs = static_cast<int>(jobs.size());
    auto emit = [&](float frac, int idx, const std::string& mid, const std::string& phase,
                    const std::string& stage, const std::string& detail,
                    double eta_sec = -1.0, const std::string& log_line = {}) {
        if (progress_cb) {
            progress_cb(ModelDownloadProgress{
                std::clamp(frac, 0.0f, 1.0f), idx, total_jobs, mid, phase, stage, detail, eta_sec, log_line});
        }
    };

    auto cleanup_dir_quiet = [](const std::filesystem::path& p) {
        std::error_code rec;
        if (!p.empty() && std::filesystem::exists(p, rec)) {
            std::filesystem::remove_all(p, rec);
        }
    };

    try {
        for (int ji = 0; ji < total_jobs; ++ji) {
            if (cancel_flag && cancel_flag->load(std::memory_order_acquire)) {
                throw PipelineCancelledException();
            }
            const auto& [entry, quant] = jobs[static_cast<size_t>(ji)];
            const int   job_num        = ji + 1;
            const float job_base       = static_cast<float>(ji) / static_cast<float>(total_jobs);
            const float job_span       = 1.0f / static_cast<float>(total_jobs);
            const std::string hdr      = "Installing " + entry.name + " (" + std::to_string(job_num) + "/" + std::to_string(total_jobs) + ")";
            const ggml_type ggml_q     = parse_quant_ggml_type(quant);
            const auto out_gguf        = setup.target_models_dir / entry.gguf_filename_for_quant(quant);

            emit(std::max(0.01f, job_base), job_num, entry.id, "Downloading", hdr,
                 "Preparing " + entry.name + " [" + quant_label_upper(quant) + "]...", -1.0,
                 "[" + std::to_string(job_num) + "/" + std::to_string(total_jobs) + "] " + entry.name + " (" + quant_label_upper(quant) + ")");

            // Phase 1: Download all checkpoint files (0% .. 60% of this model's slice)
            std::vector<std::filesystem::path> downloaded_files;
            downloaded_files.reserve(entry.files.size());
            const size_t n_files = std::max<size_t>(1, entry.files.size());

            for (size_t fi = 0; fi < entry.files.size(); ++fi) {
                if (cancel_flag && cancel_flag->load(std::memory_order_acquire)) {
                    throw PipelineCancelledException();
                }
                const auto& fspec  = entry.files[fi];
                const auto  dest_p = cache_dir / entry.id / fspec.filename;
                std::filesystem::create_directories(dest_p.parent_path(), ec);

                const float f_base = job_base + job_span * 0.60f * static_cast<float>(fi) / static_cast<float>(n_files);
                const float f_span = job_span * 0.60f / static_cast<float>(n_files);

                emit(f_base, job_num, entry.id, "Downloading", hdr,
                     "Downloading " + fspec.filename + " (" + std::to_string(fi + 1) + "/" + std::to_string(n_files) + ")...",
                     -1.0, "  [download] " + fspec.filename);

                std::vector<std::string> tail;
                const int rc = run_streaming_subprocess(
                    {setup.python.executable_path.string(), "-u", helper.script_path.string(),
                     "download", fspec.url, dest_p.string()},
                    cancel_flag,
                    [&](const std::string& raw) {
                        const std::string line = trim_copy(raw);
                        if (line.empty()) return;
                        double pct = 0.0, eta = -1.0;
                        uint64_t done = 0, tot = 0, spd = 0;
                        if (parse_dl_pct_line(line, pct, done, tot, spd, eta)) {
                            std::ostringstream det;
                            det << fspec.filename << " — " << format_bytes_human(done);
                            if (tot > 0) det << " / " << format_bytes_human(tot);
                            if (spd > 0) det << " (" << format_bytes_human(spd) << "/s)";
                            emit(f_base + f_span * static_cast<float>(pct / 100.0),
                                 job_num, entry.id, "Downloading", hdr, det.str(), eta);
                        } else if (line.rfind("DL_DONE=", 0) == 0) {
                            emit(f_base + f_span, job_num, entry.id, "Downloading", hdr,
                                 "Downloaded " + fspec.filename, 0.0, "  [ok] Downloaded " + fspec.filename);
                        } else if (line.rfind("LOG=", 0) == 0) {
                            emit(f_base, job_num, entry.id, "Downloading", hdr, line.substr(4), -1.0, "  " + line.substr(4));
                        } else {
                            if (tail.size() >= 10) tail.erase(tail.begin());
                            tail.push_back(line);
                        }
                    });
                if (rc != 0) {
                    std::ostringstream oss;
                    oss << "Download failed for " << fspec.filename << " (exit " << rc << ")";
                    if (!tail.empty()) oss << ": " << tail.back();
                    throw std::runtime_error(oss.str());
                }
                downloaded_files.push_back(dest_p);
            }

            // Helper to unpack one downloaded checkpoint into unpack_root/<id>_<fi>
            auto run_unpack = [&](size_t fi, float u_base, float u_span) -> std::filesystem::path {
                const auto udir = unpack_root / (entry.id + "_" + std::to_string(fi));
                cleanup_dir_quiet(udir);
                std::filesystem::create_directories(udir, ec);
                const auto& src_ckpt = downloaded_files[fi];
                emit(u_base, job_num, entry.id, "Unpacking", hdr,
                     "Unpacking " + src_ckpt.filename().string() + "...", -1.0,
                     "  [unpack] " + src_ckpt.filename().string());

                std::vector<std::string> tail;
                const int rc = run_streaming_subprocess(
                    {setup.python.executable_path.string(), "-u", helper.script_path.string(),
                     "unpack", src_ckpt.string(), udir.string()},
                    cancel_flag,
                    [&](const std::string& raw) {
                        const std::string line = trim_copy(raw);
                        if (line.empty()) return;
                        double pct = 0.0;
                        if (parse_unpack_pct_line(line, pct)) {
                            emit(u_base + u_span * static_cast<float>(pct / 100.0),
                                 job_num, entry.id, "Unpacking", hdr,
                                 "Unpacking " + src_ckpt.filename().string() + " (" +
                                     std::to_string(static_cast<int>(pct)) + "%)");
                        } else if (line.rfind("UNPACK_DONE=", 0) != 0) {
                            if (tail.size() >= 10) tail.erase(tail.begin());
                            tail.push_back(line);
                        }
                    });
                if (rc != 0) {
                    cleanup_dir_quiet(udir);
                    std::ostringstream oss;
                    oss << "Unpacking failed for " << src_ckpt.filename().string() << " (exit " << rc << ")";
                    if (!tail.empty()) oss << ": " << tail.back();
                    throw std::runtime_error(oss.str());
                }
                return udir;
            };

            // Phase 2 & 3: Unpack + Native C++ GGUF Conversion & Quantization (60% .. 96%)
            const float conv_base = job_base + job_span * 0.60f;
            const float conv_span = job_span * 0.36f;

            if (entry.files.empty()) {
                throw std::runtime_error("Model catalog entry '" + entry.id + "' defines no download files");
            }
            if (entry.converter == "direct_gguf") {
                emit(conv_base, job_num, entry.id, "Finalizing", hdr,
                     "Installing prebuilt GGUF " + out_gguf.filename().string() + "...");
                const auto tmp_gguf = std::filesystem::path(out_gguf.string() + ".tmp");
                std::filesystem::copy_file(downloaded_files.at(0), tmp_gguf, std::filesystem::copy_options::overwrite_existing);
                std::filesystem::rename(tmp_gguf, out_gguf, ec);
                if (ec) {
                    std::filesystem::remove(out_gguf, ec);
                    ec.clear();
                    std::filesystem::rename(tmp_gguf, out_gguf, ec);
                    if (ec) {
                        std::filesystem::remove(tmp_gguf, ec);
                        throw std::runtime_error("Failed finalizing GGUF copy: " + out_gguf.string());
                    }
                }
            } else if (entry.converter == "stem_fission") {
                emit(conv_base, job_num, entry.id, "Quantizing (C++)", hdr,
                     "Converting & quantizing " + entry.name + " [" + quant_label_upper(quant) + "] in C++...", -1.0,
                     "  [gguf-c++] Converting " + entry.id + " -> " + out_gguf.filename().string() + " (" + quant_label_upper(quant) + ")");
                convert_stem_fission_unpacked(
                    entry,
                    [&](size_t fi) -> std::filesystem::path {
                        const float seg = conv_span / static_cast<float>(std::max<size_t>(1, downloaded_files.size()));
                        return run_unpack(fi, conv_base + seg * static_cast<float>(fi), seg * 0.30f);
                    },
                    [&](size_t fi) {
                        cleanup_dir_quiet(unpack_root / (entry.id + "_" + std::to_string(fi)));
                    },
                    out_gguf,
                    ggml_q,
                    cancel_flag,
                    [&](float cfrac, const std::string& det) {
                        emit(conv_base + conv_span * cfrac, job_num, entry.id, "Quantizing (C++)", hdr, det);
                    });
            } else {
                const auto udir = run_unpack(0, conv_base, conv_span * 0.25f);
                const float q_base = conv_base + conv_span * 0.25f;
                const float q_span = conv_span * 0.75f;
                emit(q_base, job_num, entry.id, "Quantizing (C++)", hdr,
                     "Converting & quantizing " + entry.name + " [" + quant_label_upper(quant) + "] in C++...", -1.0,
                     "  [gguf-c++] Converting " + entry.id + " -> " + out_gguf.filename().string() + " (" + quant_label_upper(quant) + ")");
                auto ccb = [&](float cfrac, const std::string& det) {
                    emit(q_base + q_span * cfrac, job_num, entry.id, "Quantizing (C++)", hdr, det);
                };
                try {
                    if (entry.converter == "beat_this") {
                        convert_beat_this_unpacked(udir, out_gguf, ggml_q, cancel_flag, ccb);
                    } else if (entry.converter == "htdemucs") {
                        convert_htdemucs_unpacked(udir, out_gguf, ggml_q, cancel_flag, ccb);
                    } else if (entry.converter == "deformer") {
                        convert_deformer_unpacked(udir, out_gguf, ggml_q, cancel_flag, ccb);
                    } else if (entry.converter == "roformer") {
                        convert_roformer_unpacked(udir, out_gguf, ggml_q, cancel_flag, ccb);
                    } else {
                        throw std::runtime_error("Unsupported model converter: " + entry.converter);
                    }
                } catch (...) {
                    cleanup_dir_quiet(udir);
                    throw;
                }
                cleanup_dir_quiet(udir);
            }

            // Phase 4: Atomic manifest.json update + remove stale alternate quant files for same model
            emit(job_base + job_span * 0.96f, job_num, entry.id, "Finalizing", hdr,
                 "Verifying SHA-256 & updating manifest.json...");
            upsert_manifest_model_entry(setup.target_models_dir, entry, out_gguf);

            for (const auto& sq : entry.supported_quants) {
                const auto other_p = setup.target_models_dir / entry.gguf_filename_for_quant(sq);
                if (other_p != out_gguf && std::filesystem::is_regular_file(other_p, ec)) {
                    std::filesystem::remove(other_p, ec);
                }
            }

            if (clean_cache) {
                cleanup_dir_quiet(cache_dir / entry.id);
            }

            const uint64_t final_sz = std::filesystem::file_size(out_gguf, ec);
            emit(job_base + job_span, job_num, entry.id, "Done", hdr,
                 "Installed " + out_gguf.filename().string() + " (" + format_bytes_human(final_sz) + ")", 0.0,
                 "  [done] Installed " + out_gguf.filename().string() + " (" + format_bytes_human(final_sz) + ")");
        }
    } catch (...) {
        cleanup_dir_quiet(unpack_root);
        throw;
    }

    cleanup_dir_quiet(unpack_root);
    if (clean_cache) {
        cleanup_dir_quiet(staging_root);
    }

    emit(1.0f, total_jobs, "", "Complete", "Models Ready",
         "Installed " + std::to_string(total_jobs) + " model" + (total_jobs == 1 ? "" : "s") +
             " in " + setup.target_models_dir.string(), 0.0);
    return setup.target_models_dir;
}

uint64_t delete_catalog_model(
    const std::filesystem::path& models_dir,
    const std::string&           model_id,
    const std::filesystem::path& explicit_catalog) {
    if (models_dir.empty()) return 0;
    const auto catalog = load_model_catalog(explicit_catalog, models_dir);
    const ModelCatalogEntry* target = nullptr;
    for (const auto& e : catalog) {
        if (e.id == model_id) {
            target = &e;
            break;
        }
    }
    if (!target) {
        throw std::runtime_error("Unknown catalog model id: " + model_id);
    }

    std::unordered_set<std::string> candidate_files;
    for (const auto& q : target->supported_quants) {
        candidate_files.insert(target->gguf_filename_for_quant(q));
    }
    candidate_files.insert(target->gguf_filename_for_quant(target->default_quant));

    // Also include whatever path manifest.json currently references for this role
    const auto manifest_path = models_dir / "manifest.json";
    if (std::filesystem::is_regular_file(manifest_path)) {
        try {
            std::ifstream ifs(manifest_path, std::ios::binary);
            if (ifs) {
                const auto mj = nlohmann::json::parse(ifs);
                if (mj.is_object() && mj.contains("files") && mj["files"].is_object() &&
                    mj["files"].contains(target->manifest_role) &&
                    mj["files"][target->manifest_role].contains("path")) {
                    candidate_files.insert(mj["files"][target->manifest_role]["path"].get<std::string>());
                }
            }
        } catch (...) {
        }
    }

    uint64_t freed = 0;
    std::error_code ec;
    for (const auto& rel : candidate_files) {
        const auto p = models_dir / rel;
        ec.clear();
        if (std::filesystem::is_regular_file(p, ec) && !ec) {
            const uint64_t sz = std::filesystem::file_size(p, ec);
            if (!ec) freed += sz;
            std::filesystem::remove(p, ec);
        }
    }
    remove_manifest_model_entry(models_dir, target->manifest_role);
    return freed;
}

} // namespace stem
