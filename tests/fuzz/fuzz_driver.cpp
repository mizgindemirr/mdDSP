// Deterministic driver for the fuzz targets when libFuzzer is not available
// (MSVC, GCC). Usage:
//   mddsp_fuzz_<target> [--runs N] [--seed S] [--max-len L] [--timeout T]
//                         [--verbose] [--only N] [corpus files or directories...]
// Replays every corpus file, then runs N inputs (default 2000) from a
// xoshiro256** generator seeded with S (default 1): the same command line
// always executes the same inputs. Prints the number of executions.
//
// Abnormal ends are reported, never left waiting (Phase 9.8, CI run
// 50086836825, where the MSVC Debug job made no progress for 84 minutes
// after fuzz.rows failed):
// - an input running longer than T seconds (default 60, 0 = off) is a
//   finding (libFuzzer's -timeout);
// - an uncaught exception is reported with its message;
// - a single allocation above 2 GiB is a finding (libFuzzer's
//   -malloc_limit_mb);
// - on Windows, CRT error and assertion reports go to stderr and the system
//   error dialogs are off, so abort() cannot wait for a click (in Debug
//   builds the CRT otherwise reports abort() in a message box).
// Each writes the input to fuzz-finding.bin and ends the process with
// libFuzzer's status codes: 70 for a timeout, 77 otherwise (std::_Exit, not
// abort(), so no signal, crash report or dialog is involved). Oracle
// failures (fuzz::finding) still call abort(). --self-test
// hang|uncaught|oversize triggers one report on purpose; CTest uses that to
// check the reporting itself.
#include <atomic>
#include <chrono>
#include <exception>
#include <thread>
#include <typeinfo>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <algorithm>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <new>
#include <string>
#include <vector>

#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#endif
#if defined(_MSC_VER)
#include <crtdbg.h>
#endif

extern "C" int LLVMFuzzerTestOneInput(const std::uint8_t* data, std::size_t size);

namespace {
// The input being executed, for the reports below. Set before each call.
std::atomic<const std::uint8_t*> g_data{nullptr};
std::atomic<std::size_t> g_size{0};
std::atomic<long long> g_index{-1};  // corpus inputs are negative: -1 - file number
std::atomic<long long> g_started_ns{0};

long long now_ns() {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

void save_current_input() {
    const std::uint8_t* data = g_data.load();
    std::ofstream f("fuzz-finding.bin", std::ios::binary);
    if (data != nullptr) f.write(reinterpret_cast<const char*>(data), static_cast<std::streamsize>(g_size.load()));
}

constexpr int kFindingStatus = 77;  // libFuzzer -error_exitcode
constexpr int kTimeoutStatus = 70;  // libFuzzer -timeout_exitcode

[[noreturn]] void report_and_exit(const char* what, int status) {
    std::fprintf(stderr, "==FUZZ FINDING: %s (input %lld, %zu bytes; written to fuzz-finding.bin)\n", what, g_index.load(),
                 g_size.load());
    std::fflush(stderr);
    save_current_input();
    std::fflush(nullptr);
    std::_Exit(status);
}

void on_terminate() {
    static char message[512];
    std::snprintf(message, sizeof message, "uncaught exception");
    if (const std::exception_ptr e = std::current_exception()) {
        try {
            std::rethrow_exception(e);
        } catch (const std::exception& x) {
            std::snprintf(message, sizeof message, "uncaught exception %s: %s", typeid(x).name(), x.what());
        } catch (...) {
            std::snprintf(message, sizeof message, "uncaught exception of a non-standard type");
        }
    }
    report_and_exit(message, kFindingStatus);
}

void no_interactive_error_reports() {
#if defined(_WIN32)
    SetErrorMode(SEM_FAILCRITICALERRORS | SEM_NOGPFAULTERRORBOX | SEM_NOOPENFILEERRORBOX);
    // abort() (fuzz::finding, failed assertions): keep the message, exit
    // with status 3, no __fastfail crash report (0xc0000409).
    _set_error_mode(_OUT_TO_STDERR);
    _set_abort_behavior(0, _CALL_REPORTFAULT);
#endif
#if defined(_MSC_VER)
    for ([[maybe_unused]] const int type : {_CRT_WARN, _CRT_ERROR, _CRT_ASSERT}) {  // no-ops in release CRTs
        (void)_CrtSetReportMode(type, _CRTDBG_MODE_FILE);
        (void)_CrtSetReportFile(type, _CRTDBG_FILE_STDERR);
    }
#endif
}

void start_watchdog(double limit_seconds) {
    if (!(limit_seconds > 0)) return;
    const long long limit_ns = static_cast<long long>(limit_seconds * 1e9);
    std::thread([limit_ns, limit_seconds] {
        static char message[128];
        for (;;) {
            std::this_thread::sleep_for(std::chrono::milliseconds(100));
            const long long started = g_started_ns.load();
            if (started != 0 && now_ns() - started > limit_ns) {
                std::snprintf(message, sizeof message, "input exceeded the %.0f s per-input time limit", limit_seconds);
                report_and_exit(message, kTimeoutStatus);
            }
        }
    }).detach();
}

void run_one(const std::uint8_t* data, std::size_t size, long long index) {
    g_data = data;
    g_size = size;
    g_index = index;
    g_started_ns = now_ns();
    LLVMFuzzerTestOneInput(data, size);
    g_started_ns = 0;
}
}  // namespace

// Allocation limit, as libFuzzer's -malloc_limit_mb (which defaults to the CI
// job's -rss_limit_mb=2048): a single new-expression above 2 GiB is a
// finding. Without it, Windows commits tens of GiB that Linux refuses, so an
// unbounded allocation passed here and failed only in CI (fuzz.rows, Phase
// 9.8). Every operator new and delete form is replaced, the aligned ones
// with an over-allocation on malloc, so each pair stays consistent.
// ThreadSanitizer's runtime defines the global operator new and delete
// itself, so replacing them there is a duplicate definition at link time
// (CI run 50113051118, clang-tsan; the allocation counter has the same split,
// CI-014). Under TSan the same 2 GiB limit is the runtime's
// max_allocation_size_mb, which reports and stops the process.
#if defined(__SANITIZE_THREAD__)
#define MDDSP_FUZZ_TSAN 1
#elif defined(__has_feature)
#if __has_feature(thread_sanitizer)
#define MDDSP_FUZZ_TSAN 1
#endif
#endif
#ifndef MDDSP_FUZZ_TSAN
#define MDDSP_FUZZ_TSAN 0
#endif

namespace {
constexpr std::size_t kAllocationLimit = std::size_t{2048} << 20;
}  // namespace

#if MDDSP_FUZZ_TSAN
extern "C" const char* __tsan_default_options() { return "max_allocation_size_mb=2048"; }
#else
namespace {
[[noreturn]] void report_allocation_and_exit(std::size_t bytes);

[[noreturn]] void over_limit(std::size_t bytes) { report_allocation_and_exit(bytes); }

void* plain_allocate(std::size_t bytes) {
    if (bytes > kAllocationLimit) over_limit(bytes);
    return std::malloc(bytes != 0 ? bytes : 1);
}

void* aligned_allocate(std::size_t bytes, std::align_val_t al) {
    if (bytes > kAllocationLimit) over_limit(bytes);
    const std::size_t align = std::max(static_cast<std::size_t>(al), alignof(void*));
    void* raw = std::malloc(bytes + align + sizeof(void*));  // bytes <= 2 GiB: cannot wrap
    if (raw == nullptr) return nullptr;
    const std::uintptr_t addr = (reinterpret_cast<std::uintptr_t>(raw) + sizeof(void*) + align - 1) & ~(std::uintptr_t{align} - 1);
    reinterpret_cast<void**>(addr)[-1] = raw;
    return reinterpret_cast<void*>(addr);
}

void aligned_release(void* p) noexcept {
    if (p != nullptr) std::free(static_cast<void**>(p)[-1]);
}

template <class F>
void* or_throw(F allocate) {
    if (void* p = allocate()) return p;
    throw std::bad_alloc();
}
}  // namespace

void* operator new(std::size_t n) { return or_throw([&] { return plain_allocate(n); }); }
void* operator new[](std::size_t n) { return or_throw([&] { return plain_allocate(n); }); }
void* operator new(std::size_t n, const std::nothrow_t&) noexcept { return plain_allocate(n); }
void* operator new[](std::size_t n, const std::nothrow_t&) noexcept { return plain_allocate(n); }
void* operator new(std::size_t n, std::align_val_t a) { return or_throw([&] { return aligned_allocate(n, a); }); }
void* operator new[](std::size_t n, std::align_val_t a) { return or_throw([&] { return aligned_allocate(n, a); }); }
void* operator new(std::size_t n, std::align_val_t a, const std::nothrow_t&) noexcept { return aligned_allocate(n, a); }
void* operator new[](std::size_t n, std::align_val_t a, const std::nothrow_t&) noexcept { return aligned_allocate(n, a); }
void operator delete(void* p) noexcept { std::free(p); }
void operator delete[](void* p) noexcept { std::free(p); }
void operator delete(void* p, std::size_t) noexcept { std::free(p); }
void operator delete[](void* p, std::size_t) noexcept { std::free(p); }
void operator delete(void* p, const std::nothrow_t&) noexcept { std::free(p); }
void operator delete[](void* p, const std::nothrow_t&) noexcept { std::free(p); }
void operator delete(void* p, std::align_val_t) noexcept { aligned_release(p); }
void operator delete[](void* p, std::align_val_t) noexcept { aligned_release(p); }
void operator delete(void* p, std::size_t, std::align_val_t) noexcept { aligned_release(p); }
void operator delete[](void* p, std::size_t, std::align_val_t) noexcept { aligned_release(p); }
void operator delete(void* p, std::align_val_t, const std::nothrow_t&) noexcept { aligned_release(p); }
void operator delete[](void* p, std::align_val_t, const std::nothrow_t&) noexcept { aligned_release(p); }
#endif  // MDDSP_FUZZ_TSAN

namespace {
struct Xoshiro {
    std::uint64_t s[4];
    explicit Xoshiro(std::uint64_t seed) {
        for (auto& v : s) {  // splitmix64
            seed += 0x9E3779B97F4A7C15ull;
            std::uint64_t z = seed;
            z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
            z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
            v = z ^ (z >> 31);
        }
    }
    static std::uint64_t rotl(std::uint64_t x, int k) { return (x << k) | (x >> (64 - k)); }
    std::uint64_t next() {
        const std::uint64_t r = rotl(s[1] * 5, 7) * 9, t = s[1] << 17;
        s[2] ^= s[0];
        s[3] ^= s[1];
        s[1] ^= s[2];
        s[0] ^= s[3];
        s[2] ^= t;
        s[3] = rotl(s[3], 45);
        return r;
    }
};
}  // namespace

#if !MDDSP_FUZZ_TSAN
namespace {
[[noreturn]] void report_allocation_and_exit(std::size_t bytes) {
    static char message[160];
    std::snprintf(message, sizeof message, "allocation of %zu bytes exceeds the %zu MiB limit (libFuzzer -malloc_limit_mb)",
                  bytes, kAllocationLimit >> 20);
    report_and_exit(message, kFindingStatus);
}
}  // namespace
#endif

int main(int argc, char** argv) {
    no_interactive_error_reports();
    std::set_terminate(on_terminate);
    std::uint64_t runs = 2000, seed = 1;
    double timeout_seconds = 60;
    std::string self_test;
    std::size_t max_len = 512;
    bool verbose = false;
    long long only = -1;  // --only N: write run N to fuzz-run-N.bin and execute just it
    std::vector<std::string> corpus;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--runs" && i + 1 < argc) runs = std::strtoull(argv[++i], nullptr, 10);
        else if (a == "--seed" && i + 1 < argc) seed = std::strtoull(argv[++i], nullptr, 10);
        else if (a == "--max-len" && i + 1 < argc) max_len = std::strtoull(argv[++i], nullptr, 10);
        else if (a == "--timeout" && i + 1 < argc) timeout_seconds = std::strtod(argv[++i], nullptr);
        else if (a == "--self-test" && i + 1 < argc) self_test = argv[++i];
        else if (a == "--verbose") verbose = true;
        else if (a == "--only" && i + 1 < argc) only = std::strtoll(argv[++i], nullptr, 10);  // run index before each input, to locate hangs
        else if (std::filesystem::is_directory(a)) {
            std::vector<std::string> files;  // a corpus directory: every file, in a fixed order
            for (const auto& e : std::filesystem::directory_iterator(a))
                if (e.is_regular_file() && e.path().filename() != "README.md") files.push_back(e.path().string());
            std::sort(files.begin(), files.end());
            corpus.insert(corpus.end(), files.begin(), files.end());
        } else corpus.push_back(a);
    }
    start_watchdog(timeout_seconds);
    if (!self_test.empty()) {  // checks of the reporting above; each ends the process
        static const std::uint8_t marker[4] = {'t', 'e', 's', 't'};
        g_data = marker;
        g_size = sizeof marker;
        g_index = 0;
        g_started_ns = now_ns();
        if (self_test == "hang") {
            for (;;) std::this_thread::sleep_for(std::chrono::milliseconds(50));
        } else if (self_test == "uncaught") {
            throw std::bad_alloc();
        } else if (self_test == "oversize") {
            ::operator delete(::operator new(kAllocationLimit + 1));  // stops in operator new
        }
        std::fprintf(stderr, "unknown --self-test %s\n", self_test.c_str());
        return 2;
    }
    const auto start = std::chrono::steady_clock::now();
    std::uint64_t executed = 0;
    long long file_number = 0;
    for (const auto& path : corpus) {
        std::ifstream f(path, std::ios::binary);
        const std::vector<char> bytes((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
        if (verbose) {
            std::fprintf(stderr, "corpus %s (%zu bytes)\n", path.c_str(), bytes.size());
            std::fflush(stderr);
        }
        run_one(reinterpret_cast<const std::uint8_t*>(bytes.data()), bytes.size(), -1 - file_number++);
        ++executed;
    }
    Xoshiro rng(seed);
    std::vector<std::uint8_t> buf;
    for (std::uint64_t r = 0; r < runs; ++r) {
        const std::size_t len = static_cast<std::size_t>(rng.next() % (max_len + 1));
        buf.resize(len);
        for (std::size_t i = 0; i < len; i += 8) {
            const std::uint64_t v = rng.next();
            std::memcpy(buf.data() + i, &v, len - i < 8 ? len - i : 8);
        }
        if (only >= 0) {
            if (static_cast<long long>(r) != only) continue;
            std::ofstream("fuzz-run-" + std::to_string(r) + ".bin", std::ios::binary)
                .write(reinterpret_cast<const char*>(buf.data()), static_cast<std::streamsize>(len));
        }
        if (verbose) {
            std::fprintf(stderr, "run %llu (%zu bytes)\n", static_cast<unsigned long long>(r), len);
            std::fflush(stderr);
        }
        run_one(buf.data(), buf.size(), static_cast<long long>(r));
        ++executed;
    }
    const double secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
    std::printf("executed %llu inputs (%zu corpus files, seed %llu) in %.2f s\n",
                static_cast<unsigned long long>(executed), corpus.size(), static_cast<unsigned long long>(seed), secs);
    return 0;
}
