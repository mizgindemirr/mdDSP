// Allocation instrumentation for the execution paths documented as
// allocation-free (Phase 9.3). A separate executable linked with the
// allocation counter (tests/alloc/counter), which must not affect the other
// test programs.
//
// Each case constructs its plan or object first (construction may allocate),
// runs the operation once (first-touch, lazy state), then counts the
// allocations of `kRepeats` further calls. A documented allocation-free path
// must make zero. The operations measured are out-of-line library functions
// (libmddsp), so no allocation inside them can be omitted by the compiler
// at the call site in this file; positive controls below check that the
// counter does see allocations under the same build options (CI-013).

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdio>
#include <cstdint>
#include <functional>
#include <limits>
#include <new>
#include <span>
#include <stdexcept>
#include <string>
#include <system_error>
#include <vector>

#include "counter/alloc_counter.hpp"
#include "mddsp/mddsp.hpp"

namespace mddsp {
namespace {

constexpr int kRepeats = 5;
constexpr std::size_t kCalls = kRepeats;  // allocations of kRepeats calls that allocate once each

/// Allocations made by kRepeats calls of `f`, after one uncounted call.
std::size_t allocations(const std::function<void()>& f) {
    f();
    const std::size_t before = alloc_counter::count();
    for (int i = 0; i < kRepeats; ++i) f();
    return alloc_counter::count() - before;
}

std::vector<Complex<double>> signal(std::size_t n) {
    std::vector<Complex<double>> x(n);
    for (std::size_t i = 0; i < n; ++i) x[i] = {std::sin(0.1 * static_cast<double>(i)), std::cos(0.3 * static_cast<double>(i))};
    return x;
}

std::vector<double> real_signal(std::size_t n) {
    std::vector<double> x(n);
    for (std::size_t i = 0; i < n; ++i) x[i] = std::sin(0.1 * static_cast<double>(i)) + 0.01 * static_cast<double>(i);
    return x;
}

TEST(Allocations, FftPlanExecute) {
    for (std::size_t n : {1024u, 1000u}) {  // radix-2, mixed radix: workspace_size() == 0
        const FftPlan<double> plan(n);
        ASSERT_EQ(plan.workspace_size(), 0u);
        const auto x = signal(n);
        std::vector<Complex<double>> y(n);
        EXPECT_EQ(allocations([&] { plan.execute(x, y, Direction::forward); }), 0u) << n;
        EXPECT_EQ(allocations([&] { plan.execute_inplace(y, Direction::inverse); }), 0u) << n;
    }
    const FftPlan<double> blue(1009);  // Bluestein: allocation-free with a workspace
    std::vector<Complex<double>> ws(blue.workspace_size());
    const auto x = signal(1009);
    std::vector<Complex<double>> y(1009);
    EXPECT_EQ(allocations([&] { blue.execute(x, y, Direction::forward, Normalization::backward, ws); }), 0u);
}

TEST(Allocations, FftPlanWithThreadPool) {
    // Documented: "Execution ... allocation-free". The pool path builds
    // std::function objects for parallel_for; measured, not assumed.
    const std::size_t n = std::size_t{1} << 15;
    const FftPlan<double> plan(n);
    ThreadPool pool(4);
    const auto x = signal(n);
    std::vector<Complex<double>> y(n);
    const std::size_t a = allocations([&] { plan.execute(x, y, Direction::forward, Normalization::backward, pool); });
    RecordProperty("fft_pool_allocations_per_5_calls", static_cast<int>(a));
    EXPECT_EQ(a, 0u);
}

TEST(Allocations, RealFftAndDctWithWorkspace) {
    const RealFftPlan<double> even(1024);
    ASSERT_EQ(even.workspace_size(), 0u);
    const auto x = real_signal(1024);
    std::vector<Complex<double>> X(even.spectrum_size());
    std::vector<double> y(1024);
    EXPECT_EQ(allocations([&] { even.forward(x, X); }), 0u);
    EXPECT_EQ(allocations([&] { even.inverse(X, y); }), 0u);

    const DctPlan<double> dct(1000);
    std::vector<Complex<double>> ws(dct.workspace_size());
    const auto d = real_signal(1000);
    std::vector<double> c(1000);
    EXPECT_EQ(allocations([&] { dct.forward(d, c, Normalization::backward, ws); }), 0u);
}

TEST(Allocations, StreamingFilters) {
    const auto x = real_signal(4096);
    std::vector<double> y(4096);
    const std::vector<double> taps(63, 1.0 / 63);
    FirFilter<double> fir(taps);
    EXPECT_EQ(allocations([&] { fir.process(x, y); }), 0u);
    const std::vector<double> sos{1, 2, 1, 1, -0.5, 0.25, 1, 0, -1, 1, 0.1, 0.3};
    SosFilter<double> sf(sos);
    EXPECT_EQ(allocations([&] { sf.process(x, y); }), 0u);
    IirFilter<double> iir(std::vector<double>{1, 0.5}, std::vector<double>{1, -0.3});
    EXPECT_EQ(allocations([&] { iir.process(x, y); }), 0u);
    FftFirFilter<double> ols(std::vector<double>(511, 1.0 / 511), 256);
    EXPECT_EQ(allocations([&] { ols.process(std::span<const double>(x).first(4096), y); }), 0u);
    FilterBank<SosFilter<double>> bank(sf, 4);
    std::vector<double> rows(4 * 1024, 0.5), out(4 * 1024);
    const RowView<const double> in = RowView<const double>::contiguous(rows.data(), 4, 1024);
    const RowView<double> o = RowView<double>::contiguous(out.data(), 4, 1024);
    EXPECT_EQ(allocations([&] { bank.process(in, o); }), 0u);
}

TEST(Allocations, AdaptiveAndResampler) {
    const auto x = real_signal(2048);
    std::vector<double> d(2048), y(2048), e(2048);
    for (std::size_t i = 1; i < 2048; ++i) d[i] = x[i] + 0.5 * x[i - 1];
    adaptive::LmsFilter<double> lms(8, 0.01);
    EXPECT_EQ(allocations([&] { lms.process(x, d, y, e); }), 0u);
    adaptive::NlmsFilter<double> nlms(8, 0.5);
    EXPECT_EQ(allocations([&] { nlms.process(x, d, y, e); }), 0u);
    adaptive::RlsFilter<double> rls(8);
    EXPECT_EQ(allocations([&] { rls.process(x, d, y, e); }), 0u);
    PolyphaseResampler<double> rs(3, 2, resample_filter(3, 2));
    std::vector<double> out(rs.max_output(2048));
    EXPECT_EQ(allocations([&] { static_cast<void>(rs.process(x, out)); }), 0u);
}

TEST(Allocations, FeaturePlansWithWorkspace) {
    audio::SpectrogramOptions o;
    o.n_fft = 512;
    o.hop = 128;
    const audio::SpectrogramPlan<double> plan(o);
    const auto x = real_signal(8000);
    std::vector<double> out(plan.output_size(x.size()));
    std::vector<Complex<double>> ws(plan.workspace_size(x.size()));
    EXPECT_EQ(allocations([&] { plan.execute(x, out, ws); }), 0u);
    const audio::CepstralPlan<double> cep(40, 13);
    std::vector<double> energies(10 * 40, 1.0), coeff(10 * 13);
    std::vector<Complex<double>> cws(cep.workspace_size(10));
    EXPECT_EQ(allocations([&] { cep.execute(energies, coeff, cws); }), 0u);
}

TEST(Allocations, GraphProcess) {
    Graph<double> g(256);
    const auto in = g.input();
    const std::vector<double> taps(31, 1.0 / 31);
    g.output(g.add_sum(g.add_gain(g.add_fir(in, taps), 0.5), in));
    g.compile();
    const auto x = real_signal(256);
    std::vector<double> y(256);
    EXPECT_EQ(allocations([&] { g.process(x, y); }), 0u);
}


// ---------------------------------------------------------------------------
// The instrumentation itself (CI-003, CI-013, CI-014). Every allocation form
// must be counted exactly once and released through the matching
// deallocation function; under AddressSanitizer a mismatched pair aborts.

using alloc_counter::escape;

constexpr std::align_val_t kAlign128{128};

struct alignas(64) Overaligned {
    unsigned char bytes[64];
};

void* volatile g_sink = nullptr;  // keeps direct calls observable

#define REQUIRE_FAILURE_INJECTION()                                                                     \
    do {                                                                                                \
        if (!alloc_counter::supports_failure_injection())                                               \
            GTEST_SKIP() << "failure injection needs the replaced-operator backend; this build counts " \
                         << "with " << alloc_counter::backend_name();                                   \
    } while (0)

TEST(AllocationInstrumentation, ReportsItsBackend) {
    RecordProperty("backend", alloc_counter::backend_name());
    std::printf("[ info ] allocation counter backend: %s\n", alloc_counter::backend_name());
    EXPECT_NE(std::string(alloc_counter::backend_name()), "");
}

TEST(AllocationInstrumentation, EveryAllocationFormIsCountedOnce) {
    // Direct calls of the replaceable functions are not new-expressions and
    // may not be omitted; each is paired with its deallocation function.
    EXPECT_EQ(allocations([] { g_sink = ::operator new(24); ::operator delete(g_sink); }), kCalls);
    EXPECT_EQ(allocations([] { g_sink = ::operator new(24); ::operator delete(g_sink, 24); }), kCalls);
    EXPECT_EQ(allocations([] { g_sink = ::operator new[](24); ::operator delete[](g_sink); }), kCalls);
    EXPECT_EQ(allocations([] { g_sink = ::operator new[](24); ::operator delete[](g_sink, 24); }), kCalls);
    EXPECT_EQ(allocations([] { g_sink = ::operator new(24, std::nothrow); ::operator delete(g_sink, std::nothrow); }), kCalls);
    EXPECT_EQ(allocations([] { g_sink = ::operator new(24, std::nothrow); ::operator delete(g_sink); }), kCalls);
    EXPECT_EQ(allocations([] { g_sink = ::operator new[](24, std::nothrow); ::operator delete[](g_sink, std::nothrow); }),
              kCalls);
    EXPECT_EQ(allocations([] { g_sink = ::operator new[](24, std::nothrow); ::operator delete[](g_sink); }), kCalls);
    EXPECT_EQ(allocations([] { g_sink = ::operator new(24, kAlign128); ::operator delete(g_sink, kAlign128); }), kCalls);
    EXPECT_EQ(allocations([] { g_sink = ::operator new(24, kAlign128); ::operator delete(g_sink, 24, kAlign128); }), kCalls);
    EXPECT_EQ(allocations([] { g_sink = ::operator new[](24, kAlign128); ::operator delete[](g_sink, kAlign128); }), kCalls);
    EXPECT_EQ(allocations([] { g_sink = ::operator new[](24, kAlign128); ::operator delete[](g_sink, 24, kAlign128); }),
              kCalls);
    EXPECT_EQ(allocations([] {
                  g_sink = ::operator new(24, kAlign128, std::nothrow);
                  ::operator delete(g_sink, kAlign128, std::nothrow);
              }),
              kCalls);
    EXPECT_EQ(allocations([] {
                  g_sink = ::operator new[](24, kAlign128, std::nothrow);
                  ::operator delete[](g_sink, kAlign128, std::nothrow);
              }),
              kCalls);
}

TEST(AllocationInstrumentation, NewExpressionsAreCountedOnce) {
    // The pointer escapes, so the allocation may not be omitted (CI-013: with
    // `delete new int(1)` Clang omitted the allocation and the count was 0).
    EXPECT_EQ(allocations([] { delete escape(new int(1)); }), kCalls);
    EXPECT_EQ(allocations([] { delete[] escape(new int[7]); }), kCalls);
    EXPECT_EQ(allocations([] { delete escape(new (std::nothrow) int(1)); }), kCalls);
    EXPECT_EQ(allocations([] { delete[] escape(new (std::nothrow) int[7]); }), kCalls);
    EXPECT_EQ(allocations([] { delete escape(new Overaligned{}); }), kCalls);
    EXPECT_EQ(allocations([] { delete[] escape(new Overaligned[3]); }), kCalls);
    EXPECT_EQ(allocations([] { delete escape(new (std::nothrow) Overaligned{}); }), kCalls);
    EXPECT_EQ(allocations([] { delete[] escape(new (std::nothrow) Overaligned[3]); }), kCalls);
}

TEST(AllocationInstrumentation, UnescapedNewExpressionsMayBeOmitted) {
    // Documents the optimisation behind CI-013 instead of depending on it:
    // a new-expression whose pointer never escapes allocates once per call
    // or, where the compiler omits it ([expr.new]/10), not at all. Both are
    // correct; anything else would be a counter error.
    const std::size_t scalar = allocations([] { delete new int(1); });
    const std::size_t array = allocations([] { delete[] new int[7]; });
    RecordProperty("unescaped_scalar_new", static_cast<int>(scalar));
    RecordProperty("unescaped_array_new", static_cast<int>(array));
    std::printf("[ info ] unescaped new-expressions counted: scalar %zu, array %zu (of %zu calls)\n", scalar, array,
                kCalls);
    EXPECT_TRUE(scalar == 0 || scalar == kCalls) << scalar;
    EXPECT_TRUE(array == 0 || array == kCalls) << array;
}

TEST(AllocationInstrumentation, PositiveControlsAreCounted) {
    // Code that must allocate, including inside the library (other translation unit).
    // At least one allocation per call: a checked standard library (MSVC
    // debug iterators) also allocates a container proxy per container.
    std::size_t n = allocations([] {
        std::vector<double> v(1000, 1.0);
        g_sink = escape(v.data());
    });
    EXPECT_GE(n, kCalls);
    n = allocations([] {
        std::string s(1000, 'x');  // beyond any small-string buffer
        g_sink = escape(s.data());
    });
    EXPECT_GE(n, kCalls);
    n = allocations([] {
        const FftPlan<double> plan(1000);  // mixed-radix plan: twiddle tables on the heap
        g_sink = const_cast<FftPlan<double>*>(escape(&plan));
    });
    EXPECT_GE(n, kCalls);
}

TEST(AllocationInstrumentation, NegativeControlsCountZero) {
    std::vector<double> v(1000, 1.0);
    double acc = 0;
    EXPECT_EQ(allocations([&] {
                  for (double& x : v) x = x * 0.5 + 1.0;
                  for (double x : v) acc += x;
              }),
              0u);
    std::array<double, 64> stack{};
    EXPECT_EQ(allocations([&] {
                  std::span<double> s(stack);
                  std::fill(s.begin(), s.end(), acc);
              }),
              0u);
    g_sink = escape(&acc);
}

TEST(AllocationInstrumentation, StandardLibraryNothrowAllocationsAreCounted) {
    // The path of the CI-003 failure: std::stable_sort takes a temporary buffer
    // from the nothrow operator new.
    std::vector<int> v(100000);
    EXPECT_GE(allocations([&] {
                  for (std::size_t i = 0; i < v.size(); ++i) v[i] = static_cast<int>((i * 7919u) % 1000u);
                  std::stable_sort(v.begin(), v.end());
              }),
              kCalls);
    EXPECT_TRUE(std::is_sorted(v.begin(), v.end()));
}

TEST(AllocationInstrumentation, ZeroSizeAllocationsAreDistinctAndNonNull) {
    void* a = ::operator new(0);
    void* b = ::operator new(0);
    void* c = ::operator new[](0, std::nothrow);
    void* d = ::operator new(0, std::align_val_t{256});
    ASSERT_NE(a, nullptr);
    ASSERT_NE(b, nullptr);
    ASSERT_NE(c, nullptr);
    ASSERT_NE(d, nullptr);
    EXPECT_NE(a, b);
    EXPECT_EQ(reinterpret_cast<std::uintptr_t>(d) % 256u, 0u);
    ::operator delete(a);
    ::operator delete(b);
    ::operator delete[](c);
    ::operator delete(d, std::align_val_t{256});
}

TEST(AllocationInstrumentation, ExtendedAlignmentIsHonoured) {
    for (std::size_t al = 16; al <= 4096; al *= 2) {
        const std::align_val_t a{al};
        void* p = ::operator new(3 * al + 1, a);
        void* q = ::operator new[](al, a, std::nothrow);
        ASSERT_NE(q, nullptr);
        EXPECT_EQ(reinterpret_cast<std::uintptr_t>(p) % al, 0u) << al;
        EXPECT_EQ(reinterpret_cast<std::uintptr_t>(q) % al, 0u) << al;
        ::operator delete(p, 3 * al + 1, a);
        ::operator delete[](q, a);
    }
    auto* o = escape(new Overaligned[2]);
    EXPECT_EQ(reinterpret_cast<std::uintptr_t>(o) % alignof(Overaligned), 0u);
    delete[] o;
}

int g_handler_calls = 0;
void counting_handler() { ++g_handler_calls; }  // returns: the allocation is retried

TEST(AllocationInstrumentation, FailureThrowsOrReturnsNull) {
    REQUIRE_FAILURE_INJECTION();
    // Failure is injected, not provoked by exhausting the heap (which
    // AddressSanitizer reports as an error of its own by default).
    const std::new_handler saved = std::set_new_handler(nullptr);
    alloc_counter::fail_nth(1);
    bool threw = false;
    try {
        g_sink = ::operator new(16);
        ::operator delete(g_sink);
    } catch (const std::bad_alloc&) {
        threw = true;
    }
    EXPECT_TRUE(threw);
    alloc_counter::fail_nth(1);
    threw = false;
    try {
        g_sink = ::operator new[](16, std::align_val_t{64});
        ::operator delete[](g_sink, std::align_val_t{64});
    } catch (const std::bad_alloc&) {
        threw = true;
    }
    EXPECT_TRUE(threw);
    alloc_counter::fail_nth(1);
    EXPECT_EQ(::operator new(16, std::nothrow), nullptr);
    alloc_counter::fail_nth(1);
    EXPECT_EQ(::operator new[](16, std::align_val_t{64}, std::nothrow), nullptr);
    EXPECT_FALSE(alloc_counter::failure_pending());

    // With a new_handler installed the failed attempt calls it and retries.
    std::set_new_handler(counting_handler);
    g_handler_calls = 0;
    alloc_counter::fail_nth(1);
    void* p = ::operator new(16);
    EXPECT_NE(p, nullptr);
    EXPECT_EQ(g_handler_calls, 1);
    ::operator delete(p);
    std::set_new_handler(saved);
}

// ---------------------------------------------------------------------------
// ThreadPool under resource exhaustion (CI-015). Starting a worker allocates
// (the std::thread state); an allocation failure at any point of the
// constructor must stop and join the workers already started and propagate
// the exception, without std::terminate; the process must stay usable.

TEST(ThreadPoolResources, ConstructorFailureAtEveryAllocationIsClean) {
    REQUIRE_FAILURE_INJECTION();
#if defined(_MSVC_STL_VERSION) && defined(_ITERATOR_DEBUG_LEVEL) && _ITERATOR_DEBUG_LEVEL == 2
    // MSVC debug iterators: the first allocation is the container proxy of
    // the pool's std::vector member, made in the vector's noexcept default
    // constructor, so its failure calls std::terminate inside the standard
    // library before any mdDSP code runs (CI-019; every std container behaves
    // so in this mode). The injection starts at the next allocation.
    constexpr std::size_t first = 2;
    RecordProperty("skipped_injection_points", "1 (MSVC debug container proxy)");
#else
    constexpr std::size_t first = 1;
#endif
    std::size_t failures = 0;
    for (std::size_t k = first; k <= 40; ++k) {
        alloc_counter::fail_nth(k);
        try {
            ThreadPool pool(8);
            alloc_counter::fail_nth(0);
            std::vector<int> seen(64, 0);
            pool.parallel_for(seen.size(), [&](std::size_t i) { seen[i] += 1; });
            EXPECT_EQ(std::count(seen.begin(), seen.end(), 1), 64) << k;
        } catch (const std::bad_alloc&) {
            ++failures;
        } catch (const std::system_error&) {
            ++failures;  // the platform may report the failed start this way
        }
        alloc_counter::fail_nth(0);
    }
    EXPECT_GT(failures, 0u) << "no injected failure reached the constructor";
    ThreadPool after(4);  // the process is still able to start threads
    std::vector<int> seen(32, 0);
    after.parallel_for(seen.size(), [&](std::size_t i) { seen[i] = 1; });
    EXPECT_EQ(std::count(seen.begin(), seen.end(), 1), 32);
}

TEST(ThreadPoolResources, ImpossibleSizeFailsBeforeStartingThreads) {
    // A request no vector can hold fails in reserve(), before any thread.
    EXPECT_THROW(ThreadPool{std::numeric_limits<std::size_t>::max()}, std::length_error);
    ThreadPool after(2);
    EXPECT_EQ(after.size(), 2u);
}

// ---------------------------------------------------------------------------
// Size validation before allocation (Phase 9.8; CI run 50086836825). A
// constructor that allocated linear-size members before validating a matrix
// size asked for 32-96 GiB: this development machine granted it, so the
// unit test passed here, and the CI runners refused it (std::bad_alloc).
// Here the counter refuses every request above 64 MiB without reaching
// malloc, so such a regression fails with std::bad_alloc instead of
// allocating, and the largest request is checked as well. Each case must
// throw its documented exception.

constexpr std::size_t kMaxSize = std::numeric_limits<std::size_t>::max();
constexpr std::size_t kRefuseAbove = std::size_t{64} << 20;

class SizeChecksBeforeAllocation : public ::testing::Test {
protected:
    void SetUp() override {
        REQUIRE_FAILURE_INJECTION();
        alloc_counter::refuse_larger_than(kRefuseAbove);
    }
    void TearDown() override { alloc_counter::refuse_larger_than(0); }
};

#define EXPECT_REJECTED_BEFORE_ALLOCATING(statement, exception)                                              \
    do {                                                                                                     \
        alloc_counter::reset_largest_request();                                                              \
        EXPECT_THROW(statement, exception);                                                                  \
        EXPECT_LE(alloc_counter::largest_request(), kRefuseAbove) << "requested before rejecting: " #statement; \
    } while (0)

TEST_F(SizeChecksBeforeAllocation, AdaptiveFilterDimensions) {
    // SC-028: taps * taps wrapped at 2^32; at 2^31 it does not wrap, but no
    // vector can hold 2^62 doubles, so it is rejected before w_ and line_.
    EXPECT_REJECTED_BEFORE_ALLOCATING(adaptive::RlsFilter<double>(std::size_t{1} << 32, 0.99, 1.0), std::length_error);
    EXPECT_REJECTED_BEFORE_ALLOCATING(adaptive::RlsFilter<double>(std::size_t{1} << 31, 0.99, 1.0), std::length_error);
    EXPECT_REJECTED_BEFORE_ALLOCATING(adaptive::RlsFilter<float>(std::size_t{1} << 32, 0.99, 1.0), std::length_error);
    EXPECT_REJECTED_BEFORE_ALLOCATING(adaptive::RlsFilter<double>(kMaxSize, 0.99, 1.0), std::length_error);
    EXPECT_REJECTED_BEFORE_ALLOCATING(adaptive::KalmanFilter(std::size_t{1} << 32, 1), std::length_error);
    EXPECT_REJECTED_BEFORE_ALLOCATING(adaptive::KalmanFilter(1, std::size_t{1} << 32), std::length_error);
    EXPECT_REJECTED_BEFORE_ALLOCATING(adaptive::KalmanFilter(std::size_t{1} << 31, 1), std::length_error);
    EXPECT_REJECTED_BEFORE_ALLOCATING(adaptive::KalmanFilter(1, std::size_t{1} << 31), std::length_error);
    EXPECT_REJECTED_BEFORE_ALLOCATING(adaptive::KalmanFilter(kMaxSize, kMaxSize), std::length_error);
    // Linear sizes: std::vector rejects more than max_size() itself.
    EXPECT_REJECTED_BEFORE_ALLOCATING(adaptive::LmsFilter<double>(kMaxSize, 0.1), std::length_error);
    const std::vector<double> r{2.0, 1.0, 0.5};
    EXPECT_REJECTED_BEFORE_ALLOCATING(static_cast<void>(adaptive::levinson_durbin(r, kMaxSize)), std::invalid_argument);
}

TEST_F(SizeChecksBeforeAllocation, FilterBankDimensions) {
    // SC-031: n x (n_fft/2 + 1) and n + 2 were not checked; the product
    // could wrap after the edge and frequency vectors had been allocated.
    EXPECT_REJECTED_BEFORE_ALLOCATING(
        static_cast<void>(audio::mel_filterbank(16000.0, std::size_t{1} << 33, std::size_t{1} << 31, 0.0, 8000.0,
                                                audio::MelScale::htk, false)),
        std::length_error);
    EXPECT_REJECTED_BEFORE_ALLOCATING(
        static_cast<void>(audio::linear_filterbank(16000.0, 512, kMaxSize, 0.0, 8000.0, false)), std::length_error);
    EXPECT_REJECTED_BEFORE_ALLOCATING(
        static_cast<void>(audio::linear_filterbank(16000.0, 512, kMaxSize - 1, 0.0, 8000.0, false)), std::length_error);
}

TEST_F(SizeChecksBeforeAllocation, StreamingAndFeaturePlans) {
    // SC-005, SC-010, SC-026, SC-027: rejected before their buffers exist.
    const std::vector<double> h{0.5, 0.5}, taps(8, 0.125), x(16, 1.0);
    EXPECT_REJECTED_BEFORE_ALLOCATING(PolyphaseResampler<double>(kMaxSize, 1, h), std::invalid_argument);
    EXPECT_REJECTED_BEFORE_ALLOCATING(FftFirFilter<double>(taps, std::size_t{1} << 62), std::invalid_argument);
    EXPECT_REJECTED_BEFORE_ALLOCATING(static_cast<void>(resample_poly<double>(x, std::size_t{1} << 32, 1)),
                                      std::invalid_argument);
    EXPECT_REJECTED_BEFORE_ALLOCATING(static_cast<void>(resample_filter((std::size_t{1} << 20) + 1, 1)),
                                      std::invalid_argument);
    audio::SpectrogramOptions o;
    o.n_fft = std::size_t{1} << 32;
    o.hop = 348;
    EXPECT_REJECTED_BEFORE_ALLOCATING(audio::SpectrogramPlan<double>{o}, std::invalid_argument);
}

TEST_F(SizeChecksBeforeAllocation, RefusalItselfIsObserved) {
    // Positive control: a large request is refused (std::bad_alloc, no
    // allocation) and recorded as the largest request.
    alloc_counter::reset_largest_request();
    EXPECT_THROW(g_sink = ::operator new(kRefuseAbove + 1), std::bad_alloc);
    EXPECT_EQ(alloc_counter::largest_request(), kRefuseAbove + 1);
}

}  // namespace
}  // namespace mddsp
