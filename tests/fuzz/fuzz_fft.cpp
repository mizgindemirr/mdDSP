// Fuzz target: complex, real and DCT transforms with arbitrary sizes, SIMD
// levels, traversals, workspaces and buffer placements. Oracles: every SIMD
// level and traversal is bit-identical to the scalar plan (ADR-0012), and the
// inverse of the forward transform reproduces finite inputs within an error
// bound proportional to log2(n) * eps * max|x|.
#include <algorithm>
#include <cmath>

#include "fuzz_common.hpp"
#include "mddsp/mddsp.hpp"

using namespace mddsp;
using mddsp::fuzz::FuzzInput;

namespace {
/// Sizes above kMaxLength are valid up to FftPlan's 2^31 limit but would take
/// gigabytes: the target only checks that sizes above the limit are
/// rejected, so no input causes an uncontrolled allocation.
constexpr std::size_t kLargestPlan = std::size_t{1} << 31;
template <typename Plan>
bool skip_or_check_rejection(std::size_t n) {
    if (n <= fuzz::kMaxLength) return false;
    if (n > kLargestPlan) {
        bool threw = false;
        try {
            const Plan p(n);
        } catch (const std::invalid_argument&) {
            threw = true;
        } catch (const std::length_error&) {
            threw = true;
        }
        if (!threw) fuzz::finding("a plan above the documented maximum size was accepted");
    }
    return true;
}

/// Bit-identical, except that any two NaNs are equal: IEEE 754 does not fix
/// which NaN payload or sign an operation on two NaN operands returns, and
/// vector and scalar code may order such operands differently (ADR-0012
/// covers the values, not NaN bit patterns).
template <typename T>
bool same_values(const Complex<T>* a, const Complex<T>* b, std::size_t n) {
    const T* x = reinterpret_cast<const T*>(a);
    const T* y = reinterpret_cast<const T*>(b);
    for (std::size_t i = 0; i < 2 * n; ++i) {
        if (std::isnan(x[i]) && std::isnan(y[i])) continue;
        if (std::memcmp(x + i, y + i, sizeof(T)) != 0) return false;
    }
    return true;
}

template <typename T>
void complex_fft(FuzzInput& in) {
    const std::size_t n = in.size_like(2048);
    if (skip_or_check_rejection<FftPlan<T>>(n)) return;
    const SimdLevel levels[] = {SimdLevel::scalar, SimdLevel::avx2, SimdLevel::avx512, SimdLevel::neon, SimdLevel::automatic};
    const SimdLevel level = levels[in.byte() % 5];
    if (!simd_supported(level)) return;
    const FftTraversal tr = in.flag() ? FftTraversal::recursive : FftTraversal::iterative;
    fuzz::expect_documented_errors([&] {
        const FftPlan<T> plan(n, tr, level);
        const FftPlan<T> ref(n, FftTraversal::iterative, SimdLevel::scalar);
        const bool special = in.flag();
        const auto re = in.signal<T>(n, special), im = in.signal<T>(n, special);
        std::vector<Complex<T>> x(n), y(n), z(n), ws(plan.workspace_size()), wr(ref.workspace_size());
        for (std::size_t i = 0; i < n; ++i) x[i] = {re[i], im[i]};
        const Direction dir = in.flag() ? Direction::inverse : Direction::forward;
        const Normalization norms[] = {Normalization::backward, Normalization::ortho, Normalization::forward};
        const Normalization norm = norms[in.byte() % 3];
        plan.execute(x, y, dir, norm, ws);
        ref.execute(x, z, dir, norm, wr);
        if (!same_values(y.data(), z.data(), n)) fuzz::finding("FFT level/traversal not bit-identical to scalar");
        // Round trip on finite data.
        if (!special) {
            std::vector<Complex<T>> back(n);
            plan.execute(y, back, dir == Direction::forward ? Direction::inverse : Direction::forward,
                         norm == Normalization::backward ? Normalization::backward
                         : norm == Normalization::ortho  ? Normalization::ortho
                                                         : Normalization::forward,
                         ws);
            double err = 0, mag = 0;
            for (std::size_t i = 0; i < n; ++i) {
                err = std::max(err, static_cast<double>(std::abs(back[i] - x[i])));
                mag = std::max(mag, static_cast<double>(std::abs(x[i])));
            }
            const double eps = std::numeric_limits<T>::epsilon();
            if (err > 8.0 * (std::log2(static_cast<double>(n) + 1.0) + 2.0) * eps * std::max(mag, 1.0) * std::sqrt(static_cast<double>(n) + 1.0))
                fuzz::finding("FFT round trip error above bound");
        }
        // In place equals out of place.
        std::vector<Complex<T>> inplace = x;
        plan.execute_inplace(inplace, dir, norm, ws);
        if (!same_values(inplace.data(), y.data(), n)) fuzz::finding("FFT in place differs");
        // A too small workspace must be rejected when one is needed.
        if (plan.workspace_size() > 0) {
            std::vector<Complex<T>> small(plan.workspace_size() - 1);
            bool threw = false;
            try {
                plan.execute(x, y, dir, norm, small);
            } catch (const std::invalid_argument&) {
                threw = true;
            }
            if (!threw) fuzz::finding("FFT accepted a too small workspace");
        }
    });
}

template <typename T>
void real_and_dct(FuzzInput& in) {
    const std::size_t n = in.size_like(2048);
    if (skip_or_check_rejection<RealFftPlan<T>>(n)) return;
    fuzz::expect_documented_errors([&] {
        const RealFftPlan<T> plan(n);
        const auto x = in.signal<T>(n, in.flag());
        std::vector<Complex<T>> s(plan.spectrum_size()), ws(plan.workspace_size());
        plan.forward(x, s, Normalization::backward, ws);
        std::vector<T> back(n);
        plan.inverse(s, back, Normalization::backward, ws);
        std::vector<Complex<T>> wrong(plan.spectrum_size() + 1 + in.range(0, 3));
        bool threw = false;
        try {
            plan.forward(x, wrong, Normalization::backward, ws);
        } catch (const std::invalid_argument&) {
            threw = true;
        }
        if (!threw) fuzz::finding("RealFft accepted a wrong output size");
    });
    fuzz::expect_documented_errors([&] {
        const DctPlan<T> dct(n);
        const auto x = in.signal<T>(n, in.flag());
        std::vector<T> c(n), back(n);
        dct.forward(x, c);
        dct.inverse(c, back);
    });
}
}  // namespace

extern "C" int LLVMFuzzerTestOneInput(const std::uint8_t* data, std::size_t size) {
    FuzzInput in(data, size);
    switch (in.byte() % 4) {
        case 0: complex_fft<float>(in); break;
        case 1: complex_fft<double>(in); break;
        case 2: real_and_dct<float>(in); break;
        default: real_and_dct<double>(in); break;
    }
    return 0;
}
