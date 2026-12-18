// Minimal external consumer of an installed mdDSP (find_package).
#include <mddsp/mddsp.hpp>

#include <cmath>
#include <cstdio>
#include <vector>

int main() {
    const std::size_t n = 48000;   // mixed radix
    mddsp::FftPlan<double> plan(n);
    std::vector<mddsp::Complex<double>> x(n), y(n);
    for (std::size_t i = 0; i < n; ++i)
        x[i] = {std::cos(2.0 * 3.141592653589793 * 1000.0 * static_cast<double>(i) / static_cast<double>(n)), 0.0};
    plan.execute(x, y, mddsp::Direction::forward);
    const double peak = std::abs(y[1000]), leak = std::abs(y[999]);
    std::printf("bin1000=%.6f bin999=%.3e\n", peak, leak);
    return (std::abs(peak - static_cast<double>(n) / 2.0) < 1e-6 && leak < 1e-6) ? 0 : 1;
}
