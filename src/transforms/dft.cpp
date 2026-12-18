#include "mddsp/transforms/dft.hpp"

#include <complex>
#include <cstddef>
#include <span>
#include <stdexcept>

#include "mddsp/core/aligned_allocator.hpp"
#include "transforms/transform_common.hpp"

namespace mddsp {

template <Real T>
void dft(std::span<const Complex<T>> in, std::span<Complex<T>> out, Direction direction, Normalization norm) {
    const std::size_t n = in.size();
    if (n == 0) {
        throw std::invalid_argument("dft: input is empty");
    }
    if (out.size() != n) {
        detail::throw_size_mismatch("dft (output)", n, out.size());
    }
    if (detail::ranges_overlap<Complex<T>>(in, out)) {
        throw std::invalid_argument("dft: input and output must not overlap");
    }

    // roots[j] = exp(-+2*pi*i*j/N); the factor for (n, k) is roots[(n*k) mod N].
    AlignedVector<Complex<T>> roots(n);
    detail::generate_unit_roots(n, n, [&](std::size_t j, std::complex<double> w) {
        const double im = direction == Direction::forward ? w.imag() : -w.imag();
        roots[j] = {static_cast<T>(w.real()), static_cast<T>(im)};
    });

    const T scale = detail::scale_factor<T>(direction, norm, n);
    for (std::size_t k = 0; k < n; ++k) {
        T acc_re{0};
        T acc_im{0};
        std::size_t index = 0;  // (j*k) mod n, advanced incrementally
        for (std::size_t j = 0; j < n; ++j) {
            const T wr = roots[index].real();
            const T wi = roots[index].imag();
            const T xr = in[j].real();
            const T xi = in[j].imag();
            acc_re += wr * xr - wi * xi;
            acc_im += wr * xi + wi * xr;
            index += k;
            if (index >= n) {
                index -= n;
            }
        }
        out[k] = {acc_re * scale, acc_im * scale};
    }
}

template void dft<float>(std::span<const Complex<float>>, std::span<Complex<float>>, Direction, Normalization);
template void dft<double>(std::span<const Complex<double>>, std::span<Complex<double>>, Direction, Normalization);

}  // namespace mddsp
