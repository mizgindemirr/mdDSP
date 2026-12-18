// CUDA backend: bit identity with the CPU FftPlan (ADR-0014). Every test is
// skipped when the library was built without CUDA or no device is present.

#include <gtest/gtest.h>

#include <cstdio>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <vector>

#include "mddsp/backends/cuda.hpp"
#include "mddsp/transforms/fft.hpp"
#include "test_support.hpp"

namespace mddsp {
namespace {

#define REQUIRE_CUDA()                                                        \
    do {                                                                      \
        if (!cuda::available()) GTEST_SKIP() << "no CUDA backend or device"; \
    } while (0)

TEST(Cuda, ReportsDevice) {
    REQUIRE_CUDA();
    const auto info = cuda::device_info();
    std::printf("[ info ] %s, compute %d.%d, %d SMs, %.1f GiB, driver %d, runtime %d\n", info.name.c_str(),
                info.compute_major, info.compute_minor, info.multiprocessors, static_cast<double>(info.global_memory) / 1073741824.0,
                info.driver_version, info.runtime_version);
    EXPECT_GT(info.multiprocessors, 0);
}

template <typename T>
class CudaFft : public ::testing::Test {};
using SampleTypes = ::testing::Types<float, double>;
TYPED_TEST_SUITE(CudaFft, SampleTypes);

// Every power of two up to 2^22, a single row and a batch, both directions
// and all three normalisations: memcmp-equal to the CPU transform.
TYPED_TEST(CudaFft, BitIdenticalToCpuForEveryPowerOfTwo) {
    using T = TypeParam;
    REQUIRE_CUDA();
    for (std::size_t n = 1; n <= (std::size_t{1} << 22); n *= 2) {
        const std::size_t batch = n <= 4096 ? 7 : 1;
        const auto x = test::random_signal<T>(n * batch, n + 3);
        const FftPlan<T> cpu(n);
        const cuda::FftPlan<T> gpu(n);
        for (auto dir : {Direction::forward, Direction::inverse}) {
            for (auto norm : {Normalization::backward, Normalization::ortho, Normalization::forward}) {
                std::vector<Complex<T>> expected(n * batch), got(n * batch);
                for (std::size_t r = 0; r < batch; ++r) {
                    cpu.execute(std::span<const Complex<T>>(x).subspan(r * n, n),
                                std::span<Complex<T>>(expected).subspan(r * n, n), dir, norm);
                }
                gpu.execute(x, got, dir, norm);
                ASSERT_EQ(std::memcmp(expected.data(), got.data(), got.size() * sizeof(Complex<T>)), 0)
                    << "n=" << n << " passes=" << gpu.passes() << " dir=" << static_cast<int>(dir)
                    << " norm=" << static_cast<int>(norm);
            }
        }
    }
}

TYPED_TEST(CudaFft, DeviceBuffersStreamsAndLargeBatches) {
    using T = TypeParam;
    REQUIRE_CUDA();
    const std::size_t n = 1024, batch = 70000;  // more rows than one grid dimension (65535)
    const auto x = test::random_signal<T>(n * batch, 11);
    const cuda::FftPlan<T> gpu(n);
    cuda::Stream stream;
    cuda::DeviceBuffer<Complex<T>> in(n * batch), out(n * batch), ws(gpu.workspace_size(batch));
    in.upload(x, &stream);
    gpu.execute(in, out, batch, Direction::forward, Normalization::backward, ws, stream);
    std::vector<Complex<T>> got(n * batch);
    out.download(got, &stream);
    stream.synchronize();
    const FftPlan<T> cpu(n);
    std::vector<Complex<T>> row(n);
    for (std::size_t r : {std::size_t{0}, std::size_t{65534}, std::size_t{65535}, batch - 1}) {
        cpu.execute(std::span<const Complex<T>>(x).subspan(r * n, n), row, Direction::forward);
        ASSERT_EQ(std::memcmp(row.data(), got.data() + r * n, n * sizeof(Complex<T>)), 0) << "row " << r;
    }
}

// Subnormal data: the GPU must not flush denormals (no -ftz), or the CPU
// and GPU results would differ.
TYPED_TEST(CudaFft, BitIdenticalOnSubnormalData) {
    using T = TypeParam;
    REQUIRE_CUDA();
    const T tiny = std::numeric_limits<T>::denorm_min() * T(64);
    const std::size_t n = 4096;
    auto x = test::random_signal<T>(n, 41);
    for (auto& v : x) v = {v.real() * tiny, v.imag() * tiny};
    std::vector<Complex<T>> cpu(n), gpu(n);
    FftPlan<T>(n).execute(x, cpu, Direction::forward);
    cuda::FftPlan<T>(n).execute(x, gpu, Direction::forward);
    ASSERT_EQ(std::memcmp(cpu.data(), gpu.data(), n * sizeof(Complex<T>)), 0);
}

TEST(Cuda, RejectsInvalidArguments) {
    REQUIRE_CUDA();
    EXPECT_THROW(cuda::FftPlan<float>(0), std::invalid_argument);
    EXPECT_THROW(cuda::FftPlan<float>(1000), std::invalid_argument);
    const cuda::FftPlan<float> plan(64);
    std::vector<Complex<float>> a(100), b(100);
    EXPECT_THROW(plan.execute(a, b, Direction::forward), std::invalid_argument);
    cuda::Stream stream;
    cuda::DeviceBuffer<Complex<float>> in(64), ws(0);
    EXPECT_THROW(plan.execute(in, in, 1, Direction::forward, Normalization::backward, ws, stream),
                 std::invalid_argument);
    std::vector<Complex<float>> small(10);
    EXPECT_THROW(in.upload(small), std::invalid_argument);
}

TEST(Cuda, ReportsMissingBackendCleanly) {
    if (cuda::available()) GTEST_SKIP() << "backend present";
    EXPECT_THROW(cuda::FftPlan<float>(64), std::runtime_error);
}

TEST(Cuda, DeviceGuardRestoresThePreviousDevice) {
    REQUIRE_CUDA();
    const int before = cuda::current_device();
    const int target = cuda::device_count() - 1;
    {
        const cuda::DeviceGuard guard(target);
        EXPECT_EQ(cuda::current_device(), target);
    }
    EXPECT_EQ(cuda::current_device(), before);
    EXPECT_THROW(cuda::DeviceGuard{-1}, std::invalid_argument);
    EXPECT_THROW(cuda::DeviceGuard{cuda::device_count()}, std::invalid_argument);
    EXPECT_EQ(cuda::current_device(), before);  // a rejected guard changes nothing
}

// Phase 9.8 (SC-013, SC-014, SC-018): sizes that wrap and moved-from plans
// are rejected before any device memory is touched. Run on a real GPU; before
// the fix the first expectation launched kernels writing far past an
// 8-element buffer.
TEST(Cuda, ExecuteRejectsBatchesWhoseSizeWraps) {
    REQUIRE_CUDA();
    const cuda::FftPlan<float> plan(8);
    ASSERT_EQ(plan.workspace_size(1), 0u);  // single pass: the case without a workspace check
    cuda::Stream stream;
    cuda::DeviceBuffer<Complex<float>> a(8), b(8), ws;
    const std::size_t wrapping = (std::size_t{1} << 61) + 1;  // 8 * wrapping == 8 (mod 2^64)
    EXPECT_THROW(plan.execute(a, b, wrapping, Direction::forward, Normalization::backward, ws, stream),
                 std::invalid_argument);
    // The context is still healthy: a correct call works and gives the CPU result.
    std::vector<Complex<float>> host(8, {1.0f, 0.0f}), back(8);
    a.upload(host);
    plan.execute(a, b, 1, Direction::forward, Normalization::backward, ws, stream);
    stream.synchronize();
    b.download(back);
    EXPECT_EQ(back[0], (Complex<float>{8.0f, 0.0f}));
    EXPECT_EQ(back[1], (Complex<float>{0.0f, 0.0f}));
}

TEST(Cuda, BufferByteCountsThatWrapAreRejected) {
    REQUIRE_CUDA();
    const std::size_t wrapping = (std::size_t{1} << 61) + 1;  // * 8 bytes wraps to 8
    EXPECT_THROW(cuda::DeviceBuffer<Complex<float>>{wrapping}, std::length_error);
    EXPECT_THROW(cuda::PinnedBuffer<Complex<float>>{wrapping}, std::length_error);
    EXPECT_THROW(cuda::DeviceBuffer<double>{std::numeric_limits<std::size_t>::max()}, std::length_error);
}

TEST(Cuda, MovedFromPlanThrowsInsteadOfDereferencingNull) {
    REQUIRE_CUDA();
    cuda::FftPlan<double> plan(16);
    cuda::FftPlan<double> moved(std::move(plan));
    std::vector<Complex<double>> x(16), y(16);
    EXPECT_THROW(plan.execute(x, y, Direction::forward), std::logic_error);  // NOLINT(bugprone-use-after-move)
    cuda::Stream stream;
    cuda::DeviceBuffer<Complex<double>> a(16), b(16), ws;
    EXPECT_THROW(plan.execute(a, b, 1, Direction::forward, Normalization::backward, ws, stream), std::logic_error);
    EXPECT_THROW(plan.execute_device(a.data(), b.data(), 1, Direction::forward, Normalization::backward, nullptr,
                                     stream.native()),
                 std::logic_error);
    EXPECT_NO_THROW(moved.execute(x, y, Direction::forward));
}

// SC-016: a plan's twiddles (uploaded without a stream) must be complete
// before its first use on a non-blocking stream. Many fresh plans, each used
// at once on a non-blocking stream, must all give the CPU result.
TEST(Cuda, FreshPlansAreReadyForNonBlockingStreams) {
    REQUIRE_CUDA();
    cuda::Stream stream;  // created with cudaStreamNonBlocking
    for (std::size_t n : {64u, 1024u, 8192u, 65536u}) {
        const auto x = test::random_signal<float>(n, n);
        std::vector<Complex<float>> expect(n), got(n);
        FftPlan<float>(n).execute(x, expect, Direction::forward);
        for (int rep = 0; rep < 4; ++rep) {
            const cuda::FftPlan<float> plan(n);
            cuda::DeviceBuffer<Complex<float>> a(n), b(n), ws(plan.workspace_size(1));
            a.upload(x);
            plan.execute(a, b, 1, Direction::forward, Normalization::backward, ws, stream);
            stream.synchronize();
            b.download(got);
            ASSERT_EQ(std::memcmp(got.data(), expect.data(), n * sizeof(Complex<float>)), 0) << n << ' ' << rep;
        }
    }
}

// A build without the CUDA backend (MDDSP_ENABLE_CUDA=OFF, as in the CPU-only
// CI jobs) must report the backend as missing from every entry point instead
// of doing nothing. Skipped in CUDA builds, where the tests above apply.
TEST(Cuda, CpuOnlyBuildThrowsFromEveryEntryPoint) {
    if (cuda::built()) GTEST_SKIP() << "CUDA backend built";
    EXPECT_FALSE(cuda::available());
    EXPECT_EQ(cuda::device_count(), 0);
    EXPECT_THROW(static_cast<void>(cuda::device_info()), std::runtime_error);
    EXPECT_THROW(static_cast<void>(cuda::current_device()), std::runtime_error);
    EXPECT_THROW(cuda::DeviceGuard{0}, std::runtime_error);
    EXPECT_THROW(cuda::Stream{}, std::runtime_error);
    EXPECT_THROW(cuda::DeviceBuffer<float>{4}, std::runtime_error);
    EXPECT_THROW(cuda::FftPlan<float>{64}, std::runtime_error);
    EXPECT_THROW(cuda::FftPlan<double>{64}, std::runtime_error);
    cuda::DeviceBuffer<Complex<double>> empty;  // no allocation, so no throw
    std::vector<Complex<double>> host;
    EXPECT_THROW(empty.upload(host), std::runtime_error);
    EXPECT_THROW(empty.download(host), std::runtime_error);
}

}  // namespace
}  // namespace mddsp
