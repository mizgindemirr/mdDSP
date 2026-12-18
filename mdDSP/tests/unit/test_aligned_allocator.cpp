#include <gtest/gtest.h>

#include <cstddef>
#include <cstdint>
#include <limits>
#include <new>
#include <utility>

#include "mddsp/core/aligned_allocator.hpp"
#include "mddsp/core/types.hpp"

namespace mddsp {
namespace {

bool is_aligned(const void* p, std::size_t alignment) {
    return reinterpret_cast<std::uintptr_t>(p) % alignment == 0;
}

TEST(AlignedAllocator, DataIsAlignedForEverySize) {
    for (std::size_t n = 1; n <= 1025; n += 7) {
        AlignedVector<float> f(n);
        AlignedVector<Complex<double>> c(n);
        EXPECT_TRUE(is_aligned(f.data(), default_alignment)) << "n=" << n;
        EXPECT_TRUE(is_aligned(c.data(), default_alignment)) << "n=" << n;
    }
}

TEST(AlignedAllocator, StaysAlignedAfterGrowth) {
    AlignedVector<double> v;
    for (int i = 0; i < 10000; ++i) {
        v.push_back(i);
        ASSERT_TRUE(is_aligned(v.data(), default_alignment));
    }
    EXPECT_EQ(v[9999], 9999.0);
}

TEST(AlignedAllocator, MoveTransfersOwnershipWithoutCopy) {
    AlignedVector<double> a(256, 1.5);
    const double* original = a.data();
    AlignedVector<double> b = std::move(a);
    EXPECT_EQ(b.data(), original);
    EXPECT_EQ(b.size(), 256u);
}

TEST(AlignedAllocator, RejectsOverflowingRequest) {
    AlignedAllocator<double> alloc;
    EXPECT_THROW((void)alloc.allocate(std::numeric_limits<std::size_t>::max() / 4), std::bad_array_new_length);
}

}  // namespace
}  // namespace mddsp
