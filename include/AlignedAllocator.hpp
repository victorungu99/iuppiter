#pragma once

#include <cstdlib>
#include <cstring>
#include <limits>
#include <new>
#include <type_traits>
#include <vector>

#include "RBSTypes.hpp"

// 64-byte aligned allocator for std::vector
template <typename T, std::size_t Alignment = ALLOC_ALIGN>
struct AlignedAllocator {
    using value_type = T;
    using size_type = std::size_t;
    using difference_type = std::ptrdiff_t;
    using is_always_equal = std::true_type;
    using propagate_on_container_move_assignment = std::true_type;
    using propagate_on_container_copy_assignment = std::true_type;
    using propagate_on_container_swap = std::true_type;

    AlignedAllocator() noexcept = default;

    template <typename U>
    AlignedAllocator(const AlignedAllocator<U, Alignment>& other) noexcept {
    }

    [[nodiscard]] auto allocate(std::size_t n) -> T* {
        if (n == 0) {
            return nullptr;
        }
        if (n > std::numeric_limits<std::size_t>::max() / sizeof(T)) {
            throw std::bad_alloc{};
        }

        std::size_t bytes = (n * sizeof(T) + Alignment - 1U) & ~(Alignment - 1U);
        void* ptr = std::aligned_alloc(Alignment, bytes);
        if (ptr == nullptr) {
            throw std::bad_alloc{};
        }
        return static_cast<T*>(ptr);
    }

    void deallocate(T* ptr, std::size_t size) noexcept {
        std::free(ptr);
    }

    template <typename U>
    struct rebind {
        using other = AlignedAllocator<U, Alignment>;
    };
};

template <typename T, std::size_t A, typename U, std::size_t B>
auto operator==(const AlignedAllocator<T, A>& lhs, const AlignedAllocator<U, B>& rhs) noexcept -> bool {
    return A == B;
}

template <typename T, std::size_t A, typename U, std::size_t B>
auto operator!=(const AlignedAllocator<T, A>& lhs, const AlignedAllocator<U, B>& rhs) noexcept -> bool {
    return !(lhs == rhs);
}

using AlignedVecD = std::vector<double, AlignedAllocator<double>>;
using AlignedVecI = std::vector<int32_t, AlignedAllocator<int32_t>>;
using AlignedFlag = std::vector<std::uint8_t, AlignedAllocator<std::uint8_t>>;
