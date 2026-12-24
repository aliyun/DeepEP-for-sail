#pragma once

#include <cstdint>
#include <hggc_runtime.h>

namespace deep_ep::legacy {

template <int kBytes>
struct VecInt {};
template<> struct VecInt<1> { using vec_t = int8_t; };
template<> struct VecInt<2> { using vec_t = int16_t; };
template<> struct VecInt<4> { using vec_t = int; };
template<> struct VecInt<8> { using vec_t = int64_t; };
template<> struct VecInt<16> { using vec_t = int4; };

#define ST_CG_FUNC "ppu.st.volatile.global"

template <typename dtype_t>
__device__  __forceinline__ void st_cg_global(const dtype_t *ptr, const dtype_t& value) {
    st_cg_global(reinterpret_cast<const typename VecInt<sizeof(dtype_t)>::vec_t*>(ptr),
                 *reinterpret_cast<const typename VecInt<sizeof(dtype_t)>::vec_t*>(&value));
}

template <>
__device__  __forceinline__ void st_cg_global(const int *ptr, const int& value) {
    asm volatile(ST_CG_FUNC ".s32 [%0], %1;" ::"l"(ptr), "r"(value));
}

template <>
__device__  __forceinline__ void st_cg_global(const int64_t *ptr, const int64_t& value) {
    asm volatile(ST_CG_FUNC ".s64 [%0], %1;" ::"l"(ptr), "l"(value));
}

template <>
__device__  __forceinline__ void st_cg_global(const float *ptr, const float& value) {
    asm volatile(ST_CG_FUNC ".f32 [%0], %1;" ::"l"(ptr), "f"(value));
}

template <>
__device__  __forceinline__ void st_cg_global(const int4 *ptr, const int4& value) {
    asm volatile(ST_CG_FUNC ".v4.s32 [%0], {%1, %2, %3, %4};"
            ::"l"(ptr), "r"(value.x), "r"(value.y), "r"(value.z), "r"(value.w));
}

#undef ST_CG_FUNC

}  // namespace deep_ep::legacy
