// Copyright (c) 2026 Sitananda Prasad Josyula
// Licensed under the MIT License.

// LmHeadF16's arithmetic: the widening.
//
// Widen gives, for each of the 65,536 fp16 bit patterns, the same 32 bits as MLFloat16::ToFloat
// (Float16Impl::ToFloatImpl in include/onnxruntime/core/session/onnxruntime_float16.h), which is also what a stock
// Cast from float16 to float computes on WebAssembly: MlasConvertHalfToFloatBuffer has no platform kernel there and
// calls ToFloat on each value (core/mlas/lib/cast.cpp).
//
// The method is ToFloatImpl's own, without branches (as MLAS's x86 kernel MlasCastF16ToF32KernelSse does it). With
// em = x & 0x7fff and s = em << 13:
// - normal:             s + ((127 - 15) << 23)
// - inf and NaN:        s + ((127 - 15) << 23) + ((128 - 16) << 23), only integer adds, so a NaN keeps every
//                       payload bit
// - zero and subnormal: float(s + ((127 - 15 + 1) << 23)) - 2^-14, one float subtract of two normal numbers in
//                       [2^-14, 2^-13), which is exact and gives +0 for zero
// - then the sign bit is OR-ed in, so -0 stays -0.
// On every lane, including those whose result is not selected, the subtract's left operand is a finite normal number
// (at most 0x487fe000), so no NaN, infinity or subnormal ever reaches the float unit. Masks are selected with
// v128.bitselect in both builds, so the simd and relaxed builds run the same widening.

#pragma once

#if defined(__clang__)
#pragma clang fp contract(off)
#endif

#include <cstdint>
#include <cstring>

#if defined(__wasm_simd128__)
#include <wasm_simd128.h>
#endif

namespace lm_head_f16_math {

constexpr uint32_t kExpMantMask = 0x7fff;      // fp16 bits without the sign
constexpr uint32_t kSmallestNormal = 0x0400;   // em below this: zero or subnormal
constexpr uint32_t kLargestFinite = 0x7bff;    // em above this: inf or NaN
constexpr uint32_t kExpAdjust = 0x38000000;    // (127 - 15) << 23, and also (128 - 16) << 23
constexpr uint32_t kSubnormalBias = 0x38800000;  // (127 - 15 + 1) << 23: 2^-14 as fp32 bits
constexpr float kSubnormalMagic = 0x1p-14f;

inline float Widen(uint16_t x) {
  const uint32_t em = x & kExpMantMask;
  const uint32_t sign = (static_cast<uint32_t>(x) ^ em) << 16;
  const uint32_t s = em << 13;
  uint32_t out;
  if (em < kSmallestNormal) {
    const uint32_t biased = s + kSubnormalBias;
    float f;
    std::memcpy(&f, &biased, 4);
    f = f - kSubnormalMagic;
    std::memcpy(&out, &f, 4);
  } else {
    out = s + kExpAdjust + (em > kLargestFinite ? kExpAdjust : 0u);
  }
  out |= sign;
  float y;
  std::memcpy(&y, &out, 4);
  return y;
}

#if defined(__wasm_simd128__)

// Four values: each u32 lane holds one fp16 pattern in its low 16 bits (the high 16 bits zero).
inline v128_t Widen4(v128_t x) {
  const v128_t em = wasm_v128_and(x, wasm_i32x4_splat(kExpMantMask));
  const v128_t sign = wasm_i32x4_shl(wasm_v128_xor(x, em), 16);
  const v128_t s = wasm_i32x4_shl(em, 13);
  // em <= 0x7fff, so the signed compares are exact.
  const v128_t inf_nan = wasm_i32x4_gt(em, wasm_i32x4_splat(kLargestFinite));
  const v128_t small = wasm_i32x4_lt(em, wasm_i32x4_splat(kSmallestNormal));
  const v128_t adjust = wasm_i32x4_splat(kExpAdjust);
  const v128_t normal = wasm_i32x4_add(wasm_i32x4_add(s, adjust), wasm_v128_and(inf_nan, adjust));
  const v128_t subnormal =
      wasm_f32x4_sub(wasm_i32x4_add(s, wasm_i32x4_splat(kSubnormalBias)), wasm_f32x4_splat(kSubnormalMagic));
  return wasm_v128_or(wasm_v128_bitselect(subnormal, normal, small), sign);
}

// Eight values from one vector of eight fp16 patterns: lanes 0-3 to lo, lanes 4-7 to hi.
inline void Widen8(v128_t h, v128_t* lo, v128_t* hi) {
  *lo = Widen4(wasm_u32x4_extend_low_u16x8(h));
  *hi = Widen4(wasm_u32x4_extend_high_u16x8(h));
}

#endif

}  // namespace lm_head_f16_math
