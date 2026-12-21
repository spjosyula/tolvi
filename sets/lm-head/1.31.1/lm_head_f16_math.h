// Copyright (c) 2026 Sitananda Prasad Josyula
// Licensed under the MIT License.

// LmHeadF16's arithmetic: the widening, then LmHeadF32's order on the widened values.
//
// Y[m, j] = sum_k A[m, k] * float(h[j, k]), with h the fp16 table, row-major [N, K]. The operations and their order
// are LmHeadF32's (lm_head_f32_math.h, which states them from MLAS's pre-packed path); only where each table value
// comes from changes: it is widened in registers from fp16 instead of loaded as fp32. If the widening gives ToFloat's
// bits, every operand is the same as in FusedMatMul(A, W, transB=1) with W = ToFloat(h) pre-packed, so every result
// is too. kTile, kStrideK and TileCount are LmHeadF32's own, so the two orders cannot drift apart; the functions below
// mirror Column, Tile16 and Tiles there with fp16 loads. No table value is ever stored widened outside registers.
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

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>

#include "contrib_ops/cpu/lm_head_f32_math.h"

#if defined(__wasm_simd128__)
#include <wasm_simd128.h>
#endif

namespace lm_head_f16_math {

using lm_head_f32_math::kStrideK;
using lm_head_f32_math::kTile;
using lm_head_f32_math::TileCount;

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

// One output element: row a (K floats) against row h of the table (K fp16 patterns). LmHeadF32's Column with each
// table value widened first.
inline float Column(const float* a, const uint16_t* h, size_t K) {
  float y = 0.0f;
  for (size_t k0 = 0; k0 < K; k0 += kStrideK) {
    const size_t k1 = std::min(K, k0 + kStrideK);
    float acc = 0.0f;
    for (size_t k = k0; k < k1; ++k) {
      const float p = Widen(h[k]) * a[k];
      acc = p + acc;
    }
    y = k0 == 0 ? acc : acc + y;
  }
  return y;
}

#if defined(__wasm_simd128__)

// r[i] holds four k of table row i; afterwards c[i] holds k + i of the four rows, one row per lane. LmHeadF32's
// Tile16 transpose.
inline void Transpose4(const v128_t r[4], v128_t c[4]) {
  const v128_t t0 = wasm_i32x4_shuffle(r[0], r[1], 0, 4, 1, 5);
  const v128_t t1 = wasm_i32x4_shuffle(r[2], r[3], 0, 4, 1, 5);
  const v128_t t2 = wasm_i32x4_shuffle(r[0], r[1], 2, 6, 3, 7);
  const v128_t t3 = wasm_i32x4_shuffle(r[2], r[3], 2, 6, 3, 7);
  c[0] = wasm_i32x4_shuffle(t0, t1, 0, 1, 4, 5);
  c[1] = wasm_i32x4_shuffle(t0, t1, 2, 3, 6, 7);
  c[2] = wasm_i32x4_shuffle(t2, t3, 0, 1, 4, 5);
  c[3] = wasm_i32x4_shuffle(t2, t3, 2, 3, 6, 7);
}

// Sixteen output elements: row a against table rows h, h + K, ..., h + 15K. Each lane is one column and adds its
// products in rising k from +0 within each K block, as LmHeadF32's Tile16 and Column do. Eight k are read per row at
// a time (one 16-byte load of fp16), then four (an 8-byte load), then one.
inline void Tile16(const float* a, const uint16_t* h, size_t K, float* y_out) {
  v128_t y[4];
  for (size_t k0 = 0; k0 < K; k0 += kStrideK) {
    const size_t k1 = std::min(K, k0 + kStrideK);
    v128_t acc[4];
    for (int g = 0; g < 4; ++g) acc[g] = wasm_f32x4_splat(0.0f);
    size_t k = k0;
    for (; k + 8 <= k1; k += 8) {
      v128_t c[4][8];  // c[g][i]: columns 4g..4g+3 at k + i
      for (int g = 0; g < 4; ++g) {
        const uint16_t* r = h + static_cast<size_t>(4 * g) * K + k;
        v128_t lo[4], hi[4];
        for (int i = 0; i < 4; ++i) Widen8(wasm_v128_load(r + i * K), &lo[i], &hi[i]);
        Transpose4(lo, c[g]);
        Transpose4(hi, c[g] + 4);
      }
      for (int i = 0; i < 8; ++i) {
        const v128_t s = wasm_f32x4_splat(a[k + i]);
        for (int g = 0; g < 4; ++g) acc[g] = wasm_f32x4_add(wasm_f32x4_mul(c[g][i], s), acc[g]);
      }
    }
    for (; k + 4 <= k1; k += 4) {
      v128_t c[4][4];
      for (int g = 0; g < 4; ++g) {
        const uint16_t* r = h + static_cast<size_t>(4 * g) * K + k;
        v128_t w[4];
        for (int i = 0; i < 4; ++i) w[i] = Widen4(wasm_u32x4_extend_low_u16x8(wasm_v128_load64_zero(r + i * K)));
        Transpose4(w, c[g]);
      }
      for (int i = 0; i < 4; ++i) {
        const v128_t s = wasm_f32x4_splat(a[k + i]);
        for (int g = 0; g < 4; ++g) acc[g] = wasm_f32x4_add(wasm_f32x4_mul(c[g][i], s), acc[g]);
      }
    }
    for (; k < k1; ++k) {
      const v128_t s = wasm_f32x4_splat(a[k]);
      for (int g = 0; g < 4; ++g) {
        const uint16_t* r = h + static_cast<size_t>(4 * g) * K + k;
        const v128_t c = wasm_f32x4_make(Widen(r[0]), Widen(r[K]), Widen(r[2 * K]), Widen(r[3 * K]));
        acc[g] = wasm_f32x4_add(wasm_f32x4_mul(c, s), acc[g]);
      }
    }
    for (int g = 0; g < 4; ++g) y[g] = k0 == 0 ? acc[g] : wasm_f32x4_add(acc[g], y[g]);
  }
  for (int g = 0; g < 4; ++g) wasm_v128_store(y_out + 4 * g, y[g]);
}

#endif

// Tiles [t0, t1) of every row: Y[m, j] for j in [16 t0, min(N, 16 t1)). LmHeadF32's Tiles over the fp16 table.
inline void Tiles(const float* A, const uint16_t* h, float* Y, size_t M, size_t N, size_t K, size_t t0, size_t t1) {
  for (size_t t = t0; t < t1; ++t) {
    const size_t j0 = t * kTile;
    const size_t cols = std::min(kTile, N - j0);
    const uint16_t* b = h + j0 * K;
    for (size_t m = 0; m < M; ++m) {
      const float* a = A + m * K;
      float* y = Y + m * N + j0;
#if defined(__wasm_simd128__)
      if (cols == kTile) {
        Tile16(a, b, K, y);
        continue;
      }
#endif
      for (size_t j = 0; j < cols; ++j) y[j] = Column(a, b + j * K, K);
    }
  }
}

}  // namespace lm_head_f16_math
