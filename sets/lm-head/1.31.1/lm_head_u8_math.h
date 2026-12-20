// Copyright (c) 2026 Sitananda Prasad Josyula
// Licensed under the MIT License.

// LmHeadU8's arithmetic.
//
// Y[m, j] = sum_k A[m, k] * W[k, j], with W[k, j] = float(int(B[k, j]) - zp) * scale, computed with exactly the
// float operations, in exactly the order, that MLAS uses for MatMul(A, W) when W is a runtime fp32 tensor on
// WebAssembly. So the logits are bit-identical to MatMul over the dequantized table, while reading 1 byte per
// weight instead of 4.
//   M == 1 (MlasGemvFloatKernel): c = a0*w0, then c = c + ak*wk for k ascending. MLAS's threads split N in
//     multiples of 16, so only the last N % 4 columns take its scalar tail, which after row 0 adds rows in groups of
//     four as c = c + (((p1 + p2) + p3) + p4), then the last (K - 1) % 4 rows one at a time.
//   M > 1 (packed MlasSgemmKernel): K in blocks of MLAS_SGEMM_STRIDEK (128 on WebAssembly; unchanged because each
//     thread's N >= K); per block acc = 0, acc = acc + ak*wk; then Y = acc for the first block, Y = acc + Y after.
// B is stored flat, in panels of 16 columns: ceil(N/16) x K x 16 bytes, padding columns ignored. (Flat so the
// token embedding can Gather from the same initializer without a reshaped copy.)
// No fused multiply-add anywhere: MLAS on WebAssembly multiplies and adds separately.

#pragma once

#if defined(__clang__)
#pragma clang fp contract(off)
#endif

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>

#if defined(__wasm_simd128__)
#include <wasm_simd128.h>
#endif

namespace lm_head_u8_math {

constexpr size_t kPanel = 16;
constexpr size_t kStrideK = 128;  // MLAS_SGEMM_STRIDEK

inline float Weight(const uint8_t* panel, size_t k, size_t lane, int32_t zp, float scale) {
  return static_cast<float>(static_cast<int32_t>(panel[k * kPanel + lane]) - zp) * scale;
}

#if defined(__wasm_simd128__)

struct Dequant {
  v128_t zp, scale;
  inline void operator()(const uint8_t* p, v128_t w[4]) const {
    const v128_t q = wasm_v128_load(p);
    const v128_t lo = wasm_u16x8_extend_low_u8x16(q);
    const v128_t hi = wasm_u16x8_extend_high_u8x16(q);
    w[0] = wasm_f32x4_mul(wasm_f32x4_convert_i32x4(wasm_i32x4_sub(wasm_u32x4_extend_low_u16x8(lo), zp)), scale);
    w[1] = wasm_f32x4_mul(wasm_f32x4_convert_i32x4(wasm_i32x4_sub(wasm_u32x4_extend_high_u16x8(lo), zp)), scale);
    w[2] = wasm_f32x4_mul(wasm_f32x4_convert_i32x4(wasm_i32x4_sub(wasm_u32x4_extend_low_u16x8(hi), zp)), scale);
    w[3] = wasm_f32x4_mul(wasm_f32x4_convert_i32x4(wasm_i32x4_sub(wasm_u32x4_extend_high_u16x8(hi), zp)), scale);
  }
};

// One panel, M == 1, GEMV order for every lane.
inline void PanelGemv(const float* a, const uint8_t* panel, size_t K, const Dequant& dq, float* out) {
  v128_t w[4], acc[4];
  dq(panel, w);
  v128_t h = wasm_f32x4_splat(a[0]);
  for (int i = 0; i < 4; ++i) acc[i] = wasm_f32x4_mul(h, w[i]);
  for (size_t k = 1; k < K; ++k) {
    dq(panel + k * kPanel, w);
    h = wasm_f32x4_splat(a[k]);
    for (int i = 0; i < 4; ++i) acc[i] = wasm_f32x4_add(wasm_f32x4_mul(h, w[i]), acc[i]);
  }
  for (int i = 0; i < 4; ++i) wasm_v128_store(out + 4 * i, acc[i]);
}

// One panel, one row, packed-kernel order (K blocks, each summed from zero, then added to the output).
inline void PanelPacked(const float* a, const uint8_t* panel, size_t K, const Dequant& dq, float* out) {
  v128_t w[4], y[4];
  for (size_t k0 = 0; k0 < K; k0 += kStrideK) {
    const size_t k1 = std::min(K, k0 + kStrideK);
    v128_t acc[4];
    for (int i = 0; i < 4; ++i) acc[i] = wasm_f32x4_splat(0.0f);
    for (size_t k = k0; k < k1; ++k) {
      dq(panel + k * kPanel, w);
      const v128_t h = wasm_f32x4_splat(a[k]);
      for (int i = 0; i < 4; ++i) acc[i] = wasm_f32x4_add(wasm_f32x4_mul(w[i], h), acc[i]);
    }
    for (int i = 0; i < 4; ++i) y[i] = k0 == 0 ? acc[i] : wasm_f32x4_add(acc[i], y[i]);
  }
  for (int i = 0; i < 4; ++i) wasm_v128_store(out + 4 * i, y[i]);
}

#else

struct Dequant {
  int32_t zp;
  float scale;
};

inline void PanelGemv(const float* a, const uint8_t* panel, size_t K, const Dequant& dq, float* out) {
  for (size_t j = 0; j < kPanel; ++j) {
    float c = a[0] * Weight(panel, 0, j, dq.zp, dq.scale);
    for (size_t k = 1; k < K; ++k) {
      const float p = a[k] * Weight(panel, k, j, dq.zp, dq.scale);
      c = p + c;
    }
    out[j] = c;
  }
}

inline void PanelPacked(const float* a, const uint8_t* panel, size_t K, const Dequant& dq, float* out) {
  for (size_t j = 0; j < kPanel; ++j) {
    float y = 0.0f;
    for (size_t k0 = 0; k0 < K; k0 += kStrideK) {
      const size_t k1 = std::min(K, k0 + kStrideK);
      float acc = 0.0f;
      for (size_t k = k0; k < k1; ++k) {
        const float p = Weight(panel, k, j, dq.zp, dq.scale) * a[k];
        acc = p + acc;
      }
      y = k0 == 0 ? acc : acc + y;
    }
    out[j] = y;
  }
}

#endif

// MLAS's scalar tail column (M == 1 only): row 0, then groups of four rows summed first, then single rows.
inline float TailGemv(const float* a, const uint8_t* panel, size_t lane, size_t K, int32_t zp, float scale) {
  float c = a[0] * Weight(panel, 0, lane, zp, scale);
  size_t k = 1;
  for (size_t rem = K - 1; rem >= 4; rem -= 4, k += 4) {
    float s = a[k] * Weight(panel, k, lane, zp, scale);
    s = s + a[k + 1] * Weight(panel, k + 1, lane, zp, scale);
    s = s + a[k + 2] * Weight(panel, k + 2, lane, zp, scale);
    s = s + a[k + 3] * Weight(panel, k + 3, lane, zp, scale);
    c = c + s;
  }
  for (; k < K; ++k) c = c + a[k] * Weight(panel, k, lane, zp, scale);
  return c;
}

inline Dequant DequantOf(int32_t zp, float scale) {
#if defined(__wasm_simd128__)
  return Dequant{wasm_i32x4_splat(zp), wasm_f32x4_splat(scale)};
#else
  return Dequant{zp, scale};
#endif
}

// Panels [p0, p1) of every row: Y[m, j] for j in [16 p0, min(N, 16 p1)). For M == 1, Tails() then gives the last
// N % 4 columns.
inline void Panels(const float* A, const uint8_t* B, float* Y, size_t M, size_t N, size_t K, const Dequant& dq,
                   size_t p0, size_t p1) {
  alignas(16) float out[kPanel];
  for (size_t m = 0; m < M; ++m) {
    const float* a = A + m * K;
    float* y = Y + m * N;
    for (size_t p = p0; p < p1; ++p) {
      const uint8_t* panel = B + p * K * kPanel;
      if (M == 1) PanelGemv(a, panel, K, dq, out);
      else PanelPacked(a, panel, K, dq, out);
      const size_t j0 = p * kPanel;
      std::memcpy(y + j0, out, std::min(kPanel, N - j0) * sizeof(float));
    }
  }
}

inline void Tails(const float* A, const uint8_t* B, float* Y, size_t N, size_t K, int32_t zp, float scale) {
  for (size_t j = N & ~size_t{3}; j < N; ++j) {
    Y[j] = TailGemv(A, B + (j / kPanel) * K * kPanel, j % kPanel, K, zp, scale);
  }
}

}  // namespace lm_head_u8_math
