// Copyright (c) 2026 Sitananda Prasad Josyula
// Licensed under the MIT License.

// LmHeadU8's arithmetic.
//
// Y[m, j] = sum_k A[m, k] * W[k, j], with W[k, j] = float(int(B[k, j]) - zp) * scale, bit-identical to what
// MatMul(A, W) gives on WebAssembly when W is a runtime fp32 tensor.
//   M == 1: Panels() and Tails() run exactly the float operations of MlasGemvFloatKernel (sgemm.cpp:1115-1138), in
//     exactly its order, while reading 1 byte per weight instead of 4: c = a0*w0, then c = c + ak*wk for k ascending.
//     MLAS's threads split N in multiples of 16 (sgemm.cpp:1476-1485), so only the last N % 4 columns take its scalar
//     tail, which after row 0 adds rows in groups of four as c = c + (((p1 + p2) + p3) + p4), then the last
//     (K - 1) % 4 rows one at a time.
//   M > 1: Stock() dequantizes the table into a K x N float buffer and runs MLAS itself on it.
// B is stored flat, in panels of 16 columns: ceil(N/16) x K x 16 bytes, padding columns ignored.
// No fused multiply-add anywhere: MLAS on WebAssembly multiplies and adds separately.

#pragma once

#include "core/mlas/inc/mlas.h"  // before the pragma below, so that it does not reach MLAS's header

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
constexpr size_t kBlockRows = 16;  // rows done in one panel before the next, so reads and writes both run in sequence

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

// One row of a panel, its 16 bytes at `q`, as floats.
inline void DequantRow(const uint8_t* q, const Dequant& dq, float* w) {
  v128_t v[4];
  dq(q, v);
  for (int i = 0; i < 4; ++i) wasm_v128_store(w + 4 * i, v[i]);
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

inline void DequantRow(const uint8_t* q, const Dequant& dq, float* w) {
  for (size_t j = 0; j < kPanel; ++j) w[j] = Weight(q, 0, j, dq.zp, dq.scale);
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

// Panels [p0, p1) of one row: Y[j] for j in [16 p0, min(N, 16 p1)). Tails() then gives the last N % 4 columns.
inline void Panels(const float* A, const uint8_t* B, float* Y, size_t N, size_t K, const Dequant& dq, size_t p0,
                   size_t p1) {
  alignas(16) float out[kPanel];
  for (size_t p = p0; p < p1; ++p) {
    PanelGemv(A, B + p * K * kPanel, K, dq, out);
    const size_t j0 = p * kPanel;
    std::memcpy(Y + j0, out, std::min(kPanel, N - j0) * sizeof(float));
  }
}

inline void Tails(const float* A, const uint8_t* B, float* Y, size_t N, size_t K, int32_t zp, float scale) {
  for (size_t j = N & ~size_t{3}; j < N; ++j) {
    Y[j] = TailGemv(A, B + (j / kPanel) * K * kPanel, j % kPanel, K, zp, scale);
  }
}

// How many tasks one row is split into on a pool of degree of parallelism `dop` (1 or more): as many as MLAS's threads
// (MlasGemmBatch, sgemm.cpp:1545-1584), so a small product is not handed to a pool that stock leaves alone. That is
// floor(N K / 65536) + 1 (MLAS_SGEMM_THREAD_COMPLEXITY, mlasi.h:1556), capped at dop, then at the 16-column blocks.
// The count changes no value: a task takes whole panels, each panel is computed alone, and Tails() runs after them.
inline size_t TasksFor(size_t N, size_t K, size_t dop) {
  return std::min({N * K / 65536 + 1, dop, (N + kPanel - 1) / kPanel});
}

// The row-major [K, N] uint8 `table` in the layout above, padding columns 0. `panels` holds ceil(N/16) x K x 16 bytes.
inline void PackPanels(const uint8_t* table, size_t K, size_t N, uint8_t* panels) {
  for (size_t k0 = 0; k0 < K; k0 += kBlockRows) {
    const size_t k1 = std::min(K, k0 + kBlockRows);
    for (size_t j = 0; j < N; j += kPanel) {
      for (size_t k = k0; k < k1; ++k) {
        const uint8_t* from = table + k * N + j;
        uint8_t* to = panels + j * K + k * kPanel;
        if (N - j >= kPanel) {
          std::memcpy(to, from, kPanel);
        } else {
          std::memset(to, 0, kPanel);
          std::memcpy(to, from, N - j);
        }
      }
    }
  }
}

// The table as DequantizeLinear gives it: W[k, j], row-major, K x N floats.
inline void DequantTable(const uint8_t* B, size_t N, size_t K, const Dequant& dq, float* W) {
  alignas(16) float out[kPanel];
  for (size_t k0 = 0; k0 < K; k0 += kBlockRows) {
    const size_t k1 = std::min(K, k0 + kBlockRows);
    for (size_t j = 0; j < N; j += kPanel) {
      for (size_t k = k0; k < k1; ++k) {
        const uint8_t* from = B + j * K + k * kPanel;
        float* to = W + k * N + j;
        if (N - j >= kPanel) {
          DequantRow(from, dq, to);
        } else {
          DequantRow(from, dq, out);
          std::memcpy(to, out, (N - j) * sizeof(float));
        }
      }
    }
  }
}

// What stock computes, for any shape: DequantizeLinear's K x N float table (quantize_linear.cc:372-376,
// float(int32(q) - zp) * scale: one rounding, so the same bits however it is computed), then what MatMul<float> runs
// for a B supplied at run time (matmul.cc:541-554): A of any rank against a 2-D B is one batch of M rows
// (matmul_helper.h:49-60), and MlasGemmBatch(NoTrans, NoTrans) with alpha 1, beta 0, B not packed, on the operator's
// pool. (MatMul also passes its kernel selector config, which only chooses an override that WebAssembly does not
// have: sgemm.cpp:1533-1539.) `W` holds K x N floats.
inline void Stock(const float* A, const uint8_t* B, float* Y, size_t M, size_t N, size_t K, int32_t zp, float scale,
                  float* W, MLAS_THREADPOOL* tp) {
  DequantTable(B, N, K, DequantOf(zp, scale), W);
  MLAS_SGEMM_DATA_PARAMS d;
  d.A = A;
  d.lda = K;
  d.B = W;
  d.ldb = N;
  d.C = Y;
  d.ldc = N;
  d.alpha = 1.0f;
  d.beta = 0.0f;
  d.BIsPacked = false;
  MlasGemmBatch(CblasNoTrans, CblasNoTrans, M, N, K, &d, 1, tp, nullptr);
}

}  // namespace lm_head_u8_math
