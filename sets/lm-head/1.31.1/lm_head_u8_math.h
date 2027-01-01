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
//   M > 1: Slices() dequantizes 128 to 255 columns at a time and runs MLAS itself on them, where UseSliced() says that
//     this gives stock's bits. Otherwise Stock() dequantizes the table into a K x N float buffer and runs MLAS on it.
//     Why slices give the same bits: an output element is one sum over K, and its order depends only on the kernel and
//     on the K block, which MLAS picks from the width and K of a thread's range (sgemm.cpp:1184-1197). With two rows or
//     more the kernel is the same, and with every slice and every range of stock's over 64 columns so is the K block.
//     The kernel computes all 16 lanes of a block alike, with only the store partial, and two rows as it does one
//     (SgemmKernelWasmSimd.cpp:103-359). Slices start at multiples of 16, as MLAS's ranges do.
// B is [K, N], K x N bytes in panels of 16 columns: row k of panel p is at p * K * 16 + k * 16. If N % 16 is not 0 the
// last panel is w = N % 16 columns wide, row k at p * K * 16 + k * w. There are no bytes after it, so its rows are
// never loaded 16 bytes at a time but copied out first.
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
constexpr size_t kSlice = 128;     // columns of a slice, a multiple of kPanel; the last takes what is left as well
constexpr size_t kSliceMax = 2 * kSlice - 1;

// `stride` is the panel's width, 16 or N % 16.
inline float Weight(const uint8_t* panel, size_t stride, size_t k, size_t lane, int32_t zp, float scale) {
  return static_cast<float>(static_cast<int32_t>(panel[k * stride + lane]) - zp) * scale;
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

// One panel, M == 1, GEMV order for every lane. `row(k)` points to the 16 bytes of row k.
template <typename Row>
inline void PanelGemv(const float* a, Row row, size_t K, const Dequant& dq, float* out) {
  v128_t w[4], acc[4];
  dq(row(0), w);
  v128_t h = wasm_f32x4_splat(a[0]);
  for (int i = 0; i < 4; ++i) acc[i] = wasm_f32x4_mul(h, w[i]);
  for (size_t k = 1; k < K; ++k) {
    dq(row(k), w);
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

template <typename Row>
inline void PanelGemv(const float* a, Row row, size_t K, const Dequant& dq, float* out) {
  for (size_t j = 0; j < kPanel; ++j) {
    float c = a[0] * Weight(row(0), kPanel, 0, j, dq.zp, dq.scale);
    for (size_t k = 1; k < K; ++k) {
      const float p = a[k] * Weight(row(k), kPanel, 0, j, dq.zp, dq.scale);
      c = p + c;
    }
    out[j] = c;
  }
}

inline void DequantRow(const uint8_t* q, const Dequant& dq, float* w) {
  for (size_t j = 0; j < kPanel; ++j) w[j] = Weight(q, kPanel, 0, j, dq.zp, dq.scale);
}

#endif

// MLAS's scalar tail column (M == 1 only): row 0, then groups of four rows summed first, then single rows.
inline float TailGemv(const float* a, const uint8_t* panel, size_t stride, size_t lane, size_t K, int32_t zp,
                      float scale) {
  float c = a[0] * Weight(panel, stride, 0, lane, zp, scale);
  size_t k = 1;
  for (size_t rem = K - 1; rem >= 4; rem -= 4, k += 4) {
    float s = a[k] * Weight(panel, stride, k, lane, zp, scale);
    s = s + a[k + 1] * Weight(panel, stride, k + 1, lane, zp, scale);
    s = s + a[k + 2] * Weight(panel, stride, k + 2, lane, zp, scale);
    s = s + a[k + 3] * Weight(panel, stride, k + 3, lane, zp, scale);
    c = c + s;
  }
  for (; k < K; ++k) c = c + a[k] * Weight(panel, stride, k, lane, zp, scale);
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
    const size_t j0 = p * kPanel;
    const size_t w = std::min(kPanel, N - j0);
    const uint8_t* panel = B + j0 * K;
    if (w == kPanel) {
      PanelGemv(A, [panel](size_t k) { return panel + k * kPanel; }, K, dq, out);
    } else {
      uint8_t q[kPanel] = {};
      PanelGemv(
          A,
          [&](size_t k) {
            std::memcpy(q, panel + k * w, w);
            return q;
          },
          K, dq, out);
    }
    std::memcpy(Y + j0, out, w * sizeof(float));
  }
}

inline void Tails(const float* A, const uint8_t* B, float* Y, size_t N, size_t K, int32_t zp, float scale) {
  const size_t w = N % kPanel;  // N % 4 columns are left only in a last panel narrower than 16
  for (size_t j = N & ~size_t{3}; j < N; ++j) {
    Y[j] = TailGemv(A, B + (N - w) * K, w, j % kPanel, K, zp, scale);
  }
}

// How many tasks one row, or M < N rows, are split into on a pool of degree of parallelism `dop` (1 or more): as many
// as MLAS's threads (MlasGemmBatch, sgemm.cpp:1545-1584), so a small product is not handed to a pool that stock leaves
// alone. That is floor(M N K / 65536) + 1 (MLAS_SGEMM_THREAD_COMPLEXITY, mlasi.h:1556), the product in double as there
// (it can pass 2^32), capped at dop, then at the 16-column blocks.
// The count changes no value: a task takes whole panels, each panel is computed alone, and Tails() runs after them.
inline size_t TasksFor(size_t M, size_t N, size_t K, size_t dop) {
  const double product = static_cast<double>(M) * static_cast<double>(N) * static_cast<double>(K);
  return std::min({static_cast<size_t>(product / 65536) + 1, dop, (N + kPanel - 1) / kPanel});
}

// Whether Slices() gives stock's bits for M > 1 rows (see the top): N makes two slices or more, stock splits columns
// and not rows (N > M, sgemm.cpp:1565), and its smallest thread range is over 64 columns. That is the last one:
// floor(blocks / threads) blocks of 16 columns (MlasPartitionWork, mlasi.h:2069-2089), cut off at N.
inline bool UseSliced(size_t M, size_t N, size_t K, size_t dop) {
  if (N < 256 || N <= M) return false;
  const size_t blocks = (N + kPanel - 1) / kPanel;
  return N - kPanel * (blocks - blocks / TasksFor(M, N, K, dop)) > 64;
}

// The row-major [K, N] uint8 `table` in the layout above. `panels` holds K x N bytes.
inline void PackPanels(const uint8_t* table, size_t K, size_t N, uint8_t* panels) {
  for (size_t k0 = 0; k0 < K; k0 += kBlockRows) {
    const size_t k1 = std::min(K, k0 + kBlockRows);
    for (size_t j = 0; j < N; j += kPanel) {
      const size_t w = std::min(kPanel, N - j);
      for (size_t k = k0; k < k1; ++k) {
        const uint8_t* from = table + k * N + j;
        uint8_t* to = panels + j * K + k * w;
        if (w == kPanel) {
          std::memcpy(to, from, kPanel);  // a constant size: one load and one store
        } else {
          std::memcpy(to, from, w);
        }
      }
    }
  }
}

// Columns [j0, j1) of the table as DequantizeLinear gives them: W[k, j - j0], row-major, K x (j1 - j0) floats. j0 is a
// multiple of 16, and j1 is one or N.
inline void DequantColumns(const uint8_t* B, size_t N, size_t K, const Dequant& dq, size_t j0, size_t j1, float* W) {
  uint8_t q[kPanel] = {};
  alignas(16) float out[kPanel];
  for (size_t k0 = 0; k0 < K; k0 += kBlockRows) {
    const size_t k1 = std::min(K, k0 + kBlockRows);
    for (size_t j = j0; j < j1; j += kPanel) {
      const size_t w = std::min(kPanel, N - j);
      for (size_t k = k0; k < k1; ++k) {
        const uint8_t* from = B + j * K + k * w;
        float* to = W + k * (j1 - j0) + (j - j0);
        if (w == kPanel) {
          DequantRow(from, dq, to);
        } else {
          std::memcpy(q, from, w);
          DequantRow(q, dq, out);
          std::memcpy(to, out, w * sizeof(float));
        }
      }
    }
  }
}

// Slices [s0, s1) of the N / kSlice slices of M > 1 rows: the columns of each as floats, then MLAS on them with no
// pool, so on this thread. `W` holds K floats for each column of the widest slice in [s0, s1).
inline void Slices(const float* A, const uint8_t* B, float* Y, size_t M, size_t N, size_t K, const Dequant& dq,
                   float* W, size_t s0, size_t s1) {
  for (size_t s = s0; s < s1; ++s) {
    const size_t j0 = s * kSlice;
    const size_t j1 = s + 1 < N / kSlice ? j0 + kSlice : N;
    DequantColumns(B, N, K, dq, j0, j1, W);
    MlasGemm(CblasNoTrans, CblasNoTrans, M, j1 - j0, K, 1.0f, A, K, W, j1 - j0, 0.0f, Y + j0, N, nullptr, nullptr);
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
  DequantColumns(B, N, K, DequantOf(zp, scale), 0, N, W);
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
