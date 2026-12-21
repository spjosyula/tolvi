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
//   M > 1 (MlasSgemmKernel): K in blocks of MLAS_SGEMM_STRIDEK = 128; per block acc = 0, acc = acc + ak*wk; then
//     Y = acc for the first block, Y = acc + Y after.
// For M > 1 that is MLAS's order only when every MLAS thread gets two or more rows and a K block of 128 (or K fits in
// one block): a thread with one row takes the GEMV kernel, and each thread picks its K block from its own column
// count. PanelsAreStock() says when, for a shape and a pool size; for anything else LmHeadU8 runs MLAS itself on a
// dequantized copy (Stock()).
// B is stored flat, in panels of 16 columns: ceil(N/16) x K x 16 bytes, padding columns ignored. (Flat so the
// token embedding can Gather from the same initializer without a reshaped copy.)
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

// How many threads MLAS gives MatMul(A [M, K], W [K, N]) on a pool of degree of parallelism `dop` (MlasGemmBatch,
// sgemm.cpp:1545-1584, one batch): floor(M N K / 65536) + 1 (MLAS_SGEMM_THREAD_COMPLEXITY, mlasi.h:1556), capped at
// dop (MlasGetMaximumThreadCount, mlasi.h:2057-2067), then at the 16-column blocks when N > M (it splits N) or at M
// when N <= M (it splits M).
inline size_t ThreadsFor(size_t M, size_t N, size_t K, size_t dop) {
  std::ptrdiff_t t = std::ptrdiff_t(double(M) * double(N) * double(K) / double(64 * 1024)) + 1;
  if (t >= std::ptrdiff_t(dop)) t = std::ptrdiff_t(dop);
  const size_t cap = N > M ? (N + kPanel - 1) / kPanel : M;
  if (size_t(t) > cap) t = std::ptrdiff_t(cap);
  return size_t(t);
}

// MLAS's K block for one thread that owns `count_n` columns (MlasSgemmOperation, sgemm.cpp:1181-1197, TransA =
// NoTrans). StrideN only slices N, which changes no value, so only StrideK is returned.
inline size_t StrideKFor(size_t count_n, size_t K) {
  size_t stride_n = 128, stride_k = 128;  // MLAS_SGEMM_STRIDEN, MLAS_SGEMM_STRIDEK (mlasi.h:377-378)
  if (count_n >= K) {
    while (stride_k / 2 >= K) {
      stride_n *= 2;
      stride_k /= 2;
    }
  } else {
    while (stride_n > 16 && stride_n / 2 >= count_n) {
      stride_k *= 2;
      stride_n /= 2;
    }
  }
  return stride_k;
}

// Whether Panels() and Tails() give MatMul's bits for this shape on a pool of `dop`: whether every MLAS thread runs the
// order they compute. MlasSgemmThreaded (sgemm.cpp:1456-1511) hands each thread its rows and columns, and
// MlasSgemmOperation picks the kernel and the K block from that thread's own counts.
// - M == 1: every thread takes the GEMV kernel (sgemm.cpp:1115-1138). For N > 1 the threads split N in whole 16-column
//   blocks (:1476-1485), so only the last N % 4 columns of the product take its scalar tail; for N == 1 there is one
//   thread with one tail column. That is PanelGemv() and Tails() at any pool size.
// - N <= M (M > 1): MLAS splits M (:1578-1584, :1467; MlasPartitionWork, mlasi.h:2071-2089), so the threads with the
//   fewest rows have M / threads of them, and every thread has all N columns. A thread with one row would take GEMV.
// - N > M (M > 1): every thread has all M rows. The last thread owns the last blocked / threads blocks (the first
//   blocked % threads threads get one more), so it has the fewest columns, and fewer columns never give a smaller K
//   block.
// In both, the K block must be 128, or K must fit in one block of whatever size.
inline bool PanelsAreStock(size_t M, size_t N, size_t K, size_t dop) {
  if (M == 1) return true;
  const size_t threads = ThreadsFor(M, N, K, dop);
  if (N <= M) return M / threads >= 2 && (K <= kStrideK || StrideKFor(N, K) == kStrideK);
  const size_t blocked = (N + kPanel - 1) / kPanel;
  const size_t fewest = N - (blocked - blocked / threads) * kPanel;
  return K <= kStrideK || StrideKFor(fewest, K) == kStrideK;
}

// What stock computes, for any shape: DequantizeLinear's K x N float table (quantize_linear.cc:372-376,
// float(int32(q) - zp) * scale: one rounding, so the same bits however it is computed), then what MatMul<float> runs
// for a B supplied at run time (matmul.cc:541-554): A of any rank against a 2-D B is one batch of M rows
// (matmul_helper.h:49-60), and MlasGemmBatch(NoTrans, NoTrans) with alpha 1, beta 0, B not packed, on the operator's
// pool. (MatMul also passes its kernel selector config, which only chooses an override that WebAssembly does not
// have: sgemm.cpp:1533-1539.) `W` holds K x N floats.
inline void Stock(const float* A, const uint8_t* B, float* Y, size_t M, size_t N, size_t K, int32_t zp, float scale,
                  float* W, MLAS_THREADPOOL* tp) {
  for (size_t k = 0; k < K; ++k)
    for (size_t j = 0; j < N; ++j) W[k * N + j] = Weight(B + (j / kPanel) * K * kPanel, k, j % kPanel, zp, scale);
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
