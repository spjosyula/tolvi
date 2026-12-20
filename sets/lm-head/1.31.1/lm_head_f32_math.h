// Copyright (c) 2026 Sitananda Prasad Josyula
// Licensed under the MIT License.

// LmHeadF32's arithmetic.
//
// Y[m, j] = sum_k A[m, k] * B[j, k], with B row-major [N, K] (the vocabulary table as Gather reads it), computed with
// exactly the float operations, in exactly the order, that FusedMatMul(transB=1, alpha=1) runs on WebAssembly once its
// B has been pre-packed. So the logits are bit-identical, while the engine keeps one copy of the table instead of
// three (no PrePack).
//
// The order, read from the ONNX Runtime tag this folder is named for (core/providers/cpu/math/matmul.cc,
// core/mlas/lib/sgemm.cpp, core/mlas/lib/wasm_simd/SgemmKernelWasmSimd.cpp, core/mlas/lib/mlasi.h):
// - With a packed B, MatMul<float>::Compute sets BIsPacked and calls MlasGemmBatch with beta = 0 for EVERY M, one
//   row (each cached decode step) or several (the prompt step). MlasSgemmThreaded sends a packed B to
//   MlasSgemmPackedOperation: there is no GEMV special case on this path (that one, MlasGemvFloatKernel, exists only
//   in MlasSgemmOperation, for an unpacked B; it is the order LmHeadU8's M == 1 path mirrors, and it is NOT this).
// - MlasSgemmPackedOperation splits K into blocks of MLAS_SGEMM_PACKED_STRIDEK = 256 (not MLAS_SGEMM_STRIDEK = 128,
//   which is the unpacked path's) and N into slices of 128. For each slice and K block it calls the kernel with
//   ZeroMode for the first block and accumulate mode after.
// - The kernel (MlasSgemmKernel<ZeroMode, ProcessTwoRows>) computes 16 columns of 1 or 2 rows at a time: four f32x4
//   accumulators per row, cleared to +0, then for k rising, acc = MlasMultiplyAddFloat32x4(b, a[k], acc), which on
//   WebAssembly (both of our builds: the relaxed build does not override it) is wasm_f32x4_add(wasm_f32x4_mul(b, a),
//   acc): an unfused multiply, then an add. The loop is unrolled by two k but keeps one accumulator, so the sum is
//   strictly in rising k. Then acc = acc * alpha (alpha = 1 here: the identity, so omitted). ZeroMode stores acc;
//   accumulate mode stores acc + C. Columns past the last full 16 take the same lanes, stored one by one, so the same
//   arithmetic.
// - Threads: MlasGemmBatch splits N (N > M) into ranges of whole 16-column blocks (MLAS_SGEMM_STRIDEN_THREAD_ALIGN)
//   and never splits K. Every output element is computed by one kernel call per K block, so how columns are spread
//   over threads, slices or row pairs does not change any value.
// So, per element: y = block(0); y = block(b) + y for each later block, where block(b) = (+0 + B*a) + B*a ... over
// that block's k in rising order. That is what Column() and Tile16() compute. No fused multiply-add anywhere.

#pragma once

#if defined(__clang__)
#pragma clang fp contract(off)
#endif

#include <algorithm>
#include <cstddef>

#if defined(__wasm_simd128__)
#include <wasm_simd128.h>
#endif

namespace lm_head_f32_math {

constexpr size_t kTile = 16;      // columns per tile: the MLAS kernel's output block
constexpr size_t kStrideK = 256;  // MLAS_SGEMM_PACKED_STRIDEK

inline size_t TileCount(size_t N) { return (N + kTile - 1) / kTile; }

// One output element: row a (K floats) against row b of the table (K floats).
inline float Column(const float* a, const float* b, size_t K) {
  float y = 0.0f;
  for (size_t k0 = 0; k0 < K; k0 += kStrideK) {
    const size_t k1 = std::min(K, k0 + kStrideK);
    float acc = 0.0f;
    for (size_t k = k0; k < k1; ++k) {
      const float p = b[k] * a[k];
      acc = p + acc;
    }
    y = k0 == 0 ? acc : acc + y;
  }
  return y;
}

#if defined(__wasm_simd128__)

// Sixteen output elements: row a against table rows b, b + K, ..., b + 15K. Reads four k of each row and transposes
// them so each f32x4 lane is one column, then accumulates lane-wise in rising k, exactly as Column() does.
inline void Tile16(const float* a, const float* b, size_t K, float* y_out) {
  v128_t y[4];
  for (size_t k0 = 0; k0 < K; k0 += kStrideK) {
    const size_t k1 = std::min(K, k0 + kStrideK);
    v128_t acc[4];
    for (int g = 0; g < 4; ++g) acc[g] = wasm_f32x4_splat(0.0f);
    size_t k = k0;
    for (; k + 4 <= k1; k += 4) {
      v128_t c[4][4];  // c[g][i]: columns 4g..4g+3 at k + i
      for (int g = 0; g < 4; ++g) {
        const float* r = b + static_cast<size_t>(4 * g) * K + k;
        const v128_t r0 = wasm_v128_load(r);
        const v128_t r1 = wasm_v128_load(r + K);
        const v128_t r2 = wasm_v128_load(r + 2 * K);
        const v128_t r3 = wasm_v128_load(r + 3 * K);
        const v128_t t0 = wasm_i32x4_shuffle(r0, r1, 0, 4, 1, 5);
        const v128_t t1 = wasm_i32x4_shuffle(r2, r3, 0, 4, 1, 5);
        const v128_t t2 = wasm_i32x4_shuffle(r0, r1, 2, 6, 3, 7);
        const v128_t t3 = wasm_i32x4_shuffle(r2, r3, 2, 6, 3, 7);
        c[g][0] = wasm_i32x4_shuffle(t0, t1, 0, 1, 4, 5);
        c[g][1] = wasm_i32x4_shuffle(t0, t1, 2, 3, 6, 7);
        c[g][2] = wasm_i32x4_shuffle(t2, t3, 0, 1, 4, 5);
        c[g][3] = wasm_i32x4_shuffle(t2, t3, 2, 3, 6, 7);
      }
      for (int i = 0; i < 4; ++i) {
        const v128_t h = wasm_f32x4_splat(a[k + i]);
        for (int g = 0; g < 4; ++g) acc[g] = wasm_f32x4_add(wasm_f32x4_mul(c[g][i], h), acc[g]);
      }
    }
    for (; k < k1; ++k) {
      const v128_t h = wasm_f32x4_splat(a[k]);
      for (int g = 0; g < 4; ++g) {
        const float* r = b + static_cast<size_t>(4 * g) * K + k;
        const v128_t c = wasm_f32x4_make(r[0], r[K], r[2 * K], r[3 * K]);
        acc[g] = wasm_f32x4_add(wasm_f32x4_mul(c, h), acc[g]);
      }
    }
    for (int g = 0; g < 4; ++g) y[g] = k0 == 0 ? acc[g] : wasm_f32x4_add(acc[g], y[g]);
  }
  for (int g = 0; g < 4; ++g) wasm_v128_store(y_out + 4 * g, y[g]);
}

#endif

// Tiles [t0, t1) of every row: Y[m, j] for j in [16 t0, min(N, 16 t1)). Each tile's 16 table rows are read once per
// row of A while they are still in cache.
inline void Tiles(const float* A, const float* B, float* Y, size_t M, size_t N, size_t K, size_t t0, size_t t1) {
  for (size_t t = t0; t < t1; ++t) {
    const size_t j0 = t * kTile;
    const size_t cols = std::min(kTile, N - j0);
    const float* b = B + j0 * K;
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

}  // namespace lm_head_f32_math
