// Copyright (c) 2026 Sitananda Prasad Josyula
// Licensed under the MIT License.

// MatMulNBits (4 or 8 bits, block 32, uint8 zero points or none) on WebAssembly without the per-call float copy of B.
//
// Y = A * dequant(B)^T (+ bias first), with exactly the float operations, in exactly the order, of what
// MatMulNBits::ComputeBUnpacked runs on WebAssembly, so every output is the same bits. The order, read from the
// ONNX Runtime tag this folder is named for:
// - contrib_ops/cpu/quantization/matmul_nbits.cc:1197-1347: B is unpacked into a K x N float buffer (rows of K per
//   output column) by MlasDequantizeBlockwise<float, 4>; with a bias, each output row is first filled with the bias
//   and beta = 1; then MlasGemmBatch(NoTrans, Trans, M, N, K), alpha = 1, B not packed.
// - core/mlas/lib/q4_dq.cpp:619-638: w = (q - zp) * scale, zp = kMid = 8 without zero points; byte k/2 of column j
//   (at j * K/2) holds k in its low nibble when k is even, in its high nibble when odd; scale of column j, block b at
//   scales[j * K/32 + b]; its zero point is ZeroPoint below. q - zp is an exact small integer, so w is one rounding:
//   float(q - zp) * scale.
// - core/mlas/lib/sgemm.cpp: M == 1 does NOT take the GEMV shortcut (it needs TransB == NoTrans, :1115,1133-1138).
//   MlasGemmBatch splits N (when N > M) over threads in whole 16-column blocks (:1476-1485, :1565-1575) and never K.
//   Each thread's MlasSgemmOperation picks StrideK from ITS OWN column count (:1181-1197; StrideKFor below), and per
//   K block of that size runs the kernel in ZeroMode on the first block when beta == 0, accumulate mode otherwise
//   (:1222,1246,1274).
// - core/mlas/lib/wasm_simd/SgemmKernelWasmSimd.cpp: 16 columns at a time, accumulators cleared to +0, k rising,
//   acc = (b * a) + acc, an unfused multiply then add (mlasi.h:2981-2982, both of our builds); then acc * alpha
//   (alpha = 1: omitted); ZeroMode stores acc, accumulate mode stores acc + C (:221-227).
// So, per element: y = bias, or nothing; for each K block b in rising k: y = block_b (first block, no bias) or
// block_b + y, where block_b = (+0 + w_k a_k) + w_k+1 a_k+1 ... in rising k. No fused multiply-add anywhere.
//
// 8 bits (UnpackTile8, Range8) differ only in the unpack (q4_dq.cpp:624-637): a byte per weight, k of column j at
// j * K + k; a byte per zero point, column j, block b at zero_points[j * K/32 + b]; zp = kMid = 128 without them.
//
// Scope (the caller checks; anything else keeps the stock path): K >= 32 (StrideKFor never returns for K = 0), K a
// multiple of 32, N a multiple of 16, N > M.
// ThreadsFor, like MLAS, converts M N K / 65536 to a 32-bit integer, which would overflow from M N K = 2^47: with an
// output that fits in memory (M N below 2^30), only for K of at least 131,072.
//
// The #else branches (no SIMD) are compiled by neither of our builds, so no test runs them.

#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>

#if defined(__wasm_simd128__)
#include <wasm_simd128.h>
#endif

namespace q4_math {

constexpr size_t kTile = 16;      // columns per tile: the MLAS kernel's output block
constexpr size_t kQBlock = 32;    // weights per scale
// The largest K block StrideKFor returns: 128 doubled while StrideN halves from 128 to 16 (three times), and the
// count_n >= K branch only halves it. A tile is at most kMaxStrideK x 16 floats (64 KB).
constexpr size_t kMaxStrideK = 1024;

// How many threads MLAS gives one product (sgemm.cpp:1545-1575, one batch, N > M): floor(M N K / 65536) + 1, capped at
// the pool's degree of parallelism (MlasGetMaximumThreadCount, mlasi.h:2057-2067), then at the 16-column blocks.
inline size_t ThreadsFor(size_t M, size_t N, size_t K, size_t dop) {
  std::ptrdiff_t t = std::ptrdiff_t(double(M) * double(N) * double(K) / double(64 * 1024)) + 1;
  if (t >= std::ptrdiff_t(dop)) t = std::ptrdiff_t(dop);
  const size_t blocked = (N + kTile - 1) / kTile;
  if (size_t(t) > blocked) t = std::ptrdiff_t(blocked);
  return size_t(t);
}

// Thread `t` of `threads`: its columns [*n0, *n0 + *count_n) (MlasSgemmThreaded, sgemm.cpp:1476-1485, with
// MlasPartitionWork, mlasi.h:2071-2089, over 16-column blocks).
inline void ColumnsOf(size_t t, size_t threads, size_t N, size_t* n0, size_t* count_n) {
  const size_t blocked = (N + kTile - 1) / kTile, per = blocked / threads, extra = blocked % threads;
  size_t start, count;
  if (t < extra) {
    start = (per + 1) * t;
    count = per + 1;
  } else {
    start = per * t + extra;
    count = per;
  }
  *n0 = start * kTile;
  *count_n = std::min(N - *n0, count * kTile);
}

// MLAS's K block for one thread that owns `count_n` columns of a product with K rows (sgemm.cpp:1181-1197, TransA =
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

// Unpacks columns [j0, j0 + 16) for k in [k0, k1) into tile[(k - k0) * 16 + c]: the layout MLAS's transpose-pack gives
// the kernel. k0 and k1 are multiples of 32.
inline void UnpackTile(const uint8_t* B, const float* scales, size_t K, size_t j0, size_t k0, size_t k1, float* tile) {
  // No contraction into a fused multiply-add here or in RowTile, scoped to the function body so that a file including
  // this header keeps its own setting.
#pragma clang fp contract(off)
  const size_t row_bytes = K / 2, row_blocks = K / kQBlock;
#if defined(__wasm_simd128__)
  const v128_t low4 = wasm_i8x16_splat(0x0f);
  const v128_t eight = wasm_i32x4_splat(8);
  for (size_t g = 0; g < kTile; g += 4) {      // four columns at a time
    for (size_t kb = k0; kb < k1; kb += 16) {  // sixteen k at a time
      v128_t w[4][4];                          // w[c][i]: column g + c, k = kb + 4i .. kb + 4i + 3
      for (size_t c = 0; c < 4; ++c) {
        const size_t j = j0 + g + c;
        const v128_t s = wasm_f32x4_splat(scales[j * row_blocks + kb / kQBlock]);
        // 8 bytes = 16 nibbles; k even in the low nibble, odd in the high.
        const v128_t bytes = wasm_v128_load64_zero(B + j * row_bytes + kb / 2);
        const v128_t lo = wasm_v128_and(bytes, low4);
        const v128_t hi = wasm_u8x16_shr(bytes, 4);
        const v128_t q = wasm_i8x16_shuffle(lo, hi, 0, 16, 1, 17, 2, 18, 3, 19, 4, 20, 5, 21, 6, 22, 7, 23);
        const v128_t q16a = wasm_u16x8_extend_low_u8x16(q), q16b = wasm_u16x8_extend_high_u8x16(q);
        const v128_t qi[4] = {wasm_u32x4_extend_low_u16x8(q16a), wasm_u32x4_extend_high_u16x8(q16a),
                              wasm_u32x4_extend_low_u16x8(q16b), wasm_u32x4_extend_high_u16x8(q16b)};
        for (size_t i = 0; i < 4; ++i)
          w[c][i] = wasm_f32x4_mul(wasm_f32x4_convert_i32x4(wasm_i32x4_sub(qi[i], eight)), s);
      }
      for (size_t i = 0; i < 4; ++i) {  // 4 x 4 transpose: rows k, lanes columns
        const v128_t t0 = wasm_i32x4_shuffle(w[0][i], w[1][i], 0, 4, 1, 5);
        const v128_t t1 = wasm_i32x4_shuffle(w[2][i], w[3][i], 0, 4, 1, 5);
        const v128_t t2 = wasm_i32x4_shuffle(w[0][i], w[1][i], 2, 6, 3, 7);
        const v128_t t3 = wasm_i32x4_shuffle(w[2][i], w[3][i], 2, 6, 3, 7);
        float* out = tile + (kb - k0 + 4 * i) * kTile + g;
        wasm_v128_store(out, wasm_i32x4_shuffle(t0, t1, 0, 1, 4, 5));
        wasm_v128_store(out + kTile, wasm_i32x4_shuffle(t0, t1, 2, 3, 6, 7));
        wasm_v128_store(out + 2 * kTile, wasm_i32x4_shuffle(t2, t3, 0, 1, 4, 5));
        wasm_v128_store(out + 3 * kTile, wasm_i32x4_shuffle(t2, t3, 2, 3, 6, 7));
      }
    }
  }
#else
  for (size_t c = 0; c < kTile; ++c) {
    const size_t j = j0 + c;
    for (size_t k = k0; k < k1; ++k) {
      const uint8_t byte = B[j * row_bytes + k / 2];
      const int q = (k & 1) ? (byte >> 4) : (byte & 0x0f);
      tile[(k - k0) * kTile + c] = static_cast<float>(q - 8) * scales[j * row_blocks + k / kQBlock];
    }
  }
#endif
}

// The zero point of column j, block b (q4_dq.cpp:625-634): two per byte, low nibble first, each column on a new byte.
inline int ZeroPoint(const uint8_t* zero_points, size_t row_blocks, size_t j, size_t b) {
  const int pair = zero_points[j * ((row_blocks + 1) / 2) + b / 2];
  return (b & 1) ? pair >> 4 : pair & 0x0f;
}

// UnpackTile with a zero point per block instead of 8: w = float(q - zp) * scale.
inline void UnpackTileZp(const uint8_t* B, const float* scales, const uint8_t* zero_points, size_t K, size_t j0,
                         size_t k0, size_t k1, float* tile) {
#pragma clang fp contract(off)
  const size_t row_bytes = K / 2, row_blocks = K / kQBlock;
#if defined(__wasm_simd128__)
  const v128_t low4 = wasm_i8x16_splat(0x0f);
  for (size_t g = 0; g < kTile; g += 4) {      // four columns at a time
    for (size_t kb = k0; kb < k1; kb += 16) {  // sixteen k at a time
      v128_t w[4][4];                          // w[c][i]: column g + c, k = kb + 4i .. kb + 4i + 3
      for (size_t c = 0; c < 4; ++c) {
        const size_t j = j0 + g + c;
        const v128_t s = wasm_f32x4_splat(scales[j * row_blocks + kb / kQBlock]);
        const v128_t z = wasm_i32x4_splat(ZeroPoint(zero_points, row_blocks, j, kb / kQBlock));
        // 8 bytes = 16 nibbles; k even in the low nibble, odd in the high.
        const v128_t bytes = wasm_v128_load64_zero(B + j * row_bytes + kb / 2);
        const v128_t lo = wasm_v128_and(bytes, low4);
        const v128_t hi = wasm_u8x16_shr(bytes, 4);
        const v128_t q = wasm_i8x16_shuffle(lo, hi, 0, 16, 1, 17, 2, 18, 3, 19, 4, 20, 5, 21, 6, 22, 7, 23);
        const v128_t q16a = wasm_u16x8_extend_low_u8x16(q), q16b = wasm_u16x8_extend_high_u8x16(q);
        const v128_t qi[4] = {wasm_u32x4_extend_low_u16x8(q16a), wasm_u32x4_extend_high_u16x8(q16a),
                              wasm_u32x4_extend_low_u16x8(q16b), wasm_u32x4_extend_high_u16x8(q16b)};
        for (size_t i = 0; i < 4; ++i)
          w[c][i] = wasm_f32x4_mul(wasm_f32x4_convert_i32x4(wasm_i32x4_sub(qi[i], z)), s);
      }
      for (size_t i = 0; i < 4; ++i) {  // 4 x 4 transpose: rows k, lanes columns
        const v128_t t0 = wasm_i32x4_shuffle(w[0][i], w[1][i], 0, 4, 1, 5);
        const v128_t t1 = wasm_i32x4_shuffle(w[2][i], w[3][i], 0, 4, 1, 5);
        const v128_t t2 = wasm_i32x4_shuffle(w[0][i], w[1][i], 2, 6, 3, 7);
        const v128_t t3 = wasm_i32x4_shuffle(w[2][i], w[3][i], 2, 6, 3, 7);
        float* out = tile + (kb - k0 + 4 * i) * kTile + g;
        wasm_v128_store(out, wasm_i32x4_shuffle(t0, t1, 0, 1, 4, 5));
        wasm_v128_store(out + kTile, wasm_i32x4_shuffle(t0, t1, 2, 3, 6, 7));
        wasm_v128_store(out + 2 * kTile, wasm_i32x4_shuffle(t2, t3, 0, 1, 4, 5));
        wasm_v128_store(out + 3 * kTile, wasm_i32x4_shuffle(t2, t3, 2, 3, 6, 7));
      }
    }
  }
#else
  for (size_t c = 0; c < kTile; ++c) {
    const size_t j = j0 + c;
    for (size_t k = k0; k < k1; ++k) {
      const uint8_t byte = B[j * row_bytes + k / 2];
      const int q = (k & 1) ? (byte >> 4) : (byte & 0x0f);
      tile[(k - k0) * kTile + c] = static_cast<float>(q - ZeroPoint(zero_points, row_blocks, j, k / kQBlock)) *
                                   scales[j * row_blocks + k / kQBlock];
    }
  }
#endif
}

// One row against the tile: y[0..16) = acc (first) or acc + y, acc = sum over the tile's rows in rising k.
inline void RowTile(const float* a, const float* tile, size_t count_k, bool first, float* y) {
#pragma clang fp contract(off)
#if defined(__wasm_simd128__)
  v128_t acc[4];
  for (int g = 0; g < 4; ++g) acc[g] = wasm_f32x4_splat(0.0f);
  for (size_t k = 0; k < count_k; ++k) {
    const v128_t h = wasm_f32x4_splat(a[k]);
    const float* b = tile + k * kTile;
    for (int g = 0; g < 4; ++g) acc[g] = wasm_f32x4_add(wasm_f32x4_mul(wasm_v128_load(b + 4 * g), h), acc[g]);
  }
  for (int g = 0; g < 4; ++g) {
    const v128_t r = first ? acc[g] : wasm_f32x4_add(acc[g], wasm_v128_load(y + 4 * g));
    wasm_v128_store(y + 4 * g, r);
  }
#else
  for (size_t c = 0; c < kTile; ++c) {
    float acc = 0.0f;
    for (size_t k = 0; k < count_k; ++k) {
      const float p = tile[k * kTile + c] * a[k];
      acc = p + acc;
    }
    y[c] = first ? acc : acc + y[c];
  }
#endif
}

// Columns [n0, n0 + count_n) of Y (M x N, row stride N) for one MLAS thread's range, with that range's K block.
// `zero_points` (4 bits per block) or nullptr for 8 everywhere. `bias` (N floats) or nullptr. `tile` holds
// min(stride_k, K) x 16 floats (8 KB at the usual 128).
inline void Range(const float* A, const uint8_t* B, const float* scales, const uint8_t* zero_points, const float* bias,
                  float* Y, size_t M, size_t N, size_t K, size_t n0, size_t count_n, size_t stride_k, float* tile) {
  if (bias)
    for (size_t m = 0; m < M; ++m) std::copy(bias + n0, bias + n0 + count_n, Y + m * N + n0);
  for (size_t j0 = n0; j0 < n0 + count_n; j0 += kTile) {
    for (size_t k0 = 0; k0 < K; k0 += stride_k) {
      const size_t k1 = std::min(K, k0 + stride_k);
      if (zero_points)
        UnpackTileZp(B, scales, zero_points, K, j0, k0, k1, tile);
      else
        UnpackTile(B, scales, K, j0, k0, k1, tile);
      for (size_t m = 0; m < M; ++m) RowTile(A + m * K + k0, tile, k1 - k0, k0 == 0 && !bias, Y + m * N + j0);
    }
  }
}

// UnpackTile for 8 bits, `zero_points` or nullptr for 128 everywhere: w = float(q - zp) * scale. The sixteen-byte loads
// at kb = 0, 16, ... end exactly at K, so nothing is read past B.
inline void UnpackTile8(const uint8_t* B, const float* scales, const uint8_t* zero_points, size_t K, size_t j0,
                        size_t k0, size_t k1, float* tile) {
#pragma clang fp contract(off)
  const size_t row_blocks = K / kQBlock;
#if defined(__wasm_simd128__)
  for (size_t g = 0; g < kTile; g += 4) {      // four columns at a time
    for (size_t kb = k0; kb < k1; kb += 16) {  // sixteen k at a time
      v128_t w[4][4];                          // w[c][i]: column g + c, k = kb + 4i .. kb + 4i + 3
      for (size_t c = 0; c < 4; ++c) {
        const size_t j = j0 + g + c, block = j * row_blocks + kb / kQBlock;
        const v128_t s = wasm_f32x4_splat(scales[block]);
        const v128_t z = wasm_i32x4_splat(zero_points ? zero_points[block] : 128);
        const v128_t q = wasm_v128_load(B + j * K + kb);
        const v128_t q16a = wasm_u16x8_extend_low_u8x16(q), q16b = wasm_u16x8_extend_high_u8x16(q);
        const v128_t qi[4] = {wasm_u32x4_extend_low_u16x8(q16a), wasm_u32x4_extend_high_u16x8(q16a),
                              wasm_u32x4_extend_low_u16x8(q16b), wasm_u32x4_extend_high_u16x8(q16b)};
        for (size_t i = 0; i < 4; ++i)
          w[c][i] = wasm_f32x4_mul(wasm_f32x4_convert_i32x4(wasm_i32x4_sub(qi[i], z)), s);
      }
      for (size_t i = 0; i < 4; ++i) {  // 4 x 4 transpose: rows k, lanes columns
        const v128_t t0 = wasm_i32x4_shuffle(w[0][i], w[1][i], 0, 4, 1, 5);
        const v128_t t1 = wasm_i32x4_shuffle(w[2][i], w[3][i], 0, 4, 1, 5);
        const v128_t t2 = wasm_i32x4_shuffle(w[0][i], w[1][i], 2, 6, 3, 7);
        const v128_t t3 = wasm_i32x4_shuffle(w[2][i], w[3][i], 2, 6, 3, 7);
        float* out = tile + (kb - k0 + 4 * i) * kTile + g;
        wasm_v128_store(out, wasm_i32x4_shuffle(t0, t1, 0, 1, 4, 5));
        wasm_v128_store(out + kTile, wasm_i32x4_shuffle(t0, t1, 2, 3, 6, 7));
        wasm_v128_store(out + 2 * kTile, wasm_i32x4_shuffle(t2, t3, 0, 1, 4, 5));
        wasm_v128_store(out + 3 * kTile, wasm_i32x4_shuffle(t2, t3, 2, 3, 6, 7));
      }
    }
  }
#else
  for (size_t c = 0; c < kTile; ++c) {
    const size_t j = j0 + c;
    for (size_t k = k0; k < k1; ++k) {
      const size_t block = j * row_blocks + k / kQBlock;
      const int zp = zero_points ? zero_points[block] : 128;
      tile[(k - k0) * kTile + c] = static_cast<float>(B[j * K + k] - zp) * scales[block];
    }
  }
#endif
}

// Range for 8 bits.
inline void Range8(const float* A, const uint8_t* B, const float* scales, const uint8_t* zero_points, const float* bias,
                   float* Y, size_t M, size_t N, size_t K, size_t n0, size_t count_n, size_t stride_k, float* tile) {
  if (bias)
    for (size_t m = 0; m < M; ++m) std::copy(bias + n0, bias + n0 + count_n, Y + m * N + n0);
  for (size_t j0 = n0; j0 < n0 + count_n; j0 += kTile) {
    for (size_t k0 = 0; k0 < K; k0 += stride_k) {
      const size_t k1 = std::min(K, k0 + stride_k);
      UnpackTile8(B, scales, zero_points, K, j0, k0, k1, tile);
      for (size_t m = 0; m < M; ++m) RowTile(A + m * K + k0, tile, k1 - k0, k0 == 0 && !bias, Y + m * N + j0);
    }
  }
}

}  // namespace q4_math
