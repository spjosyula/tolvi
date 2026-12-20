// Copyright (c) 2026 Sitananda Prasad Josyula
// Licensed under the MIT License.

// LmHeadF32's and LmHeadU8's arithmetic against MLAS itself, bit for bit.
// - LmHeadF32 against what FusedMatMul(transB=1, alpha=1) runs once its B has been pre-packed:
//   MlasGemmPackB(CblasTrans) then MlasGemmBatch with BIsPacked.
// - LmHeadU8 against what MatMul runs on the dequantized table as a runtime fp32 B: MlasGemmBatch(NoTrans, NoTrans),
//   which takes the GEMV kernel for M == 1 and the K-block kernel otherwise.
// - The same K-block order with the wrong block size, which must be reported as different: the check can fail.
// Built with emscripten against an engine build's own libonnxruntime_mlas.a and run under node. Prints PASS or the
// first differing element, and exits 1 if any check fails.
#include "core/mlas/inc/mlas.h"
#include "contrib_ops/cpu/lm_head_f32_math.h"
#include "contrib_ops/cpu/lm_head_u8_math.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <vector>

// MLAS asks the engine's thread pool how many threads it has (MlasGetMaximumThreadCount). The test passes no pool,
// so MLAS runs on this thread: one, which does not change any value (every element is one kernel call per K block).
namespace onnxruntime {
namespace concurrency {
class ThreadPool {
 public:
  static int DegreeOfParallelism(const ThreadPool*);
  void SimpleParallelFor(std::ptrdiff_t total, const std::function<void(std::ptrdiff_t)>& fn);
};
int ThreadPool::DegreeOfParallelism(const ThreadPool*) { return 1; }
void ThreadPool::SimpleParallelFor(std::ptrdiff_t total, const std::function<void(std::ptrdiff_t)>& fn) {
  for (std::ptrdiff_t i = 0; i < total; ++i) fn(i);
}
}  // namespace concurrency
}  // namespace onnxruntime

namespace {

uint32_t state = 0x9e3779b9u;
uint32_t Next() {
  state ^= state << 13;
  state ^= state >> 17;
  state ^= state << 5;
  return state;
}

// Mostly small normal-ish values, plus the cases where order and sign of zero show: exact zeros, negative zeros,
// values far apart in magnitude.
float Value() {
  const uint32_t r = Next();
  switch (r % 64) {
    case 0: return 0.0f;
    case 1: return -0.0f;
    case 2: return 1e-30f;
    case 3: return -3e7f;
  }
  return (static_cast<float>(Next() % 2000001) - 1000000.0f) * 1e-6f;
}

// The first element whose bits differ, or the size when there is none.
size_t FirstDifference(const std::vector<float>& x, const std::vector<float>& y) {
  for (size_t i = 0; i < x.size(); ++i) {
    uint32_t u, v;
    std::memcpy(&u, &x[i], 4);
    std::memcpy(&v, &y[i], 4);
    if (u != v) return i;
  }
  return x.size();
}

int Compare(const char* what, size_t M, size_t N, size_t K, const std::vector<float>& ref,
            const std::vector<float>& got) {
  const size_t i = FirstDifference(ref, got);
  if (i < ref.size()) {
    uint32_t x, y;
    std::memcpy(&x, &ref[i], 4);
    std::memcpy(&y, &got[i], 4);
    std::printf("FAIL %s M=%zu N=%zu K=%zu at row %zu col %zu: MLAS %08x (%.9g) ours %08x (%.9g)\n", what, M, N, K,
                i / N, i % N, x, ref[i], y, got[i]);
    return 1;
  }
  std::printf("ok %s M=%zu N=%zu K=%zu (%zu values)\n", what, M, N, K, M * N);
  return 0;
}

// One output element in the K-block kernel's order with a K block of `block`: y = block 0, then block b + y, each
// block summed from +0 in rising k as w * a + acc. MLAS's block is 256 with a packed B (LmHeadF32) and 128 here with
// an unpacked one (LmHeadU8); with any other block the sums regroup and some bits change.
template <typename W>
float Blocked(const float* a, W w, size_t K, size_t block) {
  float y = 0.0f;
  for (size_t k0 = 0; k0 < K; k0 += block) {
    const size_t k1 = std::min(K, k0 + block);
    float acc = 0.0f;
    for (size_t k = k0; k < k1; ++k) {
      const float p = w(k) * a[k];
      acc = p + acc;
    }
    y = k0 == 0 ? acc : acc + y;
  }
  return y;
}

// Blocked() with the right block must give MLAS's bits and with the wrong one must not.
int CheckBlocks(const char* what, size_t M, size_t N, size_t K, const std::vector<float>& ref, size_t right,
                size_t wrong, const std::function<float(size_t m, size_t j, size_t block)>& element) {
  std::vector<float> got(M * N), bad(M * N);
  for (size_t m = 0; m < M; ++m)
    for (size_t j = 0; j < N; ++j) {
      got[m * N + j] = element(m, j, right);
      bad[m * N + j] = element(m, j, wrong);
    }
  if (Compare(what, M, N, K, ref, got)) return 1;
  if (FirstDifference(ref, bad) == ref.size()) {
    std::printf("FAIL %s M=%zu N=%zu K=%zu: a K block of %zu gives MLAS's bits too, so the check cannot tell\n", what,
                M, N, K, wrong);
    return 1;
  }
  std::printf("ok %s M=%zu N=%zu K=%zu: a K block of %zu is reported as different\n", what, M, N, K, wrong);
  return 0;
}

std::vector<float> F32Mlas(const std::vector<float>& a, const std::vector<float>& b, size_t M, size_t N, size_t K) {
  std::vector<float> ref(M * N, 7.0f);
  const size_t packed_bytes = MlasGemmPackBSize(CblasNoTrans, CblasTrans, N, K, nullptr);
  void* packed = std::aligned_alloc(64, (packed_bytes + 63) / 64 * 64);
  std::memset(packed, 0, packed_bytes);
  MlasGemmPackB(CblasNoTrans, CblasTrans, N, K, b.data(), K, packed, nullptr);
  MLAS_SGEMM_DATA_PARAMS d;
  d.A = a.data();
  d.lda = K;
  d.B = static_cast<const float*>(packed);
  d.ldb = K;
  d.C = ref.data();
  d.ldc = N;
  d.alpha = 1.0f;
  d.beta = 0.0f;
  d.BIsPacked = true;
  MlasGemmBatch(CblasNoTrans, CblasTrans, M, N, K, &d, 1, nullptr, nullptr);
  std::free(packed);
  return ref;
}

void F32Data(size_t M, size_t N, size_t K, bool zero_row, std::vector<float>& a, std::vector<float>& b) {
  a.resize(M * K);
  b.resize(N * K);
  for (auto& x : a) x = Value();
  for (auto& x : b) x = Value();
  if (zero_row) {
    for (size_t k = 0; k < K; ++k) a[k] = 0.0f;
    for (size_t j = 0; j < N; j += 3)
      for (size_t k = 0; k < K; ++k) b[j * K + k] = -std::fabs(b[j * K + k]) - 0.5f;
  }
}

// zero_row: row 0 of A is all +0 and every third table row is all negative, so each product in those columns is -0;
// MLAS's accumulators start at +0, so the result is +0 (a sum started at -0 would give -0).
int CheckF32(size_t M, size_t N, size_t K, bool zero_row = false) {
  std::vector<float> a, b;
  F32Data(M, N, K, zero_row, a, b);
  const std::vector<float> ref = F32Mlas(a, b, M, N, K);
  std::vector<float> got(M * N, -7.0f);
  lm_head_f32_math::Tiles(a.data(), b.data(), got.data(), M, N, K, 0, lm_head_f32_math::TileCount(N));
  return Compare("f32", M, N, K, ref, got);
}

int CheckF32Blocks(size_t M, size_t N, size_t K) {
  std::vector<float> a, b;
  F32Data(M, N, K, false, a, b);
  const std::vector<float> ref = F32Mlas(a, b, M, N, K);
  return CheckBlocks("f32 blocks", M, N, K, ref, lm_head_f32_math::kStrideK, 128,
                     [&](size_t m, size_t j, size_t block) {
                       return Blocked(a.data() + m * K, [&](size_t k) { return b[j * K + k]; }, K, block);
                     });
}

// An 8-bit table in LmHeadU8's layout (16-column panels, padding columns filled with noise that must be ignored) and
// the same table dequantized to K x N floats, as MatMul would see it.
struct U8Case {
  size_t M, N, K;
  int32_t zp;
  float scale;
  std::vector<float> a, w;
  std::vector<uint8_t> b;
};

U8Case MakeU8(size_t M, size_t N, size_t K, int32_t zp, float scale, bool zero_row) {
  constexpr size_t kPanel = lm_head_u8_math::kPanel;
  U8Case c{M, N, K, zp, scale, std::vector<float>(M * K), std::vector<float>(K * N),
           std::vector<uint8_t>((N + kPanel - 1) / kPanel * K * kPanel)};
  for (auto& x : c.a) x = Value();
  for (auto& x : c.b) x = static_cast<uint8_t>(Next());
  if (zero_row) {  // row 0 all +0, every third column all q = 0 below a positive zero point: each product there is -0
    for (size_t k = 0; k < K; ++k) c.a[k] = 0.0f;
    for (size_t j = 0; j < N; j += 3)
      for (size_t k = 0; k < K; ++k) c.b[(j / kPanel) * K * kPanel + k * kPanel + j % kPanel] = 0;
  }
  for (size_t k = 0; k < K; ++k)
    for (size_t j = 0; j < N; ++j) {
      const uint8_t q = c.b[(j / kPanel) * K * kPanel + k * kPanel + j % kPanel];
      c.w[k * N + j] = static_cast<float>(static_cast<int32_t>(q) - zp) * scale;
    }
  return c;
}

std::vector<float> U8Mlas(const U8Case& c) {
  std::vector<float> ref(c.M * c.N, 7.0f);
  MLAS_SGEMM_DATA_PARAMS d;
  d.A = c.a.data();
  d.lda = c.K;
  d.B = c.w.data();
  d.ldb = c.N;
  d.C = ref.data();
  d.ldc = c.N;
  d.alpha = 1.0f;
  d.beta = 0.0f;
  d.BIsPacked = false;
  MlasGemmBatch(CblasNoTrans, CblasNoTrans, c.M, c.N, c.K, &d, 1, nullptr, nullptr);
  return ref;
}

int CheckU8(size_t M, size_t N, size_t K, int32_t zp, float scale, bool zero_row = false) {
  const U8Case c = MakeU8(M, N, K, zp, scale, zero_row);
  const std::vector<float> ref = U8Mlas(c);
  std::vector<float> got(M * N, -7.0f);
  const size_t panels = (N + lm_head_u8_math::kPanel - 1) / lm_head_u8_math::kPanel;
  const lm_head_u8_math::Dequant dq = lm_head_u8_math::DequantOf(zp, scale);
  lm_head_u8_math::Panels(c.a.data(), c.b.data(), got.data(), M, N, K, dq, 0, panels);
  if (M == 1) lm_head_u8_math::Tails(c.a.data(), c.b.data(), got.data(), N, K, zp, scale);
  char what[64];
  std::snprintf(what, sizeof what, "u8 zp=%d scale=%g", static_cast<int>(zp), static_cast<double>(scale));
  return Compare(what, M, N, K, ref, got);
}

// M > 1 only: for M == 1 MLAS takes the GEMV kernel, which has no K blocks.
int CheckU8Blocks(size_t M, size_t N, size_t K) {
  const U8Case c = MakeU8(M, N, K, 131, 0.0123f, false);
  const std::vector<float> ref = U8Mlas(c);
  return CheckBlocks("u8 blocks", M, N, K, ref, lm_head_u8_math::kStrideK, 256,
                     [&](size_t m, size_t j, size_t block) {
                       return Blocked(c.a.data() + m * K, [&](size_t k) { return c.w[k * N + j]; }, K, block);
                     });
}

}  // namespace

int main() {
  int bad = 0;
  // The decoder's shape (vocabulary 51,865 = 3,241 tiles + 9, hidden 512 = two K blocks), one row (every cached step)
  // and the prompt steps' few rows, then shapes that reach every remainder: K not a multiple of 4 or of 256, K under
  // one block, N under one tile, odd M.
  const size_t shapes[][3] = {{1, 51865, 512}, {3, 51865, 512}, {2, 51865, 512}, {5, 51865, 512},
                              {1, 37, 300},    {4, 37, 300},    {1, 16, 7},      {3, 9, 513},
                              {1, 129, 256},   {2, 1, 1},       {7, 200, 1030}};
  for (const auto& s : shapes) bad |= CheckF32(s[0], s[1], s[2]);
  bad |= CheckF32(2, 51865, 512, true);
  bad |= CheckF32(2, 37, 300, true);
  bad |= CheckF32Blocks(3, 1003, 512);

  // LmHeadU8. M == 1 takes MLAS's GEMV order, including its scalar tail for the last N % 4 columns; M == 3 the K-block
  // order, which LmHeadU8 reproduces with MLAS's block of 128 while each thread's N >= K (as in every shape below).
  // N not a multiple of 16 (padding columns) or of 4 (the tail), K not a multiple of 4 or of 128, K of 1, and zero
  // points of 0, mid-range and 255.
  const size_t u8_shapes[][3] = {{1, 51865, 512}, {1, 1003, 300}, {1, 37, 129}, {1, 9, 5},     {1, 16, 1},
                                 {1, 3, 64},      {3, 51865, 512}, {3, 1003, 300}, {3, 600, 513}, {3, 37, 30}};
  const struct { int32_t zp; float scale; } dq[] = {{128, 0.0123f}, {7, -0.75f}, {0, 1e-3f}, {255, 3.5f}};
  size_t i = 0;
  for (const auto& s : u8_shapes) {
    const auto& q = dq[i++ % 4];
    bad |= CheckU8(s[0], s[1], s[2], q.zp, q.scale);
  }
  bad |= CheckU8(1, 1003, 300, 128, 0.0123f, true);
  bad |= CheckU8(3, 1003, 300, 128, 0.0123f, true);
  bad |= CheckU8Blocks(3, 1003, 512);
  std::printf(bad ? "FAIL\n" : "PASS\n");
  return bad;
}
