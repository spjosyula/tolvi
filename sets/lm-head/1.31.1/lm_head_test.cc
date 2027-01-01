// Copyright (c) 2026 Sitananda Prasad Josyula
// Licensed under the MIT License.

// LmHeadF32's and LmHeadU8's arithmetic against MLAS itself, bit for bit.
// - LmHeadF32 against what FusedMatMul(transB=1, alpha=1) runs once its B has been pre-packed:
//   MlasGemmPackB(CblasTrans) then MlasGemmBatch with BIsPacked.
// - LmHeadU8 as the kernel runs it (one row on the panels, more rows through Stock()) against what MatMul runs on the
//   dequantized table as a runtime fp32 B: MlasGemmBatch(NoTrans, NoTrans), which takes the GEMV kernel for M == 1.
// - One row over a sweep of shapes, pool sizes and task counts, and TasksFor() against the parts MLAS makes.
// - Stock()'s dequantized table against the plain expression, with a guard after it; PackPanels() against its layout.
// - LmHeadF32's K-block order with the wrong block size, and the panels without Tails(), which must be reported as
//   different: the check can fail.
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

// MLAS asks the engine's thread pool for its degree of parallelism (MlasGetMaximumThreadCount, mlasi.h:2057-2067) and
// splits a product into that many parts or fewer. Here it gets `test_dop`, and the parts run one after another on this
// thread, with no pool (MlasTrySimpleParallel, threading.cpp:61-95; TrySimpleParallelFor, threadpool.h:296-306) or
// with `test_pool`, which notes how many there were. That gives the bits a pool of that size gives: each part is a
// range of rows or columns fixed by its thread index alone, computed with buffers of its own on its own stack and
// written only to its own outputs, and K is never split (sgemm.cpp:1096-1097, 1456-1511, 1545-1596).
namespace onnxruntime {
namespace concurrency {
int test_dop = 1;
size_t test_parts = 1;  // of the last product given test_pool; U8Mlas() resets it, as MLAS runs one part itself
class ThreadPool {
 public:
  static int DegreeOfParallelism(const ThreadPool*);
  void SimpleParallelFor(std::ptrdiff_t total, const std::function<void(std::ptrdiff_t)>& fn);
} test_pool;
int ThreadPool::DegreeOfParallelism(const ThreadPool*) { return test_dop; }
void ThreadPool::SimpleParallelFor(std::ptrdiff_t total, const std::function<void(std::ptrdiff_t)>& fn) {
  test_parts = static_cast<size_t>(total);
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

// The first element whose bits differ, unless both are NaN (a NaN's payload and sign may differ from stock's), or the
// size when there is none.
size_t FirstDifference(const std::vector<float>& x, const std::vector<float>& y) {
  for (size_t i = 0; i < x.size(); ++i) {
    uint32_t u, v;
    std::memcpy(&u, &x[i], 4);
    std::memcpy(&v, &y[i], 4);
    if (u != v && !(std::isnan(x[i]) && std::isnan(y[i]))) return i;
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
// block summed from +0 in rising k as w * a + acc. MLAS's block is 256 with a packed B (LmHeadF32); with any other
// block the sums regroup and some bits change.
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
  onnxruntime::concurrency::test_parts = 1;
  MlasGemmBatch(CblasNoTrans, CblasNoTrans, c.M, c.N, c.K, &d, 1, &onnxruntime::concurrency::test_pool, nullptr);
  return ref;
}

// One row as lm_head_u8.cc computes it, the panels split over `tasks` tasks.
std::vector<float> OneRow(const U8Case& c, size_t tasks, bool tails = true) {
  std::vector<float> got(c.N, -7.0f);
  const size_t panels = (c.N + lm_head_u8_math::kPanel - 1) / lm_head_u8_math::kPanel;
  const lm_head_u8_math::Dequant dq = lm_head_u8_math::DequantOf(c.zp, c.scale);
  for (size_t t = 0; t < tasks; ++t)
    lm_head_u8_math::Panels(c.a.data(), c.b.data(), got.data(), c.N, c.K, dq, panels * t / tasks,
                            panels * (t + 1) / tasks);
  if (tails) lm_head_u8_math::Tails(c.a.data(), c.b.data(), got.data(), c.N, c.K, c.zp, c.scale);
  return got;
}

// LmHeadU8 as lm_head_u8.cc computes it on a pool of test_dop.
std::vector<float> U8Kernel(const U8Case& c) {
  const size_t dop = static_cast<size_t>(onnxruntime::concurrency::test_dop);
  if (c.M == 1) return OneRow(c, lm_head_u8_math::TasksFor(c.N, c.K, dop));
  std::vector<float> got(c.M * c.N, -7.0f), w(c.K * c.N, 7.0f);
  lm_head_u8_math::Stock(c.a.data(), c.b.data(), got.data(), c.M, c.N, c.K, c.zp, c.scale, w.data(),
                         &onnxruntime::concurrency::test_pool);
  return got;
}

int CheckU8(size_t M, size_t N, size_t K, int32_t zp, float scale, bool zero_row = false) {
  const U8Case c = MakeU8(M, N, K, zp, scale, zero_row);
  char what[64];
  std::snprintf(what, sizeof what, "u8 zp=%d scale=%g", static_cast<int>(zp), static_cast<double>(scale));
  return Compare(what, M, N, K, U8Mlas(c), U8Kernel(c));
}

// One row at every pool size: N under, at and over one panel, N not a multiple of 16 or of 4, K not a multiple of 4,
// products under and over MLAS's size for a second thread. TasksFor() must give as many tasks as MLAS makes parts, and
// one task, TasksFor() tasks and a task per thread must all give MLAS's bits. The panels without Tails() must differ
// from MLAS somewhere, so the check can fail.
int SweepU8() {
  const size_t Ks[] = {1, 5, 64, 128, 129, 160, 256, 500, 512, 513, 1024};
  const size_t Ns[] = {1, 3, 15, 16, 17, 32, 48, 64, 65, 96, 128, 192, 256, 1003, 2048, 2050};
  const int dops[] = {1, 2, 4, 6, 8};
  const struct { int32_t zp; float scale; } dq[] = {{131, 0.0123f}, {0, -0.75f}, {255, 1e-3f}};
  size_t cases = 0, bad = 0, untailed = 0, i = 0;
  for (size_t K : Ks)
    for (size_t N : Ns) {
      const auto& q = dq[i++ % 3];
      const U8Case c = MakeU8(1, N, K, q.zp, q.scale, false);
      const size_t panels = (N + lm_head_u8_math::kPanel - 1) / lm_head_u8_math::kPanel;
      for (int dop : dops) {
        onnxruntime::concurrency::test_dop = dop;
        const std::vector<float> ref = U8Mlas(c);
        const size_t parts = onnxruntime::concurrency::test_parts;
        const size_t threads = static_cast<size_t>(dop), tasks = lm_head_u8_math::TasksFor(N, K, threads);
        if (tasks != parts && ++bad <= 20)
          std::printf("FAIL u8 sweep N=%zu K=%zu dop=%d: MLAS makes %zu parts, TasksFor() %zu\n", N, K, dop, parts,
                      tasks);
        for (size_t n : {size_t{1}, tasks, std::min(threads, panels)}) {
          ++cases;
          const std::vector<float> got = OneRow(c, n);
          const size_t d = FirstDifference(ref, got);
          if (d < N && ++bad <= 20) {
            uint32_t x, y;
            std::memcpy(&x, &ref[d], 4);
            std::memcpy(&y, &got[d], 4);
            std::printf("FAIL u8 sweep N=%zu K=%zu dop=%d zp=%d %zu tasks at col %zu: MLAS %08x ours %08x\n", N, K,
                        dop, static_cast<int>(q.zp), n, d, x, y);
          }
        }
        if (FirstDifference(ref, OneRow(c, 1, false)) < N) ++untailed;
      }
    }
  onnxruntime::concurrency::test_dop = 1;
  const bool ok = bad == 0 && untailed > 0;
  std::printf("%s u8 sweep: %zu one-row cases, %zu failures, %zu reported as different without Tails()\n",
              ok ? "ok" : "FAIL", cases, bad, untailed);
  return ok ? 0 : 1;
}

// Stock() at several pool sizes: its output against MLAS on the table dequantized by the plain expression (MakeU8), its
// own table against that one, and the 16 floats after the table, which must keep their value.
int CheckU8Stock() {
  const struct { int32_t zp; float scale; } dq[] = {{131, 0.0123f}, {0, -0.75f}, {255, 1e-3f}};
  size_t cases = 0, bad = 0, i = 0;
  for (size_t M : {2, 4, 64, 512})
    for (size_t N : {1, 15, 17, 50, 100})
      for (size_t K : {1, 129, 257}) {
        const auto& q = dq[i++ % 3];
        const U8Case c = MakeU8(M, N, K, q.zp, q.scale, false);
        std::vector<float> table = c.w;
        table.resize(K * N + 16, 7.0f);
        for (int dop : {1, 4, 8}) {
          onnxruntime::concurrency::test_dop = dop;
          ++cases;
          std::vector<float> got(M * N, -7.0f), w(K * N + 16, 7.0f);
          lm_head_u8_math::Stock(c.a.data(), c.b.data(), got.data(), M, N, K, q.zp, q.scale, w.data(),
                                 &onnxruntime::concurrency::test_pool);
          const size_t y = FirstDifference(U8Mlas(c), got), t = FirstDifference(table, w);
          if ((y < M * N || t < w.size()) && ++bad <= 20)
            std::printf("FAIL u8 stock M=%zu N=%zu K=%zu dop=%d: output differs at %zu of %zu, table at %zu of %zu\n",
                        M, N, K, dop, y, M * N, t, K * N);
        }
      }
  onnxruntime::concurrency::test_dop = 1;
  std::printf("%s u8 stock: %zu cases, %zu differ\n", bad ? "FAIL" : "ok", cases, bad);
  return bad ? 1 : 0;
}

// PackPanels() against the layout's definition, with padding columns of 0 and 16 bytes after the panels, which must
// keep their value.
int CheckPackPanels() {
  int bad = 0;
  for (size_t N : {1, 15, 16, 17, 50, 100})
    for (size_t K : {1, 129, 257}) {
      std::vector<uint8_t> table(K * N);
      for (auto& x : table) x = static_cast<uint8_t>(Next());
      const size_t panels = (N + 15) / 16, bytes = panels * K * 16;
      std::vector<uint8_t> want(bytes), got(bytes + 16, 0xaa);
      for (size_t p = 0; p < panels; ++p)
        for (size_t k = 0; k < K; ++k)
          for (size_t lane = 0; lane < 16; ++lane)
            want[p * K * 16 + k * 16 + lane] = 16 * p + lane < N ? table[k * N + 16 * p + lane] : 0;
      want.resize(bytes + 16, 0xaa);
      lm_head_u8_math::PackPanels(table.data(), K, N, got.data());
      const bool ok = got == want;
      std::printf("%s u8 pack N=%zu K=%zu\n", ok ? "ok" : "FAIL", N, K);
      if (!ok) bad = 1;
    }
  return bad;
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

  // LmHeadU8. M == 1 takes MLAS's GEMV order, including its scalar tail for the last N % 4 columns; M == 3 goes through
  // Stock(). One thread here; SweepU8 and CheckU8Stock cover the other pool sizes.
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
  bad |= SweepU8();
  bad |= CheckU8Stock();
  bad |= CheckPackPanels();
  std::printf(bad ? "FAIL\n" : "PASS\n");
  return bad;
}
