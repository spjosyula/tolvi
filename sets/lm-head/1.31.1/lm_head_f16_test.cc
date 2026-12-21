// Copyright (c) 2026 Sitananda Prasad Josyula
// Licensed under the MIT License.

// LmHeadF16's arithmetic against ONNX Runtime's own, bit for bit.
// - T1, the widening, on every one of the 65,536 fp16 patterns, against MLFloat16::ToFloat, which is
//   Float16Impl::ToFloatImpl (core/common/float16.h). It is called here through onnxruntime_float16.h directly,
//   because core/common/float16.h pulls in headers this test is not built with. Both of the header's paths are
//   checked: Widen (scalar) and Widen8 (SIMD). Three deliberately wrong widenings must be reported as different, on
//   exactly the patterns they get wrong.
// - T2, the operator: lm_head_f16_math::Tiles(A, h) against both lm_head_f32_math::Tiles(A, W) and what
//   FusedMatMul(transB=1, alpha=1) runs once its B has been pre-packed (MlasGemmPackB(CblasTrans) then MlasGemmBatch
//   with BIsPacked), where W[i] = ToFloat(h[i]). The cases together hold every fp16 pattern, which is checked.
// - T3: a wrong widening (subnormals flushed) and a wrong K block must be reported as different: the check can fail.
// Built with emscripten against an engine build's own libonnxruntime_mlas.a and run under node, once per build (simd,
// relaxed). Prints PASS or the first difference, and exits 1 if any check fails.
#include "core/session/onnxruntime_float16.h"
#include "core/mlas/inc/mlas.h"
#include "contrib_ops/cpu/lm_head_f16_math.h"
#include "contrib_ops/cpu/lm_head_f32_math.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <vector>

#if !defined(__wasm_simd128__)
#error "both engine builds compile with SIMD, so the SIMD widening must be tested"
#endif
#include <wasm_simd128.h>

// MLAS asks the engine's thread pool for its degree of parallelism; as in lm_head_test.cc, this test passes no pool
// and runs every part on this thread, which gives the bits a pool of one gives. MLAS never splits K
// (sgemm.cpp:1096-1097), and its packed path's K block is fixed (sgemm.cpp:1368-1370), so no pool size changes a value.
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

// MLFloat16::ToFloat is defined as Base::ToFloatImpl() (core/common/float16.h), so this calls the same function.
struct Half : onnxruntime_float16::Float16Impl<Half> {
  explicit Half(uint16_t x) noexcept { val = x; }
  float ToFloat() const noexcept { return ToFloatImpl(); }
};

uint32_t Bits(float f) {
  uint32_t u;
  std::memcpy(&u, &f, 4);
  return u;
}

float FromBits(uint32_t u) {
  float f;
  std::memcpy(&f, &u, 4);
  return f;
}

uint32_t Reference(uint16_t x) { return Bits(Half(x).ToFloat()); }

bool IsNaN(uint16_t x) { return (x & 0x7c00u) == 0x7c00u && (x & 0x03ffu) != 0; }
bool IsSignallingNaN(uint16_t x) { return IsNaN(x) && (x & 0x0200u) == 0; }

// The header's widening must equal the reference on every pattern.
int CheckScalar() {
  for (uint32_t x = 0; x < 65536; ++x) {
    const uint32_t want = Reference(static_cast<uint16_t>(x));
    const uint32_t got = Bits(lm_head_f16_math::Widen(static_cast<uint16_t>(x)));
    if (got != want) {
      std::printf("FAIL widen scalar at %04x: ToFloat %08x, ours %08x\n", x, want, got);
      return 1;
    }
  }
  std::printf("ok widen scalar (65536 patterns)\n");
  return 0;
}

int CheckSimd() {
  for (uint32_t x0 = 0; x0 < 65536; x0 += 8) {
    uint16_t h[8];
    for (int i = 0; i < 8; ++i) h[i] = static_cast<uint16_t>(x0 + i);
    v128_t lo, hi;
    lm_head_f16_math::Widen8(wasm_v128_load(h), &lo, &hi);
    uint32_t got[8];
    wasm_v128_store(got, lo);
    wasm_v128_store(got + 4, hi);
    for (int i = 0; i < 8; ++i) {
      const uint32_t want = Reference(h[i]);
      if (got[i] != want) {
        std::printf("FAIL widen simd at %04x (lane %d): ToFloat %08x, ours %08x\n", h[i], i, want, got[i]);
        return 1;
      }
    }
  }
  std::printf("ok widen simd (65536 patterns)\n");
  return 0;
}

// Wrong widenings. Each must differ from the reference on exactly the patterns it gets wrong.

// Flushes subnormals to a signed zero: wrong on the 1,023 subnormal mantissas, with either sign.
uint32_t FlushSubnormals(uint16_t x) {
  if ((x & 0x7c00u) == 0) return static_cast<uint32_t>(x & 0x8000u) << 16;
  return Bits(lm_head_f16_math::Widen(x));
}

// Drops the sign of zero: wrong on -0 only.
uint32_t DropSignOfZero(uint16_t x) {
  if ((x & 0x7fffu) == 0) return 0;
  return Bits(lm_head_f16_math::Widen(x));
}

// The XNNPACK / FP16-library method (Maratyszcza), scalar form: normals and inf/NaN go through a float multiply by
// 2^-112, which quiets a signalling NaN (wasm returns an arithmetic NaN, quiet bit set, for a non-canonical NaN input).
uint32_t Xnnpack(uint16_t h) {
  const uint32_t w = static_cast<uint32_t>(h) << 16;
  const uint32_t sign = w & 0x80000000u;
  const uint32_t two_w = w + w;
  const float normalized = FromBits((two_w >> 4) + (0xe0u << 23)) * 0x1p-112f;
  const float denormalized = FromBits((two_w >> 17) | (126u << 23)) - 0.5f;
  return sign | (two_w < (1u << 27) ? Bits(denormalized) : Bits(normalized));
}

// should(x): the pattern this variant must get wrong. may(x): a pattern where the wasm spec allows it either way.
int CheckWrong(const char* name, uint32_t (*wrong)(uint16_t), bool (*should)(uint16_t), bool (*may)(uint16_t),
               size_t expected) {
  size_t differ = 0, allowed = 0;
  for (uint32_t x = 0; x < 65536; ++x) {
    const uint16_t h = static_cast<uint16_t>(x);
    const bool d = wrong(h) != Reference(h);
    if (d && !should(h) && !may(h)) {
      std::printf("FAIL wrong variant %s differs at %04x, which it should get right\n", name, x);
      return 1;
    }
    if (!d && should(h)) {
      std::printf("FAIL wrong variant %s is not caught at %04x\n", name, x);
      return 1;
    }
    if (d && should(h)) ++differ;
    if (d && may(h)) ++allowed;
  }
  if (differ != expected) {
    std::printf("FAIL wrong variant %s differs on %zu patterns, expected %zu\n", name, differ, expected);
    return 1;
  }
  std::printf("ok wrong variant %s caught (%zu patterns", name, differ);
  if (allowed) std::printf(", and %zu quiet NaNs whose payload wasm may change", allowed);
  std::printf(")\n");
  return 0;
}

bool IsSubnormal(uint16_t x) { return (x & 0x7c00u) == 0 && (x & 0x03ffu) != 0; }
bool IsNegativeZero(uint16_t x) { return x == 0x8000u; }
bool IsQuietNaN(uint16_t x) { return IsNaN(x) && !IsSignallingNaN(x); }
bool Never(uint16_t) { return false; }

// T2 and T3.

uint32_t state = 0x9e3779b9u;
uint32_t Next() {
  state ^= state << 13;
  state ^= state >> 17;
  state ^= state << 5;
  return state;
}

// A value of A: in [-1, 1], so no finite sum overflows (at most 65,504 x K in magnitude), with exact zeros of both
// signs now and then.
float AValue() {
  const uint32_t r = Next() % 64;
  if (r == 0) return 0.0f;
  if (r == 1) return -0.0f;
  return (static_cast<float>(Next() % 2000001) - 1000000.0f) * 1e-6f;
}

std::vector<float> MakeA(size_t M, size_t K) {
  std::vector<float> a(M * K);
  for (auto& x : a) x = AValue();
  return a;
}

bool IsFinite(uint16_t x) { return (x & 0x7c00u) != 0x7c00u; }

// A finite fp16 pattern: three in four with magnitudes near 1, as weights are, the rest anywhere in the finite range,
// subnormals and zeros included.
uint16_t Finite() {
  const uint32_t r = Next();
  const uint32_t sign = (r & 1u) << 15;
  const uint32_t mant = (r >> 1) & 0x3ffu;
  const uint32_t exp = (r >> 11) % 4 != 0 ? 5 + (r >> 13) % 12 : (r >> 13) % 31;
  return static_cast<uint16_t>(sign | exp << 10 | mant);
}

std::vector<uint16_t> FiniteTable(size_t N, size_t K) {
  std::vector<uint16_t> h(N * K);
  for (auto& x : h) x = Finite();
  return h;
}

// W[i] = ToFloat(h[i]): the fp32 table FusedMatMul is given in the reference graph.
std::vector<float> Widened(const std::vector<uint16_t>& h) {
  std::vector<float> w(h.size());
  for (size_t i = 0; i < h.size(); ++i) w[i] = FromBits(Reference(h[i]));
  return w;
}

// The first element whose bits differ, unless both are NaN (a NaN's payload and sign may differ from stock's), or the
// size when there is none.
size_t FirstDifference(const std::vector<float>& x, const std::vector<float>& y) {
  for (size_t i = 0; i < x.size(); ++i) {
    const uint32_t u = Bits(x[i]), v = Bits(y[i]);
    if (u != v && !(std::isnan(x[i]) && std::isnan(y[i]))) return i;
  }
  return x.size();
}

int Compare(const char* what, const char* against, size_t M, size_t N, size_t K, const std::vector<float>& ref,
            const std::vector<float>& got) {
  const size_t i = FirstDifference(ref, got);
  if (i < ref.size()) {
    std::printf("FAIL %s M=%zu N=%zu K=%zu at row %zu col %zu: %s %08x (%.9g) LmHeadF16 %08x (%.9g)\n", what, M, N, K,
                i / N, i % N, against, Bits(ref[i]), ref[i], Bits(got[i]), got[i]);
    return 1;
  }
  std::printf("ok %s M=%zu N=%zu K=%zu: equal to %s (%zu values)\n", what, M, N, K, against, M * N);
  return 0;
}

// What FusedMatMul(A, W, transB=1, alpha=1) runs once W is pre-packed, as lm_head_test.cc's F32Mlas.
std::vector<float> Mlas(const std::vector<float>& a, const std::vector<float>& w, size_t M, size_t N, size_t K) {
  std::vector<float> ref(M * N, 7.0f);
  const size_t packed_bytes = MlasGemmPackBSize(CblasNoTrans, CblasTrans, N, K, nullptr);
  void* packed = std::aligned_alloc(64, (packed_bytes + 63) / 64 * 64);
  std::memset(packed, 0, packed_bytes);
  MlasGemmPackB(CblasNoTrans, CblasTrans, N, K, w.data(), K, packed, nullptr);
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

// One T2 case: LmHeadF16 against MLAS and against LmHeadF32 over the widened table (the drift guard).
int CheckF16(const char* what, const std::vector<float>& a, const std::vector<uint16_t>& h, size_t M, size_t N,
             size_t K) {
  const std::vector<float> w = Widened(h);
  const std::vector<float> ref = Mlas(a, w, M, N, K);
  std::vector<float> f32(M * N, -7.0f), got(M * N, 7.0f);
  lm_head_f32_math::Tiles(a.data(), w.data(), f32.data(), M, N, K, 0, lm_head_f32_math::TileCount(N));
  lm_head_f16_math::Tiles(a.data(), h.data(), got.data(), M, N, K, 0, lm_head_f16_math::TileCount(N));
  return Compare(what, "MLAS", M, N, K, ref, got) | Compare(what, "LmHeadF32", M, N, K, f32, got);
}

int CheckRandom(size_t M, size_t N, size_t K) { return CheckF16("f16", MakeA(M, K), FiniteTable(N, K), M, N, K); }

// Every fp16 pattern, inf and NaN included, provably: three tables that together hold each of the 65,536 patterns.
// An output that is NaN must be NaN on both sides, with any payload; every other output is compared bit for bit.
int CheckEveryPattern() {
  std::vector<bool> seen(65536, false);
  const auto mark = [&](const std::vector<uint16_t>& h) {
    for (uint16_t x : h) seen[x] = true;
  };
  int bad = 0;
  // In order, [128, 512]: row r holds patterns 512r .. 512r + 511, so the exponent-31 patterns (inf and NaN) sit in
  // rows 62-63 and 126-127 only, and the other 124 columns stay finite.
  std::vector<uint16_t> all(65536);
  for (uint32_t x = 0; x < 65536; ++x) all[x] = static_cast<uint16_t>(x);
  mark(all);
  bad |= CheckF16("f16 every pattern in order", MakeA(1, 512), all, 1, 128, 512);
  bad |= CheckF16("f16 every pattern in order", MakeA(3, 512), all, 3, 128, 512);
  // The 63,488 finite patterns, shuffled with a fixed seed, [124, 512]: every class over lanes, tiles and both K
  // blocks; N = 124 is 7 full tiles and 12 columns, so Tile16 and Column both run.
  std::vector<uint16_t> finite;
  for (uint32_t x = 0; x < 65536; ++x)
    if (IsFinite(static_cast<uint16_t>(x))) finite.push_back(static_cast<uint16_t>(x));
  std::vector<uint16_t> shuffled = finite;
  for (size_t i = shuffled.size() - 1; i > 0; --i) std::swap(shuffled[i], shuffled[Next() % (i + 1)]);
  mark(shuffled);
  bad |= CheckF16("f16 finite patterns shuffled", MakeA(3, 512), shuffled, 3, 124, 512);
  // The finite patterns again, cycled, [127, 500]: a column tail, a k tail, and a second K block shorter than 256.
  std::vector<uint16_t> cycled(127 * 500);
  for (size_t i = 0; i < cycled.size(); ++i) cycled[i] = finite[i % finite.size()];
  mark(cycled);
  bad |= CheckF16("f16 finite patterns cycled", MakeA(3, 500), cycled, 3, 127, 500);
  const size_t missing = static_cast<size_t>(std::count(seen.begin(), seen.end(), false));
  if (missing) {
    std::printf("FAIL f16 every pattern: %zu of the 65536 patterns are in no case\n", missing);
    return 1;
  }
  std::printf("ok f16 every pattern: all 65536 patterns are in the cases above\n");
  return bad;
}

// Tables by class: all subnormal; the largest finite exponent; and F32's zero-row case, where row 0 of A is all +0
// and every third table row is all negative, so each product there is -0 and the sum, started at +0, is +0 (a sum
// started at -0 would give -0).
std::vector<uint16_t> SubnormalTable(size_t N, size_t K) {
  std::vector<uint16_t> h(N * K);
  for (auto& x : h) x = static_cast<uint16_t>((Next() & 1u) << 15 | (1u + Next() % 1023u));
  return h;
}

int CheckClasses() {
  int bad = 0;
  bad |= CheckF16("f16 all subnormal", MakeA(3, 300), SubnormalTable(100, 300), 3, 100, 300);
  std::vector<uint16_t> big(100 * 300);
  for (auto& x : big) x = static_cast<uint16_t>((Next() & 1u) << 15 | 30u << 10 | Next() % 1024u);
  bad |= CheckF16("f16 largest exponent", MakeA(3, 300), big, 3, 100, 300);
  for (const size_t N : {size_t{51865}, size_t{37}}) {
    const size_t M = 2, K = N == 37 ? 300 : 512;
    std::vector<float> a = MakeA(M, K);
    for (size_t k = 0; k < K; ++k) a[k] = 0.0f;
    std::vector<uint16_t> h = FiniteTable(N, K);
    for (size_t j = 0; j < N; j += 3)
      for (size_t k = 0; k < K; ++k) {
        uint16_t& x = h[j * K + k];
        x = static_cast<uint16_t>(x | 0x8000u);
        if ((x & 0x7fffu) == 0) x = 0xb800u;  // -0.5: a product with +0 is -0 only for a nonzero value
      }
    bad |= CheckF16("f16 zero row", a, h, M, N, K);
  }
  return bad;
}

// The kernel's thread split: each task computes tiles [tiles t / tasks, tiles (t + 1) / tasks), as lm_head_f16.cc
// cuts them. Every split must give the bits of one call over all tiles.
int CheckSplit() {
  const size_t M = 2, N = 1003, K = 300;
  const std::vector<float> a = MakeA(M, K);
  const std::vector<uint16_t> h = FiniteTable(N, K);
  const size_t tiles = lm_head_f16_math::TileCount(N);
  std::vector<float> one(M * N, 7.0f);
  lm_head_f16_math::Tiles(a.data(), h.data(), one.data(), M, N, K, 0, tiles);
  for (const size_t tasks : {2, 3, 4, 6, 8}) {
    std::vector<float> got(M * N, -7.0f);
    for (size_t t = 0; t < tasks; ++t)
      lm_head_f16_math::Tiles(a.data(), h.data(), got.data(), M, N, K, tiles * t / tasks, tiles * (t + 1) / tasks);
    const size_t d = FirstDifference(one, got);
    if (d < one.size()) {
      std::printf("FAIL f16 split into %zu tasks M=%zu N=%zu K=%zu: differs at row %zu col %zu\n", tasks, M, N, K, d / N,
                  d % N);
      return 1;
    }
  }
  std::printf("ok f16 split into 2, 3, 4, 6 and 8 tasks: equal to one call\n");
  return 0;
}

// T3. A widening that flushes subnormals to a signed zero, run through the same comparison on an all-subnormal table,
// must give other bits than MLAS.
int CheckWrongWidening() {
  const size_t M = 3, N = 100, K = 300;
  const std::vector<float> a = MakeA(M, K);
  const std::vector<uint16_t> h = SubnormalTable(N, K);
  const std::vector<float> ref = Mlas(a, Widened(h), M, N, K);
  std::vector<float> flushed(h.size());
  for (size_t i = 0; i < h.size(); ++i) flushed[i] = (h[i] & 0x8000u) ? -0.0f : 0.0f;
  std::vector<float> wrong(M * N, 7.0f);
  lm_head_f32_math::Tiles(a.data(), flushed.data(), wrong.data(), M, N, K, 0, lm_head_f32_math::TileCount(N));
  if (FirstDifference(ref, wrong) == ref.size()) {
    std::printf("FAIL f16 wrong widening: flushing subnormals gives MLAS's bits too, so the check cannot tell\n");
    return 1;
  }
  std::printf("ok f16 wrong widening: flushing subnormals is reported as different\n");
  return 0;
}

// T3. LmHeadF16's order with a K block of 128 instead of MLAS's 256 must give other bits than MLAS; with 256 it must
// give MLAS's.
float Blocked(const float* a, const uint16_t* h, size_t K, size_t block) {
  float y = 0.0f;
  for (size_t k0 = 0; k0 < K; k0 += block) {
    const size_t k1 = std::min(K, k0 + block);
    float acc = 0.0f;
    for (size_t k = k0; k < k1; ++k) {
      const float p = lm_head_f16_math::Widen(h[k]) * a[k];
      acc = p + acc;
    }
    y = k0 == 0 ? acc : acc + y;
  }
  return y;
}

int CheckWrongBlock() {
  const size_t M = 3, N = 1003, K = 512;
  const std::vector<float> a = MakeA(M, K);
  const std::vector<uint16_t> h = FiniteTable(N, K);
  const std::vector<float> ref = Mlas(a, Widened(h), M, N, K);
  std::vector<float> right(M * N), wrong(M * N);
  for (size_t m = 0; m < M; ++m)
    for (size_t j = 0; j < N; ++j) {
      right[m * N + j] = Blocked(a.data() + m * K, h.data() + j * K, K, lm_head_f16_math::kStrideK);
      wrong[m * N + j] = Blocked(a.data() + m * K, h.data() + j * K, K, 128);
    }
  if (Compare("f16 blocks", "MLAS", M, N, K, ref, right)) return 1;
  if (FirstDifference(ref, wrong) == ref.size()) {
    std::printf("FAIL f16 blocks M=%zu N=%zu K=%zu: a K block of 128 gives MLAS's bits too, so the check cannot tell\n",
                M, N, K);
    return 1;
  }
  std::printf("ok f16 blocks M=%zu N=%zu K=%zu: a K block of 128 is reported as different\n", M, N, K);
  return 0;
}

}  // namespace

int main() {
  int bad = 0;
  bad |= CheckScalar();
  bad |= CheckSimd();
  bad |= CheckWrong("flush-subnormals", FlushSubnormals, IsSubnormal, Never, 2046);
  bad |= CheckWrong("drop-sign-of-zero", DropSignOfZero, IsNegativeZero, Never, 1);
  // A quiet NaN keeps its payload through f32.mul on the engines we run, but the wasm spec does not promise it, so
  // those 1,024 patterns may differ or not; the 1,022 signalling NaNs must differ.
  bad |= CheckWrong("xnnpack", Xnnpack, IsSignallingNaN, IsQuietNaN, 1022);

  // T2. The decoder's shape (vocabulary 51,865 = 3,241 tiles + 9, hidden 512 = two K blocks) at one row (every cached
  // step) and the prompt steps' few rows; then lm_head_test.cc's remainder shapes (K not a multiple of 4 or of 256,
  // K under one block, N under one tile, odd M); then K = 7, 9, 12 and 263, so the 8-k step, the 4-k step and the
  // single-k tail each run alone and together, also in a second K block.
  const size_t shapes[][3] = {{1, 51865, 512}, {2, 51865, 512}, {3, 51865, 512}, {5, 51865, 512}, {1, 37, 300},
                              {4, 37, 300},    {1, 16, 7},      {3, 9, 513},     {1, 129, 256},   {2, 1, 1},
                              {7, 200, 1030},  {1, 37, 7},      {3, 37, 9},      {2, 37, 12},     {2, 37, 263}};
  for (const auto& s : shapes) bad |= CheckRandom(s[0], s[1], s[2]);
  bad |= CheckEveryPattern();
  bad |= CheckClasses();
  bad |= CheckSplit();
  // T3.
  bad |= CheckWrongWidening();
  bad |= CheckWrongBlock();
  std::printf(bad ? "FAIL\n" : "PASS\n");
  return bad;
}
