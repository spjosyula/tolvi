// Copyright (c) 2026 Sitananda Prasad Josyula
// Licensed under the MIT License.

// q4_math.h against what MatMulNBits runs on WebAssembly without it
// (MlasDequantizeBlockwise<float, 4 or 8> + MlasGemmBatch(NoTrans, Trans)), bit for bit.
// Built with emscripten against an engine build's own libonnxruntime_mlas.a and run under node.
// Exits 1 if any check fails.
#include "core/mlas/inc/mlas.h"
#include "core/mlas/inc/mlas_q4.h"
#include "contrib_ops/cpu/quantization/q4_math.h"

#include <algorithm>
#include <cfloat>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <functional>
#include <utility>
#include <vector>

// MLAS asks the engine's thread pool for its size; with no pool it runs serially on this thread.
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
float Value() {  // activations: mostly small, plus exact zeros, -0, tiny and huge
  const uint32_t r = Next();
  switch (r % 64) {
    case 0: return 0.0f;
    case 1: return -0.0f;
    case 2: return 1e-30f;
    case 3: return -3e7f;
  }
  return (static_cast<float>(Next() % 2000001) - 1000000.0f) * 1e-6f;
}
float Scale() {  // scales: mixed sign and size, some exact zeros
  const uint32_t r = Next();
  switch (r % 32) {
    case 0: return 0.0f;
    case 1: return 1e-20f;
    case 2: return -250.0f;
  }
  return (static_cast<float>(Next() % 2000001) - 1000000.0f) * 1e-8f;
}

struct Case {
  size_t M, N, K;
  std::vector<float> a, scales, bias;
  std::vector<uint8_t> b;
  std::vector<float> dq;  // stock's K x N float buffer ([N][K])
  std::vector<uint8_t> zp;  // zero points, two per byte (4 bits) or one (8 bits); empty for none
  size_t bits = 4;
  const uint8_t* ZeroPoints() const { return zp.empty() ? nullptr : zp.data(); }
};

void Dequantize(Case& c) {
  c.dq.resize(c.N * c.K);
  if (c.bits == 8)
    MlasDequantizeBlockwise<float, 8>(c.dq.data(), c.b.data(), c.scales.data(), c.ZeroPoints(), 32, true,
                                      static_cast<int>(c.K), static_cast<int>(c.N), nullptr);
  else
    MlasDequantizeBlockwise<float, 4>(c.dq.data(), c.b.data(), c.scales.data(), c.ZeroPoints(), 32, true,
                                      static_cast<int>(c.K), static_cast<int>(c.N), nullptr);
}

Case Make(size_t M, size_t N, size_t K, bool zero_row, bool zero_points = false, size_t bits = 4) {
  const size_t row_bytes = K * bits / 8, zp_bytes = (K / 32 * bits + 7) / 8;  // per column
  Case c{M, N, K, {}, {}, {}, {}, {}, {}, bits};
  c.a.resize(M * K);
  c.b.resize(N * row_bytes);
  c.scales.resize(N * K / 32);
  c.bias.resize(N);
  for (auto& x : c.a) x = Value();
  for (auto& x : c.b) x = static_cast<uint8_t>(Next());
  for (auto& x : c.scales) x = Scale();
  for (auto& x : c.bias) x = Value();
  if (zero_points) {
    c.zp.resize(N * zp_bytes);
    for (auto& x : c.zp) x = static_cast<uint8_t>(Next());
  }
  if (zero_row) {  // row 0 all +0, every third column all-negative weights: each product there is -0
    const uint8_t top = bits == 8 ? 0x80 : 0x88;  // the top bit of each value in a byte
    for (size_t k = 0; k < K; ++k) c.a[k] = 0.0f;
    for (size_t j = 0; j < N; j += 3) {
      for (size_t i = 0; i < row_bytes; ++i) c.b[j * row_bytes + i] &= ~top;  // q below the middle: q - 8 (or 128) < 0
      for (size_t i = 0; i < K / 32; ++i) c.scales[j * K / 32 + i] = std::fabs(c.scales[j * K / 32 + i]) + 0.5f;
      if (zero_points)
        for (size_t i = 0; i < zp_bytes; ++i) c.zp[j * zp_bytes + i] |= top;  // zp not below it: q - zp < 0
    }
  }
  Dequantize(c);
  return c;
}

// MLAS's column ranges for T threads (sgemm.cpp:1545-1575 and MlasSgemmThreaded :1456-1485, MlasPartitionWork).
std::vector<std::pair<size_t, size_t>> Ranges(size_t M, size_t N, size_t K, size_t T) {
  ptrdiff_t target = ptrdiff_t(double(M) * double(N) * double(K) / double(64 * 1024)) + 1;
  if (target >= ptrdiff_t(T)) target = ptrdiff_t(T);
  const size_t blocked = (N + 15) / 16;
  if (size_t(target) > blocked) target = ptrdiff_t(blocked);
  std::vector<std::pair<size_t, size_t>> out;
  for (ptrdiff_t t = 0; t < target; ++t) {
    const size_t per = blocked / target, extra = blocked % target;
    size_t start, count;
    if (size_t(t) < extra) {
      start = (per + 1) * t;
      count = per + 1;
    } else {
      start = per * t + extra;
      count = per;
    }
    start *= 16;
    count = std::min(N - start, count * 16);
    out.push_back({start, count});
  }
  return out;
}

// Stock: one MLAS thread's work for columns [n0, n0 + count), as MlasSgemmThreaded hands it to MlasSgemmOperation.
void Stock(const Case& c, bool bias, size_t n0, size_t count, float* Y) {
  if (bias)
    for (size_t m = 0; m < c.M; ++m) std::copy(c.bias.begin() + n0, c.bias.begin() + n0 + count, Y + m * c.N + n0);
  MLAS_SGEMM_DATA_PARAMS d;
  d.A = c.a.data();
  d.lda = c.K;
  d.B = c.dq.data() + n0 * c.K;
  d.ldb = c.K;
  d.C = Y + n0;
  d.ldc = c.N;
  d.alpha = 1.0f;
  d.beta = bias ? 1.0f : 0.0f;
  d.BIsPacked = false;
  MlasGemmBatch(CblasNoTrans, CblasTrans, c.M, count, c.K, &d, 1, nullptr, nullptr);
}

enum class Variant { Right, KBlock256, BiasLast };

void Ours(const Case& c, bool bias, size_t n0, size_t count, float* Y, std::vector<float>& tile, Variant v) {
  const size_t sk = v == Variant::KBlock256 ? 256 : q4_math::StrideKFor(count, c.K);
  const bool bias_first = bias && v != Variant::BiasLast;
  const auto range = c.bits == 8 ? q4_math::Range8 : q4_math::Range;
  range(c.a.data(), c.b.data(), c.scales.data(), c.ZeroPoints(), bias_first ? c.bias.data() : nullptr, Y, c.M, c.N, c.K,
        n0, count, sk, tile.data());
  if (bias && v == Variant::BiasLast)
    for (size_t m = 0; m < c.M; ++m)
      for (size_t j = n0; j < n0 + count; ++j) Y[m * c.N + j] = Y[m * c.N + j] + c.bias[j];
}

// Scalar mirror with the sum started at -0 (the third wrong version).
void NegZeroStart(const Case& c, float* Y) {
  for (size_t m = 0; m < c.M; ++m)
    for (size_t j = 0; j < c.N; ++j) {
      float y = 0.0f;
      const size_t sk = q4_math::StrideKFor(c.N, c.K);
      for (size_t k0 = 0; k0 < c.K; k0 += sk) {
        float acc = -0.0f;
        for (size_t k = k0; k < std::min(c.K, k0 + sk); ++k) acc = c.dq[j * c.K + k] * c.a[m * c.K + k] + acc;
        y = k0 == 0 ? acc : acc + y;
      }
      Y[m * c.N + j] = y;
    }
}

size_t Diffs(const std::vector<float>& x, const std::vector<float>& y) {
  size_t n = 0;
  for (size_t i = 0; i < x.size(); ++i) n += std::memcmp(&x[i], &y[i], 4) != 0;
  return n;
}

int checks = 0, failures = 0;

// Every thread count's split, with and without bias: ours must equal stock in every bit.
void Check(size_t M, size_t N, size_t K, bool zero_row = false, bool zero_points = false, size_t bits = 4) {
  const Case c = Make(M, N, K, zero_row, zero_points, bits);
  std::vector<float> tile(q4_math::kMaxStrideK * q4_math::kTile);
  for (bool bias : {false, true})
    for (size_t T : {1, 2, 3, 4, 5, 6, 7, 8, 16, 24}) {
      std::vector<float> ref(M * N, 7.0f), got(M * N, -7.0f);
      for (auto [n0, count] : Ranges(M, N, K, T)) {
        Stock(c, bias, n0, count, ref.data());
        Ours(c, bias, n0, count, got.data(), tile, Variant::Right);
      }
      ++checks;
      const size_t d = Diffs(ref, got);
      if (d) {
        ++failures;
        std::printf("FAIL bits=%zu M=%zu N=%zu K=%zu T=%zu bias=%d zero_row=%d zero_points=%d: %zu of %zu values differ\n",
                    bits, M, N, K, T, bias, zero_row, zero_points, d, M * N);
      }
    }
}

// A wrong version must differ from stock somewhere.
void MustFail(const char* name, size_t M, size_t N, size_t K, bool bias, bool zero_row, Variant v) {
  const Case c = Make(M, N, K, zero_row);
  std::vector<float> tile(q4_math::kMaxStrideK * q4_math::kTile), ref(M * N, 7.0f), got(M * N, -7.0f);
  Stock(c, bias, 0, N, ref.data());
  if (v == Variant::Right)
    NegZeroStart(c, got.data());
  else
    Ours(c, bias, 0, N, got.data(), tile, v);
  const size_t d = Diffs(ref, got);
  ++checks;
  if (d == 0) ++failures;
  std::printf("%s wrong version '%s': %zu of %zu values differ\n", d ? "ok" : "FAIL (not caught)", name, d, M * N);
}

// The weights alone, UnpackTileZp against MlasDequantizeBlockwise, on tables that put every weight against every zero
// point at every position a vector lane depends on.
constexpr size_t kColumns = 48;                  // three tiles: j0 = 0, 16, 32
constexpr size_t kSeen = 16 * 16 * 32 * 16 * 2;  // (q, zp, k % 32, j % 16, b % 2)
constexpr uint32_t kUnwritten = 0xdeadbeefu;     // a finite float no table holds

uint32_t Bits(float x) {
  uint32_t u;
  std::memcpy(&u, &x, 4);
  return u;
}
bool SameOrBothNaN(float x, float y) { return Bits(x) == Bits(y) || (std::isnan(x) && std::isnan(y)); }

int TableWeight(size_t k, size_t j, size_t r) { return (k + 7 * (k / 16) + 5 * j + 3 * (j / 16) + r) % 16; }
int TableZeroPoint(size_t j, size_t b, size_t s) { return (b / 2 + 5 * (b % 2) + j + 3 * (j / 16) + s) % 16; }
int EqualNibbles(size_t j, size_t b) { return (b / 2 + j + 3 * (j / 16)) % 16; }
uint32_t TableScale(size_t i) { return Bits(0.1f * (1.0f + static_cast<float>(i) / 8192.0f)); }  // each block its own

// Weights rotated by `r`, zero points zero_point(j, b), the bits of block i's scale from scale(i).
template <class ZeroPointOf, class ScaleOf>
Case Table(size_t K, size_t r, ZeroPointOf zero_point, ScaleOf scale) {
  const size_t blocks = K / 32;
  Case c{0, kColumns, K, {}, {}, {}, {}, {}, {}};
  for (size_t j = 0; j < kColumns; ++j) {
    for (size_t k = 0; k < K; k += 2)
      c.b.push_back(static_cast<uint8_t>(TableWeight(k, j, r) | TableWeight(k + 1, j, r) << 4));
    for (size_t b = 0; b < blocks; b += 2) {
      const int low = zero_point(j, b), high = b + 1 < blocks ? zero_point(j, b + 1) : low ^ 15;  // ^ 15: never read
      c.zp.push_back(static_cast<uint8_t>(low | high << 4));
    }
  }
  c.scales.resize(kColumns * blocks);
  for (size_t i = 0; i < c.scales.size(); ++i) {
    const uint32_t u = scale(i);
    std::memcpy(&c.scales[i], &u, 4);
  }
  Dequantize(c);
  return c;
}

// Every tile of a table, in K blocks of 128 and in one of K. Counts wrong values and changed words after the tile;
// compared(j, k) is called for each value.
template <class Compared>
size_t TableDiffs(const Case& c, Compared compared) {
  std::vector<float> tile(c.K * 16 + 16);
  float unwritten;
  std::memcpy(&unwritten, &kUnwritten, 4);
  size_t bad = 0;
  for (size_t split : {size_t(128), c.K})
    for (size_t j0 = 0; j0 < c.N; j0 += 16)
      for (size_t k0 = 0; k0 < c.K; k0 += split) {
        const size_t k1 = std::min(c.K, k0 + split), used = (k1 - k0) * 16;
        std::fill(tile.begin(), tile.end(), unwritten);
        const auto unpack = c.bits == 8 ? q4_math::UnpackTile8 : q4_math::UnpackTileZp;
        unpack(c.b.data(), c.scales.data(), c.ZeroPoints(), c.K, j0, k0, k1, tile.data());
        for (size_t k = k0; k < k1; ++k)
          for (size_t i = 0; i < 16; ++i) {
            bad += !SameOrBothNaN(tile[(k - k0) * 16 + i], c.dq[(j0 + i) * c.K + k]);
            compared(j0 + i, k);
          }
        for (size_t i = used; i < used + 16; ++i) bad += Bits(tile[i]) != kUnwritten;
      }
  return bad;
}

void Report(bool ok, const char* name, size_t K, size_t n, const char* what) {
  ++checks;
  failures += !ok;
  std::printf("%s weights K=%zu %s: %zu %s\n", ok ? "ok" : "FAIL", K, name, n, what);
}

void CheckSweep(size_t K) {
  const size_t blocks = K / 32, shifts = blocks == 32 ? 1 : 16;  // 32 blocks already hold every zero point
  std::vector<uint8_t> seen[3];
  for (auto& x : seen) x.resize(kSeen);
  size_t bad = 0;
  for (size_t s = 0; s < shifts; ++s)
    for (size_t r = 0; r < 16; ++r) {
      const Case c = Table(K, r, [&](size_t j, size_t b) { return TableZeroPoint(j, b, s); }, TableScale);
      bad += TableDiffs(c, [&](size_t j, size_t k) {
        const size_t b = k / 32;
        seen[j / 16][(((TableWeight(k, j, r) * 16 + TableZeroPoint(j, b, s)) * 32 + k % 32) * 16 + j % 16) * 2 + b % 2] = 1;
      });
    }
  Report(bad == 0, "every zero point", K, bad, "differ");
  size_t least = kSeen;
  for (auto& x : seen) least = std::min(least, static_cast<size_t>(std::count(x.begin(), x.end(), 1)));
  Report(least == (blocks == 1 ? kSeen / 2 : kSeen), "coverage", K, least, "combinations in each tile");
}

// All 16 rotations of the weights, as one check.
template <class ZeroPointOf, class ScaleOf>
void CheckTable(const char* name, size_t K, ZeroPointOf zero_point, ScaleOf scale) {
  size_t bad = 0;
  for (size_t r = 0; r < 16; ++r) bad += TableDiffs(Table(K, r, zero_point, scale), [](size_t, size_t) {});
  Report(bad == 0, name, K, bad, "differ");
}

// `largest`: the largest |q - zp|.
std::vector<uint32_t> SpecialScales(float largest) {
  const uint32_t limit = Bits(FLT_MAX / largest);  // about where largest * scale overflows
  return {
      0x00000000, 0x80000000,                  // zero
      Bits(1.0f), Bits(-1.0f), Bits(0.1f), Bits(-0.1f),
      Bits(FLT_MIN), Bits(-FLT_MIN),
      0x00000001, 0x80000001, 0x00400000, 0x80400000,  // subnormal: the smallest, and one in the middle
      Bits(FLT_MAX), Bits(-FLT_MAX), limit - 1, limit, limit + 1,
      0x7f800000, 0xff800000,                  // infinity
      0x7fc00000, 0xffc00000, 0x7f800001,      // NaN: quiet of both signs, signalling
  };
}

void CheckSpecialScales() {
  for (uint32_t u : SpecialScales(15)) {
    char name[32];
    std::snprintf(name, sizeof(name), "scale 0x%08x", static_cast<unsigned>(u));
    CheckTable(name, 1024, [](size_t j, size_t b) { return TableZeroPoint(j, b, 0); }, [u](size_t) { return u; });
  }
}

// With every zero point 8, UnpackTileZp must equal UnpackTile.
void CheckAllEight(size_t K) {
  size_t bad = 0;
  for (size_t r = 0; r < 16; ++r) {
    const Case c = Table(K, r, [](size_t, size_t) { return 8; }, TableScale);
    std::vector<float> with(K * 16), without(K * 16);
    for (size_t j0 = 0; j0 < c.N; j0 += 16) {
      q4_math::UnpackTileZp(c.b.data(), c.scales.data(), c.zp.data(), K, j0, 0, K, with.data());
      q4_math::UnpackTile(c.b.data(), c.scales.data(), K, j0, 0, K, without.data());
      bad += Diffs(with, without);
    }
  }
  Report(bad == 0, "every zero point 8, against UnpackTile", K, bad, "differ");
}

// Wrong readings of the zero points, as scalar copies: each must give wrong weights in every tile.
template <class Wrong>
void ZeroPointMustFail(const char* name, Wrong wrong) {
  constexpr size_t K = 160, blocks = K / 32;
  size_t n[3] = {};  // blocks with a wrong weight, per tile
  for (size_t s = 0; s < 16; ++s) {
    const Case c = Table(K, 0, [&](size_t j, size_t b) { return TableZeroPoint(j, b, s); }, TableScale);
    for (size_t j = 0; j < c.N; ++j)
      for (size_t b = 0; b < blocks; ++b) {
        bool differs = false;
        for (size_t k = b * 32; k < (b + 1) * 32; ++k) {
          const float w = static_cast<float>(TableWeight(k, j, 0) - wrong(c.zp.data(), blocks, j, b)) * c.scales[j * blocks + b];
          differs |= Bits(w) != Bits(c.dq[j * K + k]);
        }
        n[j / 16] += differs;
      }
  }
  const bool ok = n[0] && n[1] && n[2];
  ++checks;
  failures += !ok;
  std::printf("%s wrong version '%s': %zu, %zu and %zu of 1280 blocks differ, per tile\n", ok ? "ok" : "FAIL (not caught)",
              name, n[0], n[1], n[2]);
}

// Three roundings instead of one. Kept from fusing into a multiply-add, so both builds give the same count.
float Folded(float q, float zp, float scale) {
#pragma clang fp contract(off)
  const float a = q * scale;
  const float b = zp * scale;
  return a - b;
}

void FoldedMustFail() {
  bool differs[256] = {};
  for (size_t r = 0; r < 16; ++r) {
    const Case c = Table(1024, r, [](size_t j, size_t b) { return TableZeroPoint(j, b, 0); }, [](size_t) { return Bits(0.1f); });
    for (size_t j = 0; j < c.N; ++j)
      for (size_t k = 0; k < c.K; ++k) {
        const int q = TableWeight(k, j, r), zp = TableZeroPoint(j, k / 32, 0);
        const float w = Folded(static_cast<float>(q), static_cast<float>(zp), 0.1f);
        differs[q * 16 + zp] |= Bits(w) != Bits(c.dq[j * c.K + k]);
      }
  }
  const auto n = std::count(differs, differs + 256, true);
  ++checks;
  failures += n != 120;
  std::printf("%s wrong version 'q * scale - zp * scale': %d of 256 pairs differ, 120 expected\n", n == 120 ? "ok" : "FAIL",
              static_cast<int>(n));
}

// 8 bits. q - zp is another number in each column of a tile and in each block of a column; the 256 values of `r` put
// every weight against every zero point in every tile.
int TableWeight8(size_t k, size_t j, size_t r) { return (k + 7 * (k / 16) + 5 * j + 3 * (j / 16) + r) % 256; }
int TableZeroPoint8(size_t j, size_t b, size_t r) { return (37 * b + 21 * j + 11 * (j / 16) + r) % 256; }

template <class ScaleOf>
Case Table8(size_t K, size_t r, bool zero_points, ScaleOf scale) {
  const size_t blocks = K / 32;
  Case c{0, kColumns, K, {}, {}, {}, {}, {}, {}, 8};
  for (size_t j = 0; j < kColumns; ++j) {
    for (size_t k = 0; k < K; ++k) c.b.push_back(static_cast<uint8_t>(TableWeight8(k, j, r)));
    if (zero_points)
      for (size_t b = 0; b < blocks; ++b) c.zp.push_back(static_cast<uint8_t>(TableZeroPoint8(j, b, r)));
  }
  c.scales.resize(kColumns * blocks);
  for (size_t i = 0; i < c.scales.size(); ++i) {
    const uint32_t u = scale(i);
    std::memcpy(&c.scales[i], &u, 4);
  }
  Dequantize(c);
  return c;
}

void CheckSweep8(size_t K) {
  // Seen in each tile: (q, zp), then (q, k % 32, j % 16), then (zp, j % 16, b % 2).
  constexpr size_t kWeights = 256 * 256, kZeroPoints = kWeights + 256 * 32 * 16, kAll = kZeroPoints + 256 * 16 * 2;
  std::vector<uint8_t> seen[3];
  for (auto& x : seen) x.resize(kAll);
  size_t bad = 0, bad_without = 0;
  for (size_t r = 0; r < 256; ++r) {
    bad += TableDiffs(Table8(K, r, true, TableScale), [&](size_t j, size_t k) {
      const size_t q = TableWeight8(k, j, r), zp = TableZeroPoint8(j, k / 32, r);
      auto& x = seen[j / 16];
      x[q * 256 + zp] = 1;
      x[kWeights + (q * 32 + k % 32) * 16 + j % 16] = 1;
      x[kZeroPoints + (zp * 16 + j % 16) * 2 + k / 32 % 2] = 1;
    });
    bad_without += TableDiffs(Table8(K, r, false, TableScale), [](size_t, size_t) {});
  }
  Report(bad == 0, "8 bits, every zero point", K, bad, "differ");
  Report(bad_without == 0, "8 bits, no zero points", K, bad_without, "differ");
  size_t least = kAll;
  for (auto& x : seen) least = std::min(least, static_cast<size_t>(std::count(x.begin(), x.end(), 1)));
  Report(least == (K == 32 ? kAll - 256 * 16 : kAll), "8 bits, coverage", K, least, "combinations in each tile");
}

// 16 of the 256 rotations of the weights and zero points, as one check: they hold every q - zp.
template <class ScaleOf>
void CheckTable8(const char* name, bool zero_points, ScaleOf scale) {
  size_t bad = 0;
  for (size_t r = 0; r < 256; r += 16) bad += TableDiffs(Table8(1024, r, zero_points, scale), [](size_t, size_t) {});
  char text[64];
  std::snprintf(text, sizeof(text), "8 bits, zero_points=%d, %s", zero_points, name);
  Report(bad == 0, text, 1024, bad, "differ");
}

void CheckSpecialScales8(bool zero_points) {
  for (uint32_t u : SpecialScales(zero_points ? 255 : 128)) {
    char name[32];
    std::snprintf(name, sizeof(name), "scale 0x%08x", static_cast<unsigned>(u));
    CheckTable8(name, zero_points, [u](size_t) { return u; });
  }
}

// Wrong readings of an 8-bit table, as scalar copies: wrong(c, j, k) is q - zp of weight k in column j. The scale is
// always the right one, so q - zp alone must give wrong weights in every tile.
template <class Wrong>
void MustFail8(const char* name, bool zero_points, Wrong wrong) {
#pragma clang fp contract(off)
  const Case c = Table8(160, 0, zero_points, TableScale);
  size_t n[3] = {};
  for (size_t j = 0; j < c.N; ++j)
    for (size_t k = 0; k < c.K; ++k) {
      const float w = static_cast<float>(wrong(c, j, k)) * c.scales[j * 5 + k / 32];
      n[j / 16] += Bits(w) != Bits(c.dq[j * c.K + k]);
    }
  const bool ok = n[0] && n[1] && n[2];
  ++checks;
  failures += !ok;
  std::printf("%s wrong version '8 bits, %s': %zu, %zu and %zu of 2560 weights differ, per tile\n",
              ok ? "ok" : "FAIL (not caught)", name, n[0], n[1], n[2]);
}

void CheckWrong8() {
  const auto weight = [](const Case& c, size_t j, size_t k) { return c.b[j * c.K + k]; };
  const auto zero_point = [](const Case& c, size_t j, size_t b) { return c.zp[j * 5 + b]; };  // K = 160: 5 blocks
  MustFail8("zero points ignored", true, [&](const Case& c, size_t j, size_t k) { return weight(c, j, k) - 128; });
  MustFail8("no zero points taken as 8", false, [&](const Case& c, size_t j, size_t k) { return weight(c, j, k) - 8; });
  MustFail8("zero points (blocks + 1) / 2 bytes apart", true,
            [&](const Case& c, size_t j, size_t k) { return weight(c, j, k) - c.zp[j * 3 + k / 32]; });
  MustFail8("zero point b / 2", true,
            [&](const Case& c, size_t j, size_t k) { return weight(c, j, k) - zero_point(c, j, k / 32 / 2); });
  MustFail8("zero point counted from k0", true,
            [&](const Case& c, size_t j, size_t k) { return weight(c, j, k) - zero_point(c, j, k % 128 / 32); });
  MustFail8("signed weights", true, [&](const Case& c, size_t j, size_t k) {
    return static_cast<int8_t>(weight(c, j, k)) - zero_point(c, j, k / 32);
  });
  MustFail8("signed zero points", true, [&](const Case& c, size_t j, size_t k) {
    return weight(c, j, k) - static_cast<int8_t>(zero_point(c, j, k / 32));
  });
  MustFail8("weights K / 2 bytes apart", true,
            [&](const Case& c, size_t j, size_t k) { return c.b[j * c.K / 2 + k] - zero_point(c, j, k / 32); });
  MustFail8("rows swapped in pairs", true,
            [&](const Case& c, size_t j, size_t k) { return weight(c, j, k ^ 1) - zero_point(c, j, k / 32); });
  MustFail8("columns swapped in pairs", true,
            [&](const Case& c, size_t j, size_t k) { return weight(c, j ^ 1, k) - zero_point(c, j ^ 1, k / 32); });
}

void FoldedMustFail8() {
  std::vector<uint8_t> differs(65536);
  for (size_t r = 0; r < 256; ++r) {
    const Case c = Table8(32, r, true, [](size_t) { return Bits(0.1f); });
    for (size_t j = 0; j < c.N; ++j)
      for (size_t k = 0; k < c.K; ++k) {
        const int q = c.b[j * c.K + k], zp = c.zp[j];
        const float w = Folded(static_cast<float>(q), static_cast<float>(zp), 0.1f);
        differs[q * 256 + zp] |= Bits(w) != Bits(c.dq[j * c.K + k]);
      }
  }
  const auto n = std::count(differs.begin(), differs.end(), 1);
  ++checks;
  failures += n != 36476;
  std::printf("%s wrong version '8 bits, q * scale - zp * scale': %d of 65536 pairs differ, 36476 expected\n",
              n == 36476 ? "ok" : "FAIL", static_cast<int>(n));
}

}  // namespace

// The header's split (what the engine runs) must equal this file's own reading of MLAS's.
void CheckSplit() {
  size_t bad = 0, n = 0;
  for (size_t M : {1, 2, 4, 7, 16})
    for (size_t N : {16, 48, 512, 1024, 2048, 51872})
      for (size_t K : {32, 96, 512, 2048})
        for (size_t T = 1; T <= 32; ++T) {
          if (N <= M) continue;
          const auto want = Ranges(M, N, K, T);
          const size_t threads = q4_math::ThreadsFor(M, N, K, T);
          bool same = threads == want.size();
          for (size_t t = 0; same && t < threads; ++t) {
            size_t n0, count;
            q4_math::ColumnsOf(t, threads, N, &n0, &count);
            same = n0 == want[t].first && count == want[t].second;
          }
          ++n;
          bad += !same;
        }
  ++checks;
  if (bad) ++failures;
  std::printf("%s thread split: %zu of %zu cases differ\n", bad ? "FAIL" : "ok", bad, n);
}

int main() {
  CheckSplit();
  const size_t shapes[][2] = {{512, 512}, {2048, 512}, {512, 2048}, {16, 32}, {48, 96}, {1024, 160}, {2048, 2048}};
  for (auto& s : shapes)
    for (size_t M : {1, 2, 3, 4, 5, 7, 16})
      if (s[0] > M) Check(M, s[0], s[1]);
  Check(1, 512, 512, true);
  Check(3, 2048, 512, true);
  MustFail("K block 256", 1, 512, 512, false, false, Variant::KBlock256);
  MustFail("bias added last", 1, 512, 512, true, false, Variant::BiasLast);
  MustFail("sum started at -0 (scalar mirror)", 1, 512, 512, false, true, Variant::Right);

  // With zero points. After everything above, which keeps its data: all cases draw from one random stream.
  for (auto& s : shapes)
    for (size_t M : {1, 2, 3, 4, 5, 7, 16})
      if (s[0] > M) Check(M, s[0], s[1], false, true);
  Check(1, 512, 512, true, true);
  Check(3, 2048, 512, true, true);
  for (size_t K : {1024, 2048})  // K blocks of 1024: one, and two
    for (size_t M : {1, 2, 3, 4, 5, 7})
      for (bool zero_points : {false, true}) Check(M, 16, K, false, zero_points);
  for (size_t K : {1024, 32, 96, 160}) CheckSweep(K);
  CheckTable("equal zero points in each byte", 1024, EqualNibbles, TableScale);
  CheckSpecialScales();
  CheckTable("random scale bits", 1024, [](size_t j, size_t b) { return TableZeroPoint(j, b, 0); }, [](size_t) { return Next(); });
  CheckAllEight(160);
  ZeroPointMustFail("zero points of a byte swapped", [](const uint8_t* zp, size_t blocks, size_t j, size_t b) {
    const int pair = zp[j * ((blocks + 1) / 2) + b / 2];
    return (b & 1) ? pair & 0x0f : pair >> 4;
  });
  ZeroPointMustFail("zero points ignored", [](const uint8_t*, size_t, size_t, size_t) { return 8; });
  ZeroPointMustFail("columns blocks / 2 bytes apart", [](const uint8_t* zp, size_t blocks, size_t j, size_t b) {
    const int pair = zp[j * (blocks / 2) + b / 2];
    return (b & 1) ? pair >> 4 : pair & 0x0f;
  });
  FoldedMustFail();

  // 8 bits, after everything above for the same reason.
  for (bool zero_points : {false, true}) {
    for (auto& s : shapes)
      for (size_t M : {1, 2, 3, 4, 5, 7, 16})
        if (s[0] > M) Check(M, s[0], s[1], false, zero_points, 8);
    Check(1, 512, 512, true, zero_points, 8);
    Check(3, 2048, 512, true, zero_points, 8);
    for (size_t K : {1024, 2048})
      for (size_t M : {1, 2, 3, 4, 5, 7}) Check(M, 16, K, false, zero_points, 8);
  }
  for (size_t K : {32, 64, 96, 160, 1024}) CheckSweep8(K);
  CheckWrong8();
  FoldedMustFail8();
  for (bool zero_points : {false, true}) {
    CheckSpecialScales8(zero_points);
    CheckTable8("random scale bits", zero_points, [](size_t) { return Next(); });
  }
  std::printf("checks: %d, failures: %d\n", checks, failures);
  std::printf(failures ? "FAIL\n" : "PASS\n");
  return failures ? 1 : 0;
}
