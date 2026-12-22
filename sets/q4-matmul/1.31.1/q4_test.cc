// Copyright (c) 2026 Sitananda Prasad Josyula
// Licensed under the MIT License.

// q4_math.h against what MatMulNBits runs on WebAssembly without it
// (MlasDequantizeBlockwise<float, 4> + MlasGemmBatch(NoTrans, Trans)), bit for bit.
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
  std::vector<uint8_t> zp;  // zero points, two per byte; empty for none
  const uint8_t* ZeroPoints() const { return zp.empty() ? nullptr : zp.data(); }
};

void Dequantize(Case& c) {
  c.dq.resize(c.N * c.K);
  MlasDequantizeBlockwise<float, 4>(c.dq.data(), c.b.data(), c.scales.data(), c.ZeroPoints(), 32, true,
                                    static_cast<int>(c.K), static_cast<int>(c.N), nullptr);
}

Case Make(size_t M, size_t N, size_t K, bool zero_row, bool zero_points = false) {
  const size_t zp_bytes = (K / 32 + 1) / 2;  // per column
  Case c{M, N, K, {}, {}, {}, {}, {}, {}};
  c.a.resize(M * K);
  c.b.resize(N * K / 2);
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
    for (size_t k = 0; k < K; ++k) c.a[k] = 0.0f;
    for (size_t j = 0; j < N; j += 3) {
      for (size_t i = 0; i < K / 2; ++i) c.b[j * K / 2 + i] &= 0x77;  // both nibbles <= 7: q - 8 < 0
      for (size_t i = 0; i < K / 32; ++i) c.scales[j * K / 32 + i] = std::fabs(c.scales[j * K / 32 + i]) + 0.5f;
      if (zero_points)
        for (size_t i = 0; i < zp_bytes; ++i) c.zp[j * zp_bytes + i] |= 0x88;  // both zero points >= 8: q - zp < 0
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
  q4_math::Range(c.a.data(), c.b.data(), c.scales.data(), c.ZeroPoints(), bias_first ? c.bias.data() : nullptr, Y,
                 c.M, c.N, c.K, n0, count, sk, tile.data());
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
void Check(size_t M, size_t N, size_t K, bool zero_row = false, bool zero_points = false) {
  const Case c = Make(M, N, K, zero_row, zero_points);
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
        std::printf("FAIL M=%zu N=%zu K=%zu T=%zu bias=%d zero_row=%d zero_points=%d: %zu of %zu values differ\n", M, N,
                    K, T, bias, zero_row, zero_points, d, M * N);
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
        q4_math::UnpackTileZp(c.b.data(), c.scales.data(), c.zp.data(), c.K, j0, k0, k1, tile.data());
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

void CheckSpecialScales() {
  const uint32_t limit = Bits(FLT_MAX / 15);  // about where 15 * scale overflows
  const uint32_t scales[] = {
      0x00000000, 0x80000000,                  // zero
      Bits(1.0f), Bits(-1.0f), Bits(0.1f), Bits(-0.1f),
      Bits(FLT_MIN), Bits(-FLT_MIN),
      0x00000001, 0x80000001, 0x00400000, 0x80400000,  // subnormal: the smallest, and one in the middle
      Bits(FLT_MAX), Bits(-FLT_MAX), limit - 1, limit, limit + 1,
      0x7f800000, 0xff800000,                  // infinity
      0x7fc00000, 0xffc00000, 0x7f800001,      // NaN: quiet of both signs, signalling
  };
  for (uint32_t u : scales) {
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
  std::printf("checks: %d, failures: %d\n", checks, failures);
  std::printf(failures ? "FAIL\n" : "PASS\n");
  return failures ? 1 : 0;
}
