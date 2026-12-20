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
};

Case Make(size_t M, size_t N, size_t K, bool zero_row) {
  Case c{M, N, K, {}, {}, {}, {}, {}};
  c.a.resize(M * K);
  c.b.resize(N * K / 2);
  c.scales.resize(N * K / 32);
  c.bias.resize(N);
  for (auto& x : c.a) x = Value();
  for (auto& x : c.b) x = static_cast<uint8_t>(Next());
  for (auto& x : c.scales) x = Scale();
  for (auto& x : c.bias) x = Value();
  if (zero_row) {  // row 0 all +0, every third column all-negative weights: each product there is -0
    for (size_t k = 0; k < K; ++k) c.a[k] = 0.0f;
    for (size_t j = 0; j < N; j += 3) {
      for (size_t i = 0; i < K / 2; ++i) c.b[j * K / 2 + i] &= 0x77;  // both nibbles <= 7: q - 8 < 0
      for (size_t i = 0; i < K / 32; ++i) c.scales[j * K / 32 + i] = std::fabs(c.scales[j * K / 32 + i]) + 0.5f;
    }
  }
  c.dq.resize(N * K);
  MlasDequantizeBlockwise<float, 4>(c.dq.data(), c.b.data(), c.scales.data(), nullptr, 32, true,
                                    static_cast<int>(K), static_cast<int>(N), nullptr);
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
  q4_math::Range(c.a.data(), c.b.data(), c.scales.data(), bias_first ? c.bias.data() : nullptr, Y, c.M, c.N, c.K, n0,
               count, sk, tile.data());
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
void Check(size_t M, size_t N, size_t K, bool zero_row = false) {
  const Case c = Make(M, N, K, zero_row);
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
        std::printf("FAIL M=%zu N=%zu K=%zu T=%zu bias=%d zero_row=%d: %zu of %zu values differ\n", M, N, K, T, bias,
                    zero_row, d, M * N);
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
  std::printf("checks: %d, failures: %d\n", checks, failures);
  std::printf(failures ? "FAIL\n" : "PASS\n");
  return failures ? 1 : 0;
}
