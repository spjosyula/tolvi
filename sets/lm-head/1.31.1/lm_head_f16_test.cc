// Copyright (c) 2026 Sitananda Prasad Josyula
// Licensed under the MIT License.

// LmHeadF16's widening against ONNX Runtime's own fp16 conversion, bit for bit, on every one of the 65,536 patterns.
// - The reference is MLFloat16::ToFloat, which is Float16Impl::ToFloatImpl (core/common/float16.h). It is called here
//   through onnxruntime_float16.h directly, because core/common/float16.h pulls in headers this test is not built with.
// - Both of the header's paths are checked: Widen (scalar) and Widen8 (SIMD).
// - Three deliberately wrong widenings must be reported as different, on exactly the patterns they get wrong: the
//   check can fail.
// Built with emscripten with the flags of an engine build tree and run under node, once per build (simd, relaxed).
// Prints PASS or the first difference, and exits 1 if any check fails.
#include "core/session/onnxruntime_float16.h"
#include "contrib_ops/cpu/lm_head_f16_math.h"

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>

#if !defined(__wasm_simd128__)
#error "both engine builds compile with SIMD, so the SIMD widening must be tested"
#endif
#include <wasm_simd128.h>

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
  std::printf(bad ? "FAIL\n" : "PASS\n");
  return bad;
}
