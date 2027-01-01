// Copyright (c) 2026 Sitananda Prasad Josyula
// Licensed under the MIT License.

// LmHeadU8Rewrite: at session creation, after all of stock's own graph steps, replaces
//
//   DequantizeLinear(constant uint8 [K, N] table, scalar float scale, scalar uint8 zero point) -> MatMul(A, .)
//
// by LmHeadU8(A, panels, scale, zero point), where panels is the same table, [K, N] and the same size, in the kernel's
// 16-column layout.
// The session's outputs keep the bytes stock gives for the graph it replaces (a NaN may differ in payload or sign).
//
// It does not run at graph optimization level "disabled", nor when the optimized model is saved, so a saved file never
// holds a tolvi node. A pair that differs from the pattern in any way, or whose table cannot be read or packed, is
// left as stock made it.
//
// The panels are a new buffer; no byte of the table is written. Tables are done one at a time, and each is freed as
// soon as its pairs are replaced, unless something else in the graph reads it, so the next table's panels can take its
// place.

#pragma once

#include "core/optimizer/graph_transformer.h"

namespace onnxruntime {

class LmHeadU8Rewrite : public GraphTransformer {
 public:
  LmHeadU8Rewrite() : GraphTransformer("LmHeadU8Rewrite") {}

 private:
  Status ApplyImpl(Graph& graph, bool& modified, int graph_level, const logging::Logger& logger) const override;
};

}  // namespace onnxruntime
