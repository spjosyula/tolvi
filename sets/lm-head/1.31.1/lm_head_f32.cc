// Copyright (c) 2026 Sitananda Prasad Josyula
// Licensed under the MIT License.

// LmHeadF32: the vocabulary step, read from the one fp32 table the token embedding already reads.
// lm_head_f32_math.h holds the arithmetic and the order it reproduces.
//
// Y = A x transpose(B), bit-identical to FusedMatMul(A, B, transB=1, alpha=1) with B pre-packed by MLAS on
// WebAssembly. It has no PrePack, so the engine keeps only the original B (FusedMatMul keeps that plus one packed
// copy per node).

#include "core/common/common.h"
#include "core/framework/op_kernel.h"
#include "core/platform/threadpool.h"
#include "contrib_ops/cpu/lm_head_f32_math.h"

#include <algorithm>

namespace onnxruntime {
namespace contrib {

class LmHeadF32 final : public OpKernel {
 public:
  explicit LmHeadF32(const OpKernelInfo& info) : OpKernel(info) {}

  Status Compute(OpKernelContext* ctx) const override {
    const Tensor* a_t = ctx->Input<Tensor>(0);
    const Tensor* b_t = ctx->Input<Tensor>(1);
    const auto& a_shape = a_t->Shape();
    const auto& b_shape = b_t->Shape();
    ORT_RETURN_IF(a_shape.NumDimensions() < 1, "A must have a last dimension");
    ORT_RETURN_IF(b_shape.NumDimensions() != 2, "B must be [N, K], got ", b_shape);
    const size_t K = static_cast<size_t>(a_shape[a_shape.NumDimensions() - 1]);
    const size_t N = static_cast<size_t>(b_shape[0]);
    ORT_RETURN_IF(K == 0 || static_cast<size_t>(b_shape[1]) != K, "B must be [N, K] with K the last dimension of A, got A ",
                  a_shape, " and B ", b_shape);
    const size_t M = static_cast<size_t>(a_shape.Size()) / K;

    TensorShapeVector y_dims(a_shape.GetDims().begin(), a_shape.GetDims().end());
    y_dims.back() = static_cast<int64_t>(N);
    Tensor* y_t = ctx->Output(0, TensorShape(y_dims));
    if (M == 0 || N == 0) return Status::OK();
    const float* A = a_t->Data<float>();
    const float* B = b_t->Data<float>();
    float* Y = y_t->MutableData<float>();

    // Threads split whole 16-column tiles, never K, so the split does not change any value (as in MLAS).
    const size_t tiles = lm_head_f32_math::TileCount(N);
    concurrency::ThreadPool* tp = ctx->GetOperatorThreadPool();
    const std::ptrdiff_t tasks = std::max<std::ptrdiff_t>(
        1, std::min<std::ptrdiff_t>(concurrency::ThreadPool::DegreeOfParallelism(tp), static_cast<std::ptrdiff_t>(tiles)));
    concurrency::ThreadPool::TrySimpleParallelFor(tp, tasks, [&](std::ptrdiff_t t) {
      const size_t t0 = tiles * static_cast<size_t>(t) / static_cast<size_t>(tasks);
      const size_t t1 = tiles * static_cast<size_t>(t + 1) / static_cast<size_t>(tasks);
      lm_head_f32_math::Tiles(A, B, Y, M, N, K, t0, t1);
    });
    return Status::OK();
  }
};

ONNX_OPERATOR_KERNEL_EX(LmHeadF32, kTolviDomain, 1, kCpuExecutionProvider, KernelDefBuilder(), LmHeadF32);

}  // namespace contrib
}  // namespace onnxruntime
