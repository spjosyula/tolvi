// Copyright (c) 2026 Sitananda Prasad Josyula
// Licensed under the MIT License.

// LmHeadU8: an exact 8-bit vocabulary projection.
// lm_head_u8_math.h holds the arithmetic and the order it reproduces.
//
// Y = A x dequantize(B), bit-identical to MatMul over the dequantized table on WebAssembly. One row reads the table's
// bytes in place. More rows do what stock does: dequantize the table into a K x N float buffer for the call and run
// MLAS on it.

#include "core/common/common.h"
#include "core/common/safeint.h"
#include "core/framework/op_kernel.h"
#include "core/platform/threadpool.h"
#include "contrib_ops/cpu/lm_head_u8_math.h"

namespace onnxruntime {
namespace contrib {

class LmHeadU8 final : public OpKernel {
 public:
  explicit LmHeadU8(const OpKernelInfo& info) : OpKernel(info) {
    ORT_ENFORCE(info.GetAttr<int64_t>("N", &n_).IsOK() && n_ > 0, "LmHeadU8 needs a positive N");
  }

  Status Compute(OpKernelContext* ctx) const override {
#if defined(KERNEL_PROBE)
    ORT_THROW("LmHeadU8 fast path");
#endif
    const Tensor* a_t = ctx->Input<Tensor>(0);
    const Tensor* b_t = ctx->Input<Tensor>(1);
    const Tensor* s_t = ctx->Input<Tensor>(2);
    const Tensor* z_t = ctx->Input<Tensor>(3);
    const auto& a_shape = a_t->Shape();
    ORT_RETURN_IF(a_shape.NumDimensions() < 1, "A must have a last dimension");
    const int64_t k = a_shape[a_shape.NumDimensions() - 1];
    constexpr int64_t kPanel = lm_head_u8_math::kPanel;
    const int64_t panels = (n_ - 1) / kPanel + 1;
    const int64_t row = SafeInt<int64_t>(panels) * kPanel;  // bytes of B per row of the table
    const auto& b_shape = b_t->Shape();
    ORT_RETURN_IF(b_shape.NumDimensions() != 1 || b_shape[0] == 0 || b_shape[0] % row != 0,
                  "B must be 1-D, ceil(N/16) * K * 16 bytes, got ", b_shape);
    ORT_RETURN_IF(k != b_shape[0] / row, "MatMul dimension mismatch");  // stock's words (matmul_helper.h:59-61)
    // B is in memory, so its size, and with it K, N and K * N, fits in size_t.
    const size_t K = static_cast<size_t>(k);
    const size_t N = static_cast<size_t>(n_);
    ORT_RETURN_IF(s_t->Shape().Size() != 1 || z_t->Shape().Size() != 1, "scale and zero_point must be scalars");
    const float scale = *s_t->Data<float>();
    const int32_t zp = static_cast<int32_t>(*z_t->Data<uint8_t>());
    const size_t M = static_cast<size_t>(a_shape.Size()) / K;

    TensorShapeVector y_dims(a_shape.GetDims().begin(), a_shape.GetDims().end());
    y_dims.back() = n_;
    Tensor* y_t = ctx->Output(0, TensorShape(y_dims));
    if (M == 0) return Status::OK();
    const float* A = a_t->Data<float>();
    const uint8_t* B = b_t->Data<uint8_t>();
    float* Y = y_t->MutableData<float>();

    concurrency::ThreadPool* tp = ctx->GetOperatorThreadPool();
    if (M > 1) {
      AllocatorPtr alloc;
      ORT_RETURN_IF_ERROR(ctx->GetTempSpaceAllocator(&alloc));
      auto w = IAllocator::MakeUniquePtr<float>(alloc, SafeInt<size_t>(K) * N);
      lm_head_u8_math::Stock(A, B, Y, M, N, K, zp, scale, w.get(), tp);
      return Status::OK();
    }
    const lm_head_u8_math::Dequant dq = lm_head_u8_math::DequantOf(zp, scale);
    const std::ptrdiff_t tasks = static_cast<std::ptrdiff_t>(
        lm_head_u8_math::TasksFor(N, K, static_cast<size_t>(concurrency::ThreadPool::DegreeOfParallelism(tp))));
    concurrency::ThreadPool::TrySimpleParallelFor(tp, tasks, [&](std::ptrdiff_t t) {
      const size_t p0 = static_cast<size_t>(panels * t / tasks);
      const size_t p1 = static_cast<size_t>(panels * (t + 1) / tasks);
      lm_head_u8_math::Panels(A, B, Y, N, K, dq, p0, p1);
    });
    lm_head_u8_math::Tails(A, B, Y, N, K, zp, scale);
    return Status::OK();
  }

 private:
  int64_t n_ = 0;
};

ONNX_OPERATOR_KERNEL_EX(LmHeadU8, kTolviDomain, 1, kCpuExecutionProvider, KernelDefBuilder(), LmHeadU8);

}  // namespace contrib
}  // namespace onnxruntime
