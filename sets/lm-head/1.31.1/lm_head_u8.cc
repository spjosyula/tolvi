// Copyright (c) 2026 Sitananda Prasad Josyula
// Licensed under the MIT License.

// LmHeadU8: an exact 8-bit vocabulary projection.
// lm_head_u8_math.h holds the arithmetic and the order it reproduces.
//
// Y = A x dequantize(B), bit-identical to MatMul over the dequantized table on WebAssembly. One row reads the table's
// bytes in place. More rows run MLAS on the table dequantized 128 to 255 columns at a time, in a small buffer for each
// task. Where that could differ from stock (UseSliced() is false) they do what stock does: dequantize the table into a
// K x N float buffer for the call and run MLAS on it.

#include "core/common/common.h"
#include "core/common/safeint.h"
#include "core/framework/op_kernel.h"
#include "core/platform/threadpool.h"
#include "contrib_ops/cpu/lm_head_u8_math.h"

namespace onnxruntime {
namespace contrib {

class LmHeadU8 final : public OpKernel {
 public:
  explicit LmHeadU8(const OpKernelInfo& info) : OpKernel(info) {}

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
    const auto& b_shape = b_t->Shape();
    ORT_RETURN_IF(b_shape.NumDimensions() != 2 || b_shape[0] < 1 || b_shape[1] < 1,
                  "B must be [K, N], both at least 1, got ", b_shape);
    ORT_RETURN_IF(a_shape[a_shape.NumDimensions() - 1] != b_shape[0],
                  "MatMul dimension mismatch");  // stock's words (matmul_helper.h:59-61)
    // B is in memory, so its size, and with it K, N and K * N, fits in size_t.
    const size_t K = static_cast<size_t>(b_shape[0]);
    const size_t N = static_cast<size_t>(b_shape[1]);
    ORT_RETURN_IF(s_t->Shape().Size() != 1 || z_t->Shape().Size() != 1, "scale and zero_point must be scalars");
    const float scale = *s_t->Data<float>();
    const int32_t zp = static_cast<int32_t>(*z_t->Data<uint8_t>());
    const size_t M = static_cast<size_t>(a_shape.Size()) / K;

    TensorShapeVector y_dims(a_shape.GetDims().begin(), a_shape.GetDims().end());
    y_dims.back() = b_shape[1];
    Tensor* y_t = ctx->Output(0, TensorShape(y_dims));
    if (M == 0) return Status::OK();
    const float* A = a_t->Data<float>();
    const uint8_t* B = b_t->Data<uint8_t>();
    float* Y = y_t->MutableData<float>();

    const lm_head_u8_math::Dequant dq = lm_head_u8_math::DequantOf(zp, scale);
    concurrency::ThreadPool* tp = ctx->GetOperatorThreadPool();
    // What MLAS caps its threads at (MlasGetMaximumThreadCount, mlasi.h:2057-2067).
    const size_t dop = static_cast<size_t>(concurrency::ThreadPool::DegreeOfParallelism(tp));
    if (M > 1) {
      AllocatorPtr alloc;
      ORT_RETURN_IF_ERROR(ctx->GetTempSpaceAllocator(&alloc));
      if (!lm_head_u8_math::UseSliced(M, N, K, dop)) {
        auto w = IAllocator::MakeUniquePtr<float>(alloc, SafeInt<size_t>(K) * N);
        lm_head_u8_math::Stock(A, B, Y, M, N, K, zp, scale, w.get(), tp);
        return Status::OK();
      }
      const int64_t slices = static_cast<int64_t>(N / lm_head_u8_math::kSlice);
      const std::ptrdiff_t tasks = static_cast<std::ptrdiff_t>(
          std::min(lm_head_u8_math::TasksFor(M, N, K, dop), N / lm_head_u8_math::kSlice));
      const size_t task_floats = SafeInt<size_t>(K) * lm_head_u8_math::kSlice;
      // One block for all tasks, taken before they start: a worker's stack is too small for it. Only the last slice,
      // in the last task, is wider than kSlice.
      auto w = IAllocator::MakeUniquePtr<float>(
          alloc, SafeInt<size_t>(task_floats) * tasks + SafeInt<size_t>(K) * (lm_head_u8_math::kSliceMax - lm_head_u8_math::kSlice));
      concurrency::ThreadPool::TrySimpleParallelFor(tp, tasks, [&](std::ptrdiff_t t) {
        const size_t s0 = static_cast<size_t>(slices * t / tasks);
        const size_t s1 = static_cast<size_t>(slices * (t + 1) / tasks);
        lm_head_u8_math::Slices(A, B, Y, M, N, K, dq, w.get() + static_cast<size_t>(t) * task_floats, s0, s1);
      });
      return Status::OK();
    }
    const int64_t panels = static_cast<int64_t>((N - 1) / lm_head_u8_math::kPanel + 1);
    const std::ptrdiff_t tasks = static_cast<std::ptrdiff_t>(lm_head_u8_math::TasksFor(1, N, K, dop));
    concurrency::ThreadPool::TrySimpleParallelFor(tp, tasks, [&](std::ptrdiff_t t) {
      const size_t p0 = static_cast<size_t>(panels * t / tasks);
      const size_t p1 = static_cast<size_t>(panels * (t + 1) / tasks);
      lm_head_u8_math::Panels(A, B, Y, N, K, dq, p0, p1);
    });
    lm_head_u8_math::Tails(A, B, Y, N, K, zp, scale);
    return Status::OK();
  }
};

ONNX_OPERATOR_KERNEL_EX(LmHeadU8, kTolviDomain, 1, kCpuExecutionProvider, KernelDefBuilder(), LmHeadU8);

}  // namespace contrib
}  // namespace onnxruntime
