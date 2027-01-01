// Copyright (c) 2026 Sitananda Prasad Josyula
// Licensed under the MIT License.

#include "core/optimizer/lm_head_u8_rewrite.h"

#include <array>
#include <new>
#include <string>
#include <utility>

#include "core/common/inlined_containers.h"
#include "core/common/safeint.h"
#include "core/framework/allocator.h"
#include "core/framework/ort_value.h"
#include "core/framework/tensor.h"
#include "core/framework/tensorprotoutils.h"
#include "core/graph/graph_utils.h"
#include "core/graph/node_attr_utils.h"
#include "core/optimizer/utils.h"
#include "core/platform/env.h"
#include "contrib_ops/cpu/lm_head_u8_math.h"

using ONNX_NAMESPACE::TensorProto;

namespace onnxruntime {
namespace {

constexpr std::align_val_t kAlignment{64};  // a cache line, as MLAS asks of stock's tensors

struct Panels {
  OrtValue value;          // empty: not made, leave the table's pairs alone
  NodeArg* arg = nullptr;  // set once the panels are an initializer of the graph
};

bool IsCpuOnnxNode(const Node& node, const char* op_type) {
  return node.OpType() == op_type && node.Domain() == kOnnxDomain &&
         node.GetExecutionProviderType() == kCpuExecutionProvider;
}

bool IsScalarOf(const TensorProto* constant, int32_t data_type) {
  return constant != nullptr && constant->data_type() == data_type && constant->dims_size() == 0;
}

bool HasZeroPoint(const Node& dq) {
  return dq.InputDefs().size() > 2 && dq.InputDefs()[2]->Exists();
}

// The DequantizeLinear that makes this node the end of a matching pair, or nullptr.
const Node* FindDequantizeLinear(const Graph& graph, const Node& matmul) {
  if (!IsCpuOnnxNode(matmul, "MatMul")) return nullptr;
  const Node* dq = graph_utils::GetInputNode(matmul, 1);
  if (dq == nullptr || !IsCpuOnnxNode(*dq, "DequantizeLinear")) return nullptr;
  // Both MatMul inputs: A, and the DequantizeLinear's output.
  if (!optimizer_utils::IsSupportedDataType(matmul, std::array<std::string, 1>{"tensor(float)"})) return nullptr;
  if (!optimizer_utils::CheckOutputEdges(graph, *dq, 1)) return nullptr;
  // Resolve writes the default, 0, into nodes that do not name it.
  const auto* block_size = graph_utils::GetNodeAttribute(*dq, "block_size");
  if (block_size != nullptr && block_size->i() != 0) return nullptr;

  // The table must be this graph's own, so that a table shared by two branches is not copied into each.
  const auto& inputs = dq->InputDefs();
  const TensorProto* table = graph.GetConstantInitializer(inputs[0]->Name(), false);
  if (table == nullptr || table->data_type() != TensorProto::UINT8 || table->dims_size() != 2 ||
      table->dims(0) < 1 || table->dims(1) < 1) {
    return nullptr;
  }
  if (!IsScalarOf(graph.GetConstantInitializer(inputs[1]->Name(), true), TensorProto::FLOAT)) return nullptr;
  if (HasZeroPoint(*dq) &&
      !IsScalarOf(graph.GetConstantInitializer(inputs[2]->Name(), true), TensorProto::UINT8)) {
    return nullptr;
  }
  return dq;
}

// The table as panels, or an empty value if it cannot be read or the panels do not fit in memory. An exception here
// would end a session that stock creates, so the panels' size and allocation are checked without one. One case is left:
// an external table is read by stock's loader, which throws when memory runs out.
OrtValue MakePanels(const Graph& graph, const std::string& table_name) {
  OrtValue table;
  if (!graph.GetOrtValueInitializer(table_name, table) &&
      !graph.LoadExternalInitializerAsOrtValue(table_name, table).IsOK() &&
      !utils::TensorProtoToOrtValue(Env::Default(), graph.ModelPath(), *graph.GetConstantInitializer(table_name, false),
                                    CPUAllocator::DefaultInstance(), table)
           .IsOK()) {
    return {};
  }
  const Tensor& tensor = table.Get<Tensor>();
  const size_t K = static_cast<size_t>(tensor.Shape()[0]);
  const size_t N = static_cast<size_t>(tensor.Shape()[1]);
  constexpr size_t kPanel = lm_head_u8_math::kPanel;
  size_t size = 0;
  // The product inside is at most K * N, which the table already holds.
  if (!SafeMultiply(K * ((N - 1) / kPanel + 1), kPanel, size)) return {};
  void* buffer = ::operator new(size, kAlignment, std::nothrow);
  if (buffer == nullptr) return {};
  lm_head_u8_math::PackPanels(tensor.Data<uint8_t>(), K, N, static_cast<uint8_t*>(buffer));

  OrtValue panels;
  panels.Init(new Tensor(DataTypeImpl::GetType<uint8_t>(), TensorShape({static_cast<int64_t>(size)}), buffer,
                         OrtMemoryInfo(CPU, OrtAllocatorType::OrtDeviceAllocator)),
              DataTypeImpl::GetType<Tensor>(), [buffer](void* t) {
                delete static_cast<Tensor*>(t);
                ::operator delete(buffer, kAlignment);
              });
  return panels;
}

}  // namespace

Status LmHeadU8Rewrite::ApplyImpl(Graph& graph, bool& modified, int graph_level, const logging::Logger& logger) const {
  // Match everything before the first edit: removing a node changes the edge counts that matching reads.
  InlinedVector<std::pair<Node*, Node*>> pairs;
  for (Node& node : graph.Nodes()) {
    ORT_RETURN_IF_ERROR(Recurse(node, modified, graph_level, logger));
    if (const Node* dq = FindDequantizeLinear(graph, node)) pairs.emplace_back(&node, graph.GetNode(dq->Index()));
  }

  InlinedHashMap<std::string, Panels> tables;  // pairs on one table share its panels
  for (const auto& [matmul, dq] : pairs) {
    const auto [it, added] = tables.try_emplace(dq->InputDefs()[0]->Name());
    if (added) it->second.value = MakePanels(graph, it->first);
  }

  NodeArg* zero = nullptr;
  for (const auto& [matmul, dq] : pairs) {
    const auto& dq_inputs = dq->MutableInputDefs();
    const std::string& table_name = dq_inputs[0]->Name();
    Panels& panels = tables[table_name];
    if (!panels.value.IsAllocated()) continue;
    if (panels.arg == nullptr) {
      const TensorProto proto = utils::TensorToTensorProto(
          panels.value.Get<Tensor>(), graph.GenerateNodeArgName(table_name + "_lm_head_u8"), true);
      // A small tensor is stored in the proto itself.
      panels.arg = &graph_utils::AddInitializerWithOrtValue(
          graph, proto, utils::HasExternalDataInMemory(proto) ? panels.value : OrtValue());
    }
    if (!HasZeroPoint(*dq) && zero == nullptr) {
      TensorProto proto;
      proto.set_name(graph.GenerateNodeArgName("lm_head_u8_zero_point"));
      proto.set_data_type(TensorProto::UINT8);
      proto.add_int32_data(0);
      zero = &graph_utils::AddInitializer(graph, proto);
    }

    NodeAttributes attributes;
    utils::SetNodeAttribute(
        utils::MakeAttribute("N", int64_t{graph.GetConstantInitializer(table_name, false)->dims(1)}), attributes);
    Node& lm_head = graph.AddNode(
        graph.GenerateNodeName(matmul->Name() + "/LmHeadU8"), "LmHeadU8", "",
        {matmul->MutableInputDefs()[0], panels.arg, dq_inputs[1], HasZeroPoint(*dq) ? dq_inputs[2] : zero},
        {matmul->MutableOutputDefs()[0]}, &attributes, kTolviDomain);
    lm_head.SetExecutionProviderType(kCpuExecutionProvider);

    const std::array<NodeIndex, 2> replaced{matmul->Index(), dq->Index()};
    for (const NodeIndex index : replaced) {
      graph_utils::RemoveNodeOutputEdges(graph, *graph.GetNode(index));
      graph.RemoveNode(index);
    }
    graph.NotifyNodeReplacement(replaced, lm_head.Index());
    modified = true;
  }
  return Status::OK();
}

}  // namespace onnxruntime
