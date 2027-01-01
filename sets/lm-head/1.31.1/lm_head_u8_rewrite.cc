// Copyright (c) 2026 Sitananda Prasad Josyula
// Licensed under the MIT License.

#include "core/optimizer/lm_head_u8_rewrite.h"

#include <array>
#include <new>
#include <string>
#include <utility>

#include "core/common/inlined_containers.h"
#include "core/framework/allocator.h"
#include "core/framework/ort_value.h"
#include "core/framework/tensor.h"
#include "core/framework/tensorprotoutils.h"
#include "core/graph/graph_utils.h"
#include "core/mlas/inc/mlas.h"
#include "core/optimizer/utils.h"
#include "core/platform/env.h"
#include "contrib_ops/cpu/lm_head_u8_math.h"

using ONNX_NAMESPACE::TensorProto;

namespace onnxruntime {
namespace {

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
// would end a session that stock creates, so the panels are allocated without one: this is the call CPUAllocator::Alloc
// makes on WebAssembly (allocator.cc:146-152, 170-173), which throws, in its nothrow form, and the allocator frees them. One case is
// left: an external table is read by stock's loader, which throws when memory runs out.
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
  void* buffer = ::operator new(K * N, std::align_val_t{MlasGetPreferredBufferAlignment()}, std::nothrow);
  if (buffer == nullptr) return {};
  lm_head_u8_math::PackPanels(tensor.Data<uint8_t>(), K, N, static_cast<uint8_t*>(buffer));

  OrtValue panels;
  Tensor::InitOrtValue(tensor.DataType(), tensor.Shape(), buffer, CPUAllocator::DefaultInstance(), panels);
  return panels;
}

// Whether this initializer must stay until Resolve, by Resolve's own rule for what is in use (graph.cc:5738-5764): it
// is a graph input or output, or a node reads it, itself or in a subgraph. A table of an old model that is also listed
// as an input counts, as Resolve has that entry to remove too. GetConsumerNodes is filled only at Resolve, so the nodes
// are asked.
bool IsUsed(const Graph& graph, const NodeArg* initializer) {
  if (graph.IsInputsIncludingInitializers(initializer) || graph.IsOutput(initializer)) return true;
  for (const Node& node : graph.Nodes()) {
    for (const NodeArg* def : node.InputDefs()) {
      if (def == initializer) return true;
    }
    for (const NodeArg* def : node.ImplicitInputDefs()) {
      if (def == initializer) return true;
    }
  }
  return false;
}

}  // namespace

Status LmHeadU8Rewrite::ApplyImpl(Graph& graph, bool& modified, int graph_level, const logging::Logger& logger) const {
  // Match everything before the first edit: removing a node changes the edge counts that matching reads.
  InlinedVector<NodeArg*> tables;
  InlinedHashMap<NodeArg*, InlinedVector<std::pair<Node*, Node*>>> pairs;  // by table: its pairs share its panels
  for (Node& node : graph.Nodes()) {
    ORT_RETURN_IF_ERROR(Recurse(node, modified, graph_level, logger));
    if (const Node* match = FindDequantizeLinear(graph, node)) {
      Node* dq = graph.GetNode(match->Index());
      NodeArg* table = dq->MutableInputDefs()[0];
      auto& of_table = pairs[table];
      if (of_table.empty()) tables.push_back(table);
      of_table.emplace_back(&node, dq);
    }
  }

  // One table at a time, the old one freed before the next one's panels are made: a WebAssembly heap never shrinks, so
  // the old tables and the panels must not all be alive at once.
  NodeArg* zero = nullptr;
  for (NodeArg* table : tables) {
    OrtValue panels = MakePanels(graph, table->Name());
    if (!panels.IsAllocated()) continue;  // the last point at which this table's pairs can be left as stock made them
    const TensorProto panels_proto = utils::TensorToTensorProto(
        panels.Get<Tensor>(), graph.GenerateNodeArgName(table->Name() + "_lm_head_u8"), true);
    // A small tensor is stored in the proto itself.
    NodeArg* panels_arg = &graph_utils::AddInitializerWithOrtValue(
        graph, panels_proto, utils::HasExternalDataInMemory(panels_proto) ? panels : OrtValue());

    for (const auto& [matmul, dq] : pairs[table]) {
      const auto& dq_inputs = dq->MutableInputDefs();
      if (!HasZeroPoint(*dq) && zero == nullptr) {
        TensorProto proto;
        proto.set_name(graph.GenerateNodeArgName("lm_head_u8_zero_point"));
        proto.set_data_type(TensorProto::UINT8);
        proto.add_int32_data(0);
        zero = &graph_utils::AddInitializer(graph, proto);
      }

      Node& lm_head = graph.AddNode(
          graph.GenerateNodeName(matmul->Name() + "/LmHeadU8"), "LmHeadU8", "",
          {matmul->MutableInputDefs()[0], panels_arg, dq_inputs[1], HasZeroPoint(*dq) ? dq_inputs[2] : zero},
          {matmul->MutableOutputDefs()[0]}, nullptr, kTolviDomain);
      lm_head.SetExecutionProviderType(kCpuExecutionProvider);

      const std::array<NodeIndex, 2> replaced{matmul->Index(), dq->Index()};
      for (const NodeIndex index : replaced) {
        graph_utils::RemoveNodeOutputEdges(graph, *graph.GetNode(index));
        graph.RemoveNode(index);
      }
      graph.NotifyNodeReplacement(replaced, lm_head.Index());
    }
    modified = true;

    if (!IsUsed(graph, table)) graph.RemoveInitializedTensor(table->Name());
  }
  return Status::OK();
}

}  // namespace onnxruntime
