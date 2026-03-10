/*
 * Licensed to the Apache Software Foundation (ASF) under one
 * or more contributor license agreements.  See the NOTICE file
 * distributed with this work for additional information
 * regarding copyright ownership.  The ASF licenses this file
 * to you under the Apache License, Version 2.0 (the
 * "License"); you may not use this file except in compliance
 * with the License.  You may obtain a copy of the License at
 *
 *   http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing,
 * software distributed under the License is distributed on an
 * "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY
 * KIND, either express or implied.  See the License for the
 * specific language governing permissions and limitations
 * under the License.
 */
#include <tvm/tir/op.h>

#include "../../../arith/pattern_match.h"
#include "../analysis.h"
#include "../error.h"
#include "../transform.h"
#include "../utils.h"

namespace tvm {
namespace s_tir {
using namespace tvm::tir;

namespace {

class AxisOutOfRangeError : public ScheduleError {
 public:
  explicit AxisOutOfRangeError(IRModule mod, Buffer buffer, int axis)
      : mod_(std::move(mod)), buffer_(std::move(buffer)), axis_(axis) {}

  ffi::String FastErrorString() const final {
    return "ScheduleError: The input `axis` is out of range. It is required to be in range "
           "[-(ndim + 1), ndim] where `ndim` is the number of dimensions of the write buffer";
  }

  ffi::String DetailRenderTemplate() const final {
    std::ostringstream os;
    int ndim = static_cast<int>(buffer_->shape.size());
    os << "The write buffer " << buffer_->name << " has " << ndim
       << " dimension(s), so `axis` is required to be in [" << -(ndim + 1) << ", " << ndim
       << "]. However, the input `axis` is " << axis_ << ", which is out of the expected range.";
    return os.str();
  }

  IRModule mod() const final { return mod_; }
  ffi::Array<ObjectRef> LocationsOfInterest() const final { return {}; }

  static int CheckAndUpdate(const IRModule& mod, const Buffer& buffer, int axis) {
    int ndim = static_cast<int>(buffer->shape.size());
    if (axis < -(ndim + 1) || axis > ndim) {
      throw AxisOutOfRangeError(mod, buffer, axis);
    }
    if (axis < 0) {
      axis += ndim + 1;
    }
    return axis;
  }

 private:
  IRModule mod_;
  Buffer buffer_;
  int axis_;
};

Buffer CreateExpandedBuffer(const BufferStore& store, int axis, const PrimExpr& extent) {
  Buffer buffer = store->buffer;
  ffi::Array<PrimExpr> shape = buffer->shape;
  shape.insert(shape.begin() + axis, extent);

  ObjectPtr<BufferNode> n = ffi::make_object<BufferNode>(*buffer.get());
  n->shape = shape;
  n->name = buffer->name + ".scan";
  n->data = buffer->data.copy_with_suffix(".scan");
  return Buffer(n);
}

// Replace uses of old buffer with new expanded scan buffer.
class ScanBufferReplacer : public StmtExprMutator {
 public:
  static std::pair<SBlock, ffi::Map<SBlock, SBlock>> RunOnSBlock(
      const SBlock& root_block, const For& loop, const SBlock& old_block, const SBlock& new_block,
      const Buffer& old_buf, const Buffer& new_buf, int new_axis) {
    ffi::Map<SBlock, SBlock> block_sref_reuse;
    auto replacer =
        ScanBufferReplacer(loop, old_block, new_block, old_buf, new_buf, new_axis, block_sref_reuse);
    auto new_root = Downcast<SBlock>(replacer(root_block));
    return {new_root, block_sref_reuse};
  }

 private:
  explicit ScanBufferReplacer(const For& loop, const SBlock& old_block, const SBlock& new_block,
                              const Buffer& old_buf, const Buffer& new_buf, int new_axis,
                              ffi::Map<SBlock, SBlock>& block_sref_reuse)
      : loop_(loop),
        old_block_(old_block),
        new_block_(new_block),
        old_buf_(old_buf),
        new_buf_(new_buf),
        new_axis_(new_axis),
        block_sref_reuse_(block_sref_reuse) {}

  Stmt VisitStmt_(const BufferStoreNode* op) override {
    auto op_ = Downcast<BufferStore>(StmtExprMutator::VisitStmt_(op));
    if (op_->buffer.same_as(old_buf_)) {
      auto* op_ptr = op_.CopyOnWrite();
      op_ptr->buffer = new_buf_;
      op_ptr->indices = GetUpdatedIndices(op_ptr->indices);
      return ffi::GetRef<Stmt>(op_ptr);
    }
    return op_;
  }

  PrimExpr VisitExpr_(const BufferLoadNode* op) final {
    auto op_ = Downcast<BufferLoad>(StmtExprMutator::VisitExpr_(op));
    if (op_->buffer.same_as(old_buf_)) {
      auto* op_ptr = op_.CopyOnWrite();
      op_ptr->buffer = new_buf_;
      op_ptr->indices = GetUpdatedIndices(op_ptr->indices);
      return ffi::GetRef<PrimExpr>(op_ptr);
    }
    return op_;
  }

  Stmt VisitStmt_(const SBlockRealizeNode* br_node) override {
    // Block to block replacement takes priority.
    if (br_node->block.same_as(old_block_)) {
      block_sref_reuse_.Set(old_block_, new_block_);
      return SBlockRealize(br_node->iter_values, br_node->predicate, new_block_);
    }

    // Compute index expression in the inserted scan axis.
    switch (ast_pos_) {
      case ASTPosition::kBeforeLoop:
        index_expr_ = loop_->min;
        break;
      case ASTPosition::kUnderLoop:
        // A simplified variant: use loop var directly as scan index.
        index_expr_ = loop_->loop_var;
        break;
      case ASTPosition::kAfterLoop:
        index_expr_ = loop_->min + loop_->extent - 1;
        break;
    }

    auto MutateRWRegion = [this](const BufferRegion& buffer_region) {
      if (buffer_region->buffer.same_as(old_buf_)) {
        auto region = buffer_region->region;
        region.insert(region.begin() + new_axis_, Range::FromMinExtent(index_expr_, 1));
        return BufferRegion(new_buf_, region);
      } else {
        return buffer_region;
      }
    };
    auto MutateMatchBuffer = [this](const MatchBufferRegion& match_buffer) {
      if (match_buffer->buffer.same_as(old_buf_)) {
        auto region = match_buffer->source->region;
        region.insert(region.begin() + new_axis_, Range::FromMinExtent(index_expr_, 1));
        return MatchBufferRegion(new_buf_, BufferRegion(new_buf_, region));
      } else {
        return match_buffer;
      }
    };

    auto br = ffi::GetRef<SBlockRealize>(br_node);
    auto block = br->block;
    ffi::Array<MatchBufferRegion> match_buffers = block->match_buffers.Map(MutateMatchBuffer);
    ffi::Array<BufferRegion> reads = block->reads.Map(MutateRWRegion);
    ffi::Array<BufferRegion> writes = block->writes.Map(MutateRWRegion);
    bool is_mutated = !reads.same_as(block->reads) || !writes.same_as(block->writes) ||
                      !match_buffers.same_as(block->match_buffers);
    if (!is_mutated) {
      return StmtMutator::VisitStmt_(br_node);
    }

    block = Downcast<SBlock>(StmtMutator::VisitStmt_(block.get()));
    {
      SBlockNode* n = block.CopyOnWrite();
      n->reads = std::move(reads);
      n->writes = std::move(writes);
      n->match_buffers = std::move(match_buffers);
    }
    br.CopyOnWrite()->block = block;
    block_sref_reuse_.Set(br_node->block, block);
    return br;
  }

  Stmt VisitStmt_(const SBlockNode* block_node) override {
    auto block = Downcast<SBlock>(StmtExprMutator::VisitStmt_(block_node));
    auto alloc_buffers = block_node->alloc_buffers;
    auto it = std::find(alloc_buffers.begin(), alloc_buffers.end(), old_buf_);
    if (it != alloc_buffers.end()) {
      alloc_buffers.erase(it);
      alloc_buffers.push_back(new_buf_);
      block.CopyOnWrite()->alloc_buffers = std::move(alloc_buffers);
      block_sref_reuse_.Set(ffi::GetRef<SBlock>(block_node), block);
    }
    return block;
  }

  Stmt VisitStmt_(const ForNode* for_node) override {
    bool is_target_loop = for_node->loop_var.same_as(loop_->loop_var);
    if (is_target_loop) {
      ast_pos_ = ASTPosition::kUnderLoop;
    }
    auto op_ = Downcast<For>(StmtExprMutator::VisitStmt_(for_node));
    if (is_target_loop) {
      ast_pos_ = ASTPosition::kAfterLoop;
    }
    return op_;
  }

  ffi::Array<PrimExpr> GetUpdatedIndices(ffi::Array<PrimExpr> indices) {
    indices.insert(indices.begin() + new_axis_, index_expr_);
    return indices;
  }

  enum class ASTPosition {
    kBeforeLoop,
    kUnderLoop,
    kAfterLoop,
  };

  const For& loop_;
  const SBlock &old_block_, &new_block_;
  const Buffer &old_buf_, &new_buf_;
  const int new_axis_;
  ffi::Map<SBlock, SBlock>& block_sref_reuse_;

  ASTPosition ast_pos_{ASTPosition::kBeforeLoop};
  PrimExpr index_expr_{};
};

class ScanBufferBlockCreator : public StmtExprMutator {
 public:
  static SBlock Create(const SBlock& block, const BufferStore& old_bufstore,
                       const BufferStore& new_bufstore, int axis) {
    ScanBufferBlockCreator replacer(old_bufstore, new_bufstore, axis);
    return Downcast<SBlock>(replacer(block));
  }

 private:
  ScanBufferBlockCreator(const BufferStore& old_bufstore, const BufferStore& new_bufstore, int axis)
      : old_bufstore_(old_bufstore), new_bufstore_(new_bufstore), axis_(axis) {}

  Stmt VisitStmt_(const BufferStoreNode* op) final {
    if (op == old_bufstore_.get()) {
      buffer_var_map_.Set(new_bufstore_->buffer->data, new_bufstore_->buffer);
      return StmtExprMutator::VisitStmt_(new_bufstore_.get());
    }
    buffer_var_map_.Set(op->buffer->data, op->buffer);
    return StmtExprMutator::VisitStmt_(op);
  }

  PrimExpr VisitExpr_(const BufferLoadNode* op) final {
    buffer_var_map_.Set(op->buffer->data, op->buffer);
    return StmtExprMutator::VisitExpr_(op);
  }

  Stmt VisitStmt_(const SBlockNode* block) override {
    SBlock mutated_block = Downcast<SBlock>(StmtMutator::VisitStmt_(block));
    SBlockNode* n = mutated_block.CopyOnWrite();
    n->init = std::nullopt;
    n->iter_vars.MutateByApply([](IterVar iv) {
      if (iv->iter_type == kCommReduce) {
        iv.CopyOnWrite()->iter_type = kOrdered;
      }
      return iv;
    });
    auto rw_regions = GetSBlockReadWriteRegion(mutated_block, buffer_var_map_);
    n->reads = std::move(rw_regions[0]);
    n->writes = std::move(rw_regions[1]);
    return WithAnnotation(n, tir::attr::tir_scan_buf_dim, Integer(axis_));
  }

  const BufferStore &old_bufstore_, new_bufstore_;
  int axis_;
  ffi::Map<Var, Buffer> buffer_var_map_;
};

// Replace all uses of `store->buffer[store->indices]` in store->value by a placeholder var.
std::function<PrimExpr(PrimExpr)> SubstBufferStoreLHS(const BufferStore& store) {
  Var placeholder_var("__scan_lhs_load", store->buffer->dtype);
  BufferLoad expected(store->buffer, store->indices);
  class LHSLoadReplacer : public StmtExprMutator {
   public:
    LHSLoadReplacer(BufferStore store, BufferLoad expected, Var placeholder)
        : store_(std::move(store)), expected_(std::move(expected)), placeholder_(std::move(placeholder)) {}

    PrimExpr Run(const PrimExpr& expr) { return this->VisitExpr(expr); }

   private:
    PrimExpr VisitExpr_(const BufferLoadNode* op) final {
      BufferLoad load = Downcast<BufferLoad>(StmtExprMutator::VisitExpr_(op));
      if (load->buffer.same_as(store_->buffer)) {
        TVM_FFI_ICHECK(arith::PConst<PrimExpr>(expected_).Match(load))
            << "Expected self-reduction load " << expected_ << ", but got " << load;
        return placeholder_;
      }
      return load;
    }

    BufferStore store_;
    BufferLoad expected_;
    Var placeholder_;
  };

  PrimExpr subst_expr = LHSLoadReplacer(store, expected, placeholder_var).Run(store->value);
  return [=](PrimExpr load) -> PrimExpr { return Substitute(subst_expr, {{placeholder_var, load}}); };
}

}  // namespace

void ReduceToScan(ScheduleState self, const StmtSRef& block_sref, const StmtSRef& loop_sref,
                  int write_buffer_index, int axis) {
  // 1) Check and match reduction block.
  StmtSRef scope_root = GetScopeRoot(self, block_sref, /*require_stage_pipeline=*/true);
  CheckReductionBlock(self, block_sref, scope_root);
  auto br = GetSBlockRealize(self, block_sref);
  auto [init_values, updates] = GetInitValuesAndUpdatesFromReductionBlock(self, br->block);
  TVM_FFI_ICHECK(0 <= write_buffer_index && write_buffer_index < static_cast<int>(updates.size()))
      << "Invalid write_buffer_index = " << write_buffer_index
      << "; expected 0 <= write_buffer_index < " << updates.size();
  PrimExpr init_value = init_values[write_buffer_index];
  BufferStore update = updates[write_buffer_index];
  axis = AxisOutOfRangeError::CheckAndUpdate(self->mod, update->buffer, axis);

  // Build a substituter for RHS self-load.
  auto rhs_creator = SubstBufferStoreLHS(update);

  // 2) Find the reduction iv bound to the target loop var.
  arith::Analyzer analyzer;
  std::vector<IterVar> reduce_ivs;
  {
    auto loop = TVM_SREF_TO_FOR(loop_sref);
    for (size_t i = 0; i < br->iter_values.size(); ++i) {
      auto iv = br->block->iter_vars[i];
      if (iv->iter_type == kCommReduce) {
        TVM_FFI_ICHECK(analyzer.CanProveEqual(br->iter_values[i], loop->loop_var))
            << "The reduction IterVar " << iv->var << " does not map to loop var " << loop->loop_var;
        reduce_ivs.push_back(iv);
      }
    }
  }
  TVM_FFI_ICHECK(reduce_ivs.size() == 1)
      << "ReduceToScan expects exactly one reduction IterVar mapped to the loop.";
  IterVar riv = reduce_ivs[0];

  // 3) Expand output buffer with scan axis and rewrite store.
  PrimExpr extent = riv->dom->extent;
  PrimExpr index = riv->var;
  Buffer new_buffer = CreateExpandedBuffer(update, axis, extent);

  ffi::Array<PrimExpr> lhs_indices = update->indices;
  ffi::Array<PrimExpr> rhs_indices = update->indices;
  lhs_indices.insert(lhs_indices.begin() + axis, index);
  rhs_indices.insert(rhs_indices.begin() + axis, index - 1);
  PrimExpr new_comb_lhs = Select(index > 0, BufferLoad(new_buffer, rhs_indices), init_value);
  PrimExpr new_store_rhs = analyzer.Simplify(rhs_creator(new_comb_lhs));
  BufferStore new_store(new_buffer, new_store_rhs, lhs_indices);

  // 4) Rebuild block and rewrite all uses in scope.
  SBlock new_block = ScanBufferBlockCreator::Create(br->block, update, new_store, axis);
  auto scope_block = ffi::GetRef<SBlock>(TVM_SREF_TO_SBLOCK(scope_root));
  auto [new_scope_block, block_sref_reuse] =
      ScanBufferReplacer::RunOnSBlock(scope_block, ffi::GetRef<For>(TVM_SREF_TO_FOR(loop_sref)),
                                      br->block, new_block, update->buffer, new_buffer, axis);

  self->Replace(scope_root, new_scope_block, block_sref_reuse);
  // NOTE: Conservatively keep this true. A stricter info refresh can be done in follow-up passes.
  self->block_info.at(scope_root).stage_pipeline = true;
}

}  // namespace s_tir
}  // namespace tvm
