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
#include <tvm/ffi/reflection/registry.h>
#include <atomic>
#include <algorithm>
#include <functional>
#include <optional>
#include <string>

#include "../../../support/utils.h"
#include "../utils.h"

namespace tvm {
namespace s_tir {
using namespace tvm::tir;

namespace {

bool SoftmaxRepairLogEnabled() {
  static const bool enabled = support::BoolEnvironmentVar("TVM_S_TIR_SOFTMAX_REPAIR_LOG");
  return enabled;
}

void SoftmaxRepairLog(const std::string& stage, const std::string& msg) {
  if (SoftmaxRepairLogEnabled()) {
    LOG(INFO) << "[s_tir][softmax_repair][" << stage << "] " << msg;
  }
}

int64_t NextRepairRewriteId() {
  static std::atomic<int64_t> counter{0};
  return ++counter;
}

ffi::Array<BufferRegion> EnsureReadsCoverBufferLoads(ffi::Array<BufferRegion> reads, const Stmt& body) {
  std::unordered_set<Buffer, ObjectPtrHash, ObjectPtrEqual> seen;
  for (const BufferRegion& region : reads) {
    seen.insert(region->buffer);
  }
  PostOrderVisit(body, [&](const ObjectRef& obj) {
    if (const auto* load = obj.as<BufferLoadNode>()) {
      Buffer buffer = load->buffer;
      if (seen.count(buffer)) {
        return;
      }
      ffi::Array<Range> full_region;
      full_region.reserve(buffer->shape.size());
      for (const PrimExpr& dim : buffer->shape) {
        full_region.push_back(Range::FromMinExtent(0, dim));
      }
      reads.push_back(BufferRegion(buffer, full_region));
      seen.insert(buffer);
    }
  });
  return reads;
}

}  // namespace

/*!
 * \brief A helper class to create a new scope that contains decomposed init body
 * and replaced old reduction block.
 */
class DecomposeReductionBlockReplacer : public StmtMutator {
 public:
  /*!
   * \brief The open interface to users to call the helper class
   * \param old_scope_root The original block scope before decomposition
   * \param target_loop The loop we insert the decomposed init body before
   * \param decompose_body The decomposed init body
   * \param old_reduction_block The reduction block we want to decompose
   * \return The new block scope and the updated reduction block
   */
  static std::pair<SBlock, SBlock> Replace(SBlock old_scope_root, For target_loop,
                                           Stmt decomposed_body, SBlock old_reduction_block) {
    DecomposeReductionBlockReplacer replacer(std::move(target_loop), std::move(decomposed_body),
                                             std::move(old_reduction_block));
    return std::make_pair(Downcast<SBlock>(replacer(std::move(old_scope_root))),
                          replacer.new_reduction_block_);
  }

 private:
  explicit DecomposeReductionBlockReplacer(For target_loop, Stmt decomposed_body,
                                           SBlock old_reduction_block)
      : target_loop_(std::move(target_loop)),
        decomposed_body_(std::move(decomposed_body)),
        old_reduction_block_(std::move(old_reduction_block)) {}

  Stmt VisitStmt_(const ForNode* loop) final {
    Stmt mutated_stmt = StmtMutator::VisitStmt_(loop);
    if (loop == target_loop_.get()) {
      return SeqStmt({decomposed_body_, mutated_stmt});
    } else {
      return mutated_stmt;
    }
  }

  Stmt VisitStmt_(const SBlockNode* block) final {
    if (block == old_reduction_block_.get()) {
      ObjectPtr<SBlockNode> p_new_block = CopyOnWrite(block);
      p_new_block->name_hint = p_new_block->name_hint + "_update";
      p_new_block->init = std::nullopt;
      // Add write regions back to read regions in update block.
      ffi::Array<BufferRegion> new_reads;
      std::unordered_set<const BufferNode*> read_bufs;
      for (const BufferRegion& read_access : block->reads) {
        read_bufs.insert(read_access->buffer.get());
      }
      for (const BufferRegion& write_access : block->writes) {
        if (read_bufs.find(write_access->buffer.get()) == read_bufs.end()) {
          new_reads.push_back(write_access);
        }
      }
      for (const BufferRegion& read_access : block->reads) {
        new_reads.push_back(read_access);
      }
      p_new_block->reads = new_reads;
      new_reduction_block_ = SBlock(p_new_block);
      return new_reduction_block_;
    } else {
      return StmtMutator::VisitStmt_(block);
    }
  }

  Stmt VisitStmt_(const SeqStmtNode* seq) final {
    ffi::Array<Stmt> new_stmts;
    new_stmts.reserve(seq->seq.size());
    for (const Stmt& old_stmt : seq->seq) {
      new_stmts.push_back(VisitStmt(old_stmt));
    }
    return SeqStmt::Flatten(new_stmts);
  }

 private:
  For target_loop_;
  Stmt decomposed_body_;
  SBlock old_reduction_block_;
  SBlock new_reduction_block_;
};

class LoopHeightError : public ScheduleError {
 public:
  static void CheckLoopHigherThanReduceLoops(const IRModule& mod, const SBlockNode* block,
                                             const SBlockRealizeNode* realize,
                                             const ffi::Array<StmtSRef>& loops,
                                             const StmtSRef& loop_sref) {
    for (int i = 0, n = block->iter_vars.size(); i < n; ++i) {
      // For each block var of type kCommReduce, check its binding
      const IterVar& iter_var = block->iter_vars[i];
      const PrimExpr& binding = realize->iter_values[i];
      if (iter_var->iter_type != IterVarType::kCommReduce) {
        continue;
      }
      for (const StmtSRef& higher_loop : loops) {
        // Only check loops not lower than the target loop
        if (higher_loop.same_as(loop_sref)) {
          break;
        }
        // loop_var of a higher loop shouldn't contain loop var
        const Var& loop_var = higher_loop->StmtAs<ForNode>()->loop_var;
        if (UsesVar(binding, [v = loop_var.get()](const VarNode* var) { return var == v; })) {
          const ForNode* loop = TVM_SREF_TO_FOR(loop_sref);
          throw LoopHeightError(mod, ffi::GetRef<For>(loop), ffi::GetRef<SBlock>(block));
        }
      }
    }
  }

  explicit LoopHeightError(IRModule mod, For loop, SBlock block)
      : mod_(std::move(mod)), loop_(std::move(loop)), block_(std::move(block)) {}

  ffi::String FastErrorString() const final {
    return "ScheduleError: decompose_reduction expect the loop to be higher than all the loops "
           "related to reduce block var";
  }

  ffi::String DetailRenderTemplate() const final {
    std::ostringstream os;
    os << "ScheduleError: decompose_reduction expect the loop {0} to be higher than all the loops "
          "related to reduce block var of block {1}";
    return os.str();
  }

  IRModule mod() const final { return mod_; }
  ffi::Array<ObjectRef> LocationsOfInterest() const final { return {loop_, block_}; }

  IRModule mod_;
  For loop_;
  SBlock block_;
};

PrimExpr RemakePredicate(PrimExpr pred, const std::unordered_set<const VarNode*>& discarded_loops) {
  if (is_one(pred)) return Bool(true);
  PrimExpr new_pred = Bool(true);
  auto f = [&](const VarNode* var) { return discarded_loops.count(var); };
  arith::PVar<PrimExpr> lhs, rhs, rest;
  for (;;) {
    if ((rest && (lhs < rhs)).Match(pred)) {
      if (!UsesVar(lhs.Eval(), f)) new_pred = new_pred && (lhs.Eval() < rhs.Eval());
      pred = rest.Eval();
    } else if ((lhs < rhs).Match(pred)) {
      if (!UsesVar(lhs.Eval(), f)) new_pred = new_pred && (lhs.Eval() < rhs.Eval());
      break;
    } else {
      TVM_FFI_ICHECK(false) << "Unexpected predicate for reduction block";
    }
  }
  return new_pred;
}

StmtSRef DecomposeReduction(ScheduleState self, const StmtSRef& block_sref,
                            const StmtSRef& loop_sref) {
  /*!
   *  Check
   *    - block is a reduction block
   *    - loop is not lower than all the loops related to reduce block var
   *  Mutate
   *    - generate loops related to data par block vars
   *    - generate corresponding init block and update block
   */
  // Condition Checks and Information Collection
  const SBlockNode* block = TVM_SREF_TO_SBLOCK(block_sref);
  const ForNode* loop = TVM_SREF_TO_FOR(loop_sref);
  // Get the outer loops from high to low
  ffi::Array<StmtSRef> loops = GetLoops(block_sref);
  const SBlockRealizeNode* realize = GetSBlockRealize(self, block_sref).get();
  StmtSRef scope_root_sref = GetScopeRoot(self, block_sref,
                                          /*require_stage_pipeline=*/false);
  if (self->enable_check) {
    // Cond 0. Check loop_sref is an ancestor of block_sref
    if (std::find(loops.begin(), loops.end(), loop_sref) == loops.end()) {
      throw LoopPositionError(self->mod, ffi::GetRef<For>(loop), ffi::GetRef<SBlock>(block),
                              "decompose_reduction");
    }
    // Cond 1. Check block is reduction
    CheckReductionBlock(self, block_sref, scope_root_sref);
    // Cond 2. Check 'loop' is higher than all the loops related to block var of type reduction
    LoopHeightError::CheckLoopHigherThanReduceLoops(self->mod, block, realize, loops, loop_sref);
  }
  // IR Manipulation
  ObjectPtr<SBlockNode> init_block = ffi::make_object<SBlockNode>();
  ObjectPtr<SBlockRealizeNode> init_realize = ffi::make_object<SBlockRealizeNode>();
  init_block->name_hint = block->name_hint + "_init";
  init_block->annotations = block->annotations;
  init_realize->iter_values = {};
  init_realize->block = SBlock(init_block);
  // Step 1. Create new block vars and their bindings
  // Maps an old block var to the new corresponding block var
  std::unordered_map<Var, Var> block_var_map;
  block_var_map.reserve(block->iter_vars.size());
  for (int i = 0, n = block->iter_vars.size(); i < n; ++i) {
    const IterVar& iter_var = block->iter_vars[i];
    const PrimExpr& binding = realize->iter_values[i];
    // Only process data parallel block vars
    if (iter_var->iter_type != IterVarType::kDataPar) {
      continue;
    }
    // Create a new block var
    IterVar new_iter_var(/*dom=*/iter_var->dom,
                         /*var=*/iter_var->var.copy_with_suffix(""),
                         /*iter_type=*/iter_var->iter_type,
                         /*thread_tag=*/iter_var->thread_tag);
    // Add a block var and its binding
    init_block->iter_vars.push_back(new_iter_var);
    init_realize->iter_values.push_back(binding);
    // Add a mapping from old block vars to new block vars
    block_var_map[iter_var->var] = new_iter_var->var;
  }
  // Step 2. After copying block vars, substitute them in init block
  init_block->body = Substitute(block->init.value(), block_var_map);
  for (const BufferRegion& write : block->writes) {
    init_block->writes.push_back(
        BufferRegion(write->buffer, Substitute(write->region, block_var_map)));
  }
  // Step 3. Scan loops not higher than the specified loop above the reduction block.
  //         If the loop is used in the init block binding, then it is chosen.
  //         Otherwise, it is discarded.
  std::unordered_set<const VarNode*> discarded_loops;
  std::vector<int> chosen_loops;
  for (int i = static_cast<int>(loops.size()) - 1; i >= 0; --i) {
    const VarNode* loop_var = loops[i]->StmtAs<ForNode>()->loop_var.get();
    bool discarded = true;
    for (const PrimExpr& expr : init_realize->iter_values) {
      if (!UsesVar(expr, [v = loop_var](const VarNode* var) { return var == v; })) {
        continue;
      }
      // The loop is related to init block bindings;
      chosen_loops.push_back(i);
      discarded = false;
      break;
    }
    if (discarded) discarded_loops.insert(loop_var);
    // Only scan loops not higher than the given loop
    if (loops[i].same_as(loop_sref)) {
      break;
    }
  }
  // Step 4. After scanning loops, make a new predicate in the init block realize
  //         We discard predicate that is related to discarded loops
  init_realize->predicate = RemakePredicate(realize->predicate, discarded_loops);
  // Step 5. Create new loops above init block
  std::unordered_map<Var, Var> loop_var_map;
  Stmt body = SBlockRealize(init_realize);
  for (int i : chosen_loops) {
    For old_loop = ffi::GetRef<For>(TVM_SREF_TO_FOR(loops[i]));
    // Create a new equivalent to the chosen loop
    Var old_loop_var = old_loop->loop_var;
    Var new_loop_var = old_loop_var.copy_with_suffix("_init");
    loop_var_map[old_loop_var] = new_loop_var;
    ffi::Optional<IterVar> opt_thread_binding = old_loop->thread_binding;
    if (opt_thread_binding) {
      auto thread_binding = opt_thread_binding.value();
      auto new_var = thread_binding->var.copy_with_suffix("");
      thread_binding.CopyOnWrite()->var = new_var;
      opt_thread_binding = thread_binding;
    }
    auto new_loop = old_loop.CopyOnWrite();
    new_loop->loop_var = new_loop_var;
    new_loop->thread_binding = opt_thread_binding;
    new_loop->body = body;
    body = ffi::GetRef<For>(new_loop);
  }
  body = Substitute(body, loop_var_map);
  // Step 6. Mutate IR
  const SBlockNode* old_scope_root = TVM_SREF_TO_SBLOCK(scope_root_sref);
  auto [new_scope_root, new_reduction_block] = DecomposeReductionBlockReplacer::Replace(
      ffi::GetRef<SBlock>(old_scope_root), ffi::GetRef<For>(loop), body,
      ffi::GetRef<SBlock>(block));
  self->Replace(scope_root_sref, new_scope_root,
                {{ffi::GetRef<SBlock>(old_scope_root), new_scope_root},
                 {ffi::GetRef<SBlock>(block), new_reduction_block}});
  self->UpdateScopeSBlockInfo(new_scope_root);
  return self->stmt2ref.at(init_block.get());
}

/******** Commutative Reducer ********/

/*!
 * \brief A structure used for registering new commutative reducers, and store all the registered
 * reducers. The reducers are preserved in a list, in the form of "reducer-getter function". When
 * invoking a reducer-getter function with a specific datatype, the reducer-getter will return the
 * CommReducer of the corresponding reduction pattern and the specific datatype
 */
struct ReducerRegistry {
  ReducerRegistry()
      : reducer_getters{
            CreateReducerGetter(
                /*n_buffers=*/1,
                [](const ffi::Array<Var>& x, const ffi::Array<Var>& y) {
                  return ffi::Array<PrimExpr>{x[0] + y[0]};
                },
                [](const ffi::Array<PrimExpr>& values) {
                  return ffi::Array<PrimExpr>{make_const(values[0]->dtype, 0)};
                }),
            CreateReducerGetter(
                /*n_buffers=*/1,
                [](const ffi::Array<Var>& x, const ffi::Array<Var>& y) {
                  return ffi::Array<PrimExpr>{x[0] * y[0]};
                },
                [](const ffi::Array<PrimExpr>& values) {
                  return ffi::Array<PrimExpr>{make_const(values[0]->dtype, 1)};
                }),
            CreateReducerGetter(
                /*n_buffers=*/1,
                [](const ffi::Array<Var>& x, const ffi::Array<Var>& y) {
                  return ffi::Array<PrimExpr>{min(x[0], y[0])};
                },
                [](const ffi::Array<PrimExpr>& values) {
                  return ffi::Array<PrimExpr>{max_value(values[0]->dtype)};
                }),
            CreateReducerGetter(
                /*n_buffers=*/1,
                [](const ffi::Array<Var>& x, const ffi::Array<Var>& y) {
                  return ffi::Array<PrimExpr>{max(x[0], y[0])};
                },
                [](const ffi::Array<PrimExpr>& values) {
                  return ffi::Array<PrimExpr>{min_value(values[0]->dtype)};
                }),
            CreateReducerGetter(
                /*n_buffers=*/2,
                [](const ffi::Array<Var>& x, const ffi::Array<Var>& y) {
                  return ffi::Array<PrimExpr>{x[0] + y[0], x[1] + y[1]};
                },
                [](const ffi::Array<PrimExpr>& values) {
                  return ffi::Array<PrimExpr>{make_const(values[0]->dtype, 0),
                                              make_const(values[1]->dtype, 0)};
                }),
            CreateReducerGetter(
                /*n_buffers=*/2,
                [](const ffi::Array<Var>& x, const ffi::Array<Var>& y) {
                  PrimExpr idx = Select(x[1] >= y[1], x[0], y[0]);
                  PrimExpr val = Select(x[1] >= y[1], x[1], y[1]);
                  return ffi::Array<PrimExpr>{idx, val};
                },
                [](const ffi::Array<PrimExpr>& values) {
                  return ffi::Array<PrimExpr>{make_const(values[0]->dtype, -1),
                                              min_value(values[1]->dtype)};
                }),
            CreateReducerGetter(
                /*n_buffers=*/2,
                [](const ffi::Array<Var>& x, const ffi::Array<Var>& y) {
                  PrimExpr idx =
                      Select(Or(greater(x[1], y[1]), And(equal(x[1], y[1]), less(x[0], y[0]))),
                             x[0], y[0]);
                  PrimExpr val = Select(greater(x[1], y[1]), x[1], y[1]);
                  return ffi::Array<PrimExpr>{idx, val};
                },
                [](const ffi::Array<PrimExpr>& values) {
                  return ffi::Array<PrimExpr>{make_const(values[0]->dtype, -1),
                                              min_value(values[1]->dtype)};
                }),
            CreateReducerGetter(
                /*n_buffers=*/2,
                [](const ffi::Array<Var>& x, const ffi::Array<Var>& y) {
                  PrimExpr idx = Select(x[1] <= y[1], x[0], y[0]);
                  PrimExpr val = Select(x[1] <= y[1], x[1], y[1]);
                  return ffi::Array<PrimExpr>{idx, val};
                },
                [](const ffi::Array<PrimExpr>& values) {
                  return ffi::Array<PrimExpr>{make_const(values[0]->dtype, -1),
                                              max_value(values[1]->dtype)};
                }),
            CreateReducerGetter(
                /*n_buffers=*/2,
                [](const ffi::Array<Var>& x, const ffi::Array<Var>& y) {
                  PrimExpr idx = Select(
                      Or(less(x[1], y[1]), And(equal(x[1], y[1]), less(x[0], y[0]))), x[0], y[0]);
                  PrimExpr val = Select(less(x[1], y[1]), x[1], y[1]);
                  return ffi::Array<PrimExpr>{idx, val};
                },
                [](const ffi::Array<PrimExpr>& values) {
                  return ffi::Array<PrimExpr>{make_const(values[0]->dtype, -1),
                                              max_value(values[1]->dtype)};
                })} {}

  static void RegisterReducer(
      int n_buffers,
      ffi::TypedFunction<ffi::Array<PrimExpr>(ffi::Array<Var>, ffi::Array<Var>)> combiner_getter,
      ffi::TypedFunction<ffi::Array<PrimExpr>(ffi::Array<PrimExpr>)> identity_getter) {
    ReducerRegistry::Global()->reducer_getters.push_back(ReducerRegistry::CreateReducerGetter(
        n_buffers, std::move(combiner_getter), std::move(identity_getter)));
  }

  static ffi::TypedFunction<ffi::Optional<CommReducer>(ffi::Array<PrimExpr>)> CreateReducerGetter(
      int n_buffers,
      ffi::TypedFunction<ffi::Array<PrimExpr>(ffi::Array<Var>, ffi::Array<Var>)> combiner_getter,
      ffi::TypedFunction<ffi::Array<PrimExpr>(ffi::Array<PrimExpr>)> identity_getter) {
    return [n_buffers,                                     //
            combiner_getter = std::move(combiner_getter),  //
            identity_getter = std::move(identity_getter)   //
    ](ffi::Array<PrimExpr> values) -> ffi::Optional<CommReducer> {
      if (static_cast<int>(values.size()) != n_buffers) {
        return std::nullopt;
      }
      ffi::Array<Var> lhs;
      ffi::Array<Var> rhs;
      for (int i = 0; i < n_buffers; ++i) {
        lhs.push_back(Var("x" + std::to_string(i), values[i]->dtype));
        rhs.push_back(Var("y" + std::to_string(i), values[i]->dtype));
      }
      return CommReducer(lhs, rhs, combiner_getter(lhs, rhs), identity_getter(values));
    };
  }

  static ReducerRegistry* Global() {
    static ReducerRegistry instance;
    return &instance;
  }

  std::vector<ffi::TypedFunction<ffi::Optional<CommReducer>(ffi::Array<PrimExpr>)>> reducer_getters;
};

std::vector<ffi::TypedFunction<ffi::Optional<CommReducer>(ffi::Array<PrimExpr>)>>
GetReducerGetters() {
  return ReducerRegistry::Global()->reducer_getters;
}

class NotSerialLoopKindError : public ScheduleError {
 public:
  explicit NotSerialLoopKindError(IRModule mod, For loop)
      : mod_(std::move(mod)), loop_(std::move(loop)) {}

  ffi::String FastErrorString() const final {
    return "ScheduleError: The input loop of rfactor is required to be `kSerial`";
  }

  ffi::String DetailRenderTemplate() const final {
    ffi::String str_kind = ForKind2String(loop_->kind);
    std::ostringstream os;
    os << "ScheduleError: The input loop {0} of rfactor is required to be `Serial`. However, the "
          "kind of {0} is `"
       << str_kind << "`";
    return os.str();
  }

  IRModule mod() const final { return mod_; }
  ffi::Array<ObjectRef> LocationsOfInterest() const final { return {loop_}; }

  IRModule mod_;
  For loop_;
};

class FactorAxisOutOfRangeError : public ScheduleError {
 public:
  explicit FactorAxisOutOfRangeError(IRModule mod, Buffer buffer, int factor_axis)
      : mod_(std::move(mod)), buffer_(std::move(buffer)), factor_axis_(factor_axis) {}

  ffi::String FastErrorString() const final {
    return "ScheduleError: The input `factor_axis` is out of range. It is required to be in range "
           "[-(ndim + 1), ndim] where `ndim` is the number of dimensions of the write buffer";
  }

  ffi::String DetailRenderTemplate() const final {
    std::ostringstream os;
    int ndim = static_cast<int>(buffer_->shape.size());
    os << "The write buffer " << buffer_->name << " has " << ndim
       << " dimension(s), so `factor_axis` is required to be in [" << -(ndim + 1) << ", " << ndim
       << "] for rfactor. However, the input `factor_axis` is " << factor_axis_
       << ", which is out of the expected range";
    return os.str();
  }

  IRModule mod() const final { return mod_; }
  ffi::Array<ObjectRef> LocationsOfInterest() const final { return {}; }

  static int CheckAndUpdate(const IRModule& mod, const Buffer& buffer, int factor_axis) {
    int ndim = static_cast<int>(buffer->shape.size());
    if (factor_axis < -(ndim + 1) || factor_axis > ndim) {
      throw FactorAxisOutOfRangeError(mod, buffer, factor_axis);
    }
    // If factor_axis is negative, convert it to a non-negative one.
    if (factor_axis < 0) {
      factor_axis += ndim + 1;
    }
    return factor_axis;
  }

  IRModule mod_;
  Buffer buffer_;
  int factor_axis_;
};

class LoopPropertyError : public ScheduleError {
 public:
  enum ErrorType {
    kDataParIterTouchRFactorLoop = 0,
    kLoopTouchedByBothKindsOfBlockIters = 1,
    kNotFirstChildBlockOfOutermostLoop = 2,
    kUnboundLoopUnderReductionLoop = 3
  };

  explicit LoopPropertyError(IRModule mod, For loop, ErrorType error_type)
      : mod_(std::move(mod)), loop_(std::move(loop)), error_type_(error_type) {}

  ffi::String FastErrorString() const final {
    switch (error_type_) {
      case kDataParIterTouchRFactorLoop:
        return "ScheduleError: The loop to be applied rfactor is required not to be touched by any "
               "data parallel block iter of the block";
      case kLoopTouchedByBothKindsOfBlockIters:
        return "ScheduleError: The loops outside of the reduction block are required not to be "
               "touched by both data parallel block iters and reduction block iters";
      case kNotFirstChildBlockOfOutermostLoop:
        return "ScheduleError: The reduction block should be the first child block of the "
               "outermost loop outside of it";
      case kUnboundLoopUnderReductionLoop:
        return "ScheduleError: A loop who has extent greater than one and is not bound to any "
               "block iter should not appear under a reduction loop";
    }
    TVM_FFI_ICHECK(false) << "Unreachable";
    throw;
  }

  ffi::String DetailRenderTemplate() const final {
    switch (error_type_) {
      case kDataParIterTouchRFactorLoop:
        return "The loop to be applied rfactor is {0}, which is required not to be touched by any "
               "data parallel block iter of the block below. However, some of the block's data "
               "parallel block iters touch this loop";
      case kLoopTouchedByBothKindsOfBlockIters:
        return "It is not allowed that the loop {0} is touched by both some data parallel block "
               "iters and some reduction block iters";
      case kNotFirstChildBlockOfOutermostLoop:
        return "The first child block of the outermost loop {0} is not the reduction block.";
      case kUnboundLoopUnderReductionLoop:
        return "The loop {0} has extent greater than one, and is not bound to any block iter. "
               "Therefore it shouldn't appear under a reduction loop";
    }
    TVM_FFI_ICHECK(false) << "Unreachable";
    throw;
  }

  IRModule mod() const final { return mod_; }
  ffi::Array<ObjectRef> LocationsOfInterest() const final { return {loop_}; }

  static void CheckLoopProperty(const ScheduleState& self, const ffi::Array<For>& loops,
                                const ForNode* rf_loop, const SBlock& block,
                                const std::unordered_set<const VarNode*>& data_par_loop_vars,
                                const std::unordered_set<const VarNode*>& reduce_loop_vars) {
    ffi::Array<SBlockRealize> children_of_outermost_loop =
        GetChildBlockRealizeOnSRefTree(self->stmt2ref.at(loops[0].get()));
    if (!children_of_outermost_loop[0]->block.same_as(block)) {
      throw LoopPropertyError(self->mod, loops[0], kNotFirstChildBlockOfOutermostLoop);
    }

    bool meet_reduction_loop = false;
    for (const For& loop : loops) {
      bool data_par_touched = data_par_loop_vars.count(loop->loop_var.get());
      bool reduction_touched = reduce_loop_vars.count(loop->loop_var.get());

      if (data_par_touched && reduction_touched) {
        throw LoopPropertyError(self->mod, loop, kLoopTouchedByBothKindsOfBlockIters);
      } else if (data_par_touched) {
        if (loop.get() == rf_loop) {
          throw LoopPropertyError(self->mod, loop, kDataParIterTouchRFactorLoop);
        }
        continue;
      } else if (reduction_touched) {
        if (!meet_reduction_loop) {
          CheckGetSingleChildBlockRealizeOnSRefTree(self, self->stmt2ref.at(loop.get()));
          meet_reduction_loop = true;
        }
        continue;
      } else if (meet_reduction_loop && !is_one(loop->extent)) {
        throw LoopPropertyError(self->mod, loop, kUnboundLoopUnderReductionLoop);
      }
    }
  }

  IRModule mod_;
  For loop_;
  ErrorType error_type_;
};

/*!
 * \brief For each loop in the given array of loop, associate its loop var with the loop itself
 * using a mapping
 * \param loops The loops to be analyzed
 * \return A mapping from loops to their corresponding loop vars
 */
std::unordered_map<const VarNode*, For> GetLoopVar2LoopMap(const ffi::Array<For>& loops) {
  std::unordered_map<const VarNode*, For> loop_vars2loop;
  loop_vars2loop.reserve(loops.size());
  for (const For& loop : loops) {
    loop_vars2loop[loop->loop_var.get()] = loop;
  }
  return loop_vars2loop;
}

/*!
 * \brief Create the intermediate rfactor buffers, which the rfactor block writes to and the
 * write-back block reads from
 * \param buf_stores The BufferStores of the original block, where the rfactor buffers will be
 * created from
 * \param factor_axis The `factor_axis` parameter of rfactor
 * \param rf_loop The rfactor loop
 * \return The new created intermediate rfactor buffer
 */
ffi::Array<Buffer> CreateRFactorBuffers(const ffi::Array<BufferStore>& buf_stores, int factor_axis,
                                        const ForNode* rf_loop) {
  ffi::Array<Buffer> rf_buffers;
  rf_buffers.reserve(buf_stores.size());
  for (const BufferStore& buf_store : buf_stores) {
    Buffer buffer = buf_store->buffer;
    ffi::Array<PrimExpr> rf_shape = buffer->shape;
    rf_shape.insert(rf_shape.begin() + factor_axis, rf_loop->extent);

    ObjectPtr<BufferNode> n = ffi::make_object<BufferNode>(*buffer.get());
    n->shape = rf_shape;
    n->name = buffer->name + ".rf";
    n->data = buffer->data.copy_with_suffix(".rf");
    rf_buffers.push_back(Buffer(n));
  }
  return rf_buffers;
}

/*!
 * \brief The base class of the rfactor/write-back block creator, which creates the blocks in four
 * steps:
 * 1) Create the new block iters and the their iter bindings
 * 2) Create the body and init of the new block
 * 3) Create the read/write regions of the new block
 * 4) Create the new block and the new block-realize
 */
class BaseBlockCreator {
 public:
  explicit BaseBlockCreator(SBlockRealize old_block_realize, For rf_loop,
                            ffi::Array<BufferStore> old_reduction_updates, CommReducer reducer,
                            ffi::Array<Buffer> rf_buffers, bool is_rf_block)
      : old_block_realize_(std::move(old_block_realize)),
        rf_loop_(std::move(rf_loop)),
        old_reduction_updates_(std::move(old_reduction_updates)),
        reducer_(std::move(reducer)),
        rf_buffers_(std::move(rf_buffers)),
        n_buffers_(static_cast<int>(rf_buffers_.size())),
        is_rf_block_(is_rf_block) {
    n_block_iters_ = static_cast<int>(old_block_realize_->iter_values.size());
    update_buffers_.reserve(n_buffers_);
    update_indices_.reserve(n_buffers_);
    update_lhs_.reserve(n_buffers_);
    update_rhs_.reserve(n_buffers_);
  }

  void CreateBlock() {
    CreateAdditionalIter();
    for (int i = 0; i < n_block_iters_; ++i) {
      CreateNormalIters(i);
    }
    bool has_reduce_iter = false;
    for (const IterVar& iter_var : iter_vars_) {
      if (iter_var->iter_type == IterVarType::kCommReduce) {
        has_reduce_iter = true;
        break;
      }
    }

    // The pre-processing finds out the buffers written in the block, the indices of the buffer
    // accesses, and the reduction LHS and RHS of the stored values.
    PreProcess();
    Stmt block_body = Substitute(CreateBlockBody(has_reduce_iter), var_map_);
    ffi::Optional<Stmt> block_init = CreateBlockInit(has_reduce_iter);
    if (block_init.defined()) {
      block_init = Substitute(block_init.value(), var_map_);
    }
    CreateReadWriteRegions();

    ffi::String new_block_name = old_block_realize_->block->name_hint;
    PrimExpr predicate = const_true();
    if (is_rf_block_) {
      new_block_name = new_block_name + "_rf";
      predicate = old_block_realize_->predicate;
    }
    new_block_ = SBlock(
        /*iter_vars=*/iter_vars_,
        /*reads=*/read_regions_,
        /*writes=*/write_regions_,
        /*name_hint=*/new_block_name,
        /*body=*/std::move(block_body),
        /*init=*/std::move(block_init),
        /*alloc_buffers=*/{},
        /*match_buffers=*/{},
        /*annotations=*/old_block_realize_->block->annotations);
    new_block_realize_ = SBlockRealize(iter_values_, predicate, new_block_);
  }

 private:
  virtual void CreateAdditionalIter() = 0;
  virtual void CreateNormalIters(int idx) = 0;
  virtual void PreProcess() = 0;
  virtual void CreateReadWriteRegions() = 0;

  Stmt CreateBlockBody(bool has_reduce_iter) {
    ffi::Array<Stmt> buf_stores;
    buf_stores.reserve(n_buffers_);

    // Case 1. If the block has no reduction iterator, we just store the RHS values into the
    // buffers.
    if (!has_reduce_iter) {
      for (int i = 0; i < n_buffers_; ++i) {
        buf_stores.push_back(BufferStore(update_buffers_[i], update_rhs_[i], update_indices_[i]));
      }
      return n_buffers_ > 1 ? SeqStmt(buf_stores) : buf_stores[0];
    }

    // Case 2. If the reduction is for single buffer, the block body is a single BufferStore.
    ffi::Array<PrimExpr> stored_values = (*reducer_.get())(update_lhs_, update_rhs_);
    if (n_buffers_ == 1) {
      return BufferStore(update_buffers_[0], stored_values[0], update_indices_[0]);
    }

    // Case 3. In case the reduction is for multiple buffers, we should create the reduction with
    // LetStmt so that the reduction execution generates correct results.
    ffi::Array<Var> let_vars;
    let_vars.reserve(n_buffers_);
    for (int i = 0; i < n_buffers_; ++i) {
      Var var("v_" + update_buffers_[i]->name, PrimType(stored_values[i]->dtype));
      let_vars.push_back(var);
      buf_stores.push_back(BufferStore(update_buffers_[i], var, update_indices_[i]));
    }
    Stmt body = SeqStmt(buf_stores);
    for (int i = n_buffers_ - 1; i >= 0; --i) {
      body = LetStmt(let_vars[i], stored_values[i], std::move(body));
    }
    return body;
  }

  ffi::Optional<Stmt> CreateBlockInit(bool has_reduce_iter) {
    if (!has_reduce_iter) {
      return std::nullopt;
    }

    ffi::Array<Stmt> inits;
    inits.reserve(n_buffers_);
    for (int i = 0; i < n_buffers_; ++i) {
      inits.push_back(
          BufferStore(update_buffers_[i], reducer_->identity_element[i], update_indices_[i]));
    }
    return n_buffers_ > 1 ? SeqStmt(inits) : inits[0];
  }

 public:
  /*! \brief The new created block */
  SBlock new_block_;
  /*! \brief The new created block-realize */
  SBlockRealize new_block_realize_;
  /*! \brief The indices used to access the intermediate rfactor buffer */
  ffi::Array<PrimExpr> rf_buf_access_indices_;

 protected:
  /*! \brief The old block-realize */
  SBlockRealize old_block_realize_;
  /*! \brief The number of block iters in the old block */
  int n_block_iters_;
  /*! \brief The rfactor loop */
  For rf_loop_;
  /*! \brief The update BufferStores of the old block */
  ffi::Array<BufferStore> old_reduction_updates_;
  /*! \brief The matched commutative reducer */
  CommReducer reducer_;
  /*! \brief The intermediate rfactor buffers */
  ffi::Array<Buffer> rf_buffers_;
  /*! \brief The number of rfactor buffers. */
  const int n_buffers_;
  /*!
   * \brief A mapping which maps old block iters to new expressions. The old iters will be replaced
   * by the expressions in future substitution for the two blocks
   */
  ffi::Map<Var, PrimExpr> var_map_;

  /*! \brief Whether we are creating the rfactor block or the write-back block */
  bool is_rf_block_;
  /*! \brief The new block iters of the new created block */
  std::vector<IterVar> iter_vars_;
  /*! \brief The new block iter bindings of the new created block-realize */
  std::vector<PrimExpr> iter_values_;
  /*! \brief The buffers updated in this block */
  ffi::Array<Buffer> update_buffers_;
  /*! \brief The indices of the buffers updated in this block, respectively */
  ffi::Array<ffi::Array<PrimExpr>> update_indices_;
  /*! \brief The LHS values of the reduction in this block */
  ffi::Array<PrimExpr> update_lhs_;
  /*! \brief THe RHS values of the reduction in this block */
  ffi::Array<PrimExpr> update_rhs_;
  /*! \brief The read regions of the new created block */
  ffi::Array<BufferRegion> read_regions_;
  /*! \brief The write regions of the new created block */
  ffi::Array<BufferRegion> write_regions_;
};

/*!
 * \brief The derived class of the rfactor block creator, which implements all virtual methods in
 * the base creator
 * \details Start constructing the rfactor block. The main difficulty to construct the rfactor block
 * is to create its block iters. So here we introduce the algorithm to create the block iters.
 *  1. Create a block iter for the rfactor loop. The block binding of this iter is the loop var, and
 *     the block iter is data parallel.
 *  2. For all the old block's block iters, there are two cases:
 *    (a) If it is data parallel block iter, or a reduction block iter which doesn't touch the
 *        rfactor loop, we keep it and its block binding in the rfactor block.
 *    (b) Otherwise it is a reduction block iter which touches the rfactor loop. In this case, we
 *        "split" the block iter into one or more new block iters and do not keep the old block
 *        var. More specifically, we create a new reduction block iter for each loop var that
 *        appears in the reduction block iter's binding (except for the rfactor loop), and the
 *        binding of the new block iter is exactly the loop var. (Note that for each loop var, we
 *        create at most one block iter, even if there are multiple old block iters which touch
 *        both this loop and the rfactor loop).
 *        Then we substitute the appearances of the old block iter with the new created block
 *        iters by recording two mappings: one maps loops vars to new created block iters which
 *        is used for binding substitution, and another maps old block iters to new expressions
 *        which is used for substitutions of the old block iters.
 */
class RFactorBlockCreator : public BaseBlockCreator {
 public:
  explicit RFactorBlockCreator(SBlockRealize old_block_realize, For rf_loop,
                               ffi::Array<BufferStore> old_reduction_updates, CommReducer reducer,
                               ffi::Array<Buffer> rf_buffers,
                               std::unordered_map<const VarNode*, For> loop_vars2loop,
                               int factor_axis, ffi::Array<PrimExpr> combiner_rhs)
      : BaseBlockCreator(std::move(old_block_realize), std::move(rf_loop),
                         std::move(old_reduction_updates), std::move(reducer),
                         std::move(rf_buffers), true),
        loop_vars2loop_(std::move(loop_vars2loop)),
        factor_axis_(factor_axis),
        combiner_rhs_(std::move(combiner_rhs)) {}

 private:
  void CreateAdditionalIter() final {
    // Create a new data parallel block iter for the rfactor loop.
    additional_iter_ =
        IterVarFromLoop(rf_loop_, "v" + rf_loop_->loop_var->name_hint, IterVarType::kDataPar);
    loop_var2block_binding_[rf_loop_->loop_var.get()] = additional_iter_->var;
    iter_vars_.push_back(additional_iter_);
    iter_values_.push_back(rf_loop_->loop_var);
  }

  void CreateNormalIters(int idx) final {
    IterVar old_iter = old_block_realize_->block->iter_vars[idx];
    PrimExpr old_binding = old_block_realize_->iter_values[idx];
    if (old_iter->iter_type == IterVarType::kDataPar ||
        !UsesVar(old_binding,
                 [v = rf_loop_->loop_var.get()](const VarNode* var) { return var == v; })) {
      // The old block iter is either a data parallel block iter, or a reduction block iter that
      // doesn't touch the rfactor loop. In this case reuse the old reduction block iter and its
      // corresponding binding.
      iter_vars_.push_back(old_iter);
      iter_values_.push_back(old_binding);
      return;
    }
    TVM_FFI_ICHECK(old_iter->iter_type == kCommReduce);
    // This block iter is a reduction block iter that touches the rfactor loop. So next we try to
    // create a new block iter for all loop vars that appear in the old binding.
    ffi::Array<Var> vars_in_old_binding = UndefinedVars(old_binding);
    for (const Var& var : vars_in_old_binding) {
      auto it = loop_vars2loop_.find(var.get());
      if (it == loop_vars2loop_.end()) {
        // `var` is not a loop var. So skip.
        continue;
      }
      const For& loop = it->second;
      if (loop_var2block_binding_.find(var.get()) == loop_var2block_binding_.end()) {
        // We haven't created the new block iter for `var`. So here we create it, append it
        // and its binding to `rf_block_iter_vars` and `rf_block_iter_values` respectively.
        IterVar new_iter_var =
            IterVarFromLoop(loop, "v" + loop->loop_var->name_hint, IterVarType::kCommReduce);
        loop_var2block_binding_[var.get()] = new_iter_var->var;
        iter_vars_.push_back(new_iter_var);
        iter_values_.push_back(var);
      }
    }
    // Substitute the original binding with new block iters. Store the result expression
    // in `rf_var_map` for future substitution.
    var_map_.Set(old_iter->var, Substitute(old_binding, loop_var2block_binding_));
  }

  void PreProcess() final {
    // The accessed indices for all reduction buffers are the same.
    rf_buf_access_indices_ = old_reduction_updates_[0]->indices;
    rf_buf_access_indices_.insert(rf_buf_access_indices_.begin() + factor_axis_,
                                  additional_iter_->var);
    for (int i = 0; i < n_buffers_; ++i) {
      update_buffers_.push_back(rf_buffers_[i]);
      update_indices_.push_back(rf_buf_access_indices_);
      update_lhs_.push_back(BufferLoad(update_buffers_[i], rf_buf_access_indices_));
      update_rhs_.push_back(combiner_rhs_[i]);
    }
  }

  void CreateReadWriteRegions() final {
    ffi::Map<Buffer, Buffer> buffer_map;
    for (int i = 0; i < n_buffers_; ++i) {
      buffer_map.Set(old_reduction_updates_[i]->buffer, rf_buffers_[i]);
    }
    const SBlock& old_block = old_block_realize_->block;
    read_regions_.reserve(old_block->reads.size());
    for (const BufferRegion& read_region : old_block->reads) {
      read_regions_.push_back(
          BufferRegion(read_region->buffer, Substitute(read_region->region, var_map_)));
    }
    write_regions_.reserve(old_block->writes.size());
    for (const BufferRegion& write_region : old_block->writes) {
      ffi::Array<Range> region = write_region->region;
      region.insert(region.begin() + factor_axis_,
                    Range::FromMinExtent(additional_iter_->var,
                                         make_const(additional_iter_->var.dtype(), 1)));
      ffi::Optional<Buffer> rf_buffer = buffer_map.Get(write_region->buffer);
      TVM_FFI_ICHECK(rf_buffer.defined());
      write_regions_.push_back(BufferRegion(rf_buffer.value(), Substitute(region, var_map_)));
    }
  }

 public:
  /*! \brief The generated additional block iter in rfactor block for the rfactor loop */
  IterVar additional_iter_;

 private:
  /*!
   * \brief A mapping which maps a loop var to its corresponding For loop for all the reduction
   * block's outer loops
   */
  std::unordered_map<const VarNode*, For> loop_vars2loop_;
  /*! \brief The factor_axis specified for rfactor */
  int factor_axis_;
  /*! \brief The RHS values of the reduction in the old block */
  ffi::Array<PrimExpr> combiner_rhs_;
  /*!
   * \brief A mapping which maps loop vars to new created block iters. This map is used to
   * substitute the loop vars which appear in the bindings of some old block iters with the new
   * created block iters
   */
  std::unordered_map<const VarNode*, Var> loop_var2block_binding_;
};

/*!
 * \brief The derived class of the write-back block creator, which implements all virtual methods in
 * the base creator
 */
class WriteBackBlockCreator : public BaseBlockCreator {
 public:
  explicit WriteBackBlockCreator(SBlockRealize old_block_realize, For rf_loop,
                                 ffi::Array<BufferStore> old_reduction_updates, CommReducer reducer,
                                 ffi::Array<Buffer> rf_buffers, IterVar rf_additional_iter,
                                 ffi::Array<PrimExpr> combiner_lhs,
                                 ffi::Array<PrimExpr> rf_buf_access_indices)
      : BaseBlockCreator(std::move(old_block_realize), std::move(rf_loop),
                         std::move(old_reduction_updates), std::move(reducer),
                         std::move(rf_buffers), false),
        rf_additional_iter_(std::move(rf_additional_iter)),
        combiner_lhs_(std::move(combiner_lhs)) {
    iter_vars_.reserve(n_block_iters_);
    iter_values_.reserve(n_block_iters_);
    rf_buf_access_indices_ = std::move(rf_buf_access_indices);
  }

  const ffi::Map<Var, PrimExpr>& GetVarMap() const { return var_map_; }

 private:
  void CreateAdditionalIter() final {
    // Create a new reduction block iter for the rfactor loop.
    IterVar wb_new_block_iter =
        IterVarFromLoop(rf_loop_, "v" + rf_loop_->loop_var->name_hint, kCommReduce);
    iter_vars_.push_back(wb_new_block_iter);
    iter_values_.push_back(rf_loop_->loop_var);
    var_map_.Set(rf_additional_iter_->var, wb_new_block_iter->var);
  }

  void CreateNormalIters(int idx) final {
    IterVar old_block_iter = old_block_realize_->block->iter_vars[idx];
    if (old_block_iter->iter_type == IterVarType::kDataPar) {
      iter_vars_.emplace_back(old_block_iter->dom, old_block_iter->var.copy_with_suffix(""),
                              kDataPar);
      iter_values_.push_back(old_block_realize_->iter_values[idx]);
      var_map_.Set(old_block_iter->var, iter_vars_.back());
    }
  }

  void PreProcess() final {
    for (int i = 0; i < n_buffers_; ++i) {
      PrimExpr rhs = BufferLoad(rf_buffers_[i], rf_buf_access_indices_);
      update_buffers_.push_back(old_reduction_updates_[i]->buffer);
      update_indices_.push_back(old_reduction_updates_[i]->indices);
      update_lhs_.push_back(Substitute(combiner_lhs_[i], var_map_));
      update_rhs_.push_back(Substitute(std::move(rhs), var_map_));
    }
  }

  void CreateReadWriteRegions() final {
    CreateRegion(update_rhs_, true);
    CreateRegion(update_lhs_, false);
  }

  void CreateRegion(const ffi::Array<PrimExpr>& buf_loads, bool is_read) {
    ffi::Array<BufferRegion>& buf_regions = is_read ? read_regions_ : write_regions_;
    for (const PrimExpr& expr : buf_loads) {
      const auto* buf_load = expr.as<BufferLoadNode>();
      TVM_FFI_ICHECK(buf_load != nullptr);
      ffi::Array<Range> region;
      region.reserve(buf_load->indices.size());
      for (const PrimExpr& index : buf_load->indices) {
        region.push_back(Range::FromMinExtent(index, make_const(index.dtype(), 1)));
      }
      buf_regions.push_back(BufferRegion(buf_load->buffer, std::move(region)));
    }
  }

 private:
  /*! \brief The new created additional block iter of the rfactor block */
  IterVar rf_additional_iter_;
  /*! \brief The LHS values of the reduction in the old block */
  ffi::Array<PrimExpr> combiner_lhs_;
};

/*!
 * \brief Create new outer loops for the rfactor block, meanwhile update the rfactor block's iter
 * bindings to use the new created loop vars
 * \param rf_block_realize The BlockRealize of the rfactor block
 * \param loops The loops to be wrapped over the rfactor block
 * \return A Stmt which is the wrapping result
 */
Stmt CreateLoopOutsideRfactorBlock(SBlockRealize rf_block_realize, const ffi::Array<For>& loops) {
  int n_loops = static_cast<int>(loops.size());

  // Step 1. Create new loop vars.
  ffi::Array<For> new_loops;
  std::unordered_map<const VarNode*, Var> new_loop_var_map;
  new_loops.reserve(n_loops);
  new_loop_var_map.reserve(n_loops);
  for (const For& old_loop : loops) {
    Var new_loop_var = old_loop->loop_var.copy_with_suffix("");
    new_loop_var_map[old_loop->loop_var.get()] = new_loop_var;
  }

  // Step 2. Update the iter bindings and predicate of the rfactor block.
  ffi::Array<PrimExpr> new_bindings;
  new_bindings.reserve(rf_block_realize->iter_values.size());
  for (const PrimExpr& old_binding : rf_block_realize->iter_values) {
    new_bindings.push_back(Substitute(old_binding, new_loop_var_map));
  }
  {
    SBlockRealizeNode* p_rf_block_realize = rf_block_realize.CopyOnWrite();
    p_rf_block_realize->iter_values = new_bindings;
    p_rf_block_realize->predicate = Substitute(rf_block_realize->predicate, new_loop_var_map);
  }

  // Step 3. Wrap `rf_block_realize` with outer loops.
  Stmt rf_body = rf_block_realize;
  for (int i = n_loops - 1; i >= 0; --i) {
    ObjectPtr<ForNode> p_loop = ffi::make_object<ForNode>(*loops[i].get());
    p_loop->loop_var = Downcast<Var>(new_loop_var_map[loops[i]->loop_var.get()]);
    p_loop->body = rf_body;
    rf_body = For(std::move(p_loop));
  }

  return rf_body;
}

class BlockReplacer : public StmtMutator {
 public:
  /*!
   * \brief The replace takes the old scope root block as input, and does four things:
   *  1) replace the reduction block with the write-back block,
   *  2) remove loops outside the write-back block that are touched by reduction block iters, except
   *  for the rfactor loop
   *  3) combine the rfactor block (wrapped with outer loops) and the transformed outermost loop
   *  into a SeqStmt, and
   *  4) insert the rfactor buffer into the scope root block's `alloc_buffers`
   * After transformation, the function returns the new scope root block
   * \param scope_root_block The old scope root block
   * \param rf_body The rfactor block, which is already wrapped with outer loops
   * \param outermost_loop The loop that is outermost among all loops outside the reduction block
   * \param wb_block_realize The new created BlockRealize of the write-back block
   * \param old_block_realize The BlockRealize of the reduction block
   * \param rf_loop The rfactor loop, which should be kept outside the write-back block
   * \param reduce_loop_vars The loops that are touched by reduction block iters, used to remove
   * loops outside the write-back block
   * \param loop_vars2loop The mapping from loop vars to loops that are outside the reduction block,
   * which is used to reduce redundant recursive visits
   * \param rf_buffer The rfactor buffer to be added into the scope root's `alloc_buffers`
   * \return The transformed new scope root block
   */
  static SBlock Replace(SBlock scope_root_block, Stmt rf_body, For outermost_loop,
                        SBlockRealize wb_block_realize, SBlockRealize old_block_realize,
                        For rf_loop, std::unordered_set<const VarNode*> reduce_loop_vars,
                        std::unordered_map<const VarNode*, For> loop_vars2loop,
                        const ffi::Array<Buffer>& rf_buffers) {
    BlockReplacer replacer(std::move(rf_body), std::move(outermost_loop),
                           std::move(wb_block_realize), std::move(old_block_realize),
                           std::move(rf_loop), std::move(reduce_loop_vars),
                           std::move(loop_vars2loop));
    SBlock new_scope_root = Downcast<SBlock>(replacer(std::move(scope_root_block)));
    SBlockNode* p = new_scope_root.CopyOnWrite();
    for (const Buffer& rf_buffer : rf_buffers) {
      p->alloc_buffers.push_back(rf_buffer);
    }
    return new_scope_root;
  }

 private:
  explicit BlockReplacer(Stmt rf_body, For outermost_loop, SBlockRealize wb_block_realize,
                         SBlockRealize old_block_realize, For rf_loop,
                         std::unordered_set<const VarNode*> reduce_loop_vars,
                         std::unordered_map<const VarNode*, For> loop_vars2loop)
      : rf_body_(std::move(rf_body)),
        outermost_loop_(std::move(outermost_loop)),
        wb_block_realize_(std::move(wb_block_realize)),
        old_block_realize_(std::move(old_block_realize)),
        rf_loop_(std::move(rf_loop)),
        reduce_loop_vars_(std::move(reduce_loop_vars)),
        loop_vars2loop_(std::move(loop_vars2loop)) {}

  Stmt VisitStmt_(const ForNode* loop) final {
    // Step 1. Check whether this loop is outside the reduction block. Given that we've made sure
    // that the scope root block has stage-pipeline property, if this loop is not outside the
    // reduction block, there's no need to recursively mutate.
    if (!loop_vars2loop_.count(loop->loop_var.get())) {
      return ffi::GetRef<For>(loop);
    }

    // Step 2. Recursively mutate.
    Stmt body = StmtMutator::VisitStmt(loop->body);

    // Step 3. If this loop is the rfactor loop and isn't touched by any reduction block iter, it
    // should be kept outside the write-back block. Otherwise it shouldn't.
    if (loop == rf_loop_.get() || !reduce_loop_vars_.count(loop->loop_var.get())) {
      ObjectPtr<ForNode> p_loop = CopyOnWrite(loop);
      p_loop->body = body;
      body = Stmt(p_loop);
    }

    // Step 4. If this loop is the outermost loop of the reduction block, return the combination of
    // `rf_body_` and the mutation result `body`. Otherwise return the mutation result.
    return loop == outermost_loop_.get() ? SeqStmt({rf_body_, body}) : body;
  }

  Stmt VisitStmt_(const SBlockRealizeNode* block_realize) final {
    // Due to the visitor's behavior on ForNode, this block-realize must be the reduction block's
    // block-realize. And we directly return the new `wb_block_realize`.
    TVM_FFI_ICHECK_EQ(block_realize, old_block_realize_.get());
    return wb_block_realize_;
  }

  Stmt VisitStmt_(const SeqStmtNode* seq) final {
    ffi::Array<Stmt> new_stmts;
    new_stmts.reserve(static_cast<int>(seq->seq.size()));

    for (const Stmt old_stmt : seq->seq) {
      new_stmts.push_back(VisitStmt(old_stmt));
    }
    return SeqStmt::Flatten(new_stmts);
  }

 private:
  Stmt rf_body_;
  For outermost_loop_;
  SBlockRealize wb_block_realize_;
  SBlockRealize old_block_realize_;
  For rf_loop_;
  std::unordered_set<const VarNode*> reduce_loop_vars_;
  std::unordered_map<const VarNode*, For> loop_vars2loop_;
};

StmtSRef RFactor(ScheduleState self, const StmtSRef& rf_loop_sref, int factor_axis) {
  // *****************************************************
  // *    Condition Checks and Information Collection    *
  // *****************************************************

  // Step 1. Check some basic conditions for rfactor. Get the block and block-realize.
  SBlockRealize block_realize = CheckGetSingleChildBlockRealizeOnSRefTree(self, rf_loop_sref);
  const StmtSRef& block_sref = self->stmt2ref.at(block_realize->block.get());
  const SBlock& block = block_realize->block;
  StmtSRef scope_root = GetScopeRoot(self, block_sref,  //
                                     /*require_stage_pipeline=*/true);
  if (self->enable_check) {
    CheckReductionBlock(self, block_sref, scope_root);
  }
  const ForNode* rf_loop = TVM_SREF_TO_FOR(rf_loop_sref);
  if (rf_loop->kind != ForKind::kSerial) {
    throw NotSerialLoopKindError(self->mod, ffi::GetRef<For>(rf_loop));
  }

  // Step 2. Collect loop vars that are touched by data parallel block iters and reduction block
  // iters, respectively.
  std::unordered_set<const VarNode*> data_par_loop_vars;
  std::unordered_set<const VarNode*> reduce_loop_vars;
  GetVarsTouchedByBlockIters(block_realize, &data_par_loop_vars, &reduce_loop_vars);

  // Step 3. Collect the loops of the reduction block. Construct a mapping from loops to
  // corresponding loop vars.
  ffi::Array<For> loops = LoopSRefs2Loops(GetLoops(block_sref));
  std::unordered_map<const VarNode*, For> loop_vars2loop = GetLoopVar2LoopMap(loops);

  // Step 4. Check four properties that the loops should have:
  // - the rfactor loop cannot be touched by any data parallel block iter;
  // - all the loops cannot be touched by both data parallel block iters and reduction block iters;
  // - the outermost loop should have the reduction block as its first child block;
  // - the outermost loop that is touched by some reduction block iters can only have one child
  // block.
  if (self->enable_check) {
    LoopPropertyError::CheckLoopProperty(self, loops, rf_loop, block, data_par_loop_vars,
                                         reduce_loop_vars);
  }

  // Step 5. Get the `init` identity and the `update` combiner of the reduction. Extract the
  // commutative reducer, combiner lhs and combiner rhs from the reduction identity and the
  // reduction combiner. The lhs will be used when constructing the write-back block, and the rhs
  // will be used when constructing the rfactor block.
  ffi::Array<PrimExpr> init_values{nullptr};
  ffi::Array<BufferStore> updates{nullptr};
  CommReducer reducer{nullptr};
  ffi::Array<PrimExpr> combiner_lhs{nullptr};
  ffi::Array<PrimExpr> combiner_rhs{nullptr};
  std::tie(init_values, updates) = GetInitValuesAndUpdatesFromReductionBlock(self, block);
  std::tie(reducer, combiner_lhs, combiner_rhs) =
      GetReducerAndCombinerLhsRhs(self, init_values, updates);

  // Step 6. Check whether `factor_axis` is in a correct range, and convert it to non-negative if it
  // is negative.
  factor_axis =
      FactorAxisOutOfRangeError::CheckAndUpdate(self->mod, updates[0]->buffer, factor_axis);

  // *****************************************************
  // *                 IR Manipulation                   *
  // *****************************************************
  // Since rfactor splits the reduction block into two, we call the first one "rfactor block", and
  // the latter one "write-back block", and the intermediate buffer is called "rfactor buffer".

  // Step 1. Create the intermediate buffer (a.k.a. rfactor buffer), which has an additional
  // dimension that specified by `factor_axis` and `rf_loop`.
  ffi::Array<Buffer> rf_buffers = CreateRFactorBuffers(updates, factor_axis, rf_loop);

  // Step 2. Create the rfactor block.
  RFactorBlockCreator rf_block_creator(block_realize, ffi::GetRef<For>(rf_loop), updates, reducer,
                                       rf_buffers, loop_vars2loop, factor_axis,
                                       std::move(combiner_rhs));
  rf_block_creator.CreateBlock();

  // Step 3. Create the write-back block.
  WriteBackBlockCreator wb_block_creator(block_realize, ffi::GetRef<For>(rf_loop), updates, reducer,
                                         rf_buffers, std::move(rf_block_creator.additional_iter_),
                                         std::move(combiner_lhs),
                                         std::move(rf_block_creator.rf_buf_access_indices_));
  wb_block_creator.CreateBlock();

  // Step 4. Wrap the rfactor block with loops.
  Stmt rf_body = CreateLoopOutsideRfactorBlock(rf_block_creator.new_block_realize_, loops);

  // *****************************************************
  // *           Schedule Replacement & Update           *
  // *****************************************************

  // Step 1. Substitute the old scope root block with the new scope root block.
  SBlock old_scope_root_block = ffi::GetRef<SBlock>(scope_root->StmtAs<SBlockNode>());
  SBlock new_scope_root_block = BlockReplacer::Replace(
      old_scope_root_block, rf_body, loops[0], wb_block_creator.new_block_realize_, block_realize,
      ffi::GetRef<For>(rf_loop), reduce_loop_vars, loop_vars2loop, rf_buffers);
  self->Replace(
      scope_root, new_scope_root_block,
      {{old_scope_root_block, new_scope_root_block}, {block, wb_block_creator.new_block_}});

  // Step 2. Update scope information.
  std::vector<StmtSRef> new_block_srefs{self->stmt2ref.at(rf_block_creator.new_block_.get()),
                                        self->stmt2ref.at(wb_block_creator.new_block_.get())};
  for (const StmtSRef& new_block_sref : new_block_srefs) {
    SBlockInfo& info = self->block_info[new_block_sref];
    info.affine_binding = true;
    info.region_cover = true;
    info.stage_pipeline = true;
  }
  return new_block_srefs[0];
}

namespace {

template <typename K, typename V>
using ObjectMap = std::unordered_map<K, V, ObjectPtrHash, ObjectPtrEqual>;
template <typename K>
using ObjectSet = std::unordered_set<K, ObjectPtrHash, ObjectPtrEqual>;

BufferRegion GetUniqueWrite(const SBlockNode* block) {
  TVM_FFI_ICHECK_EQ(block->writes.size(), 1) << "Only one write buffer is supported";
  return block->writes[0];
}

std::optional<std::tuple<bool, Buffer, size_t>> PreviousRollingUpdateAnnot(const SBlockNode* block) {
  auto rf_buffer_annot_ = GetAnn<ffi::Array<ObjectRef>>(block, tir::attr::tir_rfactor_data);
  if (!rf_buffer_annot_.defined()) {
    return std::nullopt;
  }
  auto rf_buffer_annot = rf_buffer_annot_.value();
  TVM_FFI_ICHECK_EQ(rf_buffer_annot.size(), 3);
  auto is_writeback = Downcast<Bool>(rf_buffer_annot[0]);
  auto rf_buffer = Downcast<Buffer>(rf_buffer_annot[1]);
  auto factor_axis = Downcast<Integer>(rf_buffer_annot[2]);
  return std::make_tuple(is_writeback->value, rf_buffer, static_cast<size_t>(factor_axis->value));
}

bool IsAnnotatedRFactorBlock(const SBlockNode* block) {
  auto annot = PreviousRollingUpdateAnnot(block);
  return annot.has_value() && !std::get<0>(annot.value());
}

bool IsIncompleteUnderLoop(const ScheduleState& self, const StmtSRef& block_sref,
                           const StmtSRef& loop_sref) {
  // 1) If `loop_sref` is not an ancestor loop of the block, it is complete under that loop.
  auto loops = GetLoops(block_sref);
  auto loop_it = std::find(loops.begin(), loops.end(), loop_sref);
  if (loop_it == loops.end()) {
    return false;
  }
  // 2) If any reduction iter-var uses `loop_sref`'s loop var, result is incomplete under loop.
  //    If it uses loops outside `loop_sref`, currently unsupported.
  auto br = GetSBlockRealize(self, block_sref);
  std::unordered_set<const VarNode*> forbidden_loop_vars;
  for (auto it = loops.begin(); it != loop_it; ++it) {
    forbidden_loop_vars.insert(TVM_SREF_TO_FOR(*it)->loop_var.get());
  }
  auto loop = TVM_SREF_TO_FOR(loop_sref);
  for (size_t i = 0; i < br->iter_values.size(); ++i) {
    IterVar iv = br->block->iter_vars[i];
    PrimExpr iv_expr = br->iter_values[i];
    if (iv->iter_type != IterVarType::kCommReduce && iv->iter_type != IterVarType::kOrdered) {
      continue;
    }
    bool uses_forbidden =
        UsesVar(iv_expr, [&](const VarNode* var) { return forbidden_loop_vars.count(var) != 0; });
    TVM_FFI_ICHECK(!uses_forbidden)
        << "Reduction iter-var " << iv << " = " << iv_expr
        << " uses loops outside target loop. This is not supported.";
    bool uses_loop_var =
        UsesVar(iv_expr, [&](const VarNode* var) { return var == loop->loop_var.get(); });
    if (uses_loop_var) {
      return true;
    }
  }
  return false;
}

struct AfterLoopFinder {
  AfterLoopFinder(const StmtSRef& scope_root_sref, const For& loop) : loop_(loop) {
    bool is_after_loop = false;
    PostOrderVisit(ffi::GetRef<Stmt>(scope_root_sref->stmt), [&](const ObjectRef& node) {
      if (node.same_as(loop_)) {
        is_after_loop = true;
      } else if (const auto* block = node.as<SBlockNode>(); block && is_after_loop) {
        blocks_after_loop_.insert(block);
      }
    });
  }

  bool IsReductionAfterLoop(const StmtSRef& block_sref) const {
    auto block = TVM_SREF_TO_SBLOCK(block_sref);
    bool has_reduce_iv = std::any_of(block->iter_vars.begin(), block->iter_vars.end(),
                                     [](const IterVar& iv) {
                                       return iv->iter_type == IterVarType::kCommReduce;
                                     });
    return has_reduce_iv && blocks_after_loop_.count(block);
  }

  For loop_;
  std::unordered_set<const SBlockNode*> blocks_after_loop_;
};

auto FrontierBuildHelper(const ScheduleState& self, const StmtSRef& b0_sref,
                         const StmtSRef& loop_sref, const StmtSRef& scope_root_sref) {
  auto loop = ffi::GetRef<For>(TVM_SREF_TO_FOR(loop_sref));
  AfterLoopFinder block_finder(scope_root_sref, loop);
  auto BlockName = [](const StmtSRef& sref) -> std::string {
    return std::string(TVM_SREF_TO_SBLOCK(sref)->name_hint);
  };
  auto JoinNames = [&](const std::vector<StmtSRef>& srefs) -> std::string {
    std::string out = "[";
    for (size_t i = 0; i < srefs.size(); ++i) {
      if (i) {
        out += ", ";
      }
      out += BlockName(srefs[i]);
    }
    out += "]";
    return out;
  };
  auto JoinSetNames = [&](const ObjectSet<StmtSRef>& srefs) -> std::string {
    std::vector<StmtSRef> vec;
    vec.reserve(srefs.size());
    for (const StmtSRef& sref : srefs) {
      vec.push_back(sref);
    }
    return JoinNames(vec);
  };

  ObjectSet<StmtSRef> post_l_frontier, under_l_frontier, seen;
  std::vector<StmtSRef> topo_order;
  std::function<bool(const StmtSRef&)> Visitor = [&](const StmtSRef& cur_sref) -> bool {
    seen.insert(cur_sref);
    auto block = TVM_SREF_TO_SBLOCK(cur_sref);
    bool incomplete_under_loop = IsIncompleteUnderLoop(self, cur_sref, loop_sref);
    bool annotated_rfactor = IsAnnotatedRFactorBlock(block);
    if (SoftmaxRepairLogEnabled()) {
      SoftmaxRepairLog("frontier",
                       "visit block=" + BlockName(cur_sref) +
                           ", incomplete_under_loop=" + (incomplete_under_loop ? "1" : "0") +
                           ", annotated_rfactor=" + (annotated_rfactor ? "1" : "0"));
    }
    if (incomplete_under_loop || annotated_rfactor) {
      under_l_frontier.insert(cur_sref);
      if (SoftmaxRepairLogEnabled()) {
        SoftmaxRepairLog("frontier", "  -> under_l_frontier (cut recursion): " + BlockName(cur_sref));
      }
      return true;
    }
    if (!cur_sref.same_as(b0_sref) && block_finder.IsReductionAfterLoop(cur_sref)) {
      post_l_frontier.insert(cur_sref);
      if (SoftmaxRepairLogEnabled()) {
        SoftmaxRepairLog("frontier", "  -> post_l_frontier (cut recursion): " + BlockName(cur_sref));
      }
      return true;
    }
    bool found_incomplete = false;
    ffi::Array<StmtSRef> producers = GetProducers(self, cur_sref);
    if (SoftmaxRepairLogEnabled()) {
      std::vector<StmtSRef> producer_vec;
      producer_vec.reserve(producers.size());
      for (const StmtSRef& producer_sref : producers) {
        producer_vec.push_back(producer_sref);
      }
      SoftmaxRepairLog("frontier",
                       "  producers(" + BlockName(cur_sref) + ")=" + JoinNames(producer_vec));
    }
    for (const StmtSRef& producer_sref : producers) {
      if (!seen.count(producer_sref)) {
        found_incomplete |= Visitor(producer_sref);
      } else if (SoftmaxRepairLogEnabled()) {
        SoftmaxRepairLog("frontier", "  skip seen producer=" + BlockName(producer_sref));
      }
    }
    if (found_incomplete) {
      topo_order.push_back(cur_sref);
      if (SoftmaxRepairLogEnabled()) {
        SoftmaxRepairLog("frontier", "  -> topo_push " + BlockName(cur_sref));
      }
    }
    if (SoftmaxRepairLogEnabled()) {
      SoftmaxRepairLog("frontier",
                       "leave block=" + BlockName(cur_sref) +
                           ", found_incomplete=" + (found_incomplete ? "1" : "0"));
    }
    return found_incomplete;
  };

  Visitor(b0_sref);
  if (topo_order.empty()) {
    topo_order.push_back(b0_sref);
  } else {
    TVM_FFI_ICHECK(topo_order.back().same_as(b0_sref));
  }
  if (SoftmaxRepairLogEnabled()) {
    SoftmaxRepairLog("frontier", "final under_l_frontier=" + JoinSetNames(under_l_frontier));
    SoftmaxRepairLog("frontier", "final post_l_frontier=" + JoinSetNames(post_l_frontier));
    SoftmaxRepairLog("frontier", "final topo_order=" + JoinNames(topo_order));
  }
  return std::make_tuple(post_l_frontier, under_l_frontier, topo_order);
}

struct ReduceBlockFrontier {
  virtual bool HasIncompleteBuffer(const Buffer& buffer) const = 0;
  virtual ~ReduceBlockFrontier() = default;
};

struct RollingUpdateBlockFrontier : ReduceBlockFrontier {
  static std::tuple<RollingUpdateBlockFrontier, std::vector<StmtSRef>> Build(
      const ScheduleState& self, const StmtSRef& block_sref, const StmtSRef& loop_sref,
      const StmtSRef& scope_root_sref, size_t scan_dim) {
    auto [post_l_frontier, under_l_frontier, topo_order] =
        FrontierBuildHelper(self, block_sref, loop_sref, scope_root_sref);
    TVM_FFI_ICHECK(post_l_frontier.empty())
        << "Found post-loop reduction producers in rolling-update.";
    return {RollingUpdateBlockFrontier(under_l_frontier, scan_dim), topo_order};
  }

  void ApplyAllReduceToScan(ScheduleState& self, const StmtSRef& loop_sref) {
    for (const StmtSRef& block_sref : block_srefs_) {
      auto scan_dim_annot = GetAnn<Integer>(block_sref, tir::attr::tir_scan_buf_dim);
      if (scan_dim_annot.defined()) {
        auto write = GetUniqueWrite(TVM_SREF_TO_SBLOCK(block_sref));
        bufs_scan_dim_.emplace(write->buffer, static_cast<size_t>(scan_dim_annot.value()->value));
      } else {
        ReduceToScan(self, block_sref, loop_sref, /*write_buffer_index=*/0, arg_scan_dim_);
        auto write = GetUniqueWrite(TVM_SREF_TO_SBLOCK(block_sref));
        bufs_scan_dim_.emplace(write->buffer, arg_scan_dim_);
      }
    }
  }

  std::optional<size_t> GetScanDim(const Buffer& buffer) const {
    auto it = bufs_scan_dim_.find(buffer);
    if (it == bufs_scan_dim_.end()) {
      return std::nullopt;
    }
    return it->second;
  }

  bool HasIncompleteBuffer(const Buffer& buffer) const final {
    return GetScanDim(buffer).has_value();
  }

 private:
  RollingUpdateBlockFrontier(ObjectSet<StmtSRef> block_srefs, size_t arg_scan_dim)
      : arg_scan_dim_(arg_scan_dim), block_srefs_(std::move(block_srefs)) {}

  size_t arg_scan_dim_;
  ObjectSet<StmtSRef> block_srefs_;
  ObjectMap<Buffer, size_t> bufs_scan_dim_;
};

class SplitKBufferLoadSubstituter : public StmtExprMutator {
 public:
  static std::pair<SBlock, bool> Run(
      const SBlock& block, const ObjectMap<Buffer, std::pair<Buffer, size_t>>& wb_to_rf,
      const Var& loop_var) {
    SplitKBufferLoadSubstituter substituter(wb_to_rf, loop_var);
    SBlock new_block = Downcast<SBlock>(substituter(block));
    return {new_block, substituter.modified_};
  }

 private:
  SplitKBufferLoadSubstituter(const ObjectMap<Buffer, std::pair<Buffer, size_t>>& wb_to_rf,
                              const Var& loop_var)
      : wb_to_rf_(wb_to_rf), loop_var_(loop_var) {}

  PrimExpr VisitExpr_(const BufferLoadNode* op) final {
    BufferLoad load = Downcast<BufferLoad>(StmtExprMutator::VisitExpr_(op));
    auto it = wb_to_rf_.find(load->buffer);
    if (it == wb_to_rf_.end()) {
      return load;
    }
    auto [rf_buffer, rf_dim] = it->second;
    ffi::Array<PrimExpr> indices = load->indices;
    indices.insert(indices.begin() + rf_dim, loop_var_);
    modified_ = true;
    return BufferLoad(rf_buffer, indices);
  }

  const ObjectMap<Buffer, std::pair<Buffer, size_t>>& wb_to_rf_;
  Var loop_var_;
  bool modified_{false};
};

struct SplitKBlockFrontier : ReduceBlockFrontier {
  static std::tuple<SplitKBlockFrontier, std::vector<StmtSRef>> Build(
      const ScheduleState& self, const StmtSRef& block_sref, const StmtSRef& loop_sref,
      const StmtSRef& scope_root_sref) {
    auto [post_l_frontier, under_l_frontier, topo_order] =
        FrontierBuildHelper(self, block_sref, loop_sref, scope_root_sref);
    return {SplitKBlockFrontier(post_l_frontier, under_l_frontier), topo_order};
  }

  bool InitiateBlockBufferSubst(ScheduleState& self, const StmtSRef& block_sref,
                                const StmtSRef& loop_sref) const {
    if (wb_to_rf_.empty()) {
      return false;
    }
    SBlock old_block = ffi::GetRef<SBlock>(TVM_SREF_TO_SBLOCK(block_sref));
    Var loop_var = TVM_SREF_TO_FOR(loop_sref)->loop_var;
    auto [new_block, modified] = SplitKBufferLoadSubstituter::Run(old_block, wb_to_rf_, loop_var);
    if (!modified) {
      return false;
    }
    PrimExpr loop_extent = TVM_SREF_TO_FOR(loop_sref)->extent;
    Range split_range = Range::FromMinExtent(make_zero(loop_extent.dtype()), loop_extent);
    ffi::Array<BufferRegion> rewritten_reads;
    rewritten_reads.reserve(old_block->reads.size());
    for (const BufferRegion& read_region : old_block->reads) {
      auto it = wb_to_rf_.find(read_region->buffer);
      if (it == wb_to_rf_.end()) {
        rewritten_reads.push_back(read_region);
      } else {
        auto [rf_buffer, rf_dim] = it->second;
        Region region = read_region->region;
        region.insert(region.begin() + rf_dim, split_range);
        rewritten_reads.push_back(BufferRegion(rf_buffer, region));
      }
    }
    {
      auto block_ptr = new_block.CopyOnWrite();
      // Keep metadata synchronized with load substitution using deterministic region rewrite.
      block_ptr->reads = std::move(rewritten_reads);
      block_ptr->reads = EnsureReadsCoverBufferLoads(block_ptr->reads, block_ptr->body);
      block_ptr->writes = old_block->writes;
    }
    self->Replace(block_sref, new_block, {{old_block, new_block}});
    return true;
  }

  void FinishBlockBufferSubst(ScheduleState& self, const StmtSRef& block_sref,
                              const StmtSRef& loop_sref) const {
    For loop = ffi::GetRef<For>(TVM_SREF_TO_FOR(loop_sref));
    Var loop_var = loop->loop_var;
    PrimExpr loop_extent = loop->extent;
    MutateAndReplaceSBlockRealize(self, block_sref, [&](SBlockRealize br) -> SBlockRealize {
      Range split_range = Range::FromMinExtent(make_zero(loop_extent.dtype()), loop_extent);
      auto [new_br, new_iv] = SplitVarFromIterVars(br, loop_var, split_range);
      auto block = Downcast<SBlock>(Substitute(new_br->block, {{loop_var, new_iv->var}}));
      return SBlockRealize(new_br->iter_values, new_br->predicate, block, new_br->span);
    });
  }

  std::optional<std::pair<Buffer, size_t>> GetWBBufferFromRFBuffer(const Buffer& buffer) const {
    auto it = rf_to_wb_.find(buffer);
    if (it == rf_to_wb_.end()) {
      return std::nullopt;
    }
    return it->second;
  }

  bool HasIncompleteBuffer(const Buffer& buffer) const final {
    return GetWBBufferFromRFBuffer(buffer).has_value();
  }

 private:
  SplitKBlockFrontier(const ObjectSet<StmtSRef>& post_l_frontier,
                      const ObjectSet<StmtSRef>& under_l_frontier) {
    auto GetSplitKAnnot = [](const SBlockNode* block) {
      auto annot = PreviousRollingUpdateAnnot(block);
      TVM_FFI_ICHECK(annot.has_value())
          << "Block " << block->name_hint << " is expected to have annotation "
          << tir::attr::tir_rfactor_data << " in split-k-update";
      return annot.value();
    };
    for (const StmtSRef& block_sref : post_l_frontier) {
      const SBlockNode* block = TVM_SREF_TO_SBLOCK(block_sref);
      auto [is_writeback, rf_buffer, rf_dim] = GetSplitKAnnot(block);
      TVM_FFI_ICHECK(is_writeback)
          << "Block " << block->name_hint
          << " is expected to be a write-back block in split-k-update";
      Buffer write_buffer = GetUniqueWrite(block)->buffer;
      wb_to_rf_[write_buffer] = std::make_pair(rf_buffer, rf_dim);
      rf_to_wb_[rf_buffer] = std::make_pair(write_buffer, rf_dim);
    }
    for (const StmtSRef& block_sref : under_l_frontier) {
      const SBlockNode* block = TVM_SREF_TO_SBLOCK(block_sref);
      auto [is_writeback, wb_buffer, rf_dim] = GetSplitKAnnot(block);
      TVM_FFI_ICHECK(!is_writeback)
          << "Block " << block->name_hint
          << " is expected to be an rfactor block in split-k-update";
      Buffer rf_write_buffer = GetUniqueWrite(block)->buffer;
      rf_to_wb_[rf_write_buffer] = std::make_pair(wb_buffer, rf_dim);
    }
  }

  ObjectMap<Buffer, std::pair<Buffer, size_t>> wb_to_rf_;
  ObjectMap<Buffer, std::pair<Buffer, size_t>> rf_to_wb_;
};

class BufferLoadRewriter : public ExprMutator {
 public:
  using FRewrite = std::function<PrimExpr(const BufferLoadNode*)>;

  static PrimExpr Rewrite(const PrimExpr& expr, FRewrite frewrite) {
    BufferLoadRewriter rewriter(std::move(frewrite));
    return rewriter(expr);
  }

 private:
  explicit BufferLoadRewriter(FRewrite frewrite) : frewrite_(std::move(frewrite)) {}

  PrimExpr VisitExpr_(const BufferLoadNode* op) final { return frewrite_(op); }

  FRewrite frewrite_;
};

struct ReduceRepairer {
  using BufAndVxT = std::vector<std::tuple<BufferLoad, Var, Var>>;
  using BufLoadRewriter = std::function<std::pair<BufferLoad, BufferLoad>(const BufferLoad&)>;

  static std::optional<ReduceRepairer> DeriveSoftmaxRepairer(const CommReducer& reducer,
                                                             PrimExpr combiner_rhs,
                                                             const ReduceBlockFrontier& frontier);

  static ReduceRepairer DeriveFromBlockExpr(const CommReducer& reducer, PrimExpr combiner_rhs,
                                            const ReduceBlockFrontier& frontier);

  SBlock RewriteBlockExpr(SBlock block, const ffi::Map<Var, PrimExpr>& iv_transform,
                          BufLoadRewriter buf_load_rewriter, PrimExpr load_condition,
                          arith::Analyzer& analyzer, bool apply_to_lhs) const;

  ReduceRepairer() = default;
  ReduceRepairer(PrimExpr h_expr, Var vr, BufAndVxT buf_and_vx)
      : h_expr_(std::move(h_expr)), vr_(std::move(vr)), buf_and_vx_(std::move(buf_and_vx)) {}

  PrimExpr h_expr_{};
  Var vr_{};
  BufAndVxT buf_and_vx_{};
};

StmtSRef FindUniqueBlockByName(const ScheduleState& self, const ffi::String& block_name) {
  const PrimFuncNode* func = tir::FindEntryFunc(self->mod, nullptr);
  TVM_FFI_ICHECK(func != nullptr) << "Cannot find entry function";
  std::vector<const SBlockNode*> matches;
  PostOrderVisit(func->body, [&](const ObjectRef& obj) {
    if (const auto* block = obj.as<SBlockNode>()) {
      if (block->name_hint == block_name) {
        matches.push_back(block);
      }
    }
  });
  TVM_FFI_ICHECK_EQ(matches.size(), 1) << "Expected unique block name: " << block_name;
  return self->stmt2ref.at(matches[0]);
}

SBlock MockInlineBlocks(const ScheduleState& base_state, const std::vector<StmtSRef>& blocks) {
  // Perform inlining in a cloned ScheduleState so we don't mutate the caller state.
  // Rolling-update may transiently produce IR that is not globally well-formed before repair.
  // Mock-inline is a symbolic derivation path only, so disable global check on this clone.
  ScheduleState new_state(base_state->mod, base_state->debug_mask, /*enable_check=*/false);
  TVM_FFI_ICHECK(!blocks.empty());

  std::vector<ffi::String> block_names;
  block_names.reserve(blocks.size());
  for (const StmtSRef& block_sref : blocks) {
    block_names.push_back(TVM_SREF_TO_SBLOCK(block_sref)->name_hint);
  }
  ffi::String last_name = block_names.back();

  for (size_t i = 0; i + 1 < block_names.size(); ++i) {
    StmtSRef block_sref = FindUniqueBlockByName(new_state, block_names[i]);
    s_tir::ComputeInline(new_state, block_sref);
  }

  StmtSRef last_sref = FindUniqueBlockByName(new_state, last_name);
  return ffi::GetRef<SBlock>(TVM_SREF_TO_SBLOCK(last_sref));
}

std::optional<ReduceRepairer> ReduceRepairer::DeriveSoftmaxRepairer(
    const CommReducer& reducer, PrimExpr combiner_rhs, const ReduceBlockFrontier& frontier) {
  if (SoftmaxRepairLogEnabled()) {
    LOG(INFO) << "[s_tir][softmax_repair][enter] combiner_rhs=" << combiner_rhs;
  }
  // Replace BufferLoad usages in combiner RHS by u*/x* symbolic vars.
  std::unordered_map<const BufferLoadNode*, std::pair<Var, bool>> buf_load_subst;
  bool has_incomplete = false;
  PrimExpr g_expr = BufferLoadRewriter::Rewrite(combiner_rhs, [&](const BufferLoadNode* load) {
    auto it = buf_load_subst.find(load);
    if (it != buf_load_subst.end()) {
      return PrimExpr(it->second.first);
    }
    bool is_incomplete = frontier.HasIncompleteBuffer(load->buffer);
    has_incomplete |= is_incomplete;
    ffi::String prefix = is_incomplete ? "x" : "u";
    Var x(prefix + std::to_string(buf_load_subst.size()), load->dtype);
    buf_load_subst.emplace(load, std::make_pair(x, is_incomplete));
    return PrimExpr(x);
  });
  if (SoftmaxRepairLogEnabled()) {
    LOG(INFO) << "[s_tir][softmax_repair][symbolic] g_expr=" << g_expr
              << ", has_incomplete=" << has_incomplete
              << ", num_buffer_loads=" << buf_load_subst.size();
  }

  if (!has_incomplete) {
    SoftmaxRepairLog("trivial", "No incomplete buffer found, repairer is identity.");
    return ReduceRepairer();
  }

  ffi::Map<Var, Var> x2xp;
  BufAndVxT buf_and_vx;
  for (const auto& kv : buf_load_subst) {
    const BufferLoadNode* load = kv.first;
    Var x = kv.second.first;
    bool is_incomplete = kv.second.second;
    if (!is_incomplete) {
      continue;
    }
    Var x_prime = x.copy_with_suffix("_");
    x2xp.Set(x, x_prime);
    buf_and_vx.emplace_back(ffi::GetRef<BufferLoad>(load), x, x_prime);
  }
  if (x2xp.size() != 1) {
    if (SoftmaxRepairLogEnabled()) {
      LOG(INFO) << "[s_tir][softmax_repair][miss] Need exactly one incomplete symbolic var, got "
                << x2xp.size() << ", g_expr=" << g_expr;
    }
    return std::nullopt;
  }

  // Softmax-specialized solver:
  // if g(u, x') = g(u, x) * scale(x, x') then H(r, x, x') = r * scale.
  auto IsSingleBufferAddReducer = [](const CommReducer& reducer) {
    if (reducer->result.size() != 1) {
      return false;
    }
    DataType dtype = reducer->result[0]->dtype;
    Var a("a", dtype), b("b", dtype);
    PrimExpr comb = reducer->operator()({a}, {b})[0];
    return ExprDeepEqual()(comb, a + b);
  };
  if (!IsSingleBufferAddReducer(reducer)) {
    SoftmaxRepairLog("miss", "Reducer is not single-buffer add in softmax-only matcher.");
    return std::nullopt;
  }

  Var x = (*x2xp.begin()).first;
  Var x_prime = (*x2xp.begin()).second;
  auto uses_x = [&](const PrimExpr& e) {
    return UsesVar(e, [node = x.get()](const VarNode* var) { return var == node; });
  };
  bool saw_x_exp_term = false;

  std::function<std::optional<PrimExpr>(const PrimExpr&)> InferScale =
      [&](const PrimExpr& e) -> std::optional<PrimExpr> {
    if (const auto* cast = e.as<CastNode>()) {
      return InferScale(cast->value);
    }
    if (const auto* add = e.as<AddNode>()) {
      auto lhs = InferScale(add->a);
      auto rhs = InferScale(add->b);
      if (!lhs.has_value() || !rhs.has_value()) {
        if (SoftmaxRepairLogEnabled()) {
          LOG(INFO) << "[s_tir][softmax_repair][miss] Add term cannot infer uniform scale: " << e;
        }
        return std::nullopt;
      }
      // (v1 + v2) * s == v1*s + v2*s
      if (!ExprDeepEqual()(lhs.value(), rhs.value())) {
        if (SoftmaxRepairLogEnabled()) {
          LOG(INFO) << "[s_tir][softmax_repair][miss] Add branches have different scales: lhs="
                    << lhs.value() << ", rhs=" << rhs.value() << ", expr=" << e;
        }
        return std::nullopt;
      }
      return lhs;
    }
    if (const auto* mul = e.as<MulNode>()) {
      auto lhs = InferScale(mul->a);
      auto rhs = InferScale(mul->b);
      if (!lhs.has_value() || !rhs.has_value()) {
        if (SoftmaxRepairLogEnabled()) {
          LOG(INFO) << "[s_tir][softmax_repair][miss] Mul term cannot infer scale: " << e;
        }
        return std::nullopt;
      }
      return lhs.value() * rhs.value();
    }
    if (const auto* call = e.as<CallNode>()) {
      const auto* op = call->op.as<OpNode>();
      if (op != nullptr && op->name == "tir.exp" && call->args.size() == 1) {
        PrimExpr arg = call->args[0];
        arith::PVar<PrimExpr> u;
        arith::PConst<PrimExpr> px(x);
        if ((u - px).Match(arg) && !uses_x(u.Eval())) {
          saw_x_exp_term = true;
          return exp(x - x_prime);
        }
        if ((px - u).Match(arg) && !uses_x(u.Eval())) {
          saw_x_exp_term = true;
          return exp(x_prime - x);
        }
        if (!uses_x(arg)) {
          return make_const(e->dtype, 1);
        }
        return std::nullopt;
      }
    }
    if (!uses_x(e)) {
      return make_const(e->dtype, 1);
    }
    return std::nullopt;
  };

  auto scale_opt = InferScale(g_expr);
  if (!scale_opt.has_value()) {
    if (SoftmaxRepairLogEnabled()) {
      LOG(INFO) << "[s_tir][softmax_repair][miss] Failed to infer multiplicative scale from g_expr="
                << g_expr;
    }
    return std::nullopt;
  }

  Var r("r", g_expr->dtype);
  arith::Analyzer analyzer;
  PrimExpr scale = analyzer.Simplify(scale_opt.value());
  if (!saw_x_exp_term) {
    if (SoftmaxRepairLogEnabled()) {
      LOG(INFO) << "[s_tir][softmax_repair][miss] No x-dependent exp term detected in g_expr=" << g_expr;
    }
    return std::nullopt;
  }
  bool scale_has_unexpected_vars =
      UsesVar(scale, [x = x.get(), xp = x_prime.get()](const VarNode* var) {
        return var != x && var != xp;
      });
  if (scale_has_unexpected_vars) {
    if (SoftmaxRepairLogEnabled()) {
      LOG(INFO) << "[s_tir][softmax_repair][miss] Scale contains unexpected vars: scale=" << scale;
    }
    return std::nullopt;
  }
  // NOTE: We intentionally avoid a strict `g(x') == g(x) * scale` deep-equality check here.
  // For common softmax forms, arith simplification does not always canonicalize
  // `exp(a - b) * exp(b - c)` into `exp(a - c)`, which can cause false-negative matcher misses.
  // The structural constraints above (single incomplete x, exp-based x dependence,
  // and scale vars limited to {x, x'}) are used as the matching guard instead.
  PrimExpr h_expr = analyzer.Simplify(r * scale);
  if (SoftmaxRepairLogEnabled()) {
    LOG(INFO) << "[s_tir][softmax_repair][hit] scale=" << scale << ", h_expr=" << h_expr
              << ", num_incomplete_buffers=" << buf_and_vx.size();
    for (const auto& [buf_load, vx, vx_prime] : buf_and_vx) {
      LOG(INFO) << "[s_tir][softmax_repair][hit] buffer=" << buf_load->buffer->name
                << ", x=" << vx << ", x'=" << vx_prime;
    }
  }
  return ReduceRepairer(h_expr, r, buf_and_vx);
}

ReduceRepairer ReduceRepairer::DeriveFromBlockExpr(const CommReducer& reducer, PrimExpr combiner_rhs,
                                                   const ReduceBlockFrontier& frontier) {
  if (SoftmaxRepairLogEnabled()) {
    LOG(INFO) << "[s_tir][repair][enter] combiner_rhs=" << combiner_rhs;
  }
  auto softmax_repairer = DeriveSoftmaxRepairer(reducer, combiner_rhs, frontier);
  if (softmax_repairer.has_value()) {
    SoftmaxRepairLog("select", "Use softmax-specific repairer.");
    return softmax_repairer.value();
  }
  SoftmaxRepairLog("fail_fast", "Softmax repairer did not match; raise error.");
  TVM_FFI_ICHECK(false)
      << "Softmax repairer failed to match combiner RHS in matcher-only mode. "
      << "combiner_rhs=" << combiner_rhs;
  return ReduceRepairer();
}

SBlock ReduceRepairer::RewriteBlockExpr(SBlock block, const ffi::Map<Var, PrimExpr>& iv_transform,
                                        BufLoadRewriter buf_load_rewriter, PrimExpr load_condition,
                                        arith::Analyzer& analyzer, bool apply_to_lhs) const {
  int64_t repair_id = SoftmaxRepairLogEnabled() ? NextRepairRewriteId() : -1;
  if (!h_expr_.defined()) {
    if (SoftmaxRepairLogEnabled()) {
      LOG(INFO) << "[s_tir][repair][rewrite#" << repair_id << "] block=" << block->name_hint
                << ", skipped (identity repairer)";
    }
    return block;
  }
  auto red_match = MatchSelfReduction(std::nullopt, block, std::nullopt);
  BufferStore new_store = red_match.update;
  PrimExpr original_store_expr = red_match.update->value;
  ffi::Array<BufferRegion> old_reads = block->reads;
  ffi::Array<BufferRegion> old_writes = block->writes;

  ffi::Map<Var, PrimExpr> vx_to_expr;
  for (const auto& item : buf_and_vx_) {
    BufferLoad old_buf_load = std::get<0>(item);
    Var x = std::get<1>(item);
    Var x_prime = std::get<2>(item);
    auto new_buf_load = Downcast<BufferLoad>(Substitute(old_buf_load, iv_transform));
    auto [prev_buf_load, curr_buf_load] = buf_load_rewriter(new_buf_load);
    vx_to_expr.Set(x, prev_buf_load);
    vx_to_expr.Set(x_prime, curr_buf_load);
  }

  PrimExpr our_expr = red_match.rhs;
  PrimExpr their_expr = red_match.lhs;
  if (apply_to_lhs) {
    std::swap(our_expr, their_expr);
  }
  vx_to_expr.Set(vr_, our_expr);

  PrimExpr new_expr = Substitute(h_expr_, vx_to_expr);
  if (load_condition.defined()) {
    new_expr = Select(load_condition, new_expr, our_expr);
  }
  new_expr = analyzer.Simplify(new_expr);

  PrimExpr lhs_expr = their_expr;
  PrimExpr rhs_expr = new_expr;
  if (apply_to_lhs) {
    std::swap(lhs_expr, rhs_expr);
  }
  PrimExpr full_expr = red_match.reducer->operator()({lhs_expr}, {rhs_expr})[0];
  if (SoftmaxRepairLogEnabled()) {
    LOG(INFO) << "[s_tir][repair][rewrite#" << repair_id << "] block=" << block->name_hint
              << ", apply_to_lhs=" << apply_to_lhs;
    LOG(INFO) << "[s_tir][repair][rewrite#" << repair_id << "] original_lhs=" << red_match.lhs
              << ", original_rhs=" << red_match.rhs;
    LOG(INFO) << "[s_tir][repair][rewrite#" << repair_id << "] store_before=" << original_store_expr;
    LOG(INFO) << "[s_tir][repair][rewrite#" << repair_id << "] repaired_component=" << new_expr;
    LOG(INFO) << "[s_tir][repair][rewrite#" << repair_id << "] store_after=" << full_expr;
    if (block->name_hint == "T_batch_matmul_NN") {
      LOG(INFO) << "[s_tir][repair][b5#" << repair_id
                << "] matched_incomplete_buffers=" << buf_and_vx_.size();
      for (const auto& item : buf_and_vx_) {
        BufferLoad old_buf_load = std::get<0>(item);
        Var x = std::get<1>(item);
        Var x_prime = std::get<2>(item);
        LOG(INFO) << "[s_tir][repair][b5#" << repair_id << "] buffer=" << old_buf_load->buffer->name
                  << ", x=" << x << ", x'=" << x_prime;
      }
    }
  }
  new_store.CopyOnWrite()->value = full_expr;

  {
    auto block_ptr = block.CopyOnWrite();
    block_ptr->body = new_store;
    ffi::Map<Var, Buffer> empty_map;
    auto rw_regions = GetSBlockReadWriteRegion(ffi::GetRef<SBlock>(block_ptr), empty_map);
    block_ptr->reads = rw_regions[0].empty() ? old_reads : rw_regions[0];
    block_ptr->writes = rw_regions[1].empty() ? old_writes : rw_regions[1];
    block_ptr->reads = EnsureReadsCoverBufferLoads(block_ptr->reads, block_ptr->body);

    // Ensure incomplete/frontier buffers referenced by the repaired expression are
    // reflected in block reads. This keeps subsequent split_scan_buffer rewrites
    // able to locate and replace scan-buffer accesses.
    auto has_read_buffer = [&](const Buffer& buffer) {
      for (const BufferRegion& region : block_ptr->reads) {
        if (region->buffer.same_as(buffer)) {
          return true;
        }
      }
      return false;
    };
    for (const auto& item : buf_and_vx_) {
      BufferLoad old_buf_load = std::get<0>(item);
      if (has_read_buffer(old_buf_load->buffer)) {
        continue;
      }
      ffi::Array<Range> full_region;
      full_region.reserve(old_buf_load->buffer->shape.size());
      for (const PrimExpr& dim : old_buf_load->buffer->shape) {
        full_region.push_back(Range::FromMinExtent(0, dim));
      }
      block_ptr->reads.push_back(BufferRegion(old_buf_load->buffer, full_region));
    }
  }
  if (SoftmaxRepairLogEnabled()) {
    auto RegionNames = [](const ffi::Array<BufferRegion>& regions) {
      std::ostringstream os;
      for (int i = 0, n = static_cast<int>(regions.size()); i < n; ++i) {
        if (i) {
          os << ", ";
        }
        os << regions[i]->buffer->name;
      }
      return os.str();
    };
    LOG(INFO) << "[s_tir][repair][rewrite#" << repair_id << "] reads: "
              << old_reads.size() << " -> " << block->reads.size() << " ["
              << RegionNames(old_reads) << "] -> [" << RegionNames(block->reads) << "]";
    LOG(INFO) << "[s_tir][repair][rewrite#" << repair_id << "] writes: "
              << old_writes.size() << " -> " << block->writes.size() << " ["
              << RegionNames(old_writes) << "] -> [" << RegionNames(block->writes) << "]";
  }
  return block;
}

SBlockRealize WithAnnotation(SBlockRealize block_realize, const ffi::String& attr_name,
                             const ObjectRef& value) {
  auto br_ptr = block_realize.CopyOnWrite();
  br_ptr->block = s_tir::WithAnnotation(br_ptr->block.get(), attr_name, value);
  return block_realize;
}

struct RFactorInternalProducts {
  Buffer rf_buffer;
  StmtSRef rf_block_sref;
  WriteBackBlockCreator wb_block_creator;
};

RFactorInternalProducts RFactorInternal(ScheduleState self, const StmtSRef& scope_root_sref,
                                        const StmtSRef& block_sref, const StmtSRef& loop_sref,
                                        int factor_axis, bool add_annotations) {
  auto loops = GetLoops(block_sref);
  std::vector<For> inner_loops;
  auto it = std::find(loops.begin(), loops.end(), loop_sref);
  TVM_FFI_ICHECK(it != loops.end()) << "Target loop is not an ancestor of block";
  for (auto jt = it + 1; jt != loops.end(); ++jt) {
    inner_loops.push_back(ffi::GetRef<For>(TVM_SREF_TO_FOR(*jt)));
  }
  TVM_FFI_ICHECK(!inner_loops.empty()) << "Rolling-update expects loop_sref not innermost";
  auto loop = ffi::GetRef<For>(TVM_SREF_TO_FOR(loop_sref));
  auto block_realize = GetSBlockRealize(self, block_sref);
  auto block = block_realize->block;
  std::unordered_set<const VarNode*> reduce_loop_vars;
  GetVarsTouchedByBlockIters(block_realize, nullptr, &reduce_loop_vars);

  auto red_match = MatchSelfReduction(self, block, std::nullopt);
  auto buf_store = red_match.update;
  factor_axis = FactorAxisOutOfRangeError::CheckAndUpdate(self->mod, buf_store->buffer, factor_axis);
  ffi::Array<Buffer> rf_buffers = CreateRFactorBuffers({buf_store}, factor_axis, loop.get());
  TVM_FFI_ICHECK_EQ(rf_buffers.size(), 1);

  auto loopvars2loop = GetLoopVar2LoopMap(LoopSRefs2Loops(loops));
  RFactorBlockCreator rf_block_creator(block_realize, loop, {buf_store}, red_match.reducer,
                                       rf_buffers, loopvars2loop, factor_axis, {red_match.rhs});
  rf_block_creator.CreateBlock();
  auto rf_br = rf_block_creator.new_block_realize_;
  if (add_annotations) {
    rf_br = WithAnnotation(
        rf_br, tir::attr::tir_rfactor_data,
        ffi::Array<ObjectRef>{Bool(false), red_match.update->buffer, Integer(factor_axis)});
  }
  Stmt rf_body = CreateLoopOutsideRfactorBlock(rf_br, inner_loops);

  WriteBackBlockCreator wb_block_creator(block_realize, loop, {buf_store}, red_match.reducer,
                                         rf_buffers, std::move(rf_block_creator.additional_iter_),
                                         {red_match.lhs},
                                         std::move(rf_block_creator.rf_buf_access_indices_));
  wb_block_creator.CreateBlock();
  auto wb_br = wb_block_creator.new_block_realize_;
  if (add_annotations) {
    wb_br = WithAnnotation(wb_br, tir::attr::tir_rfactor_data,
                           ffi::Array<ObjectRef>{Bool(true), rf_buffers[0], Integer(factor_axis)});
  }

  SBlock old_scope_root_block = ffi::GetRef<SBlock>(TVM_SREF_TO_SBLOCK(scope_root_sref));
  auto new_scope_root_block =
      BlockReplacer::Replace(old_scope_root_block, rf_body, inner_loops[0], wb_br, block_realize,
                             loop, reduce_loop_vars, loopvars2loop, rf_buffers);
  self->Replace(scope_root_sref, new_scope_root_block,
                {{old_scope_root_block, new_scope_root_block}, {block, wb_br->block}});
  auto new_rf_sref = self->stmt2ref.at(rf_br->block.get());

  return RFactorInternalProducts{rf_buffers[0], new_rf_sref, wb_block_creator};
}

}  // namespace

StmtSRef RollingUpdate(ScheduleState self, const StmtSRef& block_sref, const StmtSRef& loop_sref,
                       int factor_axis) {
  // Step 1. Find reduce frontier and topological order.
  StmtSRef scope_root_sref = GetScopeRoot(self, block_sref, /*require_stage_pipeline=*/false);
  auto [frontier, topo_order] =
      RollingUpdateBlockFrontier::Build(self, block_sref, loop_sref, scope_root_sref, factor_axis);

  // Step 2. Convert frontier reductions to scan form.
  frontier.ApplyAllReduceToScan(self, loop_sref);

  // Step 3. Mock-inline topo chain into target block and derive repairer.
  arith::Analyzer analyzer;
  auto new_b0 = MockInlineBlocks(self, topo_order);
  auto red_match = MatchSelfReduction(self, new_b0, std::nullopt);
  auto repairer = ReduceRepairer::DeriveFromBlockExpr(red_match.reducer,
                                                      analyzer.Simplify(red_match.rhs), frontier);

  // Step 4. Reverse-compute-at all blocks in topo_order to target loop.
  for (const StmtSRef& cur_sref : topo_order) {
    bool under_loop = GetSRefLowestCommonAncestor({cur_sref, loop_sref}).same_as(loop_sref);
    if (!under_loop) {
      s_tir::UnsafeReverseComputeAt(self, cur_sref, loop_sref, /*preserve_unit_loops=*/true);
    }
  }

  // Step 5. RFactor on target loop.
  auto rfactor_result = RFactorInternal(self, scope_root_sref, block_sref, loop_sref, factor_axis,
                                        /*add_annotations=*/false);

  // Step 6. Rewrite write-back block using derived repairer.
  auto wb_block = ffi::GetRef<SBlock>(TVM_SREF_TO_SBLOCK(block_sref));
  Var rf_iv_var = wb_block->iter_vars[0]->var;
  auto iv_var_map = rfactor_result.wb_block_creator.GetVarMap();
  SBlock new_wb_block = repairer.RewriteBlockExpr(
      wb_block, iv_var_map,
      [&, &frontier = frontier](const BufferLoad& buf_load) {
        size_t rf_dim = frontier.GetScanDim(buf_load->buffer).value();
        BufferLoad prev_buf_load = buf_load;
        prev_buf_load.CopyOnWrite()->indices.Set(rf_dim, rf_iv_var - 1);
        BufferLoad curr_buf_load = buf_load;
        curr_buf_load.CopyOnWrite()->indices.Set(rf_dim, rf_iv_var);
        return std::make_pair(prev_buf_load, curr_buf_load);
      },
      /*load_condition=*/rf_iv_var > 0, analyzer, /*apply_to_lhs=*/true);
  self->Replace(block_sref, new_wb_block, {{wb_block, new_wb_block}});
  return rfactor_result.rf_block_sref;
}

StmtSRef SplitKUpdate(ScheduleState self, const StmtSRef& block_sref, const StmtSRef& loop_sref,
                      int factor_axis) {
  // Step 1. Find reduce frontier and topological order.
  StmtSRef scope_root_sref = GetScopeRoot(self, block_sref, /*require_stage_pipeline=*/false);
  // Rebuild producer/consumer relation before frontier walk. Previous split-k steps may have
  // moved/replaced blocks (e.g. reverse-compute-root), and stale scope info can drop producers.
  self->UpdateScopeSBlockInfo(GetSBlockRealize(self, scope_root_sref));
  auto [frontier, topo_order] =
      SplitKBlockFrontier::Build(self, block_sref, loop_sref, scope_root_sref);

  // Step 2. Substitute reads from previous write-back buffers with rfactor buffers,
  // then move topo blocks under the target loop.
  std::vector<bool> block_modified(topo_order.size(), false);
  for (size_t i = 0; i < topo_order.size(); ++i) {
    block_modified[i] = frontier.InitiateBlockBufferSubst(self, topo_order[i], loop_sref);
  }
  self->UpdateScopeSBlockInfo(GetSBlockRealize(self, scope_root_sref));
  for (size_t i = 0; i < topo_order.size(); ++i) {
    const StmtSRef& cur_sref = topo_order[i];
    bool under_loop = GetSRefLowestCommonAncestor({cur_sref, loop_sref}).same_as(loop_sref);
    if (!under_loop) {
      s_tir::UnsafeReverseComputeAt(self, cur_sref, loop_sref, /*preserve_unit_loops=*/true);
    }
    if (block_modified[i]) {
      frontier.FinishBlockBufferSubst(self, cur_sref, loop_sref);
    }
  }

  // Step 3. Mock-inline topo chain into target block and derive repairer.
  arith::Analyzer analyzer;
  auto new_b0 = MockInlineBlocks(self, topo_order);
  auto red_match = MatchSelfReduction(self, new_b0, std::nullopt);
  auto repairer = ReduceRepairer::DeriveFromBlockExpr(red_match.reducer,
                                                      analyzer.Simplify(red_match.rhs), frontier);

  // Step 4. RFactor on target loop, with split-k annotations.
  // Refresh target/root srefs after step-2 movement/substitution so rfactor sees current IR.
  ffi::String target_block_name = TVM_SREF_TO_SBLOCK(block_sref)->name_hint;
  StmtSRef cur_block_sref = FindUniqueBlockByName(self, target_block_name);
  StmtSRef cur_scope_root_sref =
      GetScopeRoot(self, cur_block_sref, /*require_stage_pipeline=*/false);
  auto rfactor_result = RFactorInternal(self, cur_scope_root_sref, cur_block_sref, loop_sref,
                                        factor_axis, /*add_annotations=*/true);

  // Step 5. Rewrite write-back block using derived repairer.
  auto wb_block = ffi::GetRef<SBlock>(TVM_SREF_TO_SBLOCK(cur_block_sref));
  Var rf_iv_var = wb_block->iter_vars[0]->var;
  auto iv_var_map = rfactor_result.wb_block_creator.GetVarMap();
  SBlock new_wb_block = repairer.RewriteBlockExpr(
      wb_block, iv_var_map,
      [&, &frontier = frontier](const BufferLoad& buf_load) {
        auto [wb_buffer, rf_dim] = frontier.GetWBBufferFromRFBuffer(buf_load->buffer).value();
        BufferLoad prev_buf_load = buf_load;
        prev_buf_load.CopyOnWrite()->indices.Set(rf_dim, rf_iv_var);
        ffi::Array<PrimExpr> curr_indices = buf_load->indices;
        curr_indices.erase(curr_indices.begin() + rf_dim);
        BufferLoad curr_buf_load(wb_buffer, curr_indices);
        return std::make_pair(prev_buf_load, curr_buf_load);
      },
      /*load_condition=*/PrimExpr(), analyzer, /*apply_to_lhs=*/false);
  self->Replace(cur_block_sref, new_wb_block, {{wb_block, new_wb_block}});

  // Step 6. Pull write-back block out to scope root for stable split-k accumulation semantics.
  StmtSRef new_wb_sref = self->stmt2ref.at(new_wb_block.get());
  s_tir::ReverseComputeRoot(self, new_wb_sref);
  return rfactor_result.rf_block_sref;
}

/******** InstructionKind Registration ********/

struct DecomposeReductionTraits : public UnpackedInstTraits<DecomposeReductionTraits> {
  static constexpr const char* kName = "DecomposeReduction";
  static constexpr bool kIsPure = false;

 private:
  static constexpr size_t kNumInputs = 2;
  static constexpr size_t kNumAttrs = 0;
  static constexpr size_t kNumDecisions = 0;

  static SBlockRV UnpackedApplyToSchedule(Schedule sch, SBlockRV block_rv, LoopRV loop_rv) {
    return sch->DecomposeReduction(block_rv, loop_rv);
  }

  static ffi::String UnpackedAsPython(ffi::Array<ffi::String> outputs, ffi::String block_rv,
                                      ffi::String loop_rv) {
    PythonAPICall py("decompose_reduction");
    py.Input("block", block_rv);
    py.Input("loop", loop_rv);
    py.SingleOutput(outputs);
    return py.Str();
  }

  template <typename>
  friend struct ::tvm::s_tir::UnpackedInstTraits;
};

struct RFactorTraits : public UnpackedInstTraits<RFactorTraits> {
  static constexpr const char* kName = "RFactor";
  static constexpr bool kIsPure = false;

 private:
  static constexpr size_t kNumInputs = 1;
  static constexpr size_t kNumAttrs = 1;
  static constexpr size_t kNumDecisions = 0;

  static SBlockRV UnpackedApplyToSchedule(Schedule sch, LoopRV loop_rv, Integer factor_axis) {
    return sch->RFactor(loop_rv, factor_axis->value);
  }

  static ffi::String UnpackedAsPython(ffi::Array<ffi::String> outputs, ffi::String loop_rv,
                                      Integer factor_axis) {
    PythonAPICall py("rfactor");
    py.Input("loop", loop_rv);
    py.Input("factor_axis", factor_axis->value);
    py.SingleOutput(outputs);
    return py.Str();
  }

  template <typename>
  friend struct ::tvm::s_tir::UnpackedInstTraits;
};

struct RollingUpdateTraits : public UnpackedInstTraits<RollingUpdateTraits> {
  static constexpr const char* kName = "RollingUpdate";
  static constexpr bool kIsPure = false;

 private:
  static constexpr size_t kNumInputs = 2;
  static constexpr size_t kNumAttrs = 1;
  static constexpr size_t kNumDecisions = 0;

  static SBlockRV UnpackedApplyToSchedule(Schedule sch, SBlockRV block_rv, LoopRV loop_rv,
                                          Integer factor_axis) {
    return sch->RollingUpdate(block_rv, loop_rv, factor_axis->value);
  }

  static ffi::String UnpackedAsPython(ffi::Array<ffi::String> outputs, ffi::String block_rv,
                                      ffi::String loop_rv, Integer factor_axis) {
    PythonAPICall py("rolling_update");
    py.Input("block", block_rv);
    py.Input("loop", loop_rv);
    py.Input("factor_axis", factor_axis->value);
    py.SingleOutput(outputs);
    return py.Str();
  }

  template <typename>
  friend struct ::tvm::s_tir::UnpackedInstTraits;
};

struct SplitKUpdateTraits : public UnpackedInstTraits<SplitKUpdateTraits> {
  static constexpr const char* kName = "SplitKUpdate";
  static constexpr bool kIsPure = false;

 private:
  static constexpr size_t kNumInputs = 2;
  static constexpr size_t kNumAttrs = 1;
  static constexpr size_t kNumDecisions = 0;

  static SBlockRV UnpackedApplyToSchedule(Schedule sch, SBlockRV block_rv, LoopRV loop_rv,
                                          Integer factor_axis) {
    return sch->SplitKUpdate(block_rv, loop_rv, factor_axis->value);
  }

  static ffi::String UnpackedAsPython(ffi::Array<ffi::String> outputs, ffi::String block_rv,
                                      ffi::String loop_rv, Integer factor_axis) {
    PythonAPICall py("split_k_update");
    py.Input("block", block_rv);
    py.Input("loop", loop_rv);
    py.Input("factor_axis", factor_axis->value);
    py.SingleOutput(outputs);
    return py.Str();
  }

  template <typename>
  friend struct ::tvm::s_tir::UnpackedInstTraits;
};

struct SplitScanBufferTraits : public UnpackedInstTraits<SplitScanBufferTraits> {
  static constexpr const char* kName = "SplitScanBuffer";
  static constexpr bool kIsPure = false;

 private:
  static constexpr size_t kNumInputs = 2;
  static constexpr size_t kNumAttrs = 1;
  static constexpr size_t kNumDecisions = 0;

  static ffi::Array<SBlockRV> UnpackedApplyToSchedule(Schedule sch, SBlockRV block_rv,
                                                      LoopRV loop_rv, Integer write_buffer_index) {
    return sch->SplitScanBuffer(block_rv, loop_rv, write_buffer_index->value);
  }

  static ffi::String UnpackedAsPython(ffi::Array<ffi::String> outputs, ffi::String block_rv,
                                      ffi::String loop_rv, Integer write_buffer_index) {
    PythonAPICall py("split_scan_buffer");
    py.Input("block", block_rv);
    py.Input("loop", loop_rv);
    py.Input("write_buffer_index", write_buffer_index->value);
    py.OutputList(outputs);
    return py.Str();
  }

  template <typename>
  friend struct ::tvm::s_tir::UnpackedInstTraits;
};

TVM_REGISTER_INST_KIND_TRAITS(RFactorTraits);
TVM_REGISTER_INST_KIND_TRAITS(DecomposeReductionTraits);
TVM_REGISTER_INST_KIND_TRAITS(RollingUpdateTraits);
TVM_REGISTER_INST_KIND_TRAITS(SplitKUpdateTraits);
TVM_REGISTER_INST_KIND_TRAITS(SplitScanBufferTraits);

/******** FFI ********/

TVM_FFI_STATIC_INIT_BLOCK() {
  namespace refl = tvm::ffi::reflection;
  refl::GlobalDef().def(
      "s_tir.schedule.RegisterReducer",
      [](int n_buffers, ffi::Function combiner_getter, ffi::Function identity_getter) {
        ReducerRegistry::RegisterReducer(n_buffers, std::move(combiner_getter),
                                         std::move(identity_getter));
      });
}

}  // namespace s_tir
}  // namespace tvm
