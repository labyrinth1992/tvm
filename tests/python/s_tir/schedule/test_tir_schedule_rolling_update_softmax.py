# Licensed to the Apache Software Foundation (ASF) under one
# or more contributor license agreements.  See the NOTICE file
# distributed with this work for additional information
# regarding copyright ownership.  The ASF licenses this file
# to you under the Apache License, Version 2.0 (the
# "License"); you may not use this file except in compliance
# with the License.  You may obtain a copy of the License at
#
#   http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing,
# software distributed under the License is distributed on an
# "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY
# KIND, either express or implied.  See the License for the
# specific language governing permissions and limitations
# under the License.
# pylint: disable=missing-function-docstring,missing-module-docstring

from dataclasses import dataclass
from typing import Iterable

import numpy as np
import pytest
import tvm
import tvm.testing
from tvm import te, tir
from tvm.tir.stmt_functor import post_order_visit
from tvm.topi.utils import get_const_tuple


def batch_matmul(lhs: te.Tensor, rhs: te.Tensor, rhs_trans: bool, out_dtype: str) -> te.Tensor:
    *abatch, ai, ak = get_const_tuple(lhs.shape)
    if rhs_trans:
        *bbatch, bj, bk = get_const_tuple(rhs.shape)
    else:
        *bbatch, bk, bj = get_const_tuple(rhs.shape)
    assert ak == bk and abatch == bbatch
    k = te.reduce_axis((0, ak), name="k")

    def compute_impl(*ax):
        *baxes, i, j = ax
        lhs_indices = (*baxes, i, k)
        rhs_indices = (*baxes, j, k) if rhs_trans else (*baxes, k, j)
        return te.sum(
            lhs[lhs_indices].astype(out_dtype) * rhs[rhs_indices].astype(out_dtype),
            axis=k,
        )

    name = "T_batch_matmul_NT" if rhs_trans else "T_batch_matmul_NN"
    return te.compute(abatch + [ai, bj], compute_impl, name=name, tag="batch_matmul")


def softmax(xs: te.Tensor) -> tuple[te.Tensor, te.Tensor]:
    reduced_shape = xs.shape[:-1]
    k = te.reduce_axis((0, xs.shape[-1]), name="k")
    s_max = te.compute(reduced_shape, lambda *i: te.max(xs(*i, k), axis=k), name="T_softmax_maxelem")
    s_exp = te.compute(
        xs.shape,
        lambda *axes: te.exp(xs(*axes) - s_max(*axes[:-1])),
        name="T_softmax_exp",
    )
    s_expsum = te.compute(
        reduced_shape,
        lambda *axes: te.sum(s_exp(*axes, k), axis=k),
        name="T_softmax_expsum",
    )
    return s_exp, s_expsum


def create_general_attention(shape: tuple[int, int, int, int, int]) -> tvm.IRModule:
    b, n, qs, kvs, h = shape
    q = te.placeholder((b, n, qs, h), "float16", name="q")
    k = te.placeholder((b, n, kvs, h), "float16", name="k")
    v = te.placeholder((b, n, kvs, h), "float16", name="v")

    p = batch_matmul(q, k, rhs_trans=True, out_dtype="float32")
    scale = tir.const(h**-0.5, "float32")
    s = te.compute(p.shape, lambda *ax: p(*ax) * scale, name="T_score_mod")
    s_exp, s_expsum = softmax(s)
    s_exp_cast = te.compute(
        p.shape, lambda *axes: s_exp(*axes).astype(q.dtype), name="T_softmax_exp_cast"
    )
    sv = batch_matmul(s_exp_cast, v, rhs_trans=False, out_dtype="float32")
    sv = te.compute(sv.shape, lambda *axes: sv(*axes) / s_expsum(*axes[:-1]), name="T_softmax_norm")
    o = te.compute(sv.shape, lambda *i: sv(*i).astype(q.dtype), name="T_cast")
    func = te.create_prim_func([q, k, v, o])
    return tvm.IRModule({"neptune_attention": func})


def create_attention_expsum(shape: tuple[int, int, int, int, int]) -> tvm.IRModule:
    b, n, qs, kvs, h = shape
    q = te.placeholder((b, n, qs, h), "float16", name="q")
    k = te.placeholder((b, n, kvs, h), "float16", name="k")
    p = batch_matmul(q, k, rhs_trans=True, out_dtype="float32")
    scale = tir.const(h**-0.5, "float32")
    s = te.compute(p.shape, lambda *ax: p(*ax) * scale, name="T_score_mod")
    _s_exp, s_expsum = softmax(s)
    out = te.compute(s_expsum.shape, lambda *i: s_expsum(*i), name="T_out_expsum")
    func = te.create_prim_func([q, k, out])
    return tvm.IRModule({"neptune_attention_expsum": func})


def create_attention_expsum_poly(shape: tuple[int, int, int, int, int]) -> tvm.IRModule:
    b, n, qs, kvs, h = shape
    q = te.placeholder((b, n, qs, h), "float16", name="q")
    k = te.placeholder((b, n, kvs, h), "float16", name="k")
    p = batch_matmul(q, k, rhs_trans=True, out_dtype="float32")
    scale = tir.const(h**-0.5, "float32")
    s = te.compute(p.shape, lambda *ax: p(*ax) * scale, name="T_score_mod")
    reduced_shape = s.shape[:-1]
    kk = te.reduce_axis((0, s.shape[-1]), name="k")
    s_max = te.compute(reduced_shape, lambda *i: te.max(s(*i, kk), axis=kk), name="T_softmax_maxelem")
    s_poly = te.compute(
        s.shape,
        lambda *axes: (s(*axes) - s_max(*axes[:-1])) * (s(*axes) - s_max(*axes[:-1])),
        name="T_softmax_exp",
    )
    s_expsum = te.compute(
        reduced_shape,
        lambda *axes: te.sum(s_poly(*axes, kk), axis=kk),
        name="T_softmax_expsum",
    )
    out = te.compute(s_expsum.shape, lambda *i: s_expsum(*i), name="T_out_expsum")
    func = te.create_prim_func([q, k, out])
    return tvm.IRModule({"neptune_attention_expsum_poly": func})


def create_attention_expsum_bad_exp(shape: tuple[int, int, int, int, int]) -> tvm.IRModule:
    b, n, qs, kvs, h = shape
    q = te.placeholder((b, n, qs, h), "float16", name="q")
    k = te.placeholder((b, n, kvs, h), "float16", name="k")
    p = batch_matmul(q, k, rhs_trans=True, out_dtype="float32")
    scale = tir.const(h**-0.5, "float32")
    s = te.compute(p.shape, lambda *ax: p(*ax) * scale, name="T_score_mod")
    reduced_shape = s.shape[:-1]
    kk = te.reduce_axis((0, s.shape[-1]), name="k")
    s_max = te.compute(reduced_shape, lambda *i: te.max(s(*i, kk), axis=kk), name="T_softmax_maxelem")
    s_exp = te.compute(
        s.shape,
        lambda *axes: te.exp((s(*axes) - s_max(*axes[:-1])) * (s(*axes) - s_max(*axes[:-1]))),
        name="T_softmax_exp",
    )
    s_expsum = te.compute(
        reduced_shape,
        lambda *axes: te.sum(s_exp(*axes, kk), axis=kk),
        name="T_softmax_expsum",
    )
    out = te.compute(s_expsum.shape, lambda *i: s_expsum(*i), name="T_out_expsum")
    func = te.create_prim_func([q, k, out])
    return tvm.IRModule({"neptune_attention_expsum_bad_exp": func})


def create_layernorm_variance(shape: tuple[int, int]) -> tvm.IRModule:
    b, n = shape
    x = te.placeholder((b, n), "float32", name="x")
    k = te.reduce_axis((0, n), name="k")
    mean_sum = te.compute((b,), lambda i: te.sum(x[i, k], axis=k), name="T_mean_sum")
    mean = te.compute((b,), lambda i: mean_sum[i] / tir.const(float(n), "float32"), name="T_mean")
    kk = te.reduce_axis((0, n), name="k2")
    var_sum = te.compute(
        (b,),
        lambda i: te.sum(
            te.exp((x[i, kk] - mean[i]) * (x[i, kk] - mean[i])),
            axis=kk,
        ),
        name="T_var",
    )
    var = te.compute((b,), lambda i: var_sum[i] / tir.const(float(n), "float32"), name="T_var_norm")
    out = te.compute((b,), lambda i: var[i], name="T_out")
    func = te.create_prim_func([x, out])
    return tvm.IRModule({"layernorm_var": func})


def tile_loops(sch: tvm.s_tir.Schedule, loops: list, factors: list[int]):
    assert len(loops) == len(factors)
    outer, inner = [], []
    for loop_rv, factor in zip(loops, factors):
        lo, li = sch.split(loop_rv, factors=[None, factor])
        outer.append(lo)
        inner.append(li)
    sch.reorder(*outer, *inner)
    return outer


def bind_block_idx(sch: tvm.s_tir.Schedule, loops: list):
    if not loops:
        return
    names = ["blockIdx.z", "blockIdx.y", "blockIdx.x"]
    loops = list(loops)
    while loops and len(names) > 1:
        sch.bind(loops.pop(), names.pop())
    if len(loops) > 1:
        sch.bind(sch.fuse(*loops), names[0])
    elif len(loops) == 1:
        sch.bind(loops[0], names[0])


@dataclass
class IRSnapshot:
    block_names: list[str]
    scan_blocks: list[tuple[str, int]]
    alloc_buffers: list[str]


def _collect_snapshot(func: tir.PrimFunc) -> IRSnapshot:
    block_names: list[str] = []
    scan_blocks: list[tuple[str, int]] = []
    alloc_buffers: set[str] = set()

    def visitor(node):
        if isinstance(node, tir.SBlock):
            block_names.append(node.name_hint)
            for b in node.alloc_buffers:
                alloc_buffers.add(str(b.name))
            for k, v in node.annotations.items():
                if str(k) == "tir.scan_buffer_dim":
                    scan_blocks.append((node.name_hint, int(v)))

    post_order_visit(func.body, visitor)
    return IRSnapshot(
        block_names=block_names,
        scan_blocks=scan_blocks,
        alloc_buffers=sorted(alloc_buffers),
    )


def _require_contains_all(observed: Iterable[str], required: Iterable[str], label: str) -> None:
    observed_set = set(observed)
    missing = [x for x in required if x not in observed_set]
    if missing:
        raise AssertionError(f"Missing {label}: {missing}")


def _prepare_attention_like_schedule(sch: tvm.s_tir.Schedule):
    # We schedule around the softmax chain because rolling_update expects a
    # reduction target whose producer frontier contains the softmax dependency.
    b0 = sch.get_sblock("T_batch_matmul_NT")
    b1 = sch.get_sblock("T_score_mod")
    b2 = sch.get_sblock("T_softmax_maxelem")
    b6 = sch.get_sblock("T_softmax_expsum")
    *axes, i, j, _k = sch.get_loops(b0)
    i0, j0 = tile_loops(sch, [i, j], [128, 32])
    sch.compute_at(sch.cache_read(b0, 0, "shared"), i0)
    _ = axes
    # Place score_mod under j0 so b2/b6 share a loop context where the selected
    # loop var is legal for rolling_update frontier construction.
    sch.reverse_compute_at(b1, j0)
    return b2, b6, j0


def test_rolling_update_flash_like_chain_smoke():
    mod = create_general_attention((1, 1, 128, 128, 64))
    sch = tvm.s_tir.Schedule(mod, debug_mask="none")
    sch.work_on("neptune_attention")

    b0 = sch.get_sblock("T_batch_matmul_NT")
    b1 = sch.get_sblock("T_score_mod")
    b2 = sch.get_sblock("T_softmax_maxelem")
    b6 = sch.get_sblock("T_softmax_expsum")

    # Prelude aligned with the minimal neptune script.
    *axes, i, j, _k = sch.get_loops(b0)
    i0, j0 = tile_loops(sch, [i, j], [128, 32])
    sch.compute_at(sch.cache_read(b0, 0, "shared"), i0)
    bind_block_idx(sch, [*axes, i0])
    sch.reverse_compute_at(b1, j0)

    gv = list(sch.mod.get_global_vars())[0]
    snap0 = _collect_snapshot(sch.mod[gv])

    sch.rolling_update(b2, j0, factor_axis=0)
    snap1 = _collect_snapshot(sch.mod[gv])
    _require_contains_all(snap1.block_names, ["T_softmax_maxelem_rf"], "step1 rfactor block")
    _require_contains_all(snap1.alloc_buffers, ["T_softmax_maxelem.rf"], "step1 alloc buffer")

    sch.rolling_update(b6, j0, factor_axis=0)
    snap2 = _collect_snapshot(sch.mod[gv])
    _require_contains_all(snap2.block_names, ["T_softmax_expsum_rf"], "step2 rfactor block")
    assert ("T_softmax_maxelem", 0) in snap2.scan_blocks
    assert len(snap2.block_names) >= len(snap0.block_names)

    sch.split_scan_buffer(b2, j0, 0)
    snap3 = _collect_snapshot(sch.mod[gv])
    assert any(name.endswith(".prev") for name in snap3.alloc_buffers)
    assert any(name.endswith(".next") for name in snap3.alloc_buffers)

    sch.decompose_reduction(b6, j0)
    snap4 = _collect_snapshot(sch.mod[gv])
    _require_contains_all(
        snap4.block_names,
        ["T_softmax_expsum_init", "T_softmax_expsum_update"],
        "decomposed reduction blocks",
    )


def test_rolling_update_sum_reduction_raises():
    mod = create_attention_expsum_poly((1, 1, 128, 128, 64))
    sch = tvm.s_tir.Schedule(mod, debug_mask="none")
    sch.work_on("neptune_attention_expsum_poly")
    b2, b6, j0 = _prepare_attention_like_schedule(sch)
    # b2 is intentionally applied first to build the same frontier shape as
    # normal softmax; the mismatch is then isolated to b6 combiner semantics.
    sch.rolling_update(b2, j0, factor_axis=0)
    with pytest.raises(tvm.TVMError):
        sch.rolling_update(b6, j0, factor_axis=0)


def test_rolling_update_non_softmax_exp_raises():
    mod = create_attention_expsum_bad_exp((1, 1, 128, 128, 64))
    sch = tvm.s_tir.Schedule(mod, debug_mask="none")
    sch.work_on("neptune_attention_expsum_bad_exp")
    b2, b6, j0 = _prepare_attention_like_schedule(sch)
    # Same rationale as above: keep frontier/loop setup valid, then verify the
    # failing point is the softmax repair matcher for b6.
    sch.rolling_update(b2, j0, factor_axis=0)
    with pytest.raises(tvm.TVMError):
        sch.rolling_update(b6, j0, factor_axis=0)


def test_rolling_update_layernorm_raises():
    mod = create_layernorm_variance((8, 128))
    sch = tvm.s_tir.Schedule(mod, debug_mask="none")
    sch.work_on("layernorm_var")
    b_var = sch.get_sblock("T_var")
    i0, k0 = sch.get_loops(b_var)
    ko, ki = sch.split(k0, factors=[None, 32])
    sch.reorder(i0, ko, ki)
    # This is a precondition-negative case: choose ko (an outer split loop) so
    # rolling_update fails before softmax template matching.
    with pytest.raises(tvm.TVMError):
        sch.rolling_update(b_var, ko, factor_axis=0)


@tvm.testing.requires_llvm
def test_rolling_update_flash_like_chain_numerical_equivalence():
    shape = (1, 1, 128, 128, 64)

    # Baseline module (before rolling-update related transforms).
    mod_before = create_attention_expsum(shape)

    # Transformed module (rolling_update/split_scan_buffer/decompose_reduction applied).
    mod_after = create_attention_expsum(shape)
    # Step 1) Build the same prelude schedule context used by the attention path.
    sch = tvm.s_tir.Schedule(mod_after, debug_mask="none")
    sch.work_on("neptune_attention_expsum")
    b0 = sch.get_sblock("T_batch_matmul_NT")
    b1 = sch.get_sblock("T_score_mod")
    b2 = sch.get_sblock("T_softmax_maxelem")
    b6 = sch.get_sblock("T_softmax_expsum")
    *axes, i, j, _k = sch.get_loops(b0)
    i0, j0 = tile_loops(sch, [i, j], [128, 32])
    sch.compute_at(sch.cache_read(b0, 0, "shared"), i0)
    # Keep this test CPU-build friendly: no GPU thread binding here.
    _ = axes
    # reverse_compute_at aligns score_mod with j0 so the softmax blocks share
    # the same loop context that rolling_update expects.
    sch.reverse_compute_at(b1, j0)
    # Step 2) Apply rolling_update to max/sum and finish with the post-ops used in practice.
    # The update order follows online softmax dependencies: running max (b2)
    # must be materialized before exp-sum (b6) repair.
    sch.rolling_update(b2, j0, factor_axis=0)
    sch.rolling_update(b6, j0, factor_axis=0)
    sch.split_scan_buffer(b2, j0, 0)
    # decompose_reduction exposes init/update blocks explicitly so the reduced
    # recurrence form matches the expected lowered execution structure.
    sch.decompose_reduction(b6, j0)
    mod_after = sch.mod
    # Step 3) Lower both versions and compare runtime outputs.
    f_before = tvm.compile(mod_before, target="llvm")
    f_after = tvm.compile(mod_after, target="llvm")

    rng = np.random.default_rng(0)
    q_np = rng.standard_normal((shape[0], shape[1], shape[2], shape[4]), dtype=np.float32).astype(
        "float16"
    )
    k_np = rng.standard_normal((shape[0], shape[1], shape[3], shape[4]), dtype=np.float32).astype(
        "float16"
    )

    dev = tvm.cpu(0)
    q = tvm.runtime.tensor(q_np, dev)
    k = tvm.runtime.tensor(k_np, dev)

    out_shape = (shape[0], shape[1], shape[2])
    out_before = tvm.runtime.tensor(np.empty(out_shape, dtype="float32"), dev)
    out_after = tvm.runtime.tensor(np.empty(out_shape, dtype="float32"), dev)
    f_before(q, k, out_before)
    f_after(q, k, out_after)

    tvm.testing.assert_allclose(out_before.numpy(), out_after.numpy(), rtol=1e-5, atol=1e-5)


@tvm.testing.requires_llvm
def test_rolling_update_flash_like_chain_with_b5_numerical_equivalence():
    shape = (1, 1, 32, 32, 16)
    mod_before = create_general_attention(shape)
    mod_after = create_general_attention(shape)

    # Step 1) Build the full attention schedule context, including the value path (b5/b7/b8).
    sch = tvm.s_tir.Schedule(mod_after, debug_mask="none")
    sch.work_on("neptune_attention")
    b0 = sch.get_sblock("T_batch_matmul_NT")
    b1 = sch.get_sblock("T_score_mod")
    b2 = sch.get_sblock("T_softmax_maxelem")
    b5 = sch.get_sblock("T_batch_matmul_NN")
    b6 = sch.get_sblock("T_softmax_expsum")
    b7 = sch.get_sblock("T_softmax_norm")
    b8 = sch.get_sblock("T_cast")

    *axes, i, j, _k = sch.get_loops(b0)
    i0, j0 = tile_loops(sch, [i, j], [32, 16])
    sch.compute_at(sch.cache_read(b0, 0, "shared"), i0)
    _ = axes
    # Keep the producer/consumer chain in j0 scope before rolling_update.
    sch.reverse_compute_at(b1, j0)
    # Step 2) Apply rolling_update on the max/sum chain and on b5, then complete follow-up placement.
    # Order is semantic: b2 (running max) -> b6 (running exp-sum) -> b5
    # (value accumulation), matching flash-like online attention recurrence.
    sch.rolling_update(b2, j0, factor_axis=0)
    sch.rolling_update(b6, j0, factor_axis=0)
    sch.rolling_update(b5, j0, factor_axis=0)
    sch.reverse_compute_at(b7, i0)
    sch.reverse_compute_at(b8, i0)
    sch.split_scan_buffer(b2, j0, 0)
    # Decompose repaired reductions to explicit init/update forms for both the
    # value path (b5) and denominator path (b6).
    sch.decompose_reduction(b5, j0)
    sch.decompose_reduction(b6, j0)
    mod_after = sch.mod

    assert not tvm.ir.structural_equal(mod_before, mod_after)

    print(mod_before)
    print("==============================")
    print(mod_after)
    # Step 3) Lower both modules and validate numerical equivalence end-to-end.
    f_before = tvm.compile(mod_before, target="llvm")
    f_after = tvm.compile(mod_after, target="llvm")

    rng = np.random.default_rng(0)
    q_np = rng.standard_normal((shape[0], shape[1], shape[2], shape[4]), dtype=np.float32).astype(
        "float16"
    )
    k_np = rng.standard_normal((shape[0], shape[1], shape[3], shape[4]), dtype=np.float32).astype(
        "float16"
    )
    v_np = rng.standard_normal((shape[0], shape[1], shape[3], shape[4]), dtype=np.float32).astype(
        "float16"
    )

    dev = tvm.cpu(0)
    q = tvm.runtime.tensor(q_np, dev)
    k = tvm.runtime.tensor(k_np, dev)
    v = tvm.runtime.tensor(v_np, dev)
    out_shape = (shape[0], shape[1], shape[2], shape[4])
    out_before = tvm.runtime.tensor(np.empty(out_shape, dtype="float16"), dev)
    out_after = tvm.runtime.tensor(np.empty(out_shape, dtype="float16"), dev)
    f_before(q, k, v, out_before)
    f_after(q, k, v, out_after)

    tvm.testing.assert_allclose(
        out_before.numpy().astype("float32"),
        out_after.numpy().astype("float32"),
        rtol=2e-3,
        atol=2e-3,
    )
