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
    return tvm.IRModule({"fast_attention_expsum": func})


def create_general_attention(shape: tuple[int, int, int, int, int]) -> tvm.IRModule:
    b, n, qs, kvs, h = shape
    q = te.placeholder((b, n, qs, h), "float16", name="q")
    k = te.placeholder((b, n, kvs, h), "float16", name="k")
    v = te.placeholder((b, n, kvs, h), "float16", name="v")
    p = batch_matmul(q, k, rhs_trans=True, out_dtype="float32")
    scale = tir.const(h**-0.5, "float32")
    s = te.compute(p.shape, lambda *ax: p(*ax) * scale, name="T_score_mod")
    s_exp, s_expsum = softmax(s)
    s_exp_cast = te.compute(p.shape, lambda *axes: s_exp(*axes).astype(q.dtype), name="T_softmax_exp_cast")
    sv = batch_matmul(s_exp_cast, v, rhs_trans=False, out_dtype="float32")
    sv = te.compute(sv.shape, lambda *axes: sv(*axes) / s_expsum(*axes[:-1]), name="T_softmax_norm")
    o = te.compute(sv.shape, lambda *i: sv(*i).astype(q.dtype), name="T_cast")
    func = te.create_prim_func([q, k, v, o])
    return tvm.IRModule({"fast_attention": func})


def tile_loops(sch: tvm.s_tir.Schedule, loops: list, factors: list[int]):
    assert len(loops) == len(factors)
    outer, inner = [], []
    for loop_rv, factor in zip(loops, factors):
        lo, li = sch.split(loop_rv, factors=[None, factor])
        outer.append(lo)
        inner.append(li)
    sch.reorder(*outer, *inner)
    return outer


@dataclass
class IRSnapshot:
    block_names: list[str]
    alloc_buffers: list[str]
    rfactor_blocks: list[str]
    scan_blocks: list[str]


def _collect_snapshot(func: tir.PrimFunc) -> IRSnapshot:
    block_names: list[str] = []
    alloc_buffers: set[str] = set()
    rfactor_blocks: list[str] = []
    scan_blocks: list[str] = []

    def visitor(node):
        if isinstance(node, tir.SBlock):
            block_names.append(node.name_hint)
            for b in node.alloc_buffers:
                alloc_buffers.add(str(b.name))
            for k, _v in node.annotations.items():
                key = str(k)
                if key == "tir.rfactor_data":
                    rfactor_blocks.append(node.name_hint)
                if key == "tir.scan_buffer_dim":
                    scan_blocks.append(node.name_hint)

    post_order_visit(func.body, visitor)
    return IRSnapshot(
        block_names=block_names,
        alloc_buffers=sorted(alloc_buffers),
        rfactor_blocks=rfactor_blocks,
        scan_blocks=scan_blocks,
    )


def _find_block(func: tir.PrimFunc, name: str) -> tir.SBlock:
    found: list[tir.SBlock] = []

    def visitor(node):
        if isinstance(node, tir.SBlock) and node.name_hint == name:
            found.append(node)

    post_order_visit(func.body, visitor)
    if len(found) != 1:
        raise AssertionError(f"Expected exactly one block named {name}, got {len(found)}")
    return found[0]


def _assert_split_k_expsum_repair_pattern(func: tir.PrimFunc) -> None:
    block = _find_block(func, "T_softmax_expsum")
    if not isinstance(block.body, tir.BufferStore):
        raise AssertionError("T_softmax_expsum body is not a BufferStore")
    value = block.body.value
    flags = {
        "has_expsum_rf": False,
        "has_max_rf": False,
        "has_max": False,
        "has_exp": False,
    }

    def visitor(node):
        if isinstance(node, tir.BufferLoad):
            name = str(node.buffer.name)
            if name == "T_softmax_expsum.rf":
                flags["has_expsum_rf"] = True
            elif name == "T_softmax_maxelem.rf":
                flags["has_max_rf"] = True
            elif name == "T_softmax_maxelem":
                flags["has_max"] = True
        elif isinstance(node, tir.Call) and isinstance(node.op, tvm.ir.Op):
            if node.op.name == "tir.exp":
                flags["has_exp"] = True

    post_order_visit(value, visitor)
    missing = [k for k, v in flags.items() if not v]
    if missing:
        raise AssertionError(
            "split_k_update(b6) did not produce expected max-sum-exp repair pattern; "
            f"missing={missing}, value={value}"
        )


def _require_contains_all(observed: Iterable[str], required: Iterable[str], label: str) -> None:
    observed_set = set(observed)
    missing = [x for x in required if x not in observed_set]
    if missing:
        raise AssertionError(f"Missing {label}: {missing}")


def test_split_k_update_flash_like_chain_smoke():
    mod = create_general_attention((1, 1, 128, 128, 64))
    sch = tvm.s_tir.Schedule(mod, debug_mask="none")
    sch.work_on("fast_attention")

    b0 = sch.get_sblock("T_batch_matmul_NT")
    b1 = sch.get_sblock("T_score_mod")
    b2 = sch.get_sblock("T_softmax_maxelem")
    b6 = sch.get_sblock("T_softmax_expsum")

    *axes, _i, j, k = sch.get_loops(b0)
    j0, _k0 = tile_loops(sch, [j, k], [32, 64])
    _ = axes
    sch.reverse_compute_at(b1, j0)
    sch.split_k_update(b2, j0, factor_axis=0)
    sch.split_k_update(b6, j0, factor_axis=0)

    gv = list(sch.mod.get_global_vars())[0]
    snap = _collect_snapshot(sch.mod[gv])
    _require_contains_all(
        snap.block_names,
        ["T_softmax_maxelem_rf", "T_softmax_expsum_rf"],
        "split-k rfactor blocks",
    )
    _require_contains_all(
        snap.rfactor_blocks,
        ["T_softmax_maxelem_rf", "T_softmax_maxelem", "T_softmax_expsum_rf", "T_softmax_expsum"],
        "rfactor annotations",
    )
    _require_contains_all(
        snap.alloc_buffers,
        ["T_softmax_maxelem.rf", "T_softmax_expsum.rf"],
        "rfactor alloc buffers",
    )
    assert not snap.scan_blocks
    _assert_split_k_expsum_repair_pattern(sch.mod[gv])


def test_split_k_update_flash_like_chain_with_b5_smoke():
    mod = create_general_attention((1, 1, 128, 128, 64))
    sch = tvm.s_tir.Schedule(mod, debug_mask="none")
    sch.work_on("fast_attention")

    b0 = sch.get_sblock("T_batch_matmul_NT")
    b1 = sch.get_sblock("T_score_mod")
    b2 = sch.get_sblock("T_softmax_maxelem")
    b5 = sch.get_sblock("T_batch_matmul_NN")
    b6 = sch.get_sblock("T_softmax_expsum")

    *axes, _i, j, k = sch.get_loops(b0)
    j0, _k0 = tile_loops(sch, [j, k], [32, 64])
    _ = axes
    sch.reverse_compute_at(b1, j0)
    sch.split_k_update(b2, j0, factor_axis=0)
    sch.split_k_update(b6, j0, factor_axis=0)
    sch.split_k_update(b5, j0, factor_axis=0)

    gv = list(sch.mod.get_global_vars())[0]
    snap = _collect_snapshot(sch.mod[gv])
    _require_contains_all(
        snap.block_names,
        ["T_softmax_maxelem_rf", "T_softmax_expsum_rf", "T_batch_matmul_NN_rf"],
        "split-k deep-chain rfactor blocks",
    )
    _require_contains_all(
        snap.rfactor_blocks,
        [
            "T_softmax_maxelem_rf",
            "T_softmax_maxelem",
            "T_softmax_expsum_rf",
            "T_softmax_expsum",
            "T_batch_matmul_NN_rf",
            "T_batch_matmul_NN",
        ],
        "split-k deep-chain rfactor annotations",
    )
    _require_contains_all(
        snap.alloc_buffers,
        ["T_softmax_maxelem.rf", "T_softmax_expsum.rf", "T_batch_matmul_NN.rf"],
        "split-k deep-chain alloc buffers",
    )
    _assert_split_k_expsum_repair_pattern(sch.mod[gv])


@tvm.testing.requires_llvm
def test_split_k_update_softmax_expsum_numerical_equivalence():
    shape = (1, 1, 128, 128, 64)
    mod_before = create_attention_expsum(shape)
    mod_after = create_attention_expsum(shape)

    sch = tvm.s_tir.Schedule(mod_after, debug_mask="none")
    sch.work_on("fast_attention_expsum")
    b0 = sch.get_sblock("T_batch_matmul_NT")
    b1 = sch.get_sblock("T_score_mod")
    b2 = sch.get_sblock("T_softmax_maxelem")
    # NOTE: Numerical test focuses on the first split-k step (b2). The b6 split-k
    # chain additionally requires reverse-compute-root style placement.
    *axes, _i, j, k = sch.get_loops(b0)
    j0, _k0 = tile_loops(sch, [j, k], [32, 64])
    _ = axes
    sch.reverse_compute_at(b1, j0)
    sch.split_k_update(b2, j0, factor_axis=0)
    mod_after = sch.mod
    # Guard against accidental no-op transforms in this numerical path.
    assert not tvm.ir.structural_equal(mod_before, mod_after)

    gv = list(mod_after.get_global_vars())[0]
    snap = _collect_snapshot(mod_after[gv])
    _require_contains_all(snap.block_names, ["T_softmax_maxelem_rf"], "split-k numerical rfactor block")
    _require_contains_all(snap.alloc_buffers, ["T_softmax_maxelem.rf"], "split-k numerical alloc buffer")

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
def test_split_k_update_softmax_expsum_full_chain_numerical_equivalence():
    shape = (1, 1, 128, 128, 64)
    mod_before = create_attention_expsum(shape)
    mod_after = create_attention_expsum(shape)

    sch = tvm.s_tir.Schedule(mod_after, debug_mask="none")
    sch.work_on("fast_attention_expsum")
    b0 = sch.get_sblock("T_batch_matmul_NT")
    b1 = sch.get_sblock("T_score_mod")
    b2 = sch.get_sblock("T_softmax_maxelem")
    b6 = sch.get_sblock("T_softmax_expsum")
    *axes, _i, j, k = sch.get_loops(b0)
    j0, _k0 = tile_loops(sch, [j, k], [32, 64])
    _ = axes
    sch.reverse_compute_at(b1, j0)
    sch.split_k_update(b2, j0, factor_axis=0)
    sch.split_k_update(b6, j0, factor_axis=0)
    mod_after = sch.mod

    print(mod_before)
    print("==============================")
    print(mod_after)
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


# @pytest.mark.xfail(
#     reason="split_k_update(b5) repair is not fully merged yet (needs reverse_compute_root-style write-back)",
#     strict=True,
# )
@tvm.testing.requires_llvm
def test_split_k_update_full_attention_with_b5_numerical_equivalence():
    shape = (1, 1, 32, 32, 16)
    mod_before = create_general_attention(shape)
    mod_after = create_general_attention(shape)

    sch = tvm.s_tir.Schedule(mod_after, debug_mask="none")
    sch.work_on("fast_attention")
    b0 = sch.get_sblock("T_batch_matmul_NT")
    b1 = sch.get_sblock("T_score_mod")
    b2 = sch.get_sblock("T_softmax_maxelem")
    b5 = sch.get_sblock("T_batch_matmul_NN")
    b6 = sch.get_sblock("T_softmax_expsum")
    *axes, _i, j, k = sch.get_loops(b0)
    j0, _k0 = tile_loops(sch, [j, k], [16, 16])
    _ = axes
    sch.reverse_compute_at(b1, j0)
    sch.split_k_update(b2, j0, factor_axis=0)
    sch.split_k_update(b6, j0, factor_axis=0)
    sch.split_k_update(b5, j0, factor_axis=0)
    mod_after = sch.mod


    print(mod_before)
    print("==============================")
    print(mod_after)
    assert not tvm.ir.structural_equal(mod_before, mod_after)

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
