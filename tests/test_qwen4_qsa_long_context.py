# SPDX-License-Identifier: Apache-2.0
"""Long-context (>128K / >32,768 blocks) Qwen4 QSA selection and tree verify tests."""

from __future__ import annotations

import importlib
import math

import mlx.core as mx
import mlx.nn as nn
import pytest

from omlx.patches import mlx_vlm_qwen4_exp_compat as compat

pytestmark = pytest.mark.skipif(not mx.metal.is_available(), reason="requires Metal")

compat.apply_mlx_vlm_qwen4_exp_compat_patch()
language = importlib.import_module("mlx_vlm.models.qwen4_exp.language")
qsa_fast = importlib.import_module("mlx_vlm.models.qwen4_exp.qsa_fast")
qsa_batch_rows = importlib.import_module("mlx_vlm.models.qwen4_exp.qsa_batch_rows")
qwen4_exp = importlib.import_module("mlx_vlm.models.qwen4_exp")

from omlx.patches import qwen35_verify_qmm  # noqa: E402
from omlx.patches.mlx_vlm_mtp import qwen35_verify_linear  # noqa: E402
from omlx.patches.qwen4_tree_verify import (  # noqa: E402
    active_tree,
    build_tree_spec_from_host,
)

qwen35_verify_qmm.apply_verify_qmm_patch()
qwen35_verify_linear.apply()


def _ref_tree_select(
    iq: mx.array,
    pk: mx.array,
    loc: mx.array,
    depth: mx.array,
    past_len: int,
    ratio: int = 4,
    topk: int = 512,
    head_dim: int = 128,
) -> mx.array:
    past_complete = past_len // ratio
    shared = iq.astype(mx.float32) @ pk[:, :past_complete][:, None].astype(
        mx.float32
    ).transpose(0, 1, 3, 2)
    shared = mx.sum(mx.maximum(shared, 0), axis=1) / math.sqrt(head_dim)
    iq_loc = iq[0].transpose(1, 0, 2).astype(mx.float32)
    lsc = iq_loc @ loc.astype(mx.float32).transpose(0, 2, 1)
    lsc = (mx.sum(mx.maximum(lsc, 0), axis=1) / math.sqrt(head_dim))[None]
    all_s = mx.concatenate([shared, lsc], axis=-1)
    complete = (past_len + depth.astype(mx.int32) + 1) // ratio
    valid = mx.arange(past_complete + 2, dtype=mx.int32)[None, :] < complete[:, None]
    all_s = mx.where(valid[None], all_s, -mx.inf)
    return mx.sort(
        mx.argpartition(all_s, kth=-topk, axis=-1)[..., -topk:].astype(mx.int32),
        axis=-1,
    )


def _ref_chain_select(
    iq: mx.array,
    pk: mx.array,
    past_len: int,
    ratio: int = 4,
    topk: int = 512,
    head_dim: int = 128,
) -> mx.array:
    rows = iq.shape[2]
    max_b = (past_len + rows) // ratio
    sc = iq.astype(mx.float32) @ pk[:, :max_b][:, None].astype(mx.float32).transpose(
        0, 1, 3, 2
    )
    sc = mx.sum(mx.maximum(sc, 0), axis=1) / math.sqrt(head_dim)
    complete = (past_len + mx.arange(1, rows + 1, dtype=mx.int32)) // ratio
    valid = mx.arange(max_b, dtype=mx.int32)[None, :] < complete[:, None]
    sc = mx.where(valid[None], sc, -mx.inf)
    return mx.sort(
        mx.argpartition(sc, kth=-topk, axis=-1)[..., -topk:].astype(mx.int32),
        axis=-1,
    )


@pytest.mark.parametrize(
    "past_len",
    [
        131064,
        131067,
        131068,
        131071,
        131072,
        131072 + 512 * 4,
        131072 + 513 * 4,
        140003,
        262136,
    ],
)
def test_chunked_tree_and_chain_selection_parity(past_len: int):
    mx.random.seed(123)
    tree = build_tree_spec_from_host([1, 2, 3, 4, 5, 6, 7, 8], [-1, 0, 1, 2, 3, 1, 5, 2])
    iq = mx.random.normal((1, 4, 8, 128)).astype(mx.bfloat16)
    loc = mx.random.normal((8, 2, 128)).astype(mx.bfloat16)
    need_c = (past_len + 8) // 4
    pk = mx.random.normal((1, need_c, 128)).astype(mx.bfloat16)
    mx.eval(iq, loc, pk)

    got_tree = qsa_fast.decode_block_selection_scores_blocks_tree(
        iq,
        pk[:, : past_len // 4, :],
        loc,
        tree.depth,
        head_dim=128,
        past_len=past_len,
        compress_ratio=4,
        block_topk=512,
    )
    ref_tree = _ref_tree_select(iq, pk[:, : past_len // 4, :], loc, tree.depth, past_len)
    mx.eval(got_tree, ref_tree)
    assert got_tree is not None
    assert mx.array_equal(got_tree, ref_tree).item()

    got_chain = qsa_fast.decode_block_selection_scores_blocks(
        iq,
        pk,
        head_dim=128,
        past_len=past_len,
        compress_ratio=4,
        block_topk=512,
    )
    ref_chain = _ref_chain_select(iq, pk, past_len)
    mx.eval(got_chain, ref_chain)
    assert got_chain is not None
    assert mx.array_equal(got_chain, ref_chain).item()


@pytest.mark.parametrize("past_len", [131068, 131072, 133120, 262136])
def test_chunked_tree_selection_tie_breaking_and_local_boost(past_len: int):
    tree = build_tree_spec_from_host([1, 2, 3, 4, 5, 6, 7, 8], [-1, 0, 1, 2, 3, 1, 5, 2])
    iq = mx.ones((1, 4, 8, 128), dtype=mx.bfloat16)
    pk_zero = mx.zeros((1, past_len // 4, 128), dtype=mx.bfloat16)
    loc_zero = mx.zeros((8, 2, 128), dtype=mx.bfloat16)
    got_zero = qsa_fast.decode_block_selection_scores_blocks_tree(
        iq,
        pk_zero,
        loc_zero,
        tree.depth,
        head_dim=128,
        past_len=past_len,
        compress_ratio=4,
        block_topk=512,
    )
    ref_zero = _ref_tree_select(iq, pk_zero, loc_zero, tree.depth, past_len)
    mx.eval(got_zero, ref_zero)
    assert got_zero is not None
    assert mx.array_equal(got_zero, ref_zero).item()

    pk_const = mx.ones((1, past_len // 4, 128), dtype=mx.bfloat16)
    loc_boost = mx.full((8, 2, 128), 5.0, dtype=mx.bfloat16)
    got_boost = qsa_fast.decode_block_selection_scores_blocks_tree(
        iq,
        pk_const,
        loc_boost,
        tree.depth,
        head_dim=128,
        past_len=past_len,
        compress_ratio=4,
        block_topk=512,
    )
    ref_boost = _ref_tree_select(iq, pk_const, loc_boost, tree.depth, past_len)
    mx.eval(got_boost, ref_boost)
    assert got_boost is not None
    assert mx.array_equal(got_boost, ref_boost).item()


@pytest.mark.parametrize("disable_nax", [False, True])
def test_batched_rows_attention_above_128k(disable_nax: bool, monkeypatch):
    if disable_nax:
        monkeypatch.setattr(qsa_batch_rows, "_NAX_BATCH_DISABLED", True)
    mx.random.seed(99)
    width = 135168
    paddings = [0, 90000]
    batch, length = 2, 4
    q = mx.random.normal((batch, 16, length, 256)).astype(mx.bfloat16) * 0.2
    k = mx.random.normal((batch, 2, width, 256)).astype(mx.bfloat16) * 0.2
    v = mx.random.normal((batch, 2, width, 256)).astype(mx.bfloat16) * 0.2
    iq = mx.random.normal((batch, 4, length, 128)).astype(mx.bfloat16) * 0.2
    pk = mx.random.normal((batch, width // 4, 128)).astype(mx.bfloat16) * 0.2
    mx.eval(q, k, v, iq, pk)

    out = qsa_batch_rows.batched_rows_attention(
        iq, pk, q, k, v, paddings, width, compress_ratio=4, block_topk=512, scale=256**-0.5
    )
    assert out is not None

    visible = (
        mx.array([width - pad - length + 1 for pad in paddings], dtype=mx.int32)[:, None]
        + mx.arange(length, dtype=mx.int32)[None]
    )
    toks, valid = qsa_fast.batched_causal_block_selection(
        iq, pk, visible, compress_ratio=4, block_topk=512, indexer_head_dim=128
    )
    toks = toks + mx.array(paddings, dtype=mx.int32)[:, None, None]
    sel_w = toks.shape[-1]
    gather = toks.reshape(batch, 1, length * sel_w, 1)
    sk = (
        mx.take_along_axis(k, gather, axis=2)
        .reshape(batch, 2, length, sel_w, 256)
        .transpose(0, 2, 1, 3, 4)
        .reshape(batch * length, 2, sel_w, 256)
    )
    sv = (
        mx.take_along_axis(v, gather, axis=2)
        .reshape(batch, 2, length, sel_w, 256)
        .transpose(0, 2, 1, 3, 4)
        .reshape(batch * length, 2, sel_w, 256)
    )
    ref = mx.fast.scaled_dot_product_attention(
        q.transpose(0, 2, 1, 3).reshape(batch * length, 16, 1, 256),
        sk,
        sv,
        scale=256**-0.5,
        mask=valid.reshape(batch * length, 1, 1, sel_w),
    ).reshape(batch, length, 16, 256)
    mx.eval(out, ref)
    max_diff = float(mx.max(mx.abs(out.astype(mx.float32) - ref.astype(mx.float32))).item())
    assert max_diff < 0.01


def test_tree_sparse_verify_attention_and_defensive_fallbacks(monkeypatch):
    mx.random.seed(11)
    cfg = qwen4_exp.TextConfig(
        model_type="qwen4_moe_text",
        hidden_size=2048,
        num_hidden_layers=4,
        num_attention_heads=16,
        num_key_value_heads=2,
        head_dim=256,
        linear_num_value_heads=4,
        linear_num_key_heads=2,
        linear_key_head_dim=8,
        linear_value_head_dim=8,
        linear_conv_kernel_dim=3,
        num_experts=4,
        num_experts_per_tok=2,
        shared_expert_intermediate_size=16,
        moe_intermediate_size=16,
        rms_norm_eps=1e-6,
        vocab_size=64,
        max_position_embeddings=1048576,
        hc_count=2,
        hc_lowrank=8,
        layer_types=["linear_attention"] * 3 + ["full_attention"],
        ple_layer_ids=[],
        ple_embed_dim=32,
        ple_conv_kernel_size=3,
        ngram_size=3,
        heads_per_ngram=2,
        ngram_vocab_size_base=17,
        make_ngram_vocab_size_divisible_by=4,
        split_ngram_parts=4,
        indexer_n_heads=4,
        indexer_kv_heads=1,
        indexer_head_dim=128,
        indexer_budget=2048,
        indexer_compress_ratio=4,
        eos_token_id=1,
        rope_parameters={
            "type": "default",
            "mrope_interleaved": True,
            "mrope_section": [11, 11, 10],
            "partial_rotary_factor": 0.25,
            "rope_theta": 10_000_000,
        },
    )
    attn = language.Qwen4ExpAttention(cfg)
    for _, mod in attn.named_modules():
        if isinstance(mod, nn.Linear):
            mod.weight = (
                mx.random.normal(mod.weight.shape) * mod.weight.shape[1] ** -0.5
            ).astype(mx.bfloat16)
    nn.quantize(
        attn, group_size=64, bits=4, class_predicate=lambda _, m: isinstance(m, nn.Linear)
    )
    mx.eval(attn.parameters())

    past_len = 131068
    tree = build_tree_spec_from_host([1, 2, 3, 4, 5, 6, 7, 8], [-1, 0, 1, 2, 3, 1, 5, 2])
    x = mx.random.normal((1, 8, 2048)).astype(mx.bfloat16) * 0.1
    _, pos3d = tree.rope_position_ids(past_len)

    def make_cache():
        c = language.QSAKVCache()
        c.keys = mx.random.normal((1, 2, past_len + 16, 256)).astype(mx.bfloat16) * 0.1
        c.values = mx.random.normal((1, 2, past_len + 16, 256)).astype(mx.bfloat16) * 0.1
        c.offset = past_len
        c._index_keys = mx.random.normal((1, past_len + 16, 128)).astype(mx.bfloat16) * 0.1
        c._index_position_ids = mx.array(
            mx.broadcast_to(
                mx.arange(past_len + 16, dtype=mx.int32)[None, None],
                (3, 1, past_len + 16),
            )
        )
        c._index_offset = past_len
        c._pooled_index_keys = (
            mx.random.normal((1, past_len // 4 + 8, 128)).astype(mx.bfloat16) * 0.1
        )
        c._pooled_index_offset = past_len // 4
        c._pooled_index_ratio = 4
        c._pooled_index_tag = attn.indexer
        mx.eval(c.keys, c.values, c._index_keys, c._index_position_ids, c._pooled_index_keys)
        return c

    def clone(c):
        c2 = language.QSAKVCache()
        c2.keys = mx.array(c.keys)
        c2.values = mx.array(c.values)
        c2.offset = c.offset
        c2._index_keys = mx.array(c._index_keys)
        c2._index_position_ids = mx.array(c._index_position_ids)
        c2._index_offset = c._index_offset
        c2._pooled_index_keys = mx.array(c._pooled_index_keys)
        c2._pooled_index_offset = c._pooled_index_offset
        c2._pooled_index_ratio = c._pooled_index_ratio
        c2._pooled_index_tag = c._pooled_index_tag
        mx.eval(
            c2.keys, c2.values, c2._index_keys, c2._index_position_ids, c2._pooled_index_keys
        )
        return c2

    base = make_cache()
    qwen35_verify_qmm.set_verify_qmm_armed(True, row_exact=False)
    try:
        with active_tree(tree):
            out_fast = attn(
                x, mask="causal", cache=clone(base), position_ids=pos3d, target_verify=True
            )
        mx.eval(out_fast)

        with monkeypatch.context() as mp:
            mp.setattr(qsa_fast, "_DECODE_SELECT_DISABLED", True)
            with active_tree(tree):
                out_mlx_sel = attn(
                    x,
                    mask="causal",
                    cache=clone(base),
                    position_ids=pos3d,
                    target_verify=True,
                )
            mx.eval(out_mlx_sel)

        with monkeypatch.context() as mp:
            mp.setattr(qsa_fast, "_DECODE_SELECT_DISABLED", True)
            mp.setattr(qsa_fast, "_NAX_QSA_MAIN_DISABLED", True)
            with active_tree(tree):
                out_full_fb = attn(
                    x,
                    mask="causal",
                    cache=clone(base),
                    position_ids=pos3d,
                    target_verify=True,
                )
            mx.eval(out_full_fb)
    finally:
        qwen35_verify_qmm.set_verify_qmm_armed(False)

    assert mx.array_equal(out_fast, out_mlx_sel).item()
    diff_fb = float(
        mx.max(mx.abs(out_fast.astype(mx.float32) - out_full_fb.astype(mx.float32))).item()
    )
    assert diff_fb < 0.01
