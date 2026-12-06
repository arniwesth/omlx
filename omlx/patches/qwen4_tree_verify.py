# SPDX-License-Identifier: Apache-2.0
"""Tree-structured speculative verify context & GPU metadata helpers for Qwen4-Exp.

Enables fixed-budget (`M <= 16`, default `M = 8`) dynamic 1-checkpoint caterpillar
trees produced by DFlash2 `select_tree_kernel` to execute through all 40 Qwen4 layers
(30 GatedDeltaNet + 10 sparse/dense QSA + 1 PLE) with zero extra GPU-CPU sync and
bit-exact equivalence to serial branch evaluation.
"""

from __future__ import annotations

import contextlib
import functools
import threading
from dataclasses import dataclass, field
from typing import Any, Optional

import mlx.core as mx
import numpy as np

_ACTIVE_TREE = threading.local()

# Feature toggle (on by default on Metal 4 NAX M5+ hardware; can be toggled in tests).
_TREE_VERIFY_ENABLED = True


def is_tree_verify_enabled() -> bool:
    return bool(_TREE_VERIFY_ENABLED)


def set_tree_verify_enabled(enabled: bool) -> None:
    global _TREE_VERIFY_ENABLED
    _TREE_VERIFY_ENABLED = bool(enabled)


@dataclass
class DraftTreeSpec:
    """All GPU tensors describing a single-stream (`B = 1`) verify tree of size `M`.

    Node `0` is ALWAYS the root (anchor token `next_main`, `parent[0] = -1`, `depth[0] = 0`).
    Nodes `1 .. M - 1` are the `M - 1` draft tokens in topological order (`parent[t] < t`).
    All tensors live on GPU (zero host sync required to run backbone verify).
    """

    num_nodes: int                # M (e.g. 8)
    tokens: mx.array              # (M,) int32 — tokens[0] = anchor, tokens[1..M-1] = drafts
    parent: mx.array              # (M,) int32 — parent[0] = -1, 0 <= parent[t] < t
    depth: mx.array               # (M,) int32 — depth[0] = 0, depth[t] <= 7
    first_child: mx.array         # (M,) int32 — first child index, or -1
    next_sib: mx.array            # (M,) int32 — next sibling index under same parent, or -1
    dfs_node: mx.array            # (M,) int32 — spine-last 1-checkpoint caterpillar DFS order
    dfs_op: mx.array              # (M,) int32 — bit 0: SAVE after step, bit 1: RESTORE before step
    gdn_anc: mx.array             # (M, 3) int32 — 3 causal conv1d ancestors (<0: conv_state[3+v])
    ple_anc: mx.array             # (M, 4) int32 — 4 dilated-3 PLE conv1d taps (<0: conv_state[9+v])
    tree_mask_bits: mx.array      # (M,) uint32 — bit j set iff node j is ancestor of node i (incl. i)
    node_cand_ids: Optional[mx.array] = None  # (M, 16) int32 — candidates at parent[v] (v>=1)
    node_logq: Optional[mx.array] = None      # (M, 16) float32 — exact without-replacement log q
    vocab_size: int = 0
    # Cached per-forward derived tensors keyed by past_len (shared across all 10 QSA layers!)
    _qsa_cache: dict = field(default_factory=dict, repr=False)
    _host_gdn_anc: Optional[np.ndarray] = field(default=None, repr=False)

    def arrays(self) -> list[mx.array]:
        out = [
            self.tokens,
            self.parent,
            self.depth,
            self.first_child,
            self.next_sib,
            self.dfs_node,
            self.dfs_op,
            self.gdn_anc,
            self.ple_anc,
            self.tree_mask_bits,
        ]
        if self.node_cand_ids is not None:
            out.append(self.node_cand_ids)
        if self.node_logq is not None:
            out.append(self.node_logq)
        return out

    def host_gdn_anc(self) -> np.ndarray:
        """Host int32 ``(M, 3)`` mirror of ``gdn_anc`` for SSD-backed PLE host hashing."""
        if self._host_gdn_anc is None:
            self._host_gdn_anc = np.asarray(self.gdn_anc, dtype=np.int32)
        return self._host_gdn_anc

    def qsa_local_tables(self, past_len: int) -> tuple[mx.array, mx.array]:
        """Return ``(local_krow [M, 12], local_rel_idx [M, 8])`` on GPU for ``past_len``.

        Cached per ``past_len`` so all 10 QSA layers share one 1-microsecond launch.
        """
        key = ("local", int(past_len))
        cached = self._qsa_cache.get(key)
        if cached is not None:
            return cached
        krow, rel = build_qsa_local_tables(self.parent, self.depth, past_len)
        self._qsa_cache[key] = (krow, rel)
        return krow, rel

    def dense_attn_mask(self, past_len: int, dtype: mx.Dtype = mx.bfloat16) -> mx.array:
        """Return ``(1, 1, M, past_len + M)`` additive float mask (0.0 visible, -inf masked)."""
        key = ("dense", int(past_len), dtype)
        cached = self._qsa_cache.get(key)
        if cached is not None:
            return cached
        mask = build_dense_tree_mask(self.tree_mask_bits, past_len, dtype)
        self._qsa_cache[key] = mask
        return mask

    def rope_position_ids(self, past_len: int) -> tuple[mx.array, mx.array]:
        """Return ``(pos_2d [1, M], pos_3d [3, 1, M])`` int32 tree position ids."""
        key = ("pos", int(past_len))
        cached = self._qsa_cache.get(key)
        if cached is not None:
            return cached
        pos_2d = (self.depth + int(past_len)).astype(mx.int32).reshape(1, self.num_nodes)
        pos_3d = mx.tile(pos_2d[None], (3, 1, 1))
        self._qsa_cache[key] = (pos_2d, pos_3d)
        return pos_2d, pos_3d


@contextlib.contextmanager
def active_tree(spec: Optional[DraftTreeSpec]):
    """Bind ``spec`` as the active verify tree on the current thread."""
    prev = getattr(_ACTIVE_TREE, "spec", None)
    _ACTIVE_TREE.spec = spec
    try:
        yield spec
    finally:
        _ACTIVE_TREE.spec = prev


def get_active_tree() -> Optional[DraftTreeSpec]:
    return getattr(_ACTIVE_TREE, "spec", None)


def model_supports_tree(model: Any) -> bool:
    """True when ``model`` is a Qwen4-Exp language/VLM model on NAX GPU."""
    if not _TREE_VERIFY_ENABLED:
        return False
    lm = getattr(model, "_language_model", None) or getattr(model, "language_model", None) or model
    args = getattr(lm, "args", None)
    if getattr(args, "model_type", None) != "qwen4_moe_text":
        return False
    try:
        from omlx.custom_kernels.nax import is_nax_available

        return bool(is_nax_available())
    except Exception:
        return False


def qsa_tree_cache_safe(
    prompt_cache: Optional[list[Any]],
    num_nodes: int,
    *,
    rollback_slack: int = 0,
) -> bool:
    """True when ``prompt_cache`` is a clean singleton Qwen4 cache outside the 4-token QSA transition.

    Guards:
    - All QSA layers must be singleton ``QSAKVCache`` (not left-padded ``BatchQSAKVCache``
      surviving a shrunk multi-row batch).
    - All GDN ``ArraysCache`` layers must have ``lengths is None``.
    - ``past_len`` must stay either in dense QSA (``past_len + num_nodes <= 2048``) or
      fully in sparse QSA (``(past_len - rollback_slack + 1) // 4 > 512``), avoiding
      the 4-token ``[2044..2047]`` crossover where neither NAX tree arm is eligible
      (including pre-rollback ``predraft`` windows when ``rollback_slack > 0``).
    """
    if not prompt_cache:
        return False
    slack = max(0, int(rollback_slack))
    saw_qsa = False
    for c in prompt_cache:
        if c is None:
            continue
        if getattr(c, "lengths", None) is not None:
            return False
        if hasattr(c, "index_keys") or hasattr(c, "_index_keys") or hasattr(c, "kv_cache"):
            if type(c).__name__ != "QSAKVCache":
                return False
            off = getattr(c, "offset", None)
            if not isinstance(off, int):
                return False
            if not (off + num_nodes <= 2048 or (off - slack + 1) // 4 > 512):
                return False
            saw_qsa = True
    return saw_qsa


def unwrap_singleton_qsa_batch_cache(prompt_cache: Optional[list[Any]]) -> bool:
    """Restore a shrunk 1-row ``BatchQSAKVCache`` back to singleton ``QSAKVCache``.

    When a multi-row batch shrinks back to one surviving sequence (e.g. after a
    brief ``late-join-handoff`` with a title/summary request), ``BatchQSAKVCache.filter``
    drops the survivor's left padding and keeps a 1-row ``BatchQSAKVCache`` wrapper.
    Extracting row 0 restores native singleton ``QSAKVCache`` (preserving
    ``_pooled_index_keys``) so Front D tree verify and singleton QSA fast paths
    re-engage immediately. Subsequent ``extend()`` calls transparently re-wrap via
    ``_to_batched_cache_layer`` -> ``QSAKVCache.to_batch([0])``.
    """
    if not isinstance(prompt_cache, list) or not prompt_cache:
        return False
    unwrapped_any = False
    for i, c in enumerate(prompt_cache):
        if c is None:
            continue
        cname = type(c).__name__
        if cname == "BatchQSAKVCache":
            kv = getattr(c, "kv_cache", None)
            off = getattr(kv, "offset", None) if kv is not None else None
            if off is None or int(getattr(off, "size", 0)) != 1:
                continue
            unwrapped = c.extract(0)
            arrays = [
                a
                for a in (
                    getattr(unwrapped, "keys", None),
                    getattr(unwrapped, "values", None),
                    getattr(unwrapped, "_index_keys", None),
                    getattr(unwrapped, "_index_position_ids", None),
                    getattr(unwrapped, "_pooled_index_keys", None),
                )
                if isinstance(a, mx.array)
            ]
            if arrays:
                mx.eval(*arrays)
            prompt_cache[i] = unwrapped
            del c
            unwrapped_any = True
        elif cname == "ArraysCache":
            lp = getattr(c, "left_padding", None)
            if isinstance(lp, mx.array) and int(lp.size) == 1 and int(lp.item()) == 0:
                c.left_padding = None
    return unwrapped_any


# ---------------------------------------------------------------------------
# GPU prefix-clipping & GPU tree verifiers (greedy + exact Recursive TreeBlockVerify)
# ---------------------------------------------------------------------------

_CLIP_TREE_DFS_SOURCE = r"""
    // Recompute spine-last 1-checkpoint caterpillar DFS for clipped prefix [0 .. M-1].
    int dfs_idx = 0;
    int cur = 0;
    bool need_restore = false;
    while (cur >= 0) {
        int fc = first_child[cur];
        int side = (fc >= 0) ? next_sib[fc] : -1;
        bool has_sides = (side >= 0);
        int op = (need_restore ? 2 : 0) | (has_sides ? 1 : 0);
        dfs_node[dfs_idx] = cur;
        dfs_op[dfs_idx] = op;
        ++dfs_idx;
        if (has_sides) {
            int sr = side;
            while (sr >= 0) {
                int s = sr;
                bool first_in_side = true;
                while (s >= 0) {
                    dfs_node[dfs_idx] = s;
                    dfs_op[dfs_idx] = first_in_side ? 2 : 0;
                    ++dfs_idx;
                    first_in_side = false;
                    s = first_child[s];
                }
                sr = next_sib[sr];
            }
            need_restore = true;
        } else {
            need_restore = false;
        }
        cur = fc;
    }
"""


@functools.lru_cache(maxsize=None)
def _clip_tree_dfs_kernel():
    return mx.fast.metal_kernel(
        name="omlx_qwen4_tree_clip_dfs",
        input_names=["first_child", "next_sib"],
        output_names=["dfs_node", "dfs_op"],
        source=_CLIP_TREE_DFS_SOURCE,
        ensure_row_contiguous=True,
    )


def clip_tree_spec(tree: DraftTreeSpec, new_num_nodes: int) -> DraftTreeSpec:
    """Clip a topologically-ordered 1-checkpoint caterpillar tree to its first ``new_num_nodes`` nodes on GPU.

    Because ``select_tree_kernel`` appends nodes in best-first topological order (``parent[t] < t``)
    and without-replacement sibling log-densities only exclude earlier siblings (``< t``), every
    prefix ``0 .. new_num_nodes - 1`` is an exact optimal 1-checkpoint caterpillar tree with zero
    host synchronization.
    """
    m = int(new_num_nodes)
    if m >= tree.num_nodes:
        return tree
    if m < 2:
        raise ValueError(f"clip_tree_spec requires new_num_nodes >= 2, got {m}")
    fc = mx.where(tree.first_child[:m] < m, tree.first_child[:m], mx.array(-1, dtype=mx.int32))
    ns = mx.where(tree.next_sib[:m] < m, tree.next_sib[:m], mx.array(-1, dtype=mx.int32))
    dfs_node, dfs_op = _clip_tree_dfs_kernel()(
        inputs=[fc.astype(mx.int32), ns.astype(mx.int32)],
        grid=(1, 1, 1),
        threadgroup=(1, 1, 1),
        output_shapes=[(m,), (m,)],
        output_dtypes=[mx.int32, mx.int32],
    )
    return DraftTreeSpec(
        num_nodes=m,
        tokens=tree.tokens[:m],
        parent=tree.parent[:m],
        depth=tree.depth[:m],
        first_child=fc,
        next_sib=ns,
        dfs_node=dfs_node,
        dfs_op=dfs_op,
        gdn_anc=tree.gdn_anc[:m],
        ple_anc=tree.ple_anc[:m],
        tree_mask_bits=tree.tree_mask_bits[:m],
        node_cand_ids=tree.node_cand_ids[:m] if tree.node_cand_ids is not None else None,
        node_logq=tree.node_logq[:m] if tree.node_logq is not None else None,
        vocab_size=tree.vocab_size,
    )


_TREE_VERIFY_GREEDY_SOURCE = r"""
    int cur = 0;
    int m = 0;
    for (int i = 0; i < M; ++i) {
        packet[2 + i] = 0;
        packet[2 + M + i] = 0;
    }
    int emit_last = targets[0];
    while (true) {
        int t = targets[cur];
        int ch = first_child[cur];
        int hit = -1;
        while (ch >= 0) {
            if (tokens[ch] == t) {
                hit = ch;
                break;
            }
            ch = next_sib[ch];
        }
        if (hit < 0) {
            emit_last = t;
            break;
        }
        packet[2 + M + m] = t;
        m = m + 1;
        packet[2 + m] = hit;
        cur = hit;
    }
    packet[0] = m;
    packet[1] = emit_last;
    packet[2 + 2 * M] = (first_child[cur] < 0) ? 1 : 0;
"""


@functools.lru_cache(maxsize=None)
def _tree_verify_greedy_kernel():
    return mx.fast.metal_kernel(
        name="omlx_qwen4_tree_verify_greedy",
        input_names=["targets", "tokens", "first_child", "next_sib"],
        output_names=["packet"],
        source=_TREE_VERIFY_GREEDY_SOURCE,
        ensure_row_contiguous=True,
    )


def tree_verify_greedy(targets: mx.array, tree: DraftTreeSpec) -> mx.array:
    """Exact greedy tree walk on GPU; returns ``(3 + 2*M,)`` int32 packet."""
    m = tree.num_nodes
    (packet,) = _tree_verify_greedy_kernel()(
        inputs=[
            targets.reshape(-1).astype(mx.int32),
            tree.tokens.astype(mx.int32),
            tree.first_child.astype(mx.int32),
            tree.next_sib.astype(mx.int32),
        ],
        template=[("M", m)],
        grid=(1, 1, 1),
        threadgroup=(1, 1, 1),
        output_shapes=[(3 + 2 * m,)],
        output_dtypes=[mx.int32],
    )
    return packet


_TREE_VERIFY_BLOCK_SOURCE = r"""
    // Exact Lean-4-proved Recursive TreeBlockVerify on sparse target support (S <= 512).
    // 1 simdgroup (32 lanes), ~2.7 KB TG memory, zero host sync, zero private-stack arrays.
    const uint lane = thread_index_in_simdgroup;
    threadgroup float p_ov[512];
    threadgroup int tg_qid[16];
    threadgroup float tg_qp[16];
    threadgroup int tg_v[16];
    threadgroup int tg_u[16];
    threadgroup float tg_r_prev[16];
    threadgroup float tg_r_cur[16];
    threadgroup float tg_Z[16];
    threadgroup int tg_path[16];
    threadgroup int tg_toks[16];

    int cur_root = 0;
    int cur_head = first_child[0];
    bool has_p_ov = false;
    int m = 0;
    if (lane < 16) {
        tg_path[lane] = 0;
        tg_toks[lane] = 0;
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);

    while (cur_head >= 0) {
        int L = 0;
        if (lane == 0) {
            int node = cur_head;
            int par = cur_root;
            while (node >= 0 && L < M) {
                tg_v[L] = node;
                tg_u[L] = par;
                par = node;
                node = first_child[node];
                ++L;
            }
        }
        L = simd_broadcast_first(L);
        simdgroup_barrier(mem_flags::mem_threadgroup);

        float r = 1.0f;
        for (int j = 0; j < L; ++j) {
            const float rp_j = r;
            const int uj = tg_u[j];
            const int vj = tg_v[j];
            const int tok_v = tokens[vj];
            if (lane == 0) {
                tg_r_prev[j] = rp_j;
            }

            if (lane < 16) {
                tg_qid[lane] = q_ids[vj * 16 + int(lane)];
                float lq = q_logq[vj * 16 + int(lane)];
                tg_qp[lane] = isfinite(lq) ? exp(lq) : 0.0f;
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);

            float q_at_lane = (lane < 16 && tg_qid[lane] == tok_v) ? tg_qp[lane] : 0.0f;
            float q_at = simd_sum(q_at_lane);

            float p_at_acc = 0.0f;
            float z_acc = 0.0f;
            for (int s = int(lane); s < S; s += 32) {
                int id_s = ids[uj * S + s];
                float ps;
                if (j == 0 && has_p_ov) {
                    ps = p_ov[s];
                } else {
                    float lp = logp[uj * S + s];
                    ps = isfinite(lp) ? exp(lp) : 0.0f;
                }
                if (id_s == tok_v) {
                    p_at_acc += ps;
                }
                float qs = 0.0f;
                for (int c = 0; c < 16; ++c) {
                    if (tg_qid[c] == id_s) {
                        qs += tg_qp[c];
                    }
                }
                float diff = rp_j * ps - qs;
                if (diff > 0.0f) {
                    z_acc += diff;
                }
            }
            float p_at = simd_sum(p_at_acc);
            float zj = simd_sum(z_acc);
            if (p_at > 0.0f && q_at > 0.0f) {
                r = min(1.0f, r * (p_at / q_at));
            } else {
                r = 0.0f;
            }
            if (lane == 0) {
                tg_Z[j] = zj;
                tg_r_cur[j] = r;
            }
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);

        int m_loc = 0;
        if (lane == 0) {
            int chosen = (uniforms[tg_v[L - 1]] < tg_r_cur[L - 1]) ? L : -1;
            if (chosen < 0) {
                for (int j = L - 1; j >= 1; --j) {
                    float zj = tg_Z[j];
                    float denom = (1.0f - tg_r_prev[j]) + zj;
                    float lam = (zj > 0.0f && denom > 0.0f) ? (zj / denom) : 0.0f;
                    if (uniforms[tg_v[j - 1]] < lam) {
                        chosen = j;
                        break;
                    }
                }
            }
            m_loc = (chosen < 0) ? 0 : chosen;
            for (int j = 0; j < m_loc; ++j) {
                tg_toks[m] = tokens[tg_v[j]];
                m = m + 1;
                tg_path[m] = tg_v[j];
            }
        }
        m_loc = simd_broadcast_first(m_loc);
        m = simd_broadcast_first(m);
        simdgroup_barrier(mem_flags::mem_threadgroup);

        if (m_loc == L) {
            cur_root = tg_v[L - 1];
            cur_head = -1;
            has_p_ov = false;
            break;
        }

        const int stop_u = tg_u[m_loc];
        const int stop_v = tg_v[m_loc];
        const float rp = tg_r_prev[m_loc];
        const float z_stop = tg_Z[m_loc];
        if (lane < 16) {
            tg_qid[lane] = q_ids[stop_v * 16 + int(lane)];
            float lq = q_logq[stop_v * 16 + int(lane)];
            tg_qp[lane] = isfinite(lq) ? exp(lq) : 0.0f;
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);

        for (int s = int(lane); s < S; s += 32) {
            int id_s = ids[stop_u * S + s];
            float ps;
            if (m_loc == 0 && has_p_ov) {
                ps = p_ov[s];
            } else {
                float lp = logp[stop_u * S + s];
                ps = isfinite(lp) ? exp(lp) : 0.0f;
            }
            if (z_stop > 0.0f) {
                float qs = 0.0f;
                for (int c = 0; c < 16; ++c) {
                    if (tg_qid[c] == id_s) {
                        qs += tg_qp[c];
                    }
                }
                float w = rp * ps - qs;
                p_ov[s] = (w > 0.0f) ? (w / z_stop) : 0.0f;
            } else {
                p_ov[s] = ps;
            }
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);

        cur_root = stop_u;
        cur_head = next_sib[stop_v];
        has_p_ov = true;
    }

    // Terminal categorical draw at cur_root (bonus if !has_p_ov, else residual p_ov)
    float tot_acc = 0.0f;
    for (int s = int(lane); s < S; s += 32) {
        float ps = has_p_ov
            ? p_ov[s]
            : (isfinite(logp[cur_root * S + s]) ? exp(logp[cur_root * S + s]) : 0.0f);
        tot_acc += ps;
    }
    float tot = simd_sum(tot_acc);
    float thresh = uniforms[M] * tot;
    float running_sum = 0.0f;
    int chosen_s = -1;
    int last_pos_s = 0;
    for (int base = 0; base < S; base += 32) {
        int s = base + int(lane);
        float ps = 0.0f;
        if (s < S) {
            ps = has_p_ov
                ? p_ov[s]
                : (isfinite(logp[cur_root * S + s]) ? exp(logp[cur_root * S + s]) : 0.0f);
        }
        float chunk_pref = simd_prefix_inclusive_sum(ps);
        float chunk_sum = simd_broadcast(chunk_pref, ushort(31));
        int hit_lane = (s < S && ps > 0.0f && (running_sum + chunk_pref) > thresh) ? s : S;
        int first_hit = simd_min(hit_lane);
        int pos_lane = (s < S && ps > 0.0f) ? s : -1;
        int max_pos = simd_max(pos_lane);
        if (max_pos >= 0) {
            last_pos_s = max_pos;
        }
        if (chosen_s < 0 && first_hit < S) {
            chosen_s = first_hit;
        }
        running_sum += chunk_sum;
    }
    if (chosen_s < 0) {
        chosen_s = last_pos_s;
    }
    int emit_last = ids[cur_root * S + chosen_s];

    if (lane == 0) {
        packet[0] = m;
        packet[1] = emit_last;
        for (int i = 0; i < M; ++i) {
            packet[2 + i] = tg_path[i];
            packet[2 + M + i] = tg_toks[i];
        }
        packet[2 + 2 * M] = (!has_p_ov) ? 1 : 0;
    }
"""


@functools.lru_cache(maxsize=None)
def _tree_verify_block_kernel():
    return mx.fast.metal_kernel(
        name="omlx_qwen4_tree_verify_block",
        input_names=[
            "ids",
            "logp",
            "tokens",
            "first_child",
            "next_sib",
            "q_ids",
            "q_logq",
            "uniforms",
        ],
        output_names=["packet"],
        source=_TREE_VERIFY_BLOCK_SOURCE,
        ensure_row_contiguous=True,
    )


def tree_verify_on_support(
    ids: mx.array,
    logp: mx.array,
    tree: DraftTreeSpec,
    *,
    uniforms: Optional[mx.array] = None,
) -> mx.array:
    """Exact GPU Recursive ``TreeBlockVerify`` on sparse target support ``(M, S)`` (``S <= 512``).

    Returns ``(3 + 2*M,)`` int32 packet ``[m, emit_last, path[0..M-1], toks[0..M-1], hit_leaf]``.
    """
    m = tree.num_nodes
    s = int(ids.shape[-1])
    if s > 512:
        raise ValueError(f"tree_verify_on_support requires S <= 512, got {s}")
    if tree.node_cand_ids is None or tree.node_logq is None:
        raise ValueError("DraftTreeSpec is missing node_cand_ids / node_logq for stochastic verify")
    u = (
        uniforms.astype(mx.float32)
        if uniforms is not None
        else mx.random.uniform(shape=(m + 1,), dtype=mx.float32)
    )
    (packet,) = _tree_verify_block_kernel()(
        inputs=[
            ids.astype(mx.int32),
            logp.astype(mx.float32),
            tree.tokens.astype(mx.int32),
            tree.first_child.astype(mx.int32),
            tree.next_sib.astype(mx.int32),
            tree.node_cand_ids.astype(mx.int32),
            tree.node_logq.astype(mx.float32),
            u,
        ],
        template=[("M", m), ("S", s)],
        grid=(32, 1, 1),
        threadgroup=(32, 1, 1),
        output_shapes=[(3 + 2 * m,)],
        output_dtypes=[mx.int32],
    )
    return packet


def tree_verify_dense_host(
    target_probs: mx.array,
    tree: DraftTreeSpec,
) -> list[int]:
    """Exact full-vocab host fallback for Recursive ``TreeBlockVerify``.

    Used only when nucleus support overflows 512 tokens (``exact == 0``) or when
    the request uses a dense full-vocab sampler without top-k/top-p/min-p.
    Returns ``[m, emit_last, *path, *toks]`` matching ``tree_verify_on_support``.
    """
    m = tree.num_nodes
    u_arr = mx.random.uniform(shape=(m + 1,), dtype=mx.float32)
    mx.eval(
        target_probs,
        tree.tokens,
        tree.first_child,
        tree.next_sib,
        tree.node_cand_ids,
        tree.node_logq,
        u_arr,
    )
    p_all = np.asarray(target_probs.astype(mx.float32), dtype=np.float64)
    tokens_h = np.asarray(tree.tokens, dtype=np.int32)
    fc_h = np.asarray(tree.first_child, dtype=np.int32)
    ns_h = np.asarray(tree.next_sib, dtype=np.int32)
    q_ids_h = np.asarray(tree.node_cand_ids, dtype=np.int32)
    q_lp_h = np.asarray(tree.node_logq, dtype=np.float32)
    u_h = np.asarray(u_arr, dtype=np.float64)
    vocab = p_all.shape[-1]

    def dense_q(v_idx: int) -> np.ndarray:
        q = np.zeros(vocab, dtype=np.float64)
        ids_v = q_ids_h[v_idx]
        lp_v = q_lp_h[v_idx]
        for c in range(ids_v.shape[0]):
            if np.isfinite(lp_v[c]):
                q[int(ids_v[c])] += float(np.exp(float(lp_v[c])))
        return q

    cur_root = 0
    cur_head = int(fc_h[0])
    p_ov: Optional[np.ndarray] = None
    acc_m = 0
    path = [0] * m
    toks = [0] * m

    while cur_head >= 0:
        v_list: list[int] = []
        u_list: list[int] = []
        node = cur_head
        par = cur_root
        while node >= 0 and len(v_list) < m:
            v_list.append(node)
            u_list.append(par)
            par = node
            node = int(fc_h[node])
        L = len(v_list)
        r_prev = [1.0] * L
        r_cur = [0.0] * L
        Z = [0.0] * L
        q_cache: list[np.ndarray] = []
        r = 1.0
        for j in range(L):
            r_prev[j] = r
            pj = p_ov if (j == 0 and p_ov is not None) else p_all[u_list[j]]
            qj = dense_q(v_list[j])
            q_cache.append(qj)
            tok_v = int(tokens_h[v_list[j]])
            pa = float(pj[tok_v])
            qa = float(qj[tok_v])
            w = np.maximum(r_prev[j] * pj - qj, 0.0)
            Z[j] = float(w.sum())
            r = min(1.0, r * (pa / qa)) if (pa > 0.0 and qa > 0.0) else 0.0
            r_cur[j] = r

        chosen = L if u_h[v_list[L - 1]] < r_cur[L - 1] else -1
        if chosen < 0:
            for j in range(L - 1, 0, -1):
                denom = (1.0 - r_prev[j]) + Z[j]
                lam = (Z[j] / denom) if (Z[j] > 0.0 and denom > 0.0) else 0.0
                if u_h[v_list[j - 1]] < lam:
                    chosen = j
                    break
        m_loc = 0 if chosen < 0 else chosen

        for j in range(m_loc):
            toks[acc_m] = int(tokens_h[v_list[j]])
            acc_m += 1
            path[acc_m] = v_list[j]

        if m_loc == L:
            cur_root = v_list[L - 1]
            cur_head = -1
            p_ov = None
            break

        stop_u = u_list[m_loc]
        stop_v = v_list[m_loc]
        pj = p_ov if (m_loc == 0 and p_ov is not None) else p_all[stop_u]
        if Z[m_loc] > 0.0:
            w = np.maximum(r_prev[m_loc] * pj - q_cache[m_loc], 0.0)
            p_ov = w / Z[m_loc]
        else:
            p_ov = pj.copy()
        cur_root = stop_u
        cur_head = int(ns_h[stop_v])

    final_p = p_ov if p_ov is not None else p_all[cur_root]
    tot = float(final_p.sum())
    if tot > 0.0:
        cdf = np.cumsum(final_p)
        idx = int(np.searchsorted(cdf, u_h[m] * tot, side="right"))
        emit_last = min(idx, vocab - 1)
    else:
        emit_last = int(np.argmax(p_all[cur_root]))
    hit_leaf = 1 if p_ov is None else 0
    return [acc_m, emit_last, *path, *toks, hit_leaf]


# ---------------------------------------------------------------------------
# Tiny GPU kernels for QSA local block tables & dense additive tree masks
# ---------------------------------------------------------------------------

_QSA_LOCAL_TABLE_SOURCE = r"""
    const int tq = int(thread_position_in_grid.x);
    if (tq >= M) return;
    threadgroup int tg_chain[16][16];
    const int past = past_arr[0];
    const int past_complete = past >> 2;
    const int past_rem = past & 3;
    const int d = depth[tq];
    // Walk parent[] from tq back to root 0 to recover exact ancestor chain [a_0=0 .. a_d=tq].
    int cur = tq;
    for (int step = d; step >= 0; --step) {
        tg_chain[tq][step] = cur;
        cur = (cur > 0) ? parent[cur] : -1;
    }
    const int total_loc = past_rem + d + 1;
    for (int s = 0; s < 12; ++s) {
        const int idx = (s < total_loc) ? s : (total_loc - 1);
        int abs_row;
        int rel_row;
        if (idx < past_rem) {
            abs_row = past_complete * 4 + idx;
            rel_row = idx;
        } else {
            const int node = tg_chain[tq][idx - past_rem];
            abs_row = past + node;
            rel_row = past_rem + node;
        }
        local_krow[tq * 12 + s] = abs_row;
        if (s < 8) {
            local_rel_idx[tq * 8 + s] = rel_row;
        }
    }
"""


@functools.lru_cache(maxsize=None)
def _qsa_local_table_kernel():
    return mx.fast.metal_kernel(
        name="omlx_qwen4_tree_qsa_local_tables",
        input_names=["parent", "depth", "past_arr"],
        output_names=["local_krow", "local_rel_idx"],
        source=_QSA_LOCAL_TABLE_SOURCE,
        ensure_row_contiguous=True,
    )


def build_qsa_local_tables(
    parent: mx.array, depth: mx.array, past_len: int
) -> tuple[mx.array, mx.array]:
    """Compute ``(local_krow [M, 12], local_rel_idx [M, 8])`` int32 on GPU."""
    m = int(parent.shape[0])
    past_arr = mx.array([int(past_len)], dtype=mx.int32)
    krow, rel = _qsa_local_table_kernel()(
        inputs=[parent.astype(mx.int32), depth.astype(mx.int32), past_arr],
        template=[("M", m)],
        grid=(m, 1, 1),
        threadgroup=(min(32, m), 1, 1),
        output_shapes=[(m, 12), (m, 8)],
        output_dtypes=[mx.int32, mx.int32],
    )
    return krow, rel


def build_dense_tree_mask(
    tree_mask_bits: mx.array, past_len: int, dtype: mx.Dtype = mx.bfloat16
) -> mx.array:
    """Expand ``tree_mask_bits`` ``(M,)`` into additive ``(1, 1, M, past_len + M)`` mask."""
    m = int(tree_mask_bits.shape[0])
    col_bits = (mx.array(1, dtype=mx.uint32) << mx.arange(m, dtype=mx.uint32))[None, :]
    vis = (tree_mask_bits.astype(mx.uint32)[:, None] & col_bits) != 0
    zero = mx.array(0.0, dtype=dtype)
    neg_inf = mx.array(-float("inf"), dtype=dtype)
    tree_part = mx.where(vis, zero, neg_inf).reshape(1, 1, m, m)
    if past_len <= 0:
        return tree_part
    past_part = mx.zeros((1, 1, m, int(past_len)), dtype=dtype)
    return mx.concatenate([past_part, tree_part], axis=-1)


def build_tree_spec_from_host(
    tokens: list[int],
    parent: list[int],
    *,
    node_cand_ids: Optional[mx.array] = None,
    node_logq: Optional[mx.array] = None,
    vocab_size: int = 0,
) -> DraftTreeSpec:
    """Construct a complete ``DraftTreeSpec`` from host ``(tokens, parent)`` lists.

    Used by unit tests and offline verification to test arbitrary 1-checkpoint
    caterpillar trees against serial Qwen4 evaluation.
    """
    m = len(tokens)
    assert len(parent) == m and parent[0] == -1
    depth = [0] * m
    children: list[list[int]] = [[] for _ in range(m)]
    for i in range(1, m):
        p = parent[i]
        assert 0 <= p < i
        depth[i] = depth[p] + 1
        children[p].append(i)

    first_child = [-1] * m
    next_sib = [-1] * m
    for u in range(m):
        ch = children[u]
        if ch:
            first_child[u] = ch[0]
            for idx in range(len(ch) - 1):
                next_sib[ch[idx]] = ch[idx + 1]

    # Spine-last 1-checkpoint caterpillar DFS schedule:
    # Walk primary spine 0 -> first_child[0] -> ...
    # At each spine node u: emit u (with SAVE if u has side branches), walk all
    # side branches (each starting with RESTORE), then next spine node starts with RESTORE.
    dfs_node: list[int] = []
    dfs_op: list[int] = []
    cur = 0
    need_restore = False
    while cur >= 0:
        ch = children[cur]
        has_sides = len(ch) > 1
        op = (2 if need_restore else 0) | (1 if has_sides else 0)
        dfs_node.append(cur)
        dfs_op.append(op)
        if has_sides:
            for side_root in ch[1:]:
                # Walk linear side branch (no sub-branching in 1-checkpoint caterpillar!)
                s = side_root
                first_in_side = True
                while s >= 0:
                    assert len(children[s]) <= 1, "1-checkpoint caterpillar forbids side sub-branching"
                    dfs_node.append(s)
                    dfs_op.append(2 if first_in_side else 0)
                    first_in_side = False
                    s = children[s][0] if children[s] else -1
            need_restore = True
        else:
            need_restore = False
        cur = ch[0] if ch else -1
    assert len(dfs_node) == m, f"DFS visited {len(dfs_node)} of {m} nodes"

    # GDN 3-tap conv1d ancestors (oldest to newest before t): [-3..-1] -> conv_state, >=0 -> node
    gdn_anc = np.zeros((m, 3), dtype=np.int32)
    # PLE 4-tap dilated-3 conv1d ancestors at distances [9, 6, 3, 0]
    ple_anc = np.zeros((m, 4), dtype=np.int32)
    tree_mask_bits = np.zeros((m,), dtype=np.uint32)

    for i in range(m):
        # Ancestor chain [a_0=0, ..., a_d=i]
        chain = []
        x = i
        while x >= 0:
            chain.append(x)
            x = parent[x]
        chain.reverse()
        d = len(chain) - 1
        bits = 0
        for a in chain:
            bits |= 1 << a
        tree_mask_bits[i] = bits
        # GDN ancestors at distances 3, 2, 1 before i
        for tap_idx, dist in enumerate((3, 2, 1)):
            pos = d - dist
            gdn_anc[i, tap_idx] = chain[pos] if pos >= 0 else pos  # -3, -2, -1
        # PLE dilated-3 ancestors at distances 9, 6, 3, 0
        for tap_idx, dist in enumerate((9, 6, 3, 0)):
            pos = d - dist
            ple_anc[i, tap_idx] = chain[pos] if pos >= 0 else pos  # -9..-1

    return DraftTreeSpec(
        num_nodes=m,
        tokens=mx.array(tokens, dtype=mx.int32),
        parent=mx.array(parent, dtype=mx.int32),
        depth=mx.array(depth, dtype=mx.int32),
        first_child=mx.array(first_child, dtype=mx.int32),
        next_sib=mx.array(next_sib, dtype=mx.int32),
        dfs_node=mx.array(dfs_node, dtype=mx.int32),
        dfs_op=mx.array(dfs_op, dtype=mx.int32),
        gdn_anc=mx.array(gdn_anc, dtype=mx.int32),
        ple_anc=mx.array(ple_anc, dtype=mx.int32),
        tree_mask_bits=mx.array(tree_mask_bits, dtype=mx.uint32),
        node_cand_ids=node_cand_ids,
        node_logq=node_logq,
        vocab_size=vocab_size,
        _host_gdn_anc=gdn_anc,
    )
