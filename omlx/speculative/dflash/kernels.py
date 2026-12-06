# SPDX-License-Identifier: Apache-2.0
"""Metal kernels for the DFlash2 dynamic convolutions and candidate selector."""

from __future__ import annotations

import mlx.core as mx

# ``_grouped_dynamic_convolve`` for one of the two kernel sets in
# ``dynamic`` (B, L, 2, KS, G), one thread per output element, with the bf16
# rounding of each op in the composed version.
_CONV_SOURCE = """
    uint e = thread_position_in_grid.x;
    uint c = e % H;
    uint t = (e / H) % L;
    uint bl = e / H;
    uint g = c / GS;
    T acc = T(0);
    for (int o = 0; o < KS; ++o) {
        T xv = int(t) >= o ? x[e - uint(o) * H] : T(0);
        T k = static_cast<T>(
            float(base[(SET * KS + o) * H + c]) + float(dyn[((bl * 2 + SET) * KS + o) * G + g]));
        T prod = static_cast<T>(float(k) * float(xv));
        acc = static_cast<T>(float(acc) + float(prod));
    }
    out[e] = acc;
"""
_CONV_KERNEL = None


def _convolve(conv, hidden: mx.array, dynamic: mx.array, which: int) -> mx.array:
    global _CONV_KERNEL
    if _CONV_KERNEL is None:
        _CONV_KERNEL = mx.fast.metal_kernel(
            name="omlx_dflash2_conv",
            input_names=["x", "dyn", "base"],
            output_names=["out"],
            source=_CONV_SOURCE,
        )
    batch, length, width = hidden.shape
    (out,) = _CONV_KERNEL(
        inputs=[hidden, dynamic, conv.base_kernel],
        template=[
            ("T", hidden.dtype),
            ("H", width),
            ("L", length),
            ("GS", conv.group_size),
            ("G", width // conv.group_size),
            ("KS", conv.kernel_size),
            ("SET", which),
        ],
        grid=(hidden.size, 1, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[hidden.shape],
        output_dtypes=[hidden.dtype],
    )
    return out


def conv_prepare(conv, hidden: mx.array) -> tuple[mx.array, mx.array]:
    """``GroupedDynamicCausalConv.prepare``; returns both kernel sets."""
    groups = hidden.shape[-1] // conv.group_size
    dynamic = conv.kernel_projection(hidden).reshape(
        *hidden.shape[:-1], 2, conv.kernel_size, groups
    )
    return _convolve(conv, hidden, dynamic, 0), dynamic


def conv_finish(conv, hidden: mx.array, dynamic: mx.array) -> mx.array:
    return _convolve(conv, hidden, dynamic, 1)


# One threadgroup per row walks the positions: simdgroup c scores candidate
# c against the previous pick, then simdgroup 0 applies the row's filters
# (as ``selection.sample_candidates``) and draws by inverse CDF. Temperature <= 0
# takes the first argmax.
_SELECT_SOURCE = """
    constexpr int C = 16;
    uint lane = thread_index_in_simdgroup;
    uint sg = simdgroup_index_in_threadgroup;
    uint b = threadgroup_position_in_grid.x;
    threadgroup float scores[C];
    threadgroup int pred_tg;
    if (sg == 0 && lane == 0)
        pred_tg = anchors[b];
    float temp = params[b * 5 + 0];
    float top_p = params[b * 5 + 1];
    int top_k = int(params[b * 5 + 2]);
    float min_p = params[b * 5 + 3];
    float post_softcap = params[b * 5 + 4];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int p = 0; p < P; ++p) {
        int row = int(b) * P + p;
        int pred = pred_tg;
        int cid = cand[row * C + int(sg)];
        auto pc = pcb + long(pred) * R;
        auto sc = scb + long(cid) * R;
        auto pj = proj + long(row) * R;
        float acc = 0.0f;
        for (int i = 0; i < R / 32; ++i) {
            int d = int(lane) + i * 32;
            acc += float(pc[d]) * float(pj[d]) * float(sc[d]);
        }
        acc = simd_sum(acc);
        if (lane == 0) {
            float score = float(unary[row * C + int(sg)]) + acc;
            if (post_softcap > 0.0f)
                score = post_softcap * tanh(score / post_softcap);
            scores[sg] = score;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0) {
            bool live = int(lane) < C;
            float s = live ? scores[lane] : -INFINITY;
            float m = simd_max(s);
            int pick;
            float q = -INFINITY;
            if (temp <= 0.0f) {
                pick = simd_min((live && s == m) ? int(lane) : C);
            } else {
                // Calibrate DFlash2's flatter 16-candidate scores (q_temp = 0.70 * temp)
                // before applying top_k (< C) and mild min_p in [0.03, 0.08] instead of
                // premature 16-item top_p clipping.
                float q_temp = 0.70f * temp;
                float s_cal = live ? (s / q_temp) : -INFINITY;
                float sm0 = simd_max(s_cal);
                float lp = live ? (s_cal - sm0 - log(simd_sum(live ? exp(s_cal - sm0) : 0.0f))) : -INFINITY;
                if (top_k > 0 && top_k < C) {
                    int greater = 0;
                    for (int j = 0; j < C; ++j)
                        greater += simd_shuffle(lp, ushort(j)) > lp ? 1 : 0;
                    if (greater >= top_k)
                        lp = -INFINITY;
                }
                float q_min_p = min_p > 0.03f ? (min_p < 0.08f ? min_p : 0.08f) : 0.03f;
                float floor_ = simd_max(lp) + log(q_min_p);
                if (lp < floor_)
                    lp = -INFINITY;
                float sm = simd_max(lp);
                float e = lp == -INFINITY ? 0.0f : exp(lp - sm);
                float total = simd_sum(e);
                q = lp == -INFINITY ? -INFINITY : lp - sm - log(total);
                float cdf = simd_prefix_inclusive_sum(e) / total;
                float u = uniforms[row];
                int first = simd_min((e > 0.0f && cdf > u) ? int(lane) : C);
                int last = simd_max(e > 0.0f ? int(lane) : -1);
                pick = first < C ? first : last;
            }
            if (live)
                logq[row * C + int(lane)] = q;
            if (lane == 0) {
                int token = cand[row * C + pick];
                tokens[row] = token;
                pred_tg = token;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
"""
_SELECT_KERNEL = None


def select_kernel():
    global _SELECT_KERNEL
    if _SELECT_KERNEL is None:
        _SELECT_KERNEL = mx.fast.metal_kernel(
            name="omlx_dflash2_select",
            input_names=[
                "cand",
                "unary",
                "proj",
                "anchors",
                "pcb",
                "scb",
                "params",
                "uniforms",
            ],
            output_names=["tokens", "logq"],
            source=_SELECT_SOURCE,
        )
    return _SELECT_KERNEL


# Single-stream (B=1) dynamic 1-checkpoint caterpillar tree builder for Qwen4 Front D.
# Grid: (32 * 16, 1, 1), TG: (32 * 16, 1, 1) — all 16 simdgroups score a newly spawned
# node's 16 candidates in parallel; simdgroup 0 expands best-first up to M nodes
# (parent[t] < t, parent[1] = 0, max_branch = 3, side branches strictly linear),
# draws without-replacement siblings, and emits exact DFS + conv1d + QSA mask tables.
_SELECT_TREE_SOURCE = r"""
    constexpr int C = 16;
    constexpr int MAX_M = 16;
    const uint lane = thread_index_in_simdgroup;
    const uint sg = simdgroup_index_in_threadgroup;

    threadgroup float tg_scores[MAX_M][C];
    threadgroup float tg_qcal[MAX_M][C];
    threadgroup float tg_qmax[MAX_M];
    threadgroup int tg_tok[MAX_M];
    threadgroup int tg_par[MAX_M];
    threadgroup int tg_dep[MAX_M];
    threadgroup int tg_nch[MAX_M];
    threadgroup int tg_spine[MAX_M];
    threadgroup int tg_fc[MAX_M];
    threadgroup int tg_lc[MAX_M];
    threadgroup int tg_ns[MAX_M];
    threadgroup uint tg_used[MAX_M];
    threadgroup float tg_reach[MAX_M];
    threadgroup int tg_score_u;
    threadgroup int tg_score_d;
    threadgroup int tg_score_tok;
    threadgroup int tg_best_u;
    threadgroup float tg_best_gain;
    threadgroup int tg_chain[MAX_M];

    const float temp = params[0];
    const int top_k = int(params[2]);
    const float min_p = params[3];
    const float post_softcap = params[4];

    // 1. Initialize root node 0
    if (sg == 0 && lane == 0) {
        tg_tok[0] = anchor[0];
        tg_par[0] = -1;
        tg_dep[0] = 0;
        tg_nch[0] = 0;
        tg_spine[0] = 1;
        tg_fc[0] = -1;
        tg_lc[0] = -1;
        tg_ns[0] = -1;
        tg_used[0] = 0u;
        tg_reach[0] = 1.0f;
        tg_score_u = 0;
        tg_score_d = 0;
        tg_score_tok = anchor[0];
    }
    if (sg == 0 && lane < C) {
        node_cand_ids[int(lane)] = 0;
        node_logq[int(lane)] = -INFINITY;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Score root node 0's 16 candidates at depth 0 across all 16 simdgroups
    {
        const int pred = tg_score_tok;
        const int cid = cand[int(sg)];
        auto pc = pcb + long(pred) * R;
        auto sc = scb + long(cid) * R;
        auto pj = proj;
        float acc = 0.0f;
        for (int i = 0; i < R / 32; ++i) {
            int d_idx = int(lane) + i * 32;
            acc += float(pc[d_idx]) * float(pj[d_idx]) * float(sc[d_idx]);
        }
        acc = simd_sum(acc);
        if (lane == 0) {
            float score = float(unary[int(sg)]) + acc;
            if (post_softcap > 0.0f) {
                score = post_softcap * tanh(score / post_softcap);
            }
            tg_scores[0][sg] = score;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Compute calibrated base probabilities tg_qcal[0] and tg_qmax[0]
    if (sg == 0) {
        const bool live = int(lane) < C;
        const float q_t = (temp > 0.0f) ? temp : 0.70f;
        const float q_temp = 0.70f * q_t;
        const float s_cal = live ? (tg_scores[0][lane] / q_temp) : -INFINITY;
        const float sm0 = simd_max(s_cal);
        float lp = live
            ? (s_cal - sm0 - log(simd_sum(live ? exp(s_cal - sm0) : 0.0f)))
            : -INFINITY;
        if (temp > 0.0f && top_k > 0 && top_k < C) {
            int greater = 0;
            for (int j = 0; j < C; ++j) {
                greater += (simd_shuffle(lp, ushort(j)) > lp) ? 1 : 0;
            }
            if (greater >= top_k) {
                lp = -INFINITY;
            }
        }
        const float mp_base = (temp > 0.0f) ? min_p : 0.03f;
        const float q_min_p = mp_base > 0.03f ? (mp_base < 0.08f ? mp_base : 0.08f) : 0.03f;
        const float floor_ = simd_max(lp) + log(q_min_p);
        if (lp < floor_) {
            lp = -INFINITY;
        }
        const float sm = simd_max(lp);
        const float e = (lp == -INFINITY) ? 0.0f : exp(lp - sm);
        const float total = simd_sum(e);
        const float pr = (total > 0.0f) ? (e / total) : 0.0f;
        const float qm = simd_max(live ? pr : 0.0f);
        if (live) {
            tg_qcal[0][lane] = pr;
        }
        if (lane == 0) {
            tg_qmax[0] = qm;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 2. Iteratively spawn nodes nid = 1 .. M - 1 in best-first topological order
    for (int nid = 1; nid < M; ++nid) {
        if (sg == 0) {
            if (lane == 0) {
                float best_prio = -1.0f;
                int best_u = -1;
                for (int u = 0; u < nid; ++u) {
                    const int d = tg_dep[u];
                    if (d >= P) continue;
                    const int k_sib = tg_nch[u];
                    if (tg_spine[u] == 0 && k_sib >= 1) continue;  // 1-checkpoint caterpillar
                    if (k_sib >= 3) continue;                      // max_branch = 3
                    const uint used_u = tg_used[u];
                    float best_rem = 0.0f;
                    float rem_mass = 0.0f;
                    for (int c = 0; c < C; ++c) {
                        if (((used_u >> c) & 1u) == 0u) {
                            float qc = tg_qcal[u][c];
                            rem_mass += qc;
                            if (qc > best_rem) best_rem = qc;
                        }
                    }
                    if (best_rem <= 1e-5f || rem_mass <= 1e-6f) continue;
                    const float qm = tg_qmax[u];
                    const float excess = (qm > 0.85f) ? ((qm - 0.85f) / 0.15f) : 0.0f;
                    const float base_dec = 0.90f + 0.08f * excess;
                    float dec = 1.0f;
                    for (int dd = 0; dd < d; ++dd) dec *= base_dec;
                    float gain;
                    if (temp <= 0.0f) {
                        gain = tg_reach[u] * best_rem * dec;
                    } else {
                        const float a1_raw = (0.25f + 0.72f * qm) * dec;
                        const float a1 = (a1_raw < 0.97f) ? a1_raw : 0.97f;
                        if (k_sib == 0) {
                            gain = tg_reach[u] * a1;
                        } else {
                            const float sib_pow = (k_sib == 1) ? 1.0f : 0.55f;
                            gain = tg_reach[u] * (1.0f - a1) * sib_pow * (best_rem / rem_mass);
                        }
                    }
                    if (gain > best_prio) {
                        best_prio = gain;
                        best_u = u;
                    }
                }
                if (best_u < 0) {
                    // Fallback: extend primary spine tip (guaranteed depth < P since nid <= P)
                    for (int u = nid - 1; u >= 0; --u) {
                        if (tg_dep[u] < P && tg_nch[u] == 0) {
                            best_u = u;
                            best_prio = 1e-6f;
                            break;
                        }
                    }
                }
                tg_best_u = best_u;
                tg_best_gain = (best_prio > 0.0f) ? best_prio : 1e-6f;
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);

            const int u = tg_best_u;
            const int d = tg_dep[u];
            const int k_sib = tg_nch[u];
            const uint used_u = tg_used[u];
            const bool live = int(lane) < C;
            const bool avail = live && (((used_u >> lane) & 1u) == 0u);
            const float s_raw = avail ? tg_scores[u][lane] : -INFINITY;

            int pick = 0;
            float q_out = -INFINITY;
            if (temp <= 0.0f) {
                const float mx_s = simd_max(s_raw);
                pick = simd_min((avail && s_raw == mx_s) ? int(lane) : C);
                if (pick >= C) {
                    pick = simd_min(avail ? int(lane) : C);
                }
                q_out = (int(lane) == pick) ? 0.0f : -INFINITY;
            } else {
                const float q_temp = 0.70f * temp;
                const float s_cal = avail ? (s_raw / q_temp) : -INFINITY;
                const float sm0 = simd_max(s_cal);
                float lp = avail
                    ? (s_cal - sm0 - log(simd_sum(avail ? exp(s_cal - sm0) : 0.0f)))
                    : -INFINITY;
                if (k_sib == 0 && top_k > 0 && top_k < C) {
                    int greater = 0;
                    for (int j = 0; j < C; ++j) {
                        greater += (simd_shuffle(lp, ushort(j)) > lp) ? 1 : 0;
                    }
                    if (greater >= top_k) {
                        lp = -INFINITY;
                    }
                }
                const float q_min_p = min_p > 0.03f ? (min_p < 0.08f ? min_p : 0.08f) : 0.03f;
                const float floor_ = simd_max(lp) + log(q_min_p);
                if (lp < floor_) {
                    lp = -INFINITY;
                }
                const float sm = simd_max(lp);
                const float e = (lp == -INFINITY) ? 0.0f : exp(lp - sm);
                const float total = simd_sum(e);
                q_out = (lp == -INFINITY) ? -INFINITY : (lp - sm - log(total));
                const float cdf = simd_prefix_inclusive_sum(e) / total;
                const float u_rand = uniforms[nid];
                const int first = simd_min((e > 0.0f && cdf > u_rand) ? int(lane) : C);
                const int last = simd_max(e > 0.0f ? int(lane) : -1);
                pick = (first < C) ? first : last;
            }

            if (live) {
                node_cand_ids[nid * C + int(lane)] = cand[d * C + int(lane)];
                node_logq[nid * C + int(lane)] = q_out;
            }
            if (lane == 0) {
                const int tok = cand[d * C + pick];
                tg_tok[nid] = tok;
                tg_par[nid] = u;
                tg_dep[nid] = d + 1;
                tg_nch[nid] = 0;
                tg_spine[nid] = (tg_spine[u] != 0 && k_sib == 0) ? 1 : 0;
                tg_fc[nid] = -1;
                tg_lc[nid] = -1;
                tg_ns[nid] = -1;
                tg_used[nid] = 0u;
                tg_reach[nid] = tg_best_gain;

                if (tg_fc[u] < 0) {
                    tg_fc[u] = nid;
                } else {
                    tg_ns[tg_lc[u]] = nid;
                }
                tg_lc[u] = nid;
                tg_nch[u] = k_sib + 1;
                tg_used[u] = used_u | (1u << uint(pick));

                if (nid < M - 1 && (d + 1) < P) {
                    tg_score_u = nid;
                    tg_score_d = d + 1;
                    tg_score_tok = tok;
                } else {
                    tg_score_u = -1;
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Score newly spawned node su's 16 candidates across all 16 simdgroups (if needed)
        const int su = tg_score_u;
        if (su >= 0) {
            const int sd = tg_score_d;
            const int pred = tg_score_tok;
            const int cid = cand[sd * C + int(sg)];
            auto pc = pcb + long(pred) * R;
            auto sc = scb + long(cid) * R;
            auto pj = proj + long(sd) * R;
            float acc = 0.0f;
            for (int i = 0; i < R / 32; ++i) {
                int d_idx = int(lane) + i * 32;
                acc += float(pc[d_idx]) * float(pj[d_idx]) * float(sc[d_idx]);
            }
            acc = simd_sum(acc);
            if (lane == 0) {
                float score = float(unary[sd * C + int(sg)]) + acc;
                if (post_softcap > 0.0f) {
                    score = post_softcap * tanh(score / post_softcap);
                }
                tg_scores[su][sg] = score;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (sg == 0) {
                const bool live = int(lane) < C;
                const float q_t = (temp > 0.0f) ? temp : 0.70f;
                const float q_temp = 0.70f * q_t;
                const float s_cal = live ? (tg_scores[su][lane] / q_temp) : -INFINITY;
                const float sm0 = simd_max(s_cal);
                float lp = live
                    ? (s_cal - sm0 - log(simd_sum(live ? exp(s_cal - sm0) : 0.0f)))
                    : -INFINITY;
                if (temp > 0.0f && top_k > 0 && top_k < C) {
                    int greater = 0;
                    for (int j = 0; j < C; ++j) {
                        greater += (simd_shuffle(lp, ushort(j)) > lp) ? 1 : 0;
                    }
                    if (greater >= top_k) {
                        lp = -INFINITY;
                    }
                }
                const float mp_base = (temp > 0.0f) ? min_p : 0.03f;
                const float q_min_p = mp_base > 0.03f ? (mp_base < 0.08f ? mp_base : 0.08f) : 0.03f;
                const float floor_ = simd_max(lp) + log(q_min_p);
                if (lp < floor_) {
                    lp = -INFINITY;
                }
                const float sm = simd_max(lp);
                const float e = (lp == -INFINITY) ? 0.0f : exp(lp - sm);
                const float total = simd_sum(e);
                const float pr = (total > 0.0f) ? (e / total) : 0.0f;
                const float qm = simd_max(live ? pr : 0.0f);
                if (live) {
                    tg_qcal[su][lane] = pr;
                }
                if (lane == 0) {
                    tg_qmax[su] = qm;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    // 3. Write tree structure, spine-last 1-checkpoint caterpillar DFS, and ancestor tables
    if (sg == 0 && lane == 0) {
        for (int i = 0; i < M; ++i) {
            tokens[i] = tg_tok[i];
            parent[i] = tg_par[i];
            depth[i] = tg_dep[i];
            first_child[i] = tg_fc[i];
            next_sib[i] = tg_ns[i];
        }
        int dfs_idx = 0;
        int cur = 0;
        bool need_restore = false;
        while (cur >= 0) {
            int fc = tg_fc[cur];
            int side = (fc >= 0) ? tg_ns[fc] : -1;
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
                        s = tg_fc[s];
                    }
                    sr = tg_ns[sr];
                }
                need_restore = true;
            } else {
                need_restore = false;
            }
            cur = fc;
        }
        for (int i = 0; i < M; ++i) {
            int d = tg_dep[i];
            int x = i;
            uint bits = 0u;
            for (int step = d; step >= 0; --step) {
                tg_chain[step] = x;
                bits |= (1u << uint(x));
                x = tg_par[x];
            }
            tree_mask_bits[i] = bits;
            gdn_anc[i * 3 + 0] = (d >= 3) ? tg_chain[d - 3] : (d - 3);
            gdn_anc[i * 3 + 1] = (d >= 2) ? tg_chain[d - 2] : (d - 2);
            gdn_anc[i * 3 + 2] = (d >= 1) ? tg_chain[d - 1] : (d - 1);
            ple_anc[i * 4 + 0] = (d >= 9) ? tg_chain[d - 9] : (d - 9);
            ple_anc[i * 4 + 1] = (d >= 6) ? tg_chain[d - 6] : (d - 6);
            ple_anc[i * 4 + 2] = (d >= 3) ? tg_chain[d - 3] : (d - 3);
            ple_anc[i * 4 + 3] = tg_chain[d];
        }
    }
"""
_SELECT_TREE_KERNEL = None


def select_tree_kernel():
    global _SELECT_TREE_KERNEL
    if _SELECT_TREE_KERNEL is None:
        _SELECT_TREE_KERNEL = mx.fast.metal_kernel(
            name="omlx_dflash2_select_tree",
            input_names=[
                "cand",
                "unary",
                "proj",
                "anchor",
                "pcb",
                "scb",
                "params",
                "uniforms",
            ],
            output_names=[
                "tokens",
                "parent",
                "depth",
                "first_child",
                "next_sib",
                "dfs_node",
                "dfs_op",
                "gdn_anc",
                "ple_anc",
                "tree_mask_bits",
                "node_cand_ids",
                "node_logq",
            ],
            source=_SELECT_TREE_SOURCE,
            ensure_row_contiguous=True,
        )
    return _SELECT_TREE_KERNEL


_RING_ATTN_NAX_HEADER = r"""
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
#define UNROLL _Pragma("clang loop unroll(full)")
"""

_RING_ATTN_NAX_SPLITK_SOURCE = r"""
    // Metal 4 NAX Split-K zero-copy DFlash2 ring+proposal GQA attention (D=128).
    // Grid: (32, num_qtiles, B * KVH * SP), TG: (32, 1, 1) — 1 simdgroup, ZERO TG mem, ZERO barriers!
    // Each 16-row tile packs 16 (tq, gh) queries of one (b, kvh), walking 32 keys/step via NAX 16x32x32.
    constexpr int D = 128;
    constexpr int TDH = 8;
    const int qt = int(threadgroup_position_in_grid.y);
    const int z = int(threadgroup_position_in_grid.z);
    const int sp = z % SP;
    const int b_kvh = z / SP;
    const int kvh = b_kvh % KVH;
    const int b = b_kvh / KVH;

    const ushort lane = thread_index_in_simdgroup;
    const short qid = lane >> 2;
    const short fm = (qid & 4) | ((lane >> 1) & 3);
    const short fn = ((qid & 2) | (lane & 1)) * 4;
    const short fcol = 2 * fn;

    const int nq_rows = LQ * GQA;
    const int row0 = qt * 16 + fm;
    const int row1 = qt * 16 + fm + 8;
    const bool r0_ok = row0 < nq_rows;
    const bool r1_ok = row1 < nq_rows;
    const int tq0 = r0_ok ? (row0 / GQA) : 0;
    const int gh0 = r0_ok ? (row0 % GQA) : 0;
    const int tq1 = r1_ok ? (row1 / GQA) : 0;
    const int gh1 = r1_ok ? (row1 % GQA) : 0;
    const int h0 = kvh * GQA + gh0;
    const int h1 = kvh * GQA + gh1;

    const int total_keys = CAP + LQ;
    const int nsteps = (total_keys + 31) / 32;
    const int steps_per_sp = (nsteps + SP - 1) / SP;
    const int step_lo = sp * steps_per_sp;
    const int step_hi = min(nsteps, step_lo + steps_per_sp);

    if (step_lo >= step_hi) {
        if (fn == 0) {
            if (r0_ok) {
                const size_t qh0 = size_t(b * LQ + tq0) * (KVH * GQA) + size_t(h0);
                lse[qh0 * SP + sp] = -INFINITY;
            }
            if (r1_ok) {
                const size_t qh1 = size_t(b * LQ + tq1) * (KVH * GQA) + size_t(h1);
                lse[qh1 * SP + sp] = -INFINITY;
            }
        }
        return;
    }

    const int total = totals[b];
    const int lower0 = QUERY_WINDOWS ? (total + tq0 - SLOTS) : (total - SLOTS);
    const int lower1 = QUERY_WINDOWS ? (total + tq1 - SLOTS) : (total - SLOTS);
    const float scale2 = scale_arr[0] * 1.44269504089f;

    const device bfloat* qp0 = (const device bfloat*)q
        + (size_t(b * (KVH * GQA) + h0) * LQ + tq0) * D + fcol;
    const device bfloat* qp1 = (const device bfloat*)q
        + (size_t(b * (KVH * GQA) + h1) * LQ + tq1) * D + fcol;
    const device bfloat* rk_b = (const device bfloat*)rk + size_t(b * KVH + kvh) * CAP * D + fcol;
    const device bfloat* rv_b = (const device bfloat*)rv + size_t(b * KVH + kvh) * CAP * D + fcol;
    const device bfloat* pk_b = (const device bfloat*)pk + size_t(b * KVH + kvh) * LQ * D + fcol;
    const device bfloat* pv_b = (const device bfloat*)pv + size_t(b * KVH + kvh) * LQ * D + fcol;
    const device int* pos_b = pos + size_t(b) * CAP;

    constexpr auto qk_desc = mpp::tensor_ops::matmul2d_descriptor(
        16, 32, 32, false, true, true, mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    mpp::tensor_ops::matmul2d<qk_desc, metal::execution_simdgroup> qk_op;
    constexpr auto pv_desc = mpp::tensor_ops::matmul2d_descriptor(
        16, 32, 32, false, false, true, mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    mpp::tensor_ops::matmul2d<pv_desc, metal::execution_simdgroup> pv_op;
    auto qa_ct = qk_op.template get_left_input_cooperative_tensor<bfloat, bfloat, float>();
    auto kb_ct = qk_op.template get_right_input_cooperative_tensor<bfloat, bfloat, float>();
    using qa_t = metal::remove_addrspace_t<decltype(qa_ct)>;
    using kb_t = metal::remove_addrspace_t<decltype(kb_ct)>;
    auto pa_ct = pv_op.template get_left_input_cooperative_tensor<half, bfloat, float>();
    auto vb_ct = pv_op.template get_right_input_cooperative_tensor<half, bfloat, float>();
    using pa_t = metal::remove_addrspace_t<decltype(pa_ct)>;
    using vb_t = metal::remove_addrspace_t<decltype(vb_ct)>;
    auto of0 = pv_op.template get_destination_cooperative_tensor<pa_t, vb_t, float>();
    auto of1 = pv_op.template get_destination_cooperative_tensor<pa_t, vb_t, float>();
    auto of2 = pv_op.template get_destination_cooperative_tensor<pa_t, vb_t, float>();
    auto of3 = pv_op.template get_destination_cooperative_tensor<pa_t, vb_t, float>();
    UNROLL for (short i = 0; i < 16; ++i) {
        of0[i] = 0.0f; of1[i] = 0.0f; of2[i] = 0.0f; of3[i] = 0.0f;
    }
    float max_s[2] = {-FLT_MAX, -FLT_MAX};
    float sum_s[2] = {0.0f, 0.0f};

    for (int step = step_lo; step < step_hi; ++step) {
        const int k0 = step * 32;
        const device bfloat* kp[4];
        const device bfloat* vp[4];
        UNROLL for (short r = 0; r < 4; ++r) {
            const int t = k0 + 16 * (r >> 1) + fm + 8 * (r & 1);
            if (t < CAP) {
                kp[r] = rk_b + size_t(t) * D;
                vp[r] = rv_b + size_t(t) * D;
            } else {
                const int j = min(t - CAP, LQ - 1);
                kp[r] = pk_b + size_t(j) * D;
                vp[r] = pv_b + size_t(j) * D;
            }
        }

        // Check if any column in this 32-key step is visible before launching MMA
        bool vis0[2][4];
        bool vis1[2][4];
        bool any_vis = false;
        UNROLL for (short f = 0; f < 2; ++f) {
            UNROLL for (short j = 0; j < 4; ++j) {
                const int col = k0 + 16 * f + fn + j;
                bool ok0 = false, ok1 = false;
                if (col < CAP) {
                    const int p = pos_b[col];
                    const bool base_ok = (p >= 0) && (p < total);
                    ok0 = base_ok && (p >= lower0);
                    ok1 = base_ok && (p >= lower1);
                } else if (col < total_keys) {
                    const int jj = col - CAP;
                    ok0 = (!CAUSAL || jj <= tq0) && (!(CAUSAL && QUERY_WINDOWS) || jj >= tq0 - SLOTS);
                    ok1 = (!CAUSAL || jj <= tq1) && (!(CAUSAL && QUERY_WINDOWS) || jj >= tq1 - SLOTS);
                }
                vis0[f][j] = ok0;
                vis1[f][j] = ok1;
                any_vis = any_vis || ok0 || ok1;
            }
        }
        if (!simd_any(any_vis)) {
            continue;
        }

        auto s_ct = qk_op.template get_destination_cooperative_tensor<qa_t, kb_t, float>();
        UNROLL for (short i = 0; i < 16; ++i) {
            s_ct[i] = 0.0f;
        }
        UNROLL for (short jj = 0; jj < TDH / 2; ++jj) {
            const vec<bfloat, 8> qa = r0_ok ? *(const device vec<bfloat, 8>*)(qp0 + 32 * jj) : vec<bfloat, 8>(0);
            const vec<bfloat, 8> qb = r1_ok ? *(const device vec<bfloat, 8>*)(qp1 + 32 * jj) : vec<bfloat, 8>(0);
            const vec<bfloat, 8> a0 = *(const device vec<bfloat, 8>*)(kp[0] + 32 * jj);
            const vec<bfloat, 8> a1 = *(const device vec<bfloat, 8>*)(kp[1] + 32 * jj);
            const vec<bfloat, 8> a2 = *(const device vec<bfloat, 8>*)(kp[2] + 32 * jj);
            const vec<bfloat, 8> a3 = *(const device vec<bfloat, 8>*)(kp[3] + 32 * jj);
            UNROLL for (short j = 0; j < 4; ++j) {
                qa_ct[j] = qa[j];
                qa_ct[4 + j] = qb[j];
                qa_ct[8 + j] = qa[4 + j];
                qa_ct[12 + j] = qb[4 + j];
                kb_ct[j] = a0[j];
                kb_ct[4 + j] = a1[j];
                kb_ct[8 + j] = a2[j];
                kb_ct[12 + j] = a3[j];
                kb_ct[16 + j] = a0[4 + j];
                kb_ct[20 + j] = a1[4 + j];
                kb_ct[24 + j] = a2[4 + j];
                kb_ct[28 + j] = a3[4 + j];
            }
            qk_op.run(qa_ct, kb_ct, s_ct);
        }

        vec<float, 8> s[2];
        UNROLL for (short f = 0; f < 2; ++f) {
            UNROLL for (short j = 0; j < 4; ++j) {
                s[f][j] = vis0[f][j] ? s_ct[8 * f + j] * scale2 : -INFINITY;
                s[f][4 + j] = vis1[f][j] ? s_ct[8 * f + 4 + j] * scale2 : -INFINITY;
            }
        }

        float factor[2];
        UNROLL for (short i = 0; i < 2; ++i) {
            float m = -INFINITY;
            UNROLL for (short f = 0; f < 2; ++f) {
                m = max(m, max(max(s[f][4 * i], s[f][4 * i + 1]), max(s[f][4 * i + 2], s[f][4 * i + 3])));
            }
            m = max(m, simd_shuffle_xor(m, ushort(1)));
            m = max(m, simd_shuffle_xor(m, ushort(8)));
            const float new_max = max(max_s[i], m);
            float rs = 0.0f;
            if (new_max > -1e30f) {
                UNROLL for (short f = 0; f < 2; ++f) {
                    UNROLL for (short j = 0; j < 4; ++j) {
                        s[f][4 * i + j] = fast::exp2(s[f][4 * i + j] - new_max);
                        rs += s[f][4 * i + j];
                    }
                }
                rs += simd_shuffle_xor(rs, ushort(1));
                rs += simd_shuffle_xor(rs, ushort(8));
                factor[i] = (max_s[i] > -1e30f) ? fast::exp2(max_s[i] - new_max) : 0.0f;
                max_s[i] = new_max;
                sum_s[i] = sum_s[i] * factor[i] + rs;
            } else {
                UNROLL for (short f = 0; f < 2; ++f) {
                    UNROLL for (short j = 0; j < 4; ++j) {
                        s[f][4 * i + j] = 0.0f;
                    }
                }
                factor[i] = 1.0f;
            }
        }
        if (simd_any(factor[0] != 1.0f || factor[1] != 1.0f)) {
            UNROLL for (short h = 0; h < 2; ++h) {
                UNROLL for (short j = 0; j < 4; ++j) {
                    of0[8 * h + j] *= factor[0]; of0[8 * h + 4 + j] *= factor[1];
                    of1[8 * h + j] *= factor[0]; of1[8 * h + 4 + j] *= factor[1];
                    of2[8 * h + j] *= factor[0]; of2[8 * h + 4 + j] *= factor[1];
                    of3[8 * h + j] *= factor[0]; of3[8 * h + 4 + j] *= factor[1];
                }
            }
        }
        UNROLL for (short f = 0; f < 2; ++f) {
            vec<half, 8> p0, p1;
            UNROLL for (short i = 0; i < 8; ++i) {
                const half hi = half(s[f][i]);
                p0[i] = hi;
                p1[i] = half(s[f][i] - float(hi));
            }
            UNROLL for (short i = 0; i < 8; ++i) {
                pa_ct[i] = p0[i];
                pa_ct[8 + i] = p1[i];
            }
            UNROLL for (short id = 0; id < TDH; id += 2) {
                const vec<bfloat, 8> ra = *(const device vec<bfloat, 8>*)(vp[2 * f] + 16 * id);
                const vec<bfloat, 8> rb = *(const device vec<bfloat, 8>*)(vp[2 * f + 1] + 16 * id);
                UNROLL for (short j = 0; j < 4; ++j) {
                    vb_ct[j] = ra[j];
                    vb_ct[4 + j] = rb[j];
                    vb_ct[8 + j] = ra[4 + j];
                    vb_ct[12 + j] = rb[4 + j];
                    vb_ct[16 + j] = ra[j];
                    vb_ct[20 + j] = rb[j];
                    vb_ct[24 + j] = ra[4 + j];
                    vb_ct[28 + j] = rb[4 + j];
                }
                if (id == 0) {
                    pv_op.run(pa_ct, vb_ct, of0);
                } else if (id == 2) {
                    pv_op.run(pa_ct, vb_ct, of1);
                } else if (id == 4) {
                    pv_op.run(pa_ct, vb_ct, of2);
                } else {
                    pv_op.run(pa_ct, vb_ct, of3);
                }
            }
        }
    }

    UNROLL for (short i = 0; i < 2; ++i) {
        if ((i == 0 && !r0_ok) || (i == 1 && !r1_ok)) {
            continue;
        }
        const int tq_i = (i == 0) ? tq0 : tq1;
        const int h_i = (i == 0) ? h0 : h1;
        const size_t qh = size_t(b * LQ + tq_i) * (KVH * GQA) + size_t(h_i);
        const bool ok = sum_s[i] > 0.0f;
        if (fn == 0) {
            lse[qh * SP + sp] = ok ? (max_s[i] + fast::log2(sum_s[i])) : -INFINITY;
        }
        const float rr = ok ? (1.0f / sum_s[i]) : 0.0f;
        device float* o = (device float*)o_part + (qh * SP + sp) * D + fcol;
        UNROLL for (short jj = 0; jj < TDH / 2; ++jj) {
            vec<float, 4> w0, w1;
            UNROLL for (short j = 0; j < 4; ++j) {
                float e0, e1;
                if (jj == 0) { e0 = of0[4 * i + j]; e1 = of0[8 + 4 * i + j]; }
                else if (jj == 1) { e0 = of1[4 * i + j]; e1 = of1[8 + 4 * i + j]; }
                else if (jj == 2) { e0 = of2[4 * i + j]; e1 = of2[8 + 4 * i + j]; }
                else { e0 = of3[4 * i + j]; e1 = of3[8 + 4 * i + j]; }
                w0[j] = e0 * rr;
                w1[j] = e1 * rr;
            }
            *(device vec<float, 4>*)(o + 32 * jj) = w0;
            *(device vec<float, 4>*)(o + 32 * jj + 4) = w1;
        }
    }
"""

_RING_ATTN_COMBINE_SOURCE = r"""
    constexpr int D = 128;
    const int d = int(thread_position_in_threadgroup.x);
    const size_t qh = size_t(threadgroup_position_in_grid.y);
    const device float* lse_p = lse + qh * SP;
    float m_all = -INFINITY;
    for (int sp = 0; sp < SP; ++sp) {
        m_all = max(m_all, lse_p[sp]);
    }
    float acc = 0.0f;
    float wsum = 0.0f;
    for (int sp = 0; sp < SP; ++sp) {
        const float ls = lse_p[sp];
        if (ls > -1e30f) {
            const float w = fast::exp2(ls - m_all);
            wsum += w;
            acc = fma(w, o_part[(qh * SP + sp) * D + d], acc);
        }
    }
    out[qh * D + d] = (wsum > 0.0f) ? T(acc / wsum) : T(0.0f);
"""

_RING_ATTN_NAX_SPLITK_KERNEL = None
_RING_ATTN_COMBINE_KERNEL = None
_RING_SCALE_CACHE: dict[float, mx.array] = {}


def _ring_scale_arr(scale: float) -> mx.array:
    arr = _RING_SCALE_CACHE.get(scale)
    if arr is None:
        arr = mx.array([scale], dtype=mx.float32)
        if len(_RING_SCALE_CACHE) < 16:
            _RING_SCALE_CACHE[scale] = arr
    return arr


def ring_attention_eligible(
    n_heads: int,
    n_kv_heads: int,
    head_dim: int,
    capacity: int,
    dtype,
    *,
    sinks,
) -> bool:
    """Whether Metal 4 NAX Split-K zero-copy ring attention supports this drafter."""
    if sinks is not None or dtype != mx.bfloat16:
        return False
    if head_dim != 128 or n_kv_heads <= 0 or n_heads % n_kv_heads != 0:
        return False
    try:
        from ...custom_kernels.nax import is_nax_available

        if not is_nax_available():
            return False
    except Exception:
        return False
    gqa = n_heads // n_kv_heads
    return 1 <= gqa <= 16 and int(capacity) >= 128


def ring_attention_splitk(
    queries: mx.array,
    ring_keys: mx.array,
    ring_values: mx.array,
    prop_keys: mx.array,
    prop_values: mx.array,
    pos: mx.array,
    totals: mx.array,
    *,
    scale: float,
    slots: int,
    causal: bool,
    query_windows: bool,
    splits: int | None = None,
) -> mx.array:
    """Zero-copy Metal 4 NAX Split-K GQA attention over ``ring`` + ``prop`` returning ``[B, Lq, H * 128]``."""
    global _RING_ATTN_NAX_SPLITK_KERNEL, _RING_ATTN_COMBINE_KERNEL
    if _RING_ATTN_NAX_SPLITK_KERNEL is None:
        _RING_ATTN_NAX_SPLITK_KERNEL = mx.fast.metal_kernel(
            name="omlx_dflash2_ring_attn_nax_splitk",
            input_names=["q", "rk", "rv", "pk", "pv", "pos", "totals", "scale_arr"],
            output_names=["o_part", "lse"],
            header=_RING_ATTN_NAX_HEADER,
            source=_RING_ATTN_NAX_SPLITK_SOURCE,
            ensure_row_contiguous=True,
        )
    if _RING_ATTN_COMBINE_KERNEL is None:
        _RING_ATTN_COMBINE_KERNEL = mx.fast.metal_kernel(
            name="omlx_dflash2_ring_attn_combine",
            input_names=["o_part", "lse"],
            output_names=["out"],
            source=_RING_ATTN_COMBINE_SOURCE,
            ensure_row_contiguous=True,
        )
    batch, heads, lq, _ = queries.shape
    kvh = int(ring_keys.shape[1])
    cap = int(ring_keys.shape[2])
    gqa = heads // kvh
    num_qtiles = (lq * gqa + 15) // 16
    if splits is None:
        base_tgs = batch * kvh * num_qtiles
        nsteps = (cap + lq + 31) // 32
        if base_tgs <= 16:
            splits = min(16, max(1, nsteps // 2))
        elif base_tgs <= 32:
            splits = min(8, max(1, nsteps // 2))
        elif base_tgs <= 64:
            splits = min(4, max(1, nsteps // 2))
        else:
            splits = min(2, max(1, nsteps // 2))
    sp = max(1, int(splits))
    scale_arr = _ring_scale_arr(float(scale))
    o_part, lse = _RING_ATTN_NAX_SPLITK_KERNEL(
        inputs=[
            queries,
            ring_keys,
            ring_values,
            prop_keys,
            prop_values,
            pos,
            totals,
            scale_arr,
        ],
        template=[
            ("GQA", gqa),
            ("KVH", kvh),
            ("LQ", lq),
            ("CAP", cap),
            ("SLOTS", int(slots)),
            ("CAUSAL", 1 if causal else 0),
            ("QUERY_WINDOWS", 1 if query_windows else 0),
            ("SP", sp),
        ],
        grid=(32, num_qtiles, batch * kvh * sp),
        threadgroup=(32, 1, 1),
        output_shapes=[(batch * lq * heads, sp, 128), (batch * lq * heads, sp)],
        output_dtypes=[mx.float32, mx.float32],
    )
    (out,) = _RING_ATTN_COMBINE_KERNEL(
        inputs=[o_part, lse],
        template=[("T", queries.dtype), ("SP", sp)],
        grid=(128, batch * lq * heads, 1),
        threadgroup=(128, 1, 1),
        output_shapes=[(batch, lq, heads * 128)],
        output_dtypes=[queries.dtype],
    )
    return out
