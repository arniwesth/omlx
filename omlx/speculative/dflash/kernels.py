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
                float lp = s - m - log(simd_sum(live ? exp(s - m) : 0.0f));
                if (!live)
                    lp = -INFINITY;
                if (top_k > 0 && top_k < C) {
                    int greater = 0;
                    for (int j = 0; j < C; ++j)
                        greater += simd_shuffle(lp, ushort(j)) > lp ? 1 : 0;
                    if (greater >= top_k)
                        lp = -INFINITY;
                }
                if (top_p > 0.0f && top_p < 1.0f) {
                    float prefix = 0.0f;
                    for (int j = 0; j < C; ++j) {
                        float o = simd_shuffle(lp, ushort(j));
                        if (o > lp || (o == lp && j < int(lane)))
                            prefix += exp(o);
                    }
                    if (!(prefix < top_p))
                        lp = -INFINITY;
                }
                if (min_p > 0.0f) {
                    float floor_ = simd_max(lp) + log(min_p);
                    if (lp < floor_)
                        lp = -INFINITY;
                }
                float scaled = lp / temp;
                float sm = simd_max(scaled);
                float e = scaled == -INFINITY ? 0.0f : exp(scaled - sm);
                float total = simd_sum(e);
                q = scaled == -INFINITY ? -INFINITY : scaled - sm - log(total);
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
