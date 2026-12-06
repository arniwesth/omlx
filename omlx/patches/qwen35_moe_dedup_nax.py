# SPDX-License-Identifier: Apache-2.0
"""Metal 4 NAX expert-deduplicated + folded-shared MoE verify for Qwen4-35B-A3B.

For non-row-exact verify and batched decode windows (4 <= M <= 32) on Apple M5
NAX GPUs, consecutive tokens and concurrent requests share 49%-70% of routed
experts plus 100% of the shared expert. Instead of launching M independent
1-row qmv_fast passes (or falling back to unfused gather_qmm above M=16), this
module runs 5 GPU launches with zero CPU-GPU sync:

  1. Router projection: for M <= 16, ``omlx_moe_router_multirow_shgate``
     computes bit-exact ``router_gemv`` logits (1 simdgroup per expert reading
     each weight row once across all M rows) in parallel with the 8-bit g64
     ``shared_expert_gate`` + sigmoid; M = 17..32 uses dense ``gate(x)``.
  2. ``omlx_moe_topk_compact_slim`` (M <= 16) or ``omlx_moe_topk_compact_shgate``
     (M = 17..32) (1 TG, 256 threads): fused softmax + top-K selection +
     unique-expert compaction (and ``shared_expert_gate`` for M > 16).
  3. ``omlx_moe_dedup_nax_gate_up_v2``:
     z=0 runs 8-bit g128 NAX shared_expert gate+up+SwiGLU over all M rows;
     z=1..u_count runs 4-bit g64 NAX routed gate+up+SwiGLU once per unique expert.
     For M=17..32, grid.z adds a second 16-row M-tile (NZ=2) that exits early
     for experts with <=16 rows (zero register spill).
  4. ``omlx_moe_dedup_nax_down_v2``:
     z=0 runs 8-bit g128 NAX shared down_proj * sh_gate;
     z=1..u_count runs 4-bit g64 NAX routed down_proj * router_score.
     Each TG sweeps NT consecutive 32-col tiles (NT=8 -> 256 cols/TG, cutting
     grid TGs 8x), with M<=8 dead-row elimination, parallel 2-SG reduction,
     and coalesced vec4 stores.
  5. ``omlx_moe_combine_v2``:
     Vec4-coalesced reduction of Y_parts[M, TOPK + 1, N] -> Y[M, N].
"""

from __future__ import annotations

from functools import cache
import logging

import mlx.core as mx

from ..custom_kernels.nax import is_nax_available
from ..custom_kernels.nax_tiles import NAX_TILE_HEADER
from .module_cache import cached_per_module
from .qwen35_moe_router import TOPK_HEADER

logger = logging.getLogger(__name__)

MIN_ROWS = 4
MAX_ROWS = 32
_DISABLED = False
_ENGAGED_LOGGED = False

_SIGMOID_HELPER = r"""
template <typename U>
inline U omlx_mlx_sigmoid(U x) {
    auto y = 1 / (1 + metal::precise::exp(metal::abs(x)));
    return (x < 0) ? y : 1 - y;
}
"""

_ROUTER_MULTIROW_SHGATE_SRC = r"""
    const uint lane = thread_index_in_simdgroup;
    const int sg = int(simdgroup_index_in_threadgroup);
    const int ty = int(threadgroup_position_in_grid.y);
    const int tz = int(threadgroup_position_in_grid.z);
    const int m0 = tz * 8;
    const int m_cnt = min(8, M - m0);

    if (ty == NE / NSG) {
        const device uchar* gw_bytes = (const device uchar*)g_w;
        for (int mi = sg; mi < m_cnt; mi += NSG) {
            const int m = m0 + mi;
            const device T* xm = x + ulong(m) * ulong(K);
            float g_acc = 0.0f;
            for (uint g = lane; g < uint(K / 64); g += 32u) {
                const float gs = float(g_s[g]);
                const float gb = float(g_b[g]);
                const device uchar* wp = gw_bytes + ulong(g) * 64ul;
                const device T* xp = xm + ulong(g) * 64ul;
                float dot = 0.0f;
                float xsum = 0.0f;
                for (int i = 0; i < 64; i += 4) {
                    const uchar4 w4 = *(const device uchar4*)(wp + i);
                    const vec<T, 4> x4 = *(const device vec<T, 4>*)(xp + i);
                    const float x0 = float(x4[0]), x1 = float(x4[1]), x2 = float(x4[2]), x3 = float(x4[3]);
                    xsum += x0 + x1 + x2 + x3;
                    dot += x0 * float(w4.x) + x1 * float(w4.y) + x2 * float(w4.z) + x3 * float(w4.w);
                }
                g_acc += gs * dot + gb * xsum;
            }
            g_acc = simd_sum(g_acc);
            if (lane == 0u) {
                sh_gate[m] = omlx_mlx_sigmoid<T>(T(g_acc));
            }
        }
        return;
    }

    const int expert = ty * NSG + sg;
    const device T* w_row = gate_w + ulong(expert) * ulong(K);

    constexpr int MR = (M <= 8) ? M : 8;
    float acc[MR];
    #pragma clang loop unroll(full)
    for (int r = 0; r < MR; ++r) acc[r] = 0.0f;

    const device T* x_ptrs[MR];
    #pragma clang loop unroll(full)
    for (int r = 0; r < MR; ++r) {
        const int mr = min(m0 + r, M - 1);
        x_ptrs[r] = x + ulong(mr) * ulong(K);
    }

    for (int bn = int(lane) * 4; bn < K; bn += 128) {
        const vec<T, 4> wv = *(const device vec<T, 4>*)(w_row + bn);
        const float w0 = float(wv[0]), w1 = float(wv[1]), w2 = float(wv[2]), w3 = float(wv[3]);
        #pragma clang loop unroll(full)
        for (int r = 0; r < MR; ++r) {
            const vec<T, 4> xv = *(const device vec<T, 4>*)(x_ptrs[r] + bn);
            acc[r] += float(xv[0]) * w0 + float(xv[1]) * w1 + float(xv[2]) * w2 + float(xv[3]) * w3;
        }
    }

    #pragma clang loop unroll(full)
    for (int r = 0; r < MR; ++r) {
        for (ushort sn = 16; sn >= 1; sn >>= 1) {
            acc[r] += simd_shuffle_down(acc[r], sn);
        }
    }
    if (lane == 0u) {
        #pragma clang loop unroll(full)
        for (int r = 0; r < MR; ++r) {
            if (m0 + r < M) {
                logits[ulong(m0 + r) * ulong(NE) + ulong(expert)] = static_cast<T>(acc[r]);
            }
        }
    }
"""

_TOPK_COMPACT_SLIM_SRC = r"""
    const uint tid = thread_position_in_threadgroup.x;
    const uint lane = thread_index_in_simdgroup;
    const uint sg = simdgroup_index_in_threadgroup;

    threadgroup atomic_uint tg_mask[256];
    threadgroup uint8_t tg_slot[256 * CAP];
    threadgroup T tg_score[256 * CAP];
    threadgroup uint tg_sg_totals[8];

    atomic_store_explicit(&tg_mask[tid], 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (int m = int(sg); m < M; m += 8) {
        const device T* row_logits = logits + ulong(m) * ulong(NE);
        uint key[omlx_router_topk<T, NE>::PER];
        omlx_router_topk<T, NE>::keys(row_logits, lane, key);
        uint head[3];
        omlx_router_topk<T, NE>::top3(key, 0xffffffffu, head);
        int left = 3;
        float sel_p[TOPK];
        uint sel_i[TOPK];
        for (int j = 0; j < TOPK; ++j) {
            const uint sel = omlx_router_topk<T, NE>::step(key, head, left);
            sel_p[j] = sel == 0u ? -INFINITY : as_type<float>(((sel >> 16) - 1u) << 16);
            sel_i[j] = sel == 0u ? uint(NE) : (sel & 0xffffu);
        }
        if (lane == 0u) {
            float p_sum = 0.0f;
            for (int j = 0; j < TOPK; ++j) {
                p_sum += float(T(sel_p[j]));
            }
            const float inv = 1.0f / p_sum;
            for (int j = 0; j < TOPK; ++j) {
                const uint e = sel_i[j];
                if (e < 256u) {
                    atomic_fetch_or_explicit(&tg_mask[e], (1u << uint(m)), memory_order_relaxed);
                    tg_slot[e * uint(CAP) + uint(m)] = uint8_t(j);
                    tg_score[e * uint(CAP) + uint(m)] = T(float(T(sel_p[j])) * inv);
                }
            }
        }
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint mask = atomic_load_explicit(&tg_mask[tid], memory_order_relaxed);
    const uint active = (mask != 0u) ? 1u : 0u;
    const uint sg_off = simd_prefix_exclusive_sum(active);
    const uint sg_sum = simd_sum(active);
    if (lane == 0u) {
        tg_sg_totals[sg] = sg_sum;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint base = 0u;
    for (uint i = 0u; i < sg; ++i) {
        base += tg_sg_totals[i];
    }
    const uint u = base + sg_off;

    if (active) {
        u_expert[u] = tid;
        uint c = 0u;
        uint rem = mask;
        while (rem != 0u) {
            const uint m = ctz(rem);
            rem &= (rem - 1u);
            u_rows[u * uint(M) + c] = uint8_t(m);
            u_slots[u * uint(M) + c] = tg_slot[tid * uint(CAP) + m];
            u_scores[u * uint(M) + c] = tg_score[tid * uint(CAP) + m];
            c += 1u;
        }
        u_row_cnt[u] = uint8_t(c);
    }
    if (tid == 255u) {
        u_count[0] = base + sg_sum;
    }
"""

_TOPK_COMPACT_SHGATE_SRC = r"""
    const uint tid = thread_position_in_threadgroup.x;
    const uint lane = thread_index_in_simdgroup;
    const uint sg = simdgroup_index_in_threadgroup;

    threadgroup atomic_uint tg_mask[256];
    threadgroup uint8_t tg_slot[256 * CAP];
    threadgroup T tg_score[256 * CAP];
    threadgroup uint tg_sg_totals[8];

    atomic_store_explicit(&tg_mask[tid], 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const device uchar* gw_bytes = (const device uchar*)g_w;
    for (int m = int(sg); m < M; m += 8) {
        const device T* row_logits = logits + ulong(m) * ulong(NE);
        uint key[omlx_router_topk<T, NE>::PER];
        omlx_router_topk<T, NE>::keys(row_logits, lane, key);
        uint head[3];
        omlx_router_topk<T, NE>::top3(key, 0xffffffffu, head);
        int left = 3;
        float sel_p[TOPK];
        uint sel_i[TOPK];
        for (int j = 0; j < TOPK; ++j) {
            const uint sel = omlx_router_topk<T, NE>::step(key, head, left);
            sel_p[j] = sel == 0u ? -INFINITY : as_type<float>(((sel >> 16) - 1u) << 16);
            sel_i[j] = sel == 0u ? uint(NE) : (sel & 0xffffu);
        }
        if (lane == 0u) {
            float p_sum = 0.0f;
            for (int j = 0; j < TOPK; ++j) {
                p_sum += float(T(sel_p[j]));
            }
            const float inv = 1.0f / p_sum;
            for (int j = 0; j < TOPK; ++j) {
                const uint e = sel_i[j];
                if (e < 256u) {
                    atomic_fetch_or_explicit(&tg_mask[e], (1u << uint(m)), memory_order_relaxed);
                    tg_slot[e * uint(CAP) + uint(m)] = uint8_t(j);
                    tg_score[e * uint(CAP) + uint(m)] = T(float(T(sel_p[j])) * inv);
                }
            }
        }

        const device T* xm = x + ulong(m) * ulong(K);
        float g_acc = 0.0f;
        for (uint g = lane; g < uint(K / 64); g += 32u) {
            const float gs = float(g_s[g]);
            const float gb = float(g_b[g]);
            const device uchar* wp = gw_bytes + ulong(g) * 64ul;
            const device T* xp = xm + ulong(g) * 64ul;
            float dot = 0.0f;
            float xsum = 0.0f;
            for (int i = 0; i < 64; i += 4) {
                const uchar4 w4 = *(const device uchar4*)(wp + i);
                const vec<T, 4> x4 = *(const device vec<T, 4>*)(xp + i);
                const float x0 = float(x4[0]), x1 = float(x4[1]), x2 = float(x4[2]), x3 = float(x4[3]);
                xsum += x0 + x1 + x2 + x3;
                dot += x0 * float(w4.x) + x1 * float(w4.y) + x2 * float(w4.z) + x3 * float(w4.w);
            }
            g_acc += gs * dot + gb * xsum;
        }
        g_acc = simd_sum(g_acc);
        if (lane == 0u) {
            sh_gate[m] = omlx_mlx_sigmoid<T>(T(g_acc));
        }
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint mask = atomic_load_explicit(&tg_mask[tid], memory_order_relaxed);
    const uint active = (mask != 0u) ? 1u : 0u;
    const uint sg_off = simd_prefix_exclusive_sum(active);
    const uint sg_sum = simd_sum(active);
    if (lane == 0u) {
        tg_sg_totals[sg] = sg_sum;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint base = 0u;
    for (uint i = 0u; i < sg; ++i) {
        base += tg_sg_totals[i];
    }
    const uint u = base + sg_off;

    if (active) {
        u_expert[u] = tid;
        uint c = 0u;
        uint rem = mask;
        while (rem != 0u) {
            const uint m = ctz(rem);
            rem &= (rem - 1u);
            u_rows[u * uint(M) + c] = uint8_t(m);
            u_slots[u * uint(M) + c] = tg_slot[tid * uint(CAP) + m];
            u_scores[u * uint(M) + c] = tg_score[tid * uint(CAP) + m];
            c += 1u;
        }
        u_row_cnt[u] = uint8_t(c);
    }
    if (tid == 255u) {
        u_count[0] = base + sg_sum;
    }
"""

_NAX_GATE_UP_V2_SRC = r"""
    using namespace omlx_nax;
    using Frag = BaseNAXFrag;
    constexpr int GROUPS = K / 64;

    const uint z_all = threadgroup_position_in_grid.z;
    const uint z_stride = uint(MAX_U + 1);
    const int m_tile = int(z_all / z_stride);
    const int m0 = m_tile * 16;
    const uint z = z_all % z_stride;
    const bool is_shared = (z == 0u);
    const uint u = z - 1u;
    int lim;
    if (is_shared) {
        lim = M;
        if (m0 >= lim) {
            return;
        }
    } else {
        if (u >= u_count[0]) {
            return;
        }
        lim = int(u_row_cnt[u]);
        if (m0 >= lim) {
            return;
        }
    }

    const int n0 = int(threadgroup_position_in_grid.y) * 16;
    const int sg = int(simdgroup_index_in_threadgroup);
    const uint lane = thread_index_in_simdgroup;
    const short2 coord = Frag::get_coord();
    const int fm = coord.y;
    const int fn = coord.x;
    const int q4 = fn >> 2;

    Frag::dtype_frag_t<float> acc[2];
    acc[0] = Frag::dtype_frag_t<float>(0);
    acc[1] = Frag::dtype_frag_t<float>(0);

    if (is_shared) {
        const device uchar* wrow[2][2];
        const device T* srow[2][2];
        const device T* brow[2][2];
        constexpr ulong SH_G = ulong(K / 128);
        OMLX_NAX_UNROLL
        for (int i = 0; i < 2; ++i) {
            const ulong row = ulong(n0 + fm + 8 * i);
            wrow[0][i] = (const device uchar*)sg_w + row * ulong(K) + ulong(16 * q4);
            srow[0][i] = sg_s + row * SH_G;
            brow[0][i] = sg_b + row * SH_G;
            wrow[1][i] = (const device uchar*)su_w + row * ulong(K) + ulong(16 * q4);
            srow[1][i] = su_s + row * SH_G;
            brow[1][i] = su_b + row * SH_G;
        }
        const device T* xrow[2];
        OMLX_NAX_UNROLL
        for (int i = 0; i < 2; ++i) {
            const ulong m_row = ulong(min(m0 + fm + 8 * i, M - 1));
            xrow[i] = x + m_row * ulong(K) + ulong(16 * q4);
        }

        for (int g = sg; g < GROUPS; g += S) {
            uint4 wv[2][2];
            float s[2][2];
            float b[2][2];
            const int g128 = g >> 1;
            OMLX_NAX_UNROLL
            for (int f = 0; f < 2; ++f) {
                OMLX_NAX_UNROLL
                for (int i = 0; i < 2; ++i) {
                    wv[f][i] = *(const device uint4*)(wrow[f][i] + ulong(g) * 64ul);
                    s[f][i] = float(srow[f][i][g128]);
                    b[f][i] = float(brow[f][i][g128]);
                }
            }
            OMLX_NAX_UNROLL
            for (int j = 0; j < 4; ++j) {
                Frag::dtype_frag_t<T> A;
                OMLX_NAX_UNROLL
                for (int i = 0; i < 2; ++i) {
                    const vec<T, 4> xv = *(const device vec<T, 4>*)(xrow[i] + 64 * g + 4 * j);
                    OMLX_NAX_UNROLL
                    for (int c = 0; c < 4; ++c) {
                        A[4 * i + c] = xv[c];
                    }
                }
                Frag::dtype_frag_t<T> B[2];
                OMLX_NAX_UNROLL
                for (int f = 0; f < 2; ++f) {
                    OMLX_NAX_UNROLL
                    for (int i = 0; i < 2; ++i) {
                        const uint word = wv[f][i][j];
                        OMLX_NAX_UNROLL
                        for (int c = 0; c < 4; ++c) {
                            const float q = float((word >> (8 * c)) & 0xFFu);
                            B[f][4 * i + c] = static_cast<T>(fma(s[f][i], q, b[f][i]));
                        }
                    }
                }
                Frag::mma(acc[0], acc[1], A, metal::false_type{}, B[0], B[1], metal::true_type{});
            }
        }
    } else {
        const ulong expert = ulong(u_expert[u]);
        const device uchar* wrow[2][2];
        const device T* srow[2][2];
        const device T* brow[2][2];
        const ulong exp_row_base = expert * ulong(2 * NI);
        OMLX_NAX_UNROLL
        for (int f = 0; f < 2; ++f) {
            OMLX_NAX_UNROLL
            for (int i = 0; i < 2; ++i) {
                const ulong row = exp_row_base + ulong(f * NI + n0 + fm + 8 * i);
                wrow[f][i] = (const device uchar*)w + row * ulong(K / 2) + ulong(8 * q4);
                srow[f][i] = sc + row * ulong(GROUPS);
                brow[f][i] = bi + row * ulong(GROUPS);
            }
        }
        const device T* xrow[2];
        OMLX_NAX_UNROLL
        for (int i = 0; i < 2; ++i) {
            const int ri = min(m0 + fm + 8 * i, lim - 1);
            const ulong m_row = ulong(u_rows[u * uint(M) + uint(ri)]);
            xrow[i] = x + m_row * ulong(K) + ulong(16 * q4);
        }

        for (int g = sg; g < GROUPS; g += S) {
            uint2 wv[2][2];
            float s[2][2];
            float b[2][2];
            OMLX_NAX_UNROLL
            for (int f = 0; f < 2; ++f) {
                OMLX_NAX_UNROLL
                for (int i = 0; i < 2; ++i) {
                    wv[f][i] = *(const device uint2*)(wrow[f][i] + ulong(g) * 32ul);
                    s[f][i] = float(srow[f][i][g]);
                    b[f][i] = float(brow[f][i][g]);
                }
            }
            OMLX_NAX_UNROLL
            for (int j = 0; j < 4; ++j) {
                Frag::dtype_frag_t<T> A;
                OMLX_NAX_UNROLL
                for (int i = 0; i < 2; ++i) {
                    const vec<T, 4> xv = *(const device vec<T, 4>*)(xrow[i] + 64 * g + 4 * j);
                    OMLX_NAX_UNROLL
                    for (int c = 0; c < 4; ++c) {
                        A[4 * i + c] = xv[c];
                    }
                }
                Frag::dtype_frag_t<T> B[2];
                OMLX_NAX_UNROLL
                for (int f = 0; f < 2; ++f) {
                    OMLX_NAX_UNROLL
                    for (int i = 0; i < 2; ++i) {
                        const uint word = (j < 2) ? wv[f][i].x : wv[f][i].y;
                        const uint half_w = word >> ((j & 1) * 16);
                        OMLX_NAX_UNROLL
                        for (int c = 0; c < 4; ++c) {
                            const float q = float((half_w >> (4 * c)) & 0xFu);
                            B[f][4 * i + c] = static_cast<T>(fma(s[f][i], q, b[f][i]));
                        }
                    }
                }
                Frag::mma(acc[0], acc[1], A, metal::false_type{}, B[0], B[1], metal::true_type{});
            }
        }
    }

    if (S > 1) {
        threadgroup float red[(S > 1 ? S - 1 : 1) * 2 * 8 * 32];
        if (sg > 0) {
            OMLX_NAX_UNROLL
            for (int f = 0; f < 2; ++f) {
                OMLX_NAX_UNROLL
                for (int e = 0; e < 8; ++e) {
                    red[(((sg - 1) * 2 + f) * 8 + e) * 32 + lane] = acc[f][e];
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0) {
            for (int o = 0; o < S - 1; ++o) {
                OMLX_NAX_UNROLL
                for (int f = 0; f < 2; ++f) {
                    OMLX_NAX_UNROLL
                    for (int e = 0; e < 8; ++e) {
                        acc[f][e] += red[((o * 2 + f) * 8 + e) * 32 + lane];
                    }
                }
            }
        }
    }

    if (sg == 0) {
        OMLX_NAX_UNROLL
        for (int i = 0; i < 2; ++i) {
            const int ri = m0 + fm + 8 * i;
            if (ri < lim) {
                const ulong m_row = is_shared ? ulong(ri) : ulong(u_rows[u * uint(M) + uint(ri)]);
                const ulong slot = is_shared ? ulong(TOPK) : ulong(u_slots[u * uint(M) + uint(ri)]);
                device T* hp = H + (m_row * ulong(TOPK + 1) + slot) * ulong(NI) + ulong(n0 + fn);
                OMLX_NAX_UNROLL
                for (int c = 0; c < 4; ++c) {
                    const T g_val = static_cast<T>(acc[0][4 * i + c]);
                    const T u_val = static_cast<T>(acc[1][4 * i + c]);
                    const T t_val = g_val * omlx_mlx_sigmoid<T>(g_val);
                    hp[c] = t_val * u_val;
                }
            }
        }
    }
"""

_NAX_DOWN_V2_SRC = r"""
    using namespace omlx_nax;
    using Frag = BaseNAXFrag;
    constexpr int GROUPS = NI / 64;
    constexpr int I_LIM = (M <= 8) ? 1 : 2;
    constexpr int E_OUT = (M <= 8) ? 4 : 8;

    const uint z_all = threadgroup_position_in_grid.z;
    const uint z_stride = uint(MAX_U + 1);
    const int m_tile = int(z_all / z_stride);
    const int m0 = m_tile * 16;
    const uint z = z_all % z_stride;
    const bool is_shared = (z == 0u);
    const uint u = z - 1u;
    int lim;
    if (is_shared) {
        lim = M;
        if (m0 >= lim) {
            return;
        }
    } else {
        if (u >= u_count[0]) {
            return;
        }
        lim = int(u_row_cnt[u]);
        if (m0 >= lim) {
            return;
        }
    }

    const int n_base = int(threadgroup_position_in_grid.y) * (32 * NT);
    const int sg = int(simdgroup_index_in_threadgroup);
    const uint lane = thread_index_in_simdgroup;
    const short2 coord = Frag::get_coord();
    const int fm = coord.y;
    const int fn = coord.x;
    const int q4 = fn >> 2;

    const device T* hrow[I_LIM];
    ulong out_m[I_LIM];
    ulong out_slot[I_LIM];
    float out_mult[I_LIM];
    const ulong expert = is_shared ? 0ul : ulong(u_expert[u]);
    OMLX_NAX_UNROLL
    for (int i = 0; i < I_LIM; ++i) {
        const int ri = min(m0 + fm + 8 * i, lim - 1);
        const ulong m_row = is_shared ? ulong(ri) : ulong(u_rows[u * uint(M) + uint(ri)]);
        const ulong slot = is_shared ? ulong(TOPK) : ulong(u_slots[u * uint(M) + uint(ri)]);
        hrow[i] = H + (m_row * ulong(TOPK + 1) + slot) * ulong(NI) + ulong(16 * q4);
        out_m[i] = m_row;
        out_slot[i] = slot;
        out_mult[i] = is_shared ? float(sh_gate[m_row]) : float(u_scores[u * uint(M) + uint(ri)]);
    }

    // Parallel 2-SG reduction buffer: 3 KB for M<=8, 6 KB for M>8 (S == 4).
    threadgroup float red[2][3][E_OUT * 32];

    for (int nt = 0; nt < NT; ++nt) {
        const int n0 = n_base + nt * 32;
        Frag::dtype_frag_t<float> acc[2];
        acc[0] = Frag::dtype_frag_t<float>(0);
        acc[1] = Frag::dtype_frag_t<float>(0);

        if (is_shared) {
            constexpr ulong SH_G = ulong(NI / 128);
            const ulong brow0 = ulong(n0 + fm);
            for (int g = sg; g < GROUPS; g += 4) {
                uint4 wv[2][2];
                float s[2][2];
                float b[2][2];
                const int g128 = g >> 1;
                OMLX_NAX_UNROLL
                for (int f = 0; f < 2; ++f) {
                    OMLX_NAX_UNROLL
                    for (int i = 0; i < 2; ++i) {
                        const ulong row = brow0 + ulong(16 * f + 8 * i);
                        wv[f][i] = *(const device uint4*)((const device uchar*)sd_w + row * ulong(NI) + ulong(16 * q4) + ulong(g) * 64ul);
                        s[f][i] = float(sd_s[row * SH_G + ulong(g128)]);
                        b[f][i] = float(sd_b[row * SH_G + ulong(g128)]);
                    }
                }
                OMLX_NAX_UNROLL
                for (int j = 0; j < 4; ++j) {
                    Frag::dtype_frag_t<T> A = Frag::dtype_frag_t<T>(0);
                    OMLX_NAX_UNROLL
                    for (int i = 0; i < I_LIM; ++i) {
                        const vec<T, 4> hv = *(const device vec<T, 4>*)(hrow[i] + 64 * g + 4 * j);
                        OMLX_NAX_UNROLL
                        for (int c = 0; c < 4; ++c) {
                            A[4 * i + c] = hv[c];
                        }
                    }
                    Frag::dtype_frag_t<T> B[2];
                    OMLX_NAX_UNROLL
                    for (int f = 0; f < 2; ++f) {
                        OMLX_NAX_UNROLL
                        for (int i = 0; i < 2; ++i) {
                            const uint word = wv[f][i][j];
                            OMLX_NAX_UNROLL
                            for (int c = 0; c < 4; ++c) {
                                const float q = float((word >> (8 * c)) & 0xFFu);
                                B[f][4 * i + c] = static_cast<T>(fma(s[f][i], q, b[f][i]));
                            }
                        }
                    }
                    Frag::mma(acc[0], acc[1], A, metal::false_type{}, B[0], B[1], metal::true_type{});
                }
            }
        } else {
            const ulong brow0 = expert * ulong(N) + ulong(n0 + fm);
            for (int g = sg; g < GROUPS; g += 4) {
                uint2 wv[2][2];
                float s[2][2];
                float b[2][2];
                OMLX_NAX_UNROLL
                for (int f = 0; f < 2; ++f) {
                    OMLX_NAX_UNROLL
                    for (int i = 0; i < 2; ++i) {
                        const ulong row = brow0 + ulong(16 * f + 8 * i);
                        wv[f][i] = *(const device uint2*)((const device uchar*)w + row * ulong(NI / 2) + ulong(8 * q4) + ulong(g) * 32ul);
                        s[f][i] = float(sc[row * ulong(GROUPS) + ulong(g)]);
                        b[f][i] = float(bi[row * ulong(GROUPS) + ulong(g)]);
                    }
                }
                OMLX_NAX_UNROLL
                for (int j = 0; j < 4; ++j) {
                    Frag::dtype_frag_t<T> A = Frag::dtype_frag_t<T>(0);
                    OMLX_NAX_UNROLL
                    for (int i = 0; i < I_LIM; ++i) {
                        const vec<T, 4> hv = *(const device vec<T, 4>*)(hrow[i] + 64 * g + 4 * j);
                        OMLX_NAX_UNROLL
                        for (int c = 0; c < 4; ++c) {
                            A[4 * i + c] = hv[c];
                        }
                    }
                    Frag::dtype_frag_t<T> B[2];
                    OMLX_NAX_UNROLL
                    for (int f = 0; f < 2; ++f) {
                        OMLX_NAX_UNROLL
                        for (int i = 0; i < 2; ++i) {
                            const uint word = (j < 2) ? wv[f][i].x : wv[f][i].y;
                            const uint half_w = word >> ((j & 1) * 16);
                            OMLX_NAX_UNROLL
                            for (int c = 0; c < 4; ++c) {
                                const float q = float((half_w >> (4 * c)) & 0xFu);
                                B[f][4 * i + c] = static_cast<T>(fma(s[f][i], q, b[f][i]));
                            }
                        }
                    }
                    Frag::mma(acc[0], acc[1], A, metal::false_type{}, B[0], B[1], metal::true_type{});
                }
            }
        }

        if (nt > 0) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        if (sg != 0) {
            const int slot = sg - 1;
            OMLX_NAX_UNROLL
            for (int e = 0; e < E_OUT; ++e) {
                red[0][slot][e * 32 + int(lane)] = acc[0][e];
            }
        }
        if (sg != 1) {
            const int slot = (sg == 0) ? 0 : (sg - 1);
            OMLX_NAX_UNROLL
            for (int e = 0; e < E_OUT; ++e) {
                red[1][slot][e * 32 + int(lane)] = acc[1][e];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg < 2) {
            Frag::dtype_frag_t<float> out = (sg == 0) ? acc[0] : acc[1];
            OMLX_NAX_UNROLL
            for (int o = 0; o < 3; ++o) {
                OMLX_NAX_UNROLL
                for (int e = 0; e < E_OUT; ++e) {
                    out[e] += red[sg][o][e * 32 + int(lane)];
                }
            }
            OMLX_NAX_UNROLL
            for (int i = 0; i < I_LIM; ++i) {
                const int ri = m0 + fm + 8 * i;
                if (ri < lim) {
                    device T* yp = Y_parts + (out_m[i] * ulong(TOPK + 1) + out_slot[i]) * ulong(N) + ulong(n0 + sg * 16 + fn);
                    vec<T, 4> ov;
                    OMLX_NAX_UNROLL
                    for (int c = 0; c < 4; ++c) {
                        ov[c] = static_cast<T>(float(static_cast<T>(out[4 * i + c])) * out_mult[i]);
                    }
                    *(device vec<T, 4>*)yp = ov;
                }
            }
        }
    }
"""

_COMBINE_V2_SRC = r"""
    const uint h4 = thread_position_in_grid.x;
    const uint m = thread_position_in_grid.y;
    if (h4 * 4u >= uint(N) || m >= uint(M)) {
        return;
    }
    const ulong base = ulong(m) * ulong(TOPK + 1) * ulong(N) + ulong(h4 * 4u);
    float4 acc = float4(0.0f);
    #pragma clang loop unroll(full)
    for (int s = 0; s < TOPK + 1; ++s) {
        const vec<T, 4> v = *(const device vec<T, 4>*)(Y_parts + base + ulong(s) * ulong(N));
        acc += float4(float(v[0]), float(v[1]), float(v[2]), float(v[3]));
    }
    *(device vec<T, 4>*)(Y + ulong(m) * ulong(N) + ulong(h4 * 4u)) =
        vec<T, 4>(T(acc.x), T(acc.y), T(acc.z), T(acc.w));
"""


@cache
def _router_multirow_shgate_kernel():
    return mx.fast.metal_kernel(
        name="omlx_moe_router_multirow_shgate",
        input_names=["x", "gate_w", "g_w", "g_s", "g_b"],
        output_names=["logits", "sh_gate"],
        header="using namespace metal;\n" + _SIGMOID_HELPER,
        source=_ROUTER_MULTIROW_SHGATE_SRC,
        ensure_row_contiguous=True,
    )


@cache
def _topk_compact_slim_kernel():
    return mx.fast.metal_kernel(
        name="omlx_moe_topk_compact_slim",
        input_names=["logits"],
        output_names=["u_expert", "u_rows", "u_slots", "u_scores", "u_row_cnt", "u_count"],
        header="using namespace metal;\n" + TOPK_HEADER,
        source=_TOPK_COMPACT_SLIM_SRC,
        ensure_row_contiguous=True,
    )


@cache
def _topk_compact_shgate_kernel():
    return mx.fast.metal_kernel(
        name="omlx_moe_topk_compact_shgate",
        input_names=["logits", "x", "g_w", "g_s", "g_b"],
        output_names=["u_expert", "u_rows", "u_slots", "u_scores", "u_row_cnt", "u_count", "sh_gate"],
        header="using namespace metal;\n" + TOPK_HEADER + _SIGMOID_HELPER,
        source=_TOPK_COMPACT_SHGATE_SRC,
    )


@cache
def _nax_gate_up_v2_kernel():
    return mx.fast.metal_kernel(
        name="omlx_moe_dedup_nax_gate_up_v2",
        input_names=[
            "x", "w", "sc", "bi",
            "sg_w", "sg_s", "sg_b", "su_w", "su_s", "su_b",
            "u_expert", "u_rows", "u_slots", "u_row_cnt", "u_count",
        ],
        output_names=["H"],
        header=NAX_TILE_HEADER + _SIGMOID_HELPER,
        source=_NAX_GATE_UP_V2_SRC,
    )


@cache
def _nax_down_v2_kernel():
    return mx.fast.metal_kernel(
        name="omlx_moe_dedup_nax_down_v2",
        input_names=[
            "H", "w", "sc", "bi",
            "sd_w", "sd_s", "sd_b",
            "u_expert", "u_rows", "u_slots", "u_scores", "u_row_cnt", "u_count", "sh_gate",
        ],
        output_names=["Y_parts"],
        header=NAX_TILE_HEADER,
        source=_NAX_DOWN_V2_SRC,
    )


@cache
def _combine_v2_kernel():
    return mx.fast.metal_kernel(
        name="omlx_moe_combine_v2",
        input_names=["Y_parts"],
        output_names=["Y"],
        header="using namespace metal;\n",
        source=_COMBINE_V2_SRC,
    )


def _build_plan(block):
    from mlx_vlm.models.switch_layers import QuantizedSwitchLinear, SwiGLU
    import mlx.nn as nn

    if getattr(block, "training", False) or getattr(block, "num_experts", 0) != 256:
        return None
    if getattr(block, "top_k", 0) not in (8, 10):
        return None
    sw = block.get("switch_mlp")
    if sw is None or type(sw.get("activation")) is not SwiGLU:
        return None
    gu = sw.get("gate_up_proj")
    dn = sw.get("down_proj")
    sh = block.get("shared_expert")
    shg = block.get("shared_expert_gate")
    if gu is None or dn is None or sh is None or shg is None:
        return None
    sg = sh.get("gate_proj")
    su = sh.get("up_proj")
    sd = sh.get("down_proj")
    if sg is None or su is None or sd is None:
        return None

    def _ok(layer, cls, bits, gs):
        return (
            type(layer) is cls
            and layer.bits == bits
            and layer.group_size == gs
            and layer.mode == "affine"
            and "biases" in layer
            and "bias" not in layer
            and layer["scales"].dtype == mx.bfloat16
            and layer["biases"].dtype == mx.bfloat16
        )

    if not (
        _ok(gu, QuantizedSwitchLinear, 4, 64)
        and _ok(dn, QuantizedSwitchLinear, 4, 64)
        and _ok(sg, nn.QuantizedLinear, 8, 128)
        and _ok(su, nn.QuantizedLinear, 8, 128)
        and _ok(sd, nn.QuantizedLinear, 8, 128)
        and _ok(shg, nn.QuantizedLinear, 8, 64)
    ):
        return None

    hidden = int(dn["weight"].shape[1])
    ni = int(dn["weight"].shape[-1]) * 32 // dn.bits
    if (
        hidden % 128 != 0
        or ni % 128 != 0
        or int(gu["weight"].shape[0]) != 256
        or int(dn["weight"].shape[0]) != 256
        or int(gu["weight"].shape[1]) != 2 * ni
        or int(sg["weight"].shape[0]) != ni
        or int(su["weight"].shape[0]) != ni
        or int(sd["weight"].shape[0]) != hidden
        or int(shg["weight"].shape[0]) != 1
    ):
        return None

    gate = block.get("gate")
    gate_w = None
    if (
        type(gate) is nn.Linear
        and "bias" not in gate
        and gate["weight"].shape == (256, hidden)
        and gate["weight"].dtype == mx.bfloat16
    ):
        gate_w = gate["weight"]

    return (
        hidden,
        ni,
        int(block.top_k),
        mx.bfloat16,
        gate_w,
        (gu["weight"], gu["scales"], gu["biases"]),
        (dn["weight"], dn["scales"], dn["biases"]),
        (sg["weight"], sg["scales"], sg["biases"]),
        (su["weight"], su["scales"], su["biases"]),
        (sd["weight"], sd["scales"], sd["biases"]),
        (shg["weight"], shg["scales"], shg["biases"]),
    )


def moe_dedup_nax_verify(block, x: mx.array) -> mx.array | None:
    """Run one MoE block for non-row-exact verify/batched windows (4 <= M <= 32) on M5 NAX."""
    global _DISABLED, _ENGAGED_LOGGED
    if _DISABLED or x.ndim != 3 or x.dtype != mx.bfloat16 or not is_nax_available():
        return None
    hidden = x.shape[-1]
    rows = x.size // hidden
    if not (MIN_ROWS <= rows <= MAX_ROWS):
        return None
    plan = cached_per_module(block, "_omlx_moe_dedup_nax_plan", _build_plan, depth=2)
    if plan is None:
        return None
    K, NI, top_k, dtype, gate_w, gu_ops, dn_ops, sg_ops, su_ops, sd_ops, g_ops = plan
    if K != hidden:
        return None

    orig_shape = x.shape
    x2 = x.reshape(rows, K)
    nz = 1 if rows <= 16 else 2
    max_u = min(256, rows * top_k)
    try:
        if gate_w is not None and rows <= 16:
            rtr_nsg = 2
            rtr_tz = (rows + 7) // 8
            logits, sh_gate = _router_multirow_shgate_kernel()(
                inputs=[x2, gate_w, *g_ops],
                template=[("T", dtype), ("M", rows), ("K", K), ("NE", 256), ("NSG", rtr_nsg)],
                grid=(32 * rtr_nsg, 256 // rtr_nsg + 1, rtr_tz),
                threadgroup=(32 * rtr_nsg, 1, 1),
                output_shapes=[(rows, 256), (rows,)],
                output_dtypes=[dtype, dtype],
            )
            cap = 8 if rows <= 8 else 16
            u_expert, u_rows, u_slots, u_scores, u_row_cnt, u_count = _topk_compact_slim_kernel()(
                inputs=[logits],
                template=[("T", dtype), ("M", rows), ("NE", 256), ("TOPK", top_k), ("CAP", cap)],
                grid=(256, 1, 1),
                threadgroup=(256, 1, 1),
                output_shapes=[(max_u,), (max_u, rows), (max_u, rows), (max_u, rows), (max_u,), (1,)],
                output_dtypes=[mx.uint32, mx.uint8, mx.uint8, dtype, mx.uint8, mx.uint32],
            )
        else:
            logits = block["gate"](x2)
            cap = 16 if rows <= 16 else 32
            u_expert, u_rows, u_slots, u_scores, u_row_cnt, u_count, sh_gate = _topk_compact_shgate_kernel()(
                inputs=[logits, x2, *g_ops],
                template=[("T", dtype), ("M", rows), ("K", K), ("NE", 256), ("TOPK", top_k), ("CAP", cap)],
                grid=(256, 1, 1),
                threadgroup=(256, 1, 1),
                output_shapes=[(max_u,), (max_u, rows), (max_u, rows), (max_u, rows), (max_u,), (1,), (rows,)],
                output_dtypes=[mx.uint32, mx.uint8, mx.uint8, dtype, mx.uint8, mx.uint32, dtype],
            )

        s_gu = 4
        s_dn = 4
        nt_dn = 8 if (K % 256 == 0) else 4
        H = _nax_gate_up_v2_kernel()(
            inputs=[x2, *gu_ops, *sg_ops, *su_ops, u_expert, u_rows, u_slots, u_row_cnt, u_count],
            template=[("T", dtype), ("M", rows), ("K", K), ("NI", NI), ("TOPK", top_k), ("S", s_gu), ("MAX_U", max_u)],
            grid=(32 * s_gu, NI // 16, (max_u + 1) * nz),
            threadgroup=(32 * s_gu, 1, 1),
            output_shapes=[(rows, top_k + 1, NI)],
            output_dtypes=[dtype],
        )[0]

        Y_parts = _nax_down_v2_kernel()(
            inputs=[H, *dn_ops, *sd_ops, u_expert, u_rows, u_slots, u_scores, u_row_cnt, u_count, sh_gate],
            template=[
                ("T", dtype),
                ("M", rows),
                ("NI", NI),
                ("N", K),
                ("TOPK", top_k),
                ("MAX_U", max_u),
                ("NT", nt_dn),
            ],
            grid=(32 * s_dn, K // (32 * nt_dn), (max_u + 1) * nz),
            threadgroup=(32 * s_dn, 1, 1),
            output_shapes=[(rows, top_k + 1, K)],
            output_dtypes=[dtype],
        )[0]

        Y = _combine_v2_kernel()(
            inputs=[Y_parts],
            template=[("T", dtype), ("M", rows), ("N", K), ("TOPK", top_k)],
            grid=(K // 4, rows, 1),
            threadgroup=(256, 1, 1),
            output_shapes=[(rows, K)],
            output_dtypes=[dtype],
        )[0]

        if not _ENGAGED_LOGGED:
            mx.eval(Y)
            _ENGAGED_LOGGED = True
            logger.info("Qwen MoE Metal 4 NAX expert-deduplicated verify engaged (M=%d)", rows)
        return Y.reshape(orig_shape)
    except Exception:
        _DISABLED = True
        logger.warning("Qwen MoE NAX expert-deduplicated verify failed; fallback", exc_info=True)
        return None
