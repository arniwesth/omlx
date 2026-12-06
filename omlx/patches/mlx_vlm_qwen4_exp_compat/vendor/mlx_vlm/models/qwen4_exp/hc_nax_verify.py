# SPDX-License-Identifier: Apache-2.0
"""Metal 4 NAX Hyper-Connection verify kernels (M = 2..32) for Qwen4.

For armed non-row-exact verify windows (2 <= M <= 32, e.g. DFlash2 single-stream
M = 6..16 and multi-stream batched M = 17..32) on Apple M5 NAX GPUs, Qwen4-35B-A3B's
80+ quantized 8-bit g64 hyper-connection sites (~359 MB total) run a 2-launch
Metal 4 NAX (16x32x16 ``matmul2d``) pipeline that reads every weight once for
M <= 16 (and stays spill-free via NZ = ceil(M/16) at M = 17..32):

  1. ``omlx_hc_nax_verify_fused_nd``: exploits RMSNorm linearity
     (``down(y * inv_rms * (1 + nw)) = inv_rms * down(y * (1 + nw))``, exact in
     bfloat16 since bf16 preserves fp32's full 8-bit exponent range) to run
     residual write + per-stream ``inv_rms`` + inject partials in parallel with
     the 8-bit g64 NAX down projection (8 simdgroups/TG, parallel 2-SG reduction,
     eliminating the 30.7 MB ``xn`` intermediate buffer and 80 GPU barriers).
  2. ``omlx_hc_nax_verify_fused_up``: 8 simdgroups/TG (4 streams x 2 K-halves
     for 128-byte cache-line coalescing on ``up_w``), fusing ``inv_rms``-scaled
     stream sum + /4 + SiLU + Metal 4 NAX 16x32x16 up projection + on-the-fly
     ``y_in * inv_rms * (1 + nw) * sigmoid(up)`` 4-stream mean + inject reduction.
"""

from __future__ import annotations

from functools import cache
import logging

import mlx.core as mx
import mlx.nn as nn

from omlx.custom_kernels.nax import is_nax_available
from omlx.custom_kernels.nax_tiles import NAX_TILE_HEADER

logger = logging.getLogger(__name__)

MIN_ROWS = 2
MAX_ROWS = 32
_DISABLED = False
_ENGAGED_LOGGED = False

_SIGMOID_HEADER = r"""
template <typename U>
inline float omlx_hc_sigmoid_f32(U x) {
    float fx = float(x);
    float y = 1.0f / (1.0f + metal::exp(metal::abs(fx)));
    return (fx < 0.0f) ? y : (1.0f - y);
}
"""

_FUSED_NORM_DOWN_SRC = r"""
    using namespace omlx_nax;
    using Frag = BaseNAXFrag;
    constexpr int NSG = 8;
    constexpr int GROUPS_H = H / 64;
    constexpr int GROUPS_K = K / 64;
    constexpr int N_R_TILES = R / 32;
    constexpr int N_DOWN_TILES = N_R_TILES * NZ;
    constexpr int I_LIM = (M <= 8) ? 1 : 2;
    constexpr int E_OUT = (M <= 8) ? 4 : 8;

    const int ty = int(threadgroup_position_in_grid.y);
    const int s = int(threadgroup_position_in_grid.z);
    const int sg = int(simdgroup_index_in_threadgroup);
    const uint lane = thread_index_in_simdgroup;
    const uint t = thread_index_in_threadgroup;

    // -----------------------------------------------------------------------
    // Branch A: Residual write + per-stream inv_rms + inject partials
    // -----------------------------------------------------------------------
    if (ty >= N_DOWN_TILES) {
        const int norm_tg = ty - N_DOWN_TILES;
        const int r0 = norm_tg * ROWS_PER_NTG;
        if (r0 >= M) return;
        const int r1 = min(r0 + ROWS_PER_NTG, M);

        constexpr int EPT = H / (32 * NSG);
        constexpr int V4 = EPT / 4;
        const ulong w_off = ulong(s) * ulong(H) + ulong(t) * ulong(EPT);
#if HAS_INJ
        const uint g = uint(s) * uint(GROUPS_H) + (t * uint(EPT)) / 64u;
        const device uchar* iw_bytes = (const device uchar*)inj_w;
        threadgroup float tg_inj[NSG * 4];
#endif
        threadgroup float tg_ss[NSG];

        for (int row = r0; row < r1; ++row) {
            const ulong base = ulong(row) * ulong(K) + w_off;
            float yv[EPT];
#if HAS_WRITE
            const float gf = float(gate[ulong(row) * ulong(HC) + ulong(s)]);
            const ulong b_off = ulong(row) * ulong(H) + ulong(t) * ulong(EPT);
            OMLX_NAX_UNROLL
            for (int v = 0; v < V4; ++v) {
                const vec<T, 4> xv = *(const device vec<T, 4>*)(x + base + ulong(v * 4));
                const vec<T, 4> bv = *(const device vec<T, 4>*)(branch + b_off + ulong(v * 4));
                vec<T, 4> ov;
                OMLX_NAX_UNROLL
                for (int i = 0; i < 4; ++i) {
                    const T yt = T(float(xv[i]) + float(T(float(bv[i]) * gf)));
                    ov[i] = yt;
                    yv[v * 4 + i] = float(yt);
                }
                *(device vec<T, 4>*)(y_out + base + ulong(v * 4)) = ov;
            }
#else
            OMLX_NAX_UNROLL
            for (int v = 0; v < V4; ++v) {
                const vec<T, 4> xv = *(const device vec<T, 4>*)(x + base + ulong(v * 4));
                OMLX_NAX_UNROLL
                for (int i = 0; i < 4; ++i) {
                    yv[v * 4 + i] = float(xv[i]);
                }
            }
#endif
            float ss = 0.0f;
            OMLX_NAX_UNROLL
            for (int i = 0; i < EPT; ++i) ss = fma(yv[i], yv[i], ss);
            ss = simd_sum(ss);
            if (lane == 0u) tg_ss[sg] = ss;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            float tot = 0.0f;
            OMLX_NAX_UNROLL
            for (int k = 0; k < NSG; ++k) tot += tg_ss[k];
            const float inv = metal::rsqrt(tot / float(H) + eps[0]);
            if (t == 0u) inv_rms[ulong(row) * ulong(HC) + ulong(s)] = inv;

#if HAS_INJ
            // Normalize yv in-place to avoid doubling per-thread register footprint.
            float nsum = 0.0f;
            OMLX_NAX_UNROLL
            for (int v = 0; v < V4; ++v) {
                const vec<T, 4> nwv = *(const device vec<T, 4>*)(nw + w_off + ulong(v * 4));
                OMLX_NAX_UNROLL
                for (int i = 0; i < 4; ++i) {
                    const float nf = float(T(yv[v * 4 + i] * inv * (1.0f + float(nwv[i]))));
                    yv[v * 4 + i] = nf;
                    nsum += nf;
                }
            }
            OMLX_NAX_UNROLL
            for (int j = 0; j < 4; ++j) {
                const ulong row_w = ulong(j) * ulong(K) + w_off;
                const ulong row_g = ulong(j) * ulong(GROUPS_K) + ulong(g);
                const float sc = float(inj_s[row_g]);
                const float bi = float(inj_b[row_g]);
                float dot = 0.0f;
                OMLX_NAX_UNROLL
                for (int v = 0; v < V4; ++v) {
                    const uint word = *(const device uint*)(iw_bytes + row_w + ulong(v * 4));
                    OMLX_NAX_UNROLL
                    for (int i = 0; i < 4; ++i) {
                        dot = fma(yv[v * 4 + i], float((word >> (8 * i)) & 0xFFu), dot);
                    }
                }
                float p = simd_sum(fma(sc, dot, bi * nsum));
                if (lane == 0u) tg_inj[sg * 4 + j] = p;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (t < 4u) {
                float acc = 0.0f;
                OMLX_NAX_UNROLL
                for (int k = 0; k < NSG; ++k) acc += tg_inj[k * 4 + int(t)];
                inj_part[ulong(row) * ulong(HC * 4) + ulong(s) * 4ul + ulong(t)] = acc;
            }
#endif
            if (row + 1 < r1) threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        return;
    }

    // -----------------------------------------------------------------------
    // Branch B: Unscaled per-stream NAX down projection (multiplied by inv_rms
    //           in Launch 2 before summing across the 4 streams)
    // -----------------------------------------------------------------------
    const int m_tile = ty / N_R_TILES;
    const int n_tile = ty % N_R_TILES;
    const int m0 = m_tile * 16;
    if (m0 >= M) return;
    const int n0 = n_tile * 32;

    const short2 coord = Frag::get_coord();
    const int fm = coord.y;
    const int fn = coord.x;
    const int q4 = fn >> 2;

    Frag::dtype_frag_t<float> acc[2];
    acc[0] = Frag::dtype_frag_t<float>(0);
    acc[1] = Frag::dtype_frag_t<float>(0);

    const device uchar* wrow[2][2];
    const device T* srow[2][2];
    const device T* brow[2][2];
    OMLX_NAX_UNROLL
    for (int f = 0; f < 2; ++f) {
        OMLX_NAX_UNROLL
        for (int i = 0; i < 2; ++i) {
            const ulong row = ulong(n0 + f * 16 + fm + 8 * i);
            wrow[f][i] = (const device uchar*)down_w + row * ulong(K) + ulong(s) * ulong(H) + ulong(16 * q4);
            srow[f][i] = down_s + row * ulong(GROUPS_K) + ulong(s) * ulong(GROUPS_H);
            brow[f][i] = down_b + row * ulong(GROUPS_K) + ulong(s) * ulong(GROUPS_H);
        }
    }

    const device T* xrow[I_LIM];
#if HAS_WRITE
    const device T* brow_h[I_LIM];
    float gf_r[I_LIM];
#endif
    const device T* nw_base = nw + ulong(s) * ulong(H) + ulong(16 * q4);
    OMLX_NAX_UNROLL
    for (int i = 0; i < I_LIM; ++i) {
        const ulong m_row = ulong(min(m0 + fm + 8 * i, M - 1));
        xrow[i] = x + m_row * ulong(K) + ulong(s) * ulong(H) + ulong(16 * q4);
#if HAS_WRITE
        brow_h[i] = branch + m_row * ulong(H) + ulong(16 * q4);
        gf_r[i] = float(gate[m_row * ulong(HC) + ulong(s)]);
#endif
    }

    for (int g = sg; g < GROUPS_H; g += NSG) {
        uint4 wv[2][2];
        float sc[2][2], bi[2][2];
        OMLX_NAX_UNROLL
        for (int f = 0; f < 2; ++f) {
            OMLX_NAX_UNROLL
            for (int i = 0; i < 2; ++i) {
                wv[f][i] = *(const device uint4*)(wrow[f][i] + ulong(g) * 64ul);
                sc[f][i] = float(srow[f][i][g]);
                bi[f][i] = float(brow[f][i][g]);
            }
        }
        OMLX_NAX_UNROLL
        for (int j = 0; j < 4; ++j) {
            Frag::dtype_frag_t<T> B[2];
            OMLX_NAX_UNROLL
            for (int f = 0; f < 2; ++f) {
                OMLX_NAX_UNROLL
                for (int i = 0; i < 2; ++i) {
                    const uint word = wv[f][i][j];
                    OMLX_NAX_UNROLL
                    for (int c = 0; c < 4; ++c) {
                        B[f][4 * i + c] = static_cast<T>(fma(sc[f][i], float((word >> (8 * c)) & 0xFFu), bi[f][i]));
                    }
                }
            }
            const vec<T, 4> nwv = *(const device vec<T, 4>*)(nw_base + 64 * g + 4 * j);
            Frag::dtype_frag_t<T> A = Frag::dtype_frag_t<T>(0);
            OMLX_NAX_UNROLL
            for (int i = 0; i < I_LIM; ++i) {
                const vec<T, 4> xv = *(const device vec<T, 4>*)(xrow[i] + 64 * g + 4 * j);
#if HAS_WRITE
                const vec<T, 4> bv = *(const device vec<T, 4>*)(brow_h[i] + 64 * g + 4 * j);
                OMLX_NAX_UNROLL
                for (int c = 0; c < 4; ++c) {
                    const float yt = float(T(float(xv[c]) + float(T(float(bv[c]) * gf_r[i]))));
                    A[4 * i + c] = T(yt * (1.0f + float(nwv[c])));
                }
#else
                OMLX_NAX_UNROLL
                for (int c = 0; c < 4; ++c) {
                    A[4 * i + c] = T(float(xv[c]) * (1.0f + float(nwv[c])));
                }
#endif
            }
            Frag::mma(acc[0], acc[1], A, metal::false_type{}, B[0], B[1], metal::true_type{});
        }
    }

    // Parallel 2-SG reduction: SG0 reduces f=0 (n0..n0+15), SG1 reduces f=1 (n0+16..n0+31).
    threadgroup float red[2][NSG - 1][E_OUT * 32];
    if (sg != 0) {
        const int slot = sg - 1;
        OMLX_NAX_UNROLL
        for (int e = 0; e < E_OUT; ++e) red[0][slot][e * 32 + int(lane)] = acc[0][e];
    }
    if (sg != 1) {
        const int slot = (sg == 0) ? 0 : (sg - 1);
        OMLX_NAX_UNROLL
        for (int e = 0; e < E_OUT; ++e) red[1][slot][e * 32 + int(lane)] = acc[1][e];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg >= 2) return;

    Frag::dtype_frag_t<float> out = (sg == 0) ? acc[0] : acc[1];
    OMLX_NAX_UNROLL
    for (int k = 0; k < NSG - 1; ++k) {
        OMLX_NAX_UNROLL
        for (int e = 0; e < E_OUT; ++e) {
            out[e] += red[sg][k][e * 32 + int(lane)];
        }
    }

    const ulong sk_base = ulong(s) * ulong(M * R);
    OMLX_NAX_UNROLL
    for (int i = 0; i < I_LIM; ++i) {
        const int m = m0 + fm + 8 * i;
        if (m < M) {
            const ulong rb = sk_base + ulong(m) * ulong(R) + ulong(n0 + sg * 16 + fn);
            vec<float, 4> fv;
            OMLX_NAX_UNROLL
            for (int c = 0; c < 4; ++c) fv[c] = out[4 * i + c];
            *(device vec<float, 4>*)(parts + rb) = fv;
        }
    }
"""

_FUSED_UP_8SG_SRC = r"""
    using namespace omlx_nax;
    using Frag = BaseNAXFrag;
    constexpr int GROUPS = R / 64;
    constexpr int I_LIM = (M <= 8) ? 1 : 2;
    constexpr int E_OUT = (M <= 8) ? 4 : 8;

    const int tg_y = int(threadgroup_position_in_grid.y);
    const int m_tile = int(threadgroup_position_in_grid.z);
    const int m0 = m_tile * 16;
    const int rows_here = min(16, M - m0);
    if (rows_here <= 0) return;

    const int h0 = tg_y * 32;
    const int tid = int(thread_index_in_threadgroup);
    const int sg = int(simdgroup_index_in_threadgroup);  // 0..7
    const uint lane = thread_index_in_simdgroup;
    const int stream = sg & 3;
    const int kh = sg >> 2;  // 0 or 1 -> pairs read consecutive 64B halves of 128B cache lines
    const short2 coord = Frag::get_coord();
    const int fm = coord.y;
    const int fn = coord.x;
    const int q4 = fn >> 2;

    struct RedMix {
        float red[4 * 2 * E_OUT * 32];  // 4 KB (M<=8) / 8 KB (M>8)
        float mix[4 * 8 * 32];          // 4 KB, disjoint from red -> saves 1 barrier
    };
    union TgBuf {
        T act[M_CAP * R];
        RedMix rm;
    };
    threadgroup TgBuf smem;

    const float inv_hc = 1.0f / float(HC);
    for (int m_loc = 0; m_loc < rows_here; ++m_loc) {
        const ulong m = ulong(m0 + m_loc);
        const float r0 = inv_rms[m * ulong(HC) + 0ul];
        const float r1 = inv_rms[m * ulong(HC) + 1ul];
        const float r2 = inv_rms[m * ulong(HC) + 2ul];
        const float r3 = inv_rms[m * ulong(HC) + 3ul];
        for (int r = tid; r < R; r += 256) {
            const float sum =
                  parts[(0ul * ulong(M) + m) * ulong(R) + ulong(r)] * r0
                + parts[(1ul * ulong(M) + m) * ulong(R) + ulong(r)] * r1
                + parts[(2ul * ulong(M) + m) * ulong(R) + ulong(r)] * r2
                + parts[(3ul * ulong(M) + m) * ulong(R) + ulong(r)] * r3;
            const float xd = float(T(sum)) * inv_hc;
            smem.act[m_loc * R + r] = T(xd * omlx_hc_sigmoid_f32(xd));
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    Frag::dtype_frag_t<float> acc[2];
    acc[0] = Frag::dtype_frag_t<float>(0);
    acc[1] = Frag::dtype_frag_t<float>(0);

    const ulong stream_row_base = ulong(stream) * ulong(H) + ulong(h0);
    const device uchar* wrow[2][2];
    const device T* srow[2][2];
    const device T* brow[2][2];
    OMLX_NAX_UNROLL
    for (int f = 0; f < 2; ++f) {
        OMLX_NAX_UNROLL
        for (int i = 0; i < 2; ++i) {
            const ulong row = stream_row_base + ulong(f * 16 + fm + 8 * i);
            wrow[f][i] = (const device uchar*)up_w + row * ulong(R) + ulong(16 * q4);
            srow[f][i] = up_s + row * ulong(GROUPS);
            brow[f][i] = up_b + row * ulong(GROUPS);
        }
    }

    const int ml0 = min(fm, rows_here - 1);
    const int ml1 = min(fm + 8, rows_here - 1);

    OMLX_NAX_UNROLL
    for (int g = kh; g < GROUPS; g += 2) {
        uint4 wv[2][2];
        float s[2][2], b[2][2];
        OMLX_NAX_UNROLL
        for (int f = 0; f < 2; ++f) {
            OMLX_NAX_UNROLL
            for (int i = 0; i < 2; ++i) {
                wv[f][i] = *(const device uint4*)(wrow[f][i] + ulong(g) * 64ul);
                s[f][i] = float(srow[f][i][g]);
                b[f][i] = float(brow[f][i][g]);
            }
        }
        OMLX_NAX_UNROLL
        for (int j = 0; j < 4; ++j) {
            Frag::dtype_frag_t<T> B[2];
            OMLX_NAX_UNROLL
            for (int f = 0; f < 2; ++f) {
                OMLX_NAX_UNROLL
                for (int i = 0; i < 2; ++i) {
                    const uint word = wv[f][i][j];
                    OMLX_NAX_UNROLL
                    for (int c = 0; c < 4; ++c) {
                        B[f][4 * i + c] = static_cast<T>(fma(s[f][i], float((word >> (8 * c)) & 0xFFu), b[f][i]));
                    }
                }
            }
            Frag::dtype_frag_t<T> A = Frag::dtype_frag_t<T>(0);
            const int k_off0 = ml0 * R + 64 * g + 16 * q4 + 4 * j;
            OMLX_NAX_UNROLL
            for (int c = 0; c < 4; ++c) A[c] = smem.act[k_off0 + c];
            if constexpr (I_LIM == 2) {
                const int k_off1 = ml1 * R + 64 * g + 16 * q4 + 4 * j;
                OMLX_NAX_UNROLL
                for (int c = 0; c < 4; ++c) A[4 + c] = smem.act[k_off1 + c];
            }
            Frag::mma(acc[0], acc[1], A, metal::false_type{}, B[0], B[1], metal::true_type{});
        }
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (kh == 1) {
        OMLX_NAX_UNROLL
        for (int f = 0; f < 2; ++f) {
            OMLX_NAX_UNROLL
            for (int e = 0; e < E_OUT; ++e) {
                smem.rm.red[((stream * 2 + f) * E_OUT + e) * 32 + int(lane)] = acc[f][e];
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (kh == 0) {
        OMLX_NAX_UNROLL
        for (int f = 0; f < 2; ++f) {
            OMLX_NAX_UNROLL
            for (int e = 0; e < E_OUT; ++e) {
                acc[f][e] += smem.rm.red[((stream * 2 + f) * E_OUT + e) * 32 + int(lane)];
            }
        }
    }

    OMLX_NAX_UNROLL
    for (int i = 0; i < I_LIM; ++i) {
        const int m_base = m0 + 8 * i;
        if (m_base >= M) break;
        if (i > 0) threadgroup_barrier(mem_flags::mem_threadgroup);
        const int m = m_base + fm;
        if (kh == 0 && m < M) {
            const float inv = inv_rms[ulong(m) * ulong(HC) + ulong(stream)];
            const ulong y_base = ulong(m) * ulong(K) + stream_row_base;
            OMLX_NAX_UNROLL
            for (int f = 0; f < 2; ++f) {
                const int col_base = f * 16 + fn;
                const vec<T, 4> yv = *(const device vec<T, 4>*)(y_in + y_base + ulong(col_base));
                const vec<T, 4> nwv = *(const device vec<T, 4>*)(nw + stream_row_base + ulong(col_base));
                OMLX_NAX_UNROLL
                for (int c = 0; c < 4; ++c) {
                    const float xnf = float(T(float(yv[c]) * inv * (1.0f + float(nwv[c]))));
                    smem.rm.mix[(stream * 8 + fm) * 32 + col_base + c] =
                        omlx_hc_sigmoid_f32(T(acc[f][4 * i + c])) * xnf;
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const int rh = min(8, M - m_base);
        if (tid < rh * 32) {
            const int m_loc = tid >> 5;
            const int col = tid & 31;
            const float sum4 =
                  smem.rm.mix[(0 * 8 + m_loc) * 32 + col]
                + smem.rm.mix[(1 * 8 + m_loc) * 32 + col]
                + smem.rm.mix[(2 * 8 + m_loc) * 32 + col]
                + smem.rm.mix[(3 * 8 + m_loc) * 32 + col];
            mixed[ulong(m_base + m_loc) * ulong(H) + ulong(h0 + col)] = T(sum4 * inv_hc);
        }
    }

#if HAS_INJ
    if (tg_y == 0 && m_tile == 0 && tid < M * 4) {
        const int m = tid >> 2;
        const int j = tid & 3;
        const ulong base = ulong(m) * ulong(HC * 4) + ulong(j);
        const float sum4 = inj_part[base] + inj_part[base + 4ul]
                         + inj_part[base + 8ul] + inj_part[base + 12ul];
        inj_out[ulong(m) * 4ul + ulong(j)] = T(2.0f * omlx_hc_sigmoid_f32(T(sum4) * T(inv_hc)));
    }
#endif
"""


@cache
def _fused_norm_down_kernel(has_write: bool, has_inj: bool):
    inputs = ["x"]
    outputs = []
    if has_write:
        inputs += ["branch", "gate"]
        outputs.append("y_out")
    inputs += ["nw", "eps"]
    outputs.append("inv_rms")
    if has_inj:
        inputs += ["inj_w", "inj_s", "inj_b"]
        outputs.append("inj_part")
    inputs += ["down_w", "down_s", "down_b"]
    outputs.append("parts")
    header = (
        NAX_TILE_HEADER
        + f"\n#define HAS_WRITE {int(has_write)}\n#define HAS_INJ {int(has_inj)}\n"
    )
    return mx.fast.metal_kernel(
        name=f"omlx_hc_nax_verify_fused_nd_w{int(has_write)}_i{int(has_inj)}",
        input_names=inputs,
        output_names=outputs,
        header=header,
        source=_FUSED_NORM_DOWN_SRC,
        ensure_row_contiguous=True,
    )


@cache
def _fused_up_kernel(has_inj: bool):
    inputs = ["parts", "inv_rms", "up_w", "up_s", "up_b", "y_in", "nw"]
    outputs = ["mixed"]
    if has_inj:
        inputs.append("inj_part")
        outputs.append("inj_out")
    header = NAX_TILE_HEADER + _SIGMOID_HEADER + f"\n#define HAS_INJ {int(has_inj)}\n"
    return mx.fast.metal_kernel(
        name=f"omlx_hc_nax_verify_fused_up_i{int(has_inj)}",
        input_names=inputs,
        output_names=outputs,
        header=header,
        source=_FUSED_UP_8SG_SRC,
        ensure_row_contiguous=True,
    )


def _q8_g64_ok(proj, dtype) -> bool:
    return (
        isinstance(proj, nn.QuantizedLinear)
        and proj.bits == 8
        and proj.group_size == 64
        and getattr(proj, "mode", "affine") == "affine"
        and "biases" in proj
        and "bias" not in proj
        and proj.scales.dtype == dtype
        and proj.biases.dtype == dtype
    )


def compatible(module, hyper_input: mx.array) -> bool:
    """Whether this HC site and row count can run the Metal 4 NAX verify pipeline."""
    if _DISABLED or hyper_input.ndim != 3 or hyper_input.dtype != mx.bfloat16:
        return False
    if not is_nax_available():
        return False
    hc = getattr(module, "hc_count", 0)
    hidden = getattr(module, "hidden_size", 0)
    lowrank = getattr(module, "hc_lowrank", 0)
    if hc != 4 or hidden % 256 != 0 or (hidden // 256) not in (4, 8, 16, 32):
        return False
    if lowrank % 64 != 0 or lowrank == 0 or lowrank > 512:
        return False
    width = hc * hidden
    if hyper_input.shape[-1] != width:
        return False
    rows = hyper_input.shape[0] * hyper_input.shape[1]
    if not (MIN_ROWS <= rows <= MAX_ROWS):
        return False
    down = module.get("input_mix_weight_down")
    up = module.get("input_mix_weight_up")
    norm = getattr(module, "hc_norm", None)
    if norm is None or getattr(norm, "weight", None) is None or norm.weight.dtype != mx.bfloat16:
        return False
    if not (_q8_g64_ok(down, mx.bfloat16) and _q8_g64_ok(up, mx.bfloat16)):
        return False
    inject = module.get("block_inject_weight")
    if inject is not None and not _q8_g64_ok(inject, mx.bfloat16):
        return False
    groups = width // 64
    if groups % 32 != 0:
        return False
    return True


def forward(module, hyper_input: mx.array, write=None):
    """Run the 2-launch Metal 4 NAX HC verify forward; returns None on fallback."""
    global _DISABLED, _ENGAGED_LOGGED
    try:
        hc, hidden, lowrank = module.hc_count, module.hidden_size, module.hc_lowrank
        width = hc * hidden
        lead = hyper_input.shape[:-1]
        rows = hyper_input.size // width
        nz = 1 if rows <= 16 else 2
        m_cap = 8 if rows <= 8 else 16
        rows_per_ntg = 2 if rows <= 16 else 4
        n_norm_tgs = (rows + rows_per_ntg - 1) // rows_per_ntg
        dtype = hyper_input.dtype
        flat = hyper_input.reshape(rows, width)

        down = module["input_mix_weight_down"]
        up = module["input_mix_weight_up"]
        inject = module.get("block_inject_weight")
        has_write = write is not None
        has_inj = inject is not None

        if has_write:
            branch, gate = write
            if not (
                isinstance(branch, mx.array)
                and isinstance(gate, mx.array)
                and branch.shape == (*lead, hidden)
                and gate.shape == (*lead, hc)
                and branch.dtype == dtype
                and gate.dtype == dtype
            ):
                return None

        eps = getattr(module, "_omlx_hc_nax_eps", None)
        if eps is None:
            eps = mx.array([float(module.hc_norm.eps)], dtype=mx.float32)
            module._omlx_hc_nax_eps = eps

        nw = module.hc_norm.weight
        nd_in = [flat]
        nd_sh, nd_dt = [], []
        if has_write:
            nd_in += [branch.reshape(rows, hidden), gate.reshape(rows, hc)]
            nd_sh.append((rows, width))
            nd_dt.append(dtype)
        nd_in += [nw, eps]
        nd_sh.append((rows, hc))
        nd_dt.append(mx.float32)
        if has_inj:
            nd_in += [inject.weight, inject.scales, inject.biases]
            nd_sh.append((rows, hc, 4))
            nd_dt.append(mx.float32)
        nd_in += [down.weight, down.scales, down.biases]
        nd_sh.append((hc, rows, lowrank))
        nd_dt.append(mx.float32)

        nd_outs = _fused_norm_down_kernel(has_write, has_inj)(
            inputs=nd_in,
            template=[
                ("T", dtype),
                ("K", width),
                ("H", hidden),
                ("HC", hc),
                ("R", lowrank),
                ("M", rows),
                ("NZ", nz),
                ("ROWS_PER_NTG", rows_per_ntg),
            ],
            grid=(256, (lowrank // 32) * nz + n_norm_tgs, hc),
            threadgroup=(256, 1, 1),
            output_shapes=nd_sh,
            output_dtypes=nd_dt,
        )
        idx = 0
        written = None
        if has_write:
            written = nd_outs[idx]
            idx += 1
        inv_rms = nd_outs[idx]
        idx += 1
        inj_part = None
        if has_inj:
            inj_part = nd_outs[idx]
            idx += 1
        parts = nd_outs[idx]

        y_in = flat if written is None else written
        u_in = [parts, inv_rms, up.weight, up.scales, up.biases, y_in, nw]
        u_sh, u_dt = [(rows, hidden)], [dtype]
        if has_inj:
            u_in.append(inj_part)
            u_sh.append((rows, hc))
            u_dt.append(dtype)

        u_outs = _fused_up_kernel(has_inj)(
            inputs=u_in,
            template=[
                ("T", dtype),
                ("K", width),
                ("H", hidden),
                ("HC", hc),
                ("R", lowrank),
                ("M", rows),
                ("M_CAP", m_cap),
            ],
            grid=(256, hidden // 32, nz),
            threadgroup=(256, 1, 1),
            output_shapes=u_sh,
            output_dtypes=u_dt,
        )
        mixed = u_outs[0].reshape(*lead, hidden)
        passthrough = hyper_input if written is None else written.reshape(hyper_input.shape)
        if not _ENGAGED_LOGGED:
            mx.eval(mixed)
            _ENGAGED_LOGGED = True
            logger.info("Qwen4 Metal 4 NAX 2-launch hyper-connection verify engaged (M=%d)", rows)
        if not has_inj:
            return mixed if written is None else (mixed, passthrough)
        return mixed, passthrough, u_outs[1].reshape(*lead, hc)
    except Exception:
        _DISABLED = True
        logger.warning("Qwen4 Metal 4 NAX hyper-connection verify failed; fallback", exc_info=True)
        return None
