"""Metal 4 Neural Accelerator (NAX) fused W8A8 & RoPE kernels for Apple Silicon (M5+).

Uses Apple Metal 4 Performance Primitives (`mpp::tensor_ops::matmul2d`) inside MLX
`mx.fast.metal_kernel` to execute INT8xINT8 -> INT32 matrix multiplications directly on
M5 GPU Neural Accelerators (~20-24 TOPS on 10-core M5, ~2.5x faster than BF16/Q4 GEMM),
with in-register dequantization, bias, GELU, and residual epilogues.
"""

from __future__ import annotations

from functools import lru_cache

import mlx.core as mx
import mlx.nn as nn

_METAL_STD_HEADER = """
#include <metal_stdlib>
using namespace metal;

inline float block_absmax_256(float local_max, int tid, threadgroup float* smem) {
    float sg_max = simd_max(local_max);
    if (tid % 32 == 0) smem[tid / 32] = sg_max;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    {
        float m = simd_max((tid < 8) ? smem[tid] : 0.0f);
        if (tid == 0) smem[0] = m;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return smem[0];
}

inline int8_t quant_i8(float v, float inv_scale) {
    return int8_t(rint(clamp(v * inv_scale, -127.0f, 127.0f)));
}
"""

_METAL4_NAX_HEADER = """
#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;
"""

# ---------------------------------------------------------------------------
# Fused per-row LayerNorm + AdaLN modulation + dynamic INT8 quantization
# X: [M, K] bf16, scale: [K] bf16, shift: [K] bf16 -> Xq: [M, K] int8, sX: [M] float32
# ---------------------------------------------------------------------------
_SRC_LN_MOD_QUANT = """
    int row = threadgroup_position_in_grid.x;
    int tid = thread_position_in_threadgroup.x;
    int K = X_shape[1];
    const device bfloat* x_row = X + row * K;
    device int8_t* q_row = Xq + row * K;

    threadgroup float smem_sum[8];
    threadgroup float smem_sq[8];
    threadgroup float smem_max[8];

    float sum = 0.0f;
    float sum_sq = 0.0f;
    for (int k = tid; k < K; k += 256) {
        float v = float(x_row[k]);
        sum += v;
        sum_sq += v * v;
    }
    float sg_sum = simd_sum(sum);
    float sg_sq = simd_sum(sum_sq);
    if (tid % 32 == 0) {
        smem_sum[tid / 32] = sg_sum;
        smem_sq[tid / 32] = sg_sq;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    {
        float s = simd_sum((tid < 8) ? smem_sum[tid] : 0.0f);
        float q = simd_sum((tid < 8) ? smem_sq[tid] : 0.0f);
        if (tid == 0) {
            float m = s / float(K);
            smem_sum[0] = m;
            smem_sq[0] = rsqrt(fmax(q / float(K) - m * m, 0.0f) + 1e-5f);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float mean = smem_sum[0];
    float inv_std = smem_sq[0];

    float local_max = 0.0f;
    for (int k = tid; k < K; k += 256) {
        float h = (float(x_row[k]) - mean) * inv_std * (float(scale[k]) + 1.0f) + float(shift[k]);
        local_max = fmax(local_max, fabs(h));
    }
    float amax = block_absmax_256(local_max, tid, smem_max);
    float sc = (amax > 1e-8f) ? (amax / 127.0f) : 1.0f;
    float inv_sc = (amax > 1e-8f) ? (127.0f / amax) : 0.0f;
    if (tid == 0) sX[row] = sc;

    for (int k = tid; k < K; k += 256) {
        float h = (float(x_row[k]) - mean) * inv_std * (float(scale[k]) + 1.0f) + float(shift[k]);
        q_row[k] = quant_i8(h, inv_sc);
    }
"""

# ---------------------------------------------------------------------------
# Fast per-row dynamic INT8 quantization: X [M, K] bf16 -> Xq [M, K] int8, sX [M] float32
# ---------------------------------------------------------------------------
_SRC_QUANT_ROW = """
    int row = threadgroup_position_in_grid.x;
    int tid = thread_position_in_threadgroup.x;
    int K = X_shape[1];
    const device bfloat* x_row = X + row * K;
    device int8_t* q_row = Xq + row * K;

    threadgroup float smem[8];
    float local_max = 0.0f;
    for (int k = tid; k < K; k += 256) {
        local_max = fmax(local_max, fabs(float(x_row[k])));
    }
    float amax = block_absmax_256(local_max, tid, smem);
    float sc = (amax > 1e-8f) ? (amax / 127.0f) : 1.0f;
    float inv_sc = (amax > 1e-8f) ? (127.0f / amax) : 0.0f;
    if (tid == 0) sX[row] = sc;

    for (int k = tid; k < K; k += 256) {
        q_row[k] = quant_i8(float(x_row[k]), inv_sc);
    }
"""

# ---------------------------------------------------------------------------
# Fused SDPA output transpose + per-row INT8 quantization
# attn: [H, S, HD] float16 -> Xq: [S, H*HD] int8, sX: [S] float32
# ---------------------------------------------------------------------------
_SRC_ATTN_TRANSPOSE_QUANT = """
    int s = threadgroup_position_in_grid.x;
    int tid = thread_position_in_threadgroup.x;
    int H = attn_shape[0];
    int S = attn_shape[1];
    int HD = attn_shape[2];
    int D = H * HD;
    device int8_t* q_row = Xq + s * D;

    threadgroup float smem[8];
    float local_max = 0.0f;
    for (int d = tid; d < D; d += 256) {
        int h = d / HD;
        int hd = d - h * HD;
        local_max = fmax(local_max, fabs(float(attn[(h * S + s) * HD + hd])));
    }
    float amax = block_absmax_256(local_max, tid, smem);
    float sc = (amax > 1e-8f) ? (amax / 127.0f) : 1.0f;
    float inv_sc = (amax > 1e-8f) ? (127.0f / amax) : 0.0f;
    if (tid == 0) sX[s] = sc;

    for (int d = tid; d < D; d += 256) {
        int h = d / HD;
        int hd = d - h * HD;
        q_row[d] = quant_i8(float(attn[(h * S + s) * HD + hd]), inv_sc);
    }
"""

# ---------------------------------------------------------------------------
# Fused QKV split + QK-RMSNorm + 3D RoPE + transpose to [H, S, HD] float16
# qkv: [S, 3*D] bf16, q_norm: [HD] bf16, k_norm: [HD] bf16, cos_t: [S, HD/2] bf16, sin_t: [S, HD/2] bf16
# Dispatched with threadgroup = (HD/2, 1, 1), grid = (S * (HD/2), H, 1) where HD <= 128 and HD % 2 == 0.
# ---------------------------------------------------------------------------
_SRC_QKV_ROPE_FP16 = """
    int s = threadgroup_position_in_grid.x;
    int h = threadgroup_position_in_grid.y;
    int tid = thread_position_in_threadgroup.x;
    int S = qkv_shape[0];
    int D = qkv_shape[1] / 3;
    int HD = q_norm_shape[0];
    int HALF_HD = HD / 2;

    const device bfloat* row = qkv + s * (3 * D);
    const device bfloat* q_ptr = row + h * HD;
    const device bfloat* k_ptr = row + D + h * HD;
    const device bfloat* v_ptr = row + 2 * D + h * HD;

    float q0 = float(q_ptr[2 * tid]);
    float q1 = float(q_ptr[2 * tid + 1]);
    float k0 = float(k_ptr[2 * tid]);
    float k1 = float(k_ptr[2 * tid + 1]);

    threadgroup float smem_q[4];
    threadgroup float smem_k[4];
    float q_sq = simd_sum(q0 * q0 + q1 * q1);
    float k_sq = simd_sum(k0 * k0 + k1 * k1);
    int num_sg = (HALF_HD + 31) / 32;
    if (tid % 32 == 0) {
        smem_q[tid / 32] = q_sq;
        smem_k[tid / 32] = k_sq;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float total_q = 0.0f;
    float total_k = 0.0f;
    for (int i = 0; i < num_sg; ++i) {
        total_q += smem_q[i];
        total_k += smem_k[i];
    }
    float q_inv = rsqrt(total_q / float(HD) + 1e-6f);
    float k_inv = rsqrt(total_k / float(HD) + 1e-6f);

    float qn0 = q0 * q_inv * float(q_norm[2 * tid]);
    float qn1 = q1 * q_inv * float(q_norm[2 * tid + 1]);
    float kn0 = k0 * k_inv * float(k_norm[2 * tid]);
    float kn1 = k1 * k_inv * float(k_norm[2 * tid + 1]);

    float c = float(cos_t[s * HALF_HD + tid]);
    float sn = float(sin_t[s * HALF_HD + tid]);

    int out_base = (h * S + s) * HD;
    Q[out_base + 2 * tid]     = half(qn0 * c - qn1 * sn);
    Q[out_base + 2 * tid + 1] = half(qn0 * sn + qn1 * c);
    K[out_base + 2 * tid]     = half(kn0 * c - kn1 * sn);
    K[out_base + 2 * tid + 1] = half(kn0 * sn + kn1 * c);
    V[out_base + 2 * tid]     = half(v_ptr[2 * tid]);
    V[out_base + 2 * tid + 1] = half(v_ptr[2 * tid + 1]);
"""

# ---------------------------------------------------------------------------
# Shared Metal 4 NAX W8A8 matmul2d body with pluggable in-register epilogue
# ---------------------------------------------------------------------------
_SRC_NAX_W8A8_TEMPLATE = """
    int M = A_shape[0];
    int K = A_shape[1];
    int N = B_shape[0];

    int tile_m = threadgroup_position_in_grid.y * BM;
    int tile_n = threadgroup_position_in_grid.x * BN;
    if (tile_m >= M || tile_n >= N) return;

    auto tA = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>(
        const_cast<device int8_t*>(A), dextents<int32_t, 2>(K, M));
    auto tB = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>(
        const_cast<device int8_t*>(B), dextents<int32_t, 2>(K, N));

    constexpr auto desc = matmul2d_descriptor(
        BM, BN, dynamic_extent,
        false, true, false,
        matmul2d_descriptor::mode::multiply);
    matmul2d<desc, execution_simdgroups<4>> mm;

    auto mA = tA.slice<dynamic_extent, BM>(0, tile_m);
    auto mB = tB.slice<dynamic_extent, BN>(0, tile_n);
    auto cT = mm.template get_destination_cooperative_tensor<decltype(mA), decltype(mB), int32_t>();
    mm.run(mA, mB, cT);

    #pragma clang loop unroll(full)
    for (int i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) {
            auto idx = cT.get_multidimensional_index(i);
            int n = tile_n + idx[0];
            int m = tile_m + idx[1];
            if (m < M && n < N) {
                float val = float(cT[i]) * sA[m] * sB[n];
                if (HAS_BIAS) val += float(bias[n]);
                __EPILOGUE__
            }
        }
    }
"""

_SRC_NAX_W8A8_LINEAR = _SRC_NAX_W8A8_TEMPLATE.replace(
    "__EPILOGUE__",
    """if (APPLY_GELU) {
                    float x = val;
                    val = 0.5f * x * (1.0f + metal::precise::tanh(0.7978845608f * x * (1.0f + 0.044715f * x * x)));
                }
                C[m * N + n] = bfloat(val);""",
)

_SRC_NAX_W8A8_RESIDUAL = _SRC_NAX_W8A8_TEMPLATE.replace(
    "__EPILOGUE__",
    """float res = float(X_res[m * N + n]) + float(gate[n]) * val;
                if (HAS_EXTRA) res += float(extra[n]);
                C[m * N + n] = bfloat(res);""",
)


@lru_cache(maxsize=1)
def _k_ln_mod_quant():
    return mx.fast.metal_kernel(
        name="kandinsky_ln_mod_quant_i8",
        input_names=["X", "scale", "shift"],
        output_names=["Xq", "sX"],
        header=_METAL_STD_HEADER,
        source=_SRC_LN_MOD_QUANT,
    )


@lru_cache(maxsize=1)
def _k_quant_row():
    return mx.fast.metal_kernel(
        name="kandinsky_quant_row_i8",
        input_names=["X"],
        output_names=["Xq", "sX"],
        header=_METAL_STD_HEADER,
        source=_SRC_QUANT_ROW,
    )


@lru_cache(maxsize=1)
def _k_attn_transpose_quant():
    return mx.fast.metal_kernel(
        name="kandinsky_attn_transpose_quant_i8",
        input_names=["attn"],
        output_names=["Xq", "sX"],
        header=_METAL_STD_HEADER,
        source=_SRC_ATTN_TRANSPOSE_QUANT,
    )


@lru_cache(maxsize=1)
def _k_qkv_rope_fp16():
    return mx.fast.metal_kernel(
        name="kandinsky_qkv_rope_fp16",
        input_names=["qkv", "q_norm", "k_norm", "cos_t", "sin_t"],
        output_names=["Q", "K", "V"],
        header=_METAL_STD_HEADER,
        source=_SRC_QKV_ROPE_FP16,
    )


@lru_cache(maxsize=1)
def _k_nax_linear():
    return mx.fast.metal_kernel(
        name="kandinsky_nax_w8a8_linear",
        input_names=["A", "B", "sA", "sB", "bias"],
        output_names=["C"],
        header=_METAL4_NAX_HEADER,
        source=_SRC_NAX_W8A8_LINEAR,
    )


@lru_cache(maxsize=1)
def _k_nax_residual():
    return mx.fast.metal_kernel(
        name="kandinsky_nax_w8a8_residual",
        input_names=["A", "B", "sA", "sB", "X_res", "gate", "bias", "extra"],
        output_names=["C"],
        header=_METAL4_NAX_HEADER,
        source=_SRC_NAX_W8A8_RESIDUAL,
    )


@lru_cache(maxsize=1)
def _dummy_bf16() -> mx.array:
    arr = mx.zeros((1,), dtype=mx.bfloat16)
    mx.eval(arr)
    return arr


@lru_cache(maxsize=1)
def supports_metal4_nax() -> bool:
    """Return True if the current Apple Silicon GPU compiles and runs Metal 4 NAX INT8 matmul2d."""
    try:
        a = mx.zeros((64, 64), dtype=mx.int8)
        b = mx.zeros((64, 64), dtype=mx.int8)
        s = mx.ones((64,), dtype=mx.float32)
        (out,) = _k_nax_linear()(
            inputs=[a, b, s, s, _dummy_bf16()],
            template=[("BM", 64), ("BN", 64), ("HAS_BIAS", 0), ("APPLY_GELU", 0)],
            output_shapes=[(64, 64)],
            output_dtypes=[mx.bfloat16],
            grid=(128, 1, 1),
            threadgroup=(128, 1, 1),
        )
        mx.eval(out)
        return True
    except Exception:
        return False


def quantize_weight_int8(weight: mx.array) -> tuple[mx.array, mx.array]:
    """Per-output-channel symmetric INT8 quantization: returns (w_int8, scale_f32)."""
    w_f32 = weight.astype(mx.float32)
    amax = mx.max(mx.abs(w_f32), axis=-1)
    scale = mx.maximum(amax / 127.0, 1e-8)
    wq = mx.round(mx.clip(w_f32 / scale[:, None], -127.0, 127.0)).astype(mx.int8)
    return wq, scale


def ln_mod_quant_int8(x: mx.array, scale: mx.array, shift: mx.array) -> tuple[mx.array, mx.array]:
    """Fused LayerNorm + AdaLN modulation + dynamic per-row INT8 quantization."""
    m, k = x.shape
    xq, sx = _k_ln_mod_quant()(
        inputs=[x, scale, shift],
        output_shapes=[(m, k), (m,)],
        output_dtypes=[mx.int8, mx.float32],
        grid=(m * 256, 1, 1),
        threadgroup=(256, 1, 1),
    )
    return xq, sx


def quant_row_int8(x: mx.array) -> tuple[mx.array, mx.array]:
    """Dynamic per-row INT8 quantization of [M, K] bfloat16 -> ([M, K] int8, [M] float32)."""
    m, k = x.shape
    xq, sx = _k_quant_row()(
        inputs=[x],
        output_shapes=[(m, k), (m,)],
        output_dtypes=[mx.int8, mx.float32],
        grid=(m * 256, 1, 1),
        threadgroup=(256, 1, 1),
    )
    return xq, sx


def attn_transpose_quant_int8(attn_hsd: mx.array) -> tuple[mx.array, mx.array]:
    """Fused SDPA [H, S, HD] float16 transpose + reshape + per-row INT8 quant -> ([S, H*HD] int8, [S] float32)."""
    h, s, hd = attn_hsd.shape
    xq, sx = _k_attn_transpose_quant()(
        inputs=[attn_hsd],
        output_shapes=[(s, h * hd), (s,)],
        output_dtypes=[mx.int8, mx.float32],
        grid=(s * 256, 1, 1),
        threadgroup=(256, 1, 1),
    )
    return xq, sx


def qkv_rope_fp16(
    qkv: mx.array,
    q_norm: mx.array,
    k_norm: mx.array,
    cos_2d: mx.array,
    sin_2d: mx.array,
) -> tuple[mx.array, mx.array, mx.array]:
    """Fused QKV split + QK-RMSNorm + 3D RoPE + transpose -> (Q, K, V) each [H, S, HD] float16."""
    s, three_d = qkv.shape
    d = three_d // 3
    hd = q_norm.shape[0]
    num_heads = d // hd
    half_hd = hd // 2
    q, k, v = _k_qkv_rope_fp16()(
        inputs=[qkv, q_norm, k_norm, cos_2d, sin_2d],
        output_shapes=[(num_heads, s, hd), (num_heads, s, hd), (num_heads, s, hd)],
        output_dtypes=[mx.float16, mx.float16, mx.float16],
        grid=(s * half_hd, num_heads, 1),
        threadgroup=(half_hd, 1, 1),
    )
    return q, k, v


def _pick_nax_tile(m: int, k: int, n: int) -> tuple[int, int]:
    """Choose the fastest Metal 4 NAX (BM, BN) tile shape for a given [M, K] x [N, K] GEMM."""
    if k >= 8192 and m >= 128 and n >= 128:
        return (128, 128)  # Optimal for ff2 [4096, 10240] x [2560, 10240]
    if n >= 128 and m >= 64:
        return (64, 128)  # Optimal for qkv / ff1 / out
    return (64, 64)


def _fallback_w8a8_f32(
    xq: mx.array,
    sx: mx.array,
    wq: mx.array,
    sw: mx.array,
    bias: mx.array | None,
) -> mx.array:
    out = (xq.astype(mx.float32) @ wq.astype(mx.float32).T) * (sx[:, None] * sw[None, :])
    if bias is not None:
        out = out + bias.astype(mx.float32)
    return out


def nax_w8a8_linear(
    xq: mx.array,
    sx: mx.array,
    wq: mx.array,
    sw: mx.array,
    bias: mx.array | None = None,
    *,
    gelu: bool = False,
) -> mx.array:
    """Metal 4 NAX W8A8 Linear (+ optional bias, optional GELU) returning [M, N] bfloat16."""
    m, k = xq.shape
    n, _ = wq.shape
    if m < 64 or n < 64 or k < 64:
        out = _fallback_w8a8_f32(xq, sx, wq, sw, bias)
        if gelu:
            out = nn.gelu_fast_approx(out)
        return out.astype(mx.bfloat16)

    bm, bn = _pick_nax_tile(m, k, n)
    (out,) = _k_nax_linear()(
        inputs=[xq, wq, sx, sw, bias if bias is not None else _dummy_bf16()],
        template=[("BM", bm), ("BN", bn), ("HAS_BIAS", int(bias is not None)), ("APPLY_GELU", int(gelu))],
        output_shapes=[(m, n)],
        output_dtypes=[mx.bfloat16],
        grid=(((n + bn - 1) // bn) * 128, (m + bm - 1) // bm, 1),
        threadgroup=(128, 1, 1),
    )
    return out


def nax_w8a8_linear_residual(
    xq: mx.array,
    sx: mx.array,
    wq: mx.array,
    sw: mx.array,
    x_res: mx.array,
    gate: mx.array,
    bias: mx.array | None = None,
    extra_bias: mx.array | None = None,
) -> mx.array:
    """Metal 4 NAX W8A8 Linear with fused gated residual epilogue:
    `x_res + gate * (linear(xq, wq) + bias) + extra_bias` -> [M, N] bfloat16.
    """
    m, k = xq.shape
    n, _ = wq.shape
    if m < 64 or n < 64 or k < 64:
        out = _fallback_w8a8_f32(xq, sx, wq, sw, bias)
        res = x_res.astype(mx.float32) + gate.astype(mx.float32) * out
        if extra_bias is not None:
            res = res + extra_bias.astype(mx.float32)
        return res.astype(mx.bfloat16)

    bm, bn = _pick_nax_tile(m, k, n)
    (out,) = _k_nax_residual()(
        inputs=[
            xq,
            wq,
            sx,
            sw,
            x_res,
            gate,
            bias if bias is not None else _dummy_bf16(),
            extra_bias if extra_bias is not None else _dummy_bf16(),
        ],
        template=[
            ("BM", bm),
            ("BN", bn),
            ("HAS_BIAS", int(bias is not None)),
            ("HAS_EXTRA", int(extra_bias is not None)),
        ],
        output_shapes=[(m, n)],
        output_dtypes=[mx.bfloat16],
        grid=(((n + bn - 1) // bn) * 128, (m + bm - 1) // bm, 1),
        threadgroup=(128, 1, 1),
    )
    return out
