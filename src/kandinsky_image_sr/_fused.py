"""Inference-only QKV packing and fused RMSNorm + rotary for the 128-dimensional ImageSR heads."""

import torch
import triton
import triton.language as tl


@triton.jit
def norm_rope_kernel(
    Q,
    K,
    R,
    WQ,
    WK,
    OQ,
    OK,
    H: tl.constexpr,
    D: tl.constexpr,
    QS: tl.constexpr,
    KS: tl.constexpr,
    EPS: tl.constexpr,
    G: tl.constexpr,
):
    token = tl.program_id(0)
    heads = tl.program_id(1) * G + tl.arange(0, G)
    cols = tl.arange(0, D)
    offset = heads[:, None] * D + cols[None, :]
    active = heads[:, None] < H
    q = tl.load(Q + token * QS + offset, mask=active, other=0).to(tl.float32)
    k = tl.load(K + token * KS + offset, mask=active, other=0).to(tl.float32)
    wq = tl.load(WQ + cols).to(tl.float32)
    wk = tl.load(WK + cols).to(tl.float32)
    nq = q * tl.rsqrt(tl.sum(q * q, axis=1) / D + EPS)[:, None] * wq[None, :]
    nk = k * tl.rsqrt(tl.sum(k * k, axis=1) / D + EPS)[:, None] * wk[None, :]
    qe, qo = tl.split(tl.reshape(nq.to(tl.bfloat16).to(tl.float32), (G, D // 2, 2)))
    ke, ko = tl.split(tl.reshape(nk.to(tl.bfloat16).to(tl.float32), (G, D // 2, 2)))
    pairs = token * D * 2 + 4 * tl.arange(0, D // 2)
    a = tl.load(R + pairs).to(tl.float32)[None, :]
    b = tl.load(R + pairs + 1).to(tl.float32)[None, :]
    c = tl.load(R + pairs + 2).to(tl.float32)[None, :]
    d = tl.load(R + pairs + 3).to(tl.float32)[None, :]
    qr = tl.reshape(tl.join(a * qe + b * qo, c * qe + d * qo), (G, D))
    kr = tl.reshape(tl.join(a * ke + b * ko, c * ke + d * ko), (G, D))
    tl.store(OQ + token * H * D + offset, qr, mask=active)
    tl.store(OK + token * H * D + offset, kr, mask=active)


def norm_rope(q, k, rope, qnorm, knorm):
    batch, seq, heads, width = q.shape
    assert width == 128 and q.dtype == k.dtype == torch.bfloat16
    assert rope.shape == (batch, seq, 1, width // 2, 2, 2) and rope.is_contiguous()
    qflat = q.reshape(-1, heads, width)
    kflat = k.reshape(-1, heads, width)
    assert qflat.stride()[1:] == kflat.stride()[1:] == (width, 1)
    oq = torch.empty(q.shape, dtype=q.dtype, device=q.device)
    ok = torch.empty_like(oq)
    eps = qnorm.eps if qnorm.eps is not None else torch.finfo(torch.float32).eps
    assert qnorm.eps == knorm.eps
    norm_rope_kernel[(batch * seq, triton.cdiv(heads, 4))](
        qflat,
        kflat,
        rope,
        qnorm.weight,
        knorm.weight,
        oq,
        ok,
        heads,
        width,
        qflat.stride(0),
        kflat.stride(0),
        eps,
        4,
        num_warps=4,
        enable_fp_fusion=False,
    )
    return oq, ok


@triton.jit
def mod(X, A, B, Y):
    i = tl.program_id(0)
    j = tl.arange(0, 4096)
    mask = j < 2560
    t = i * 2560 + j
    x = tl.load(X + t, mask, 0.0).to(tl.float32)
    mean = tl.sum(x, axis=0) / 2560.0
    c = tl.where(mask, x - mean, 0.0)
    inv = tl.rsqrt(tl.sum(c * c, axis=0) / 2560.0 + 1.0e-5)
    y = c * inv * (1.0 + tl.load(B + j, mask, 0.0).to(tl.float32)) + tl.load(A + j, mask, 0.0).to(tl.float32)
    tl.store(Y + t, y, mask)


@triton.jit
def add(X, Y, G, B, BIAS: tl.constexpr):
    t = tl.program_id(0) * 512 + tl.arange(0, 512)
    out = tl.load(X + t).to(tl.float32) + tl.load(G + t % 2560).to(tl.float32) * tl.load(Y + t).to(tl.float32)
    if BIAS:
        out += tl.load(B + t % 2560).to(tl.float32)
    tl.store(X + t, out)


def norm(x, a, b):
    out = torch.empty_like(x, dtype=torch.bfloat16)
    mod[(x.numel() // 2560,)](x, a, b, out, num_warps=4)
    return out


def update(x, y, g, b=None):
    add[(x.numel() // 512,)](x, y, g, g if b is None else b, b is not None)
