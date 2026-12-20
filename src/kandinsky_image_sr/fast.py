"""Single-image BF16 inference. Flash uses sliding two-dimensional neighborhoods."""

import contextlib
import math
import warnings

import torch
import torch.nn.functional as F


def neighborhood_sdpa(q, k, v, window):
    """Exact non-causal NA with shifted edge neighborhoods and bounded score matrices."""
    _, h, w, heads, d = q.shape
    out = torch.empty_like(q)

    def span(i, n):
        end = min(i + 16, n)
        a = (torch.arange(i, end, device=q.device) - window // 2).clamp(0, n - window)
        left = max(0, min(i - window // 2, n - window))
        right = max(window, min(end + window // 2, n))
        delta = torch.arange(left, right, device=q.device)[None, :] - a[:, None]
        return slice(i, end), slice(left, right), (delta >= 0) & (delta < window)

    def flat(t):
        return t.flatten(1, 2).transpose(1, 2)

    for i in range(0, h, 16):
        rows, kr, mr = span(i, h)
        for j in range(0, w, 16):
            cols, kc, mc = span(j, w)
            mask = (mr[:, None, :, None] & mc[None, :, None, :]).reshape(mr.size(0) * mc.size(0), -1)
            y = F.scaled_dot_product_attention(
                flat(q[:, rows, cols]), flat(k[:, kr, kc]), flat(v[:, kr, kc]), attn_mask=mask
            )
            out[:, rows, cols] = y.transpose(1, 2).reshape(q.size(0), mr.size(0), mc.size(0), heads, d)
    return out


def neighborhood(q, k, v):
    window = min(31, q.shape[1], q.shape[2])
    window -= 1 - window % 2
    if q.is_cuda and window == 31:
        try:
            from natten.functional import na2d

            options = {}
            if torch.cuda.get_device_capability(q.device) == (8, 9):
                options = dict(backend="cutlass-fna", q_tile_shape=(16, 2), kv_tile_shape=(16, 8))
            return na2d(q, k, v.contiguous(), kernel_size=(window, window), dilation=1, **options)
        except torch.cuda.OutOfMemoryError:
            raise
        except (ImportError, OSError, RuntimeError, ValueError, TypeError, NotImplementedError) as exc:
            warnings.warn(f"NATTEN unavailable ({exc}). Using slower neighborhood SDPA.", stacklevel=2)
    return neighborhood_sdpa(q, k, v, window)


def _rope(h, w, device):
    freq = torch.exp((-math.log(10000) / 24) * torch.arange(24, device=device, dtype=torch.float32))
    angles = torch.zeros((h, w, 64), device=device, dtype=torch.float32)
    angles[:, :, 16:40] = torch.arange(h, device=device)[:, None, None] * freq
    angles[:, :, 40:] = torch.arange(w, device=device)[None, :, None] * freq
    c, s = angles.cos(), angles.sin()
    return torch.stack((c, -s, s, c), -1).view(1, h * w, 1, 64, 2, 2)


def _rotate(t, norm, rope):
    t = F.rms_norm(t.float(), (128,), norm.weight.float(), eps=norm.eps).bfloat16()
    return (rope * t.float().unflatten(-1, (64, 2)).unsqueeze(-2)).sum(-1).flatten(-2).bfloat16()


def _norm(x, shift, scale):
    return (F.layer_norm(x, (2560,)) * (1 + scale.float()) + shift.float()).bfloat16()


def _add(x, y, g, b=None):
    x.addcmul_(y.float(), g.float())
    if b is not None:
        x.add_(b)


def predict(model, hidden, indices, time_embed):
    flash = model.config.flash_layout is not None
    h, w = hidden.size(2) // 2, hidden.size(3) // 2
    x = model.visual_embeddings(hidden).reshape(1, h * w, 2560).float()
    rope = _rope(h, w, x.device)
    fused = None
    if x.is_cuda and getattr(model, "use_fused", True) and torch.cuda.get_device_capability(x.device)[0] >= 8:
        with contextlib.suppress(ImportError, OSError):
            from . import _fused as fused
    norm, update = (fused.norm, fused.update) if fused else (_norm, _add)
    for i, block in enumerate(model.visual_transformer_blocks):
        if flash and i == 35:
            x.add_(model.bridge(x.bfloat16()).float()).add_(model.bridge_bias)
        m = block.visual_modulation_table.index_select(0, indices).view(1, 1, -1).chunk(6, -1)
        bias = block.xattn_bias_table.index_select(0, indices).view(1, 1, -1)
        a = block.self_attention
        inputs = norm(x, m[0], m[1])
        projections = (
            a.qkv(inputs).chunk(3, -1) if flash else (a.to_query(inputs), a.to_key(inputs), a.to_value(inputs))
        )
        q, k, v = (p.reshape(1, h * w, -1, 128) for p in projections)
        del projections, inputs
        if fused:
            q, k = fused.norm_rope(q, k, rope, a.query_norm, a.key_norm)
        else:
            q, k = _rotate(q, a.query_norm, rope), _rotate(k, a.key_norm, rope)
        if flash:
            y = neighborhood(*(t.unflatten(1, (h, w)) for t in (q, k, v)))
        else:
            y = F.scaled_dot_product_attention(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)).transpose(1, 2)
        del q, k, v
        update(x, a.out_layer(y.reshape(1, h * w, -1)), m[2], bias)
        del y
        for chunk in x.split(32768, dim=1):
            update(chunk, block.feed_forward(norm(chunk, m[3], m[4])), m[5])
    return model.out_layer(x.reshape(1, 1, h, w, 2560), None, time_embed)


def vae_grid(n, side, overlap):
    if n <= side:
        return [0], n
    count = 1 + math.ceil((n - side) / (side * (1 - overlap)))
    length = min(side, math.ceil((n + (count - 1) * side * overlap) / count / 16) * 16)
    return [round(i * (n - length) / (count - 1) / 16) * 16 for i in range(count)], length


def vae_pass(fn, tensor, side, overlap, encode):
    from .tiling import boundary_aware_window

    src, dst = (1, 8) if encode else (8, 1)
    h, w = (n * src for n in tensor.shape[-2:])
    ys, th = vae_grid(h, side, overlap)
    xs, tw = vae_grid(w, side, overlap)
    if len(ys) == len(xs) == 1:
        return fn(tensor)
    acc = tensor.new_zeros((1, 16 if encode else 3, h // dst, w // dst), dtype=torch.float32)
    weights = torch.zeros_like(acc[:, :1])
    for y in ys:
        for x in xs:
            t = fn(tensor[..., y // src : (y + th) // src, x // src : (x + tw) // src])
            win = boundary_aware_window(
                th // dst, tw // dst, top=y == 0, bottom=y + th == h, left=x == 0, right=x + tw == w, device=t.device
            )
            rows, cols = slice(y // dst, (y + th) // dst), slice(x // dst, (x + tw) // dst)
            acc[..., rows, cols].addcmul_(t.float(), win)
            weights[..., rows, cols].add_(win)
    return acc.div_(weights.clamp_min_(1e-8))


def wavelet(sr, ref):
    # Five levels of the undecimated binomial filter telescope to a low-pass difference.
    kernel = sr.new_tensor([0.25, 0.5, 0.25])
    kernel = torch.outer(kernel, kernel)[None, None].repeat(3, 1, 1, 1)
    delta = ref - sr
    for r in (1, 2, 4, 8, 16):
        delta = F.conv2d(F.pad(delta, (r,) * 4, mode="replicate"), kernel, dilation=r, groups=3)
    return (sr + delta).clamp_(0, 1)


def run_flash(pipe, image, factor, timestep, index, device, side, overlap):
    ref = image.to(device)
    if factor != 1:
        ref = F.interpolate(ref, scale_factor=factor, mode="bicubic", align_corners=False).clamp_(0, 1)
    h, w = ref.shape[-2:]
    padded = F.pad(ref, (0, max(496 - w, (-w) % 16), 0, max(496 - h, (-h) % 16)), mode="replicate")
    latent = vae_pass(lambda t: pipe._encode(t, device), padded, side, overlap, True)
    del padded
    corrected = pipe._predict_latents(latent, timestep, device, index)
    decoded = vae_pass(pipe._decode, corrected, side, overlap, False)[..., :h, :w]
    return wavelet(decoded, ref).cpu()
