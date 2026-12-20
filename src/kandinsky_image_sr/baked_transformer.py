"""Text-free Diffusers model for a pre-baked Kandinsky ImageSR transformer."""

from __future__ import annotations

from typing import Any, ClassVar

import torch
import torch.nn as nn
import torch.nn.functional as F
from diffusers.configuration_utils import ConfigMixin, register_to_config
from diffusers.models.modeling_outputs import Transformer2DModelOutput
from diffusers.models.modeling_utils import ModelMixin
from diffusers.models.transformers.transformer_kandinsky import (
    Kandinsky5Attention,
    Kandinsky5FeedForward,
    Kandinsky5Modulation,
    Kandinsky5OutLayer,
    Kandinsky5RoPE3D,
    Kandinsky5VisualEmbeddings,
    fractal_flatten,
    fractal_unflatten,
)


def non_affine_layer_norm(input: torch.Tensor, eps: float = 1e-5) -> torch.Tensor:
    """Non-affine LayerNorm that avoids the macOS 27 Metal assertion on null weight/bias buffers."""
    if input.device.type == "mps":
        diff = input - input.mean(dim=-1, keepdim=True)
        var = diff.pow(2).mean(dim=-1, keepdim=True)
        return diff * torch.rsqrt(var + eps)
    return F.layer_norm(input, (input.shape[-1],), eps=eps)


class _MPSSafeLayerNorm(nn.LayerNorm):
    """Non-affine LayerNorm module using `non_affine_layer_norm`."""

    def __init__(self, normalized_shape: int, eps: float = 1e-5) -> None:
        super().__init__(normalized_shape, eps=eps, elementwise_affine=False)

    def forward(self, input: torch.Tensor) -> torch.Tensor:
        return non_affine_layer_norm(input, eps=self.eps)


class KandinskyImageSRBakedBlock(nn.Module):
    """Kandinsky 5 visual block with zero-text cross-attention replaced by a table."""

    def __init__(
        self,
        model_dim: int,
        time_dim: int,
        ff_dim: int,
        head_dim: int,
        num_timesteps: int,
        baked_visual_modulation: bool = False,
    ) -> None:
        super().__init__()
        self.visual_modulation = None if baked_visual_modulation else Kandinsky5Modulation(time_dim, model_dim, 9)
        table = torch.zeros(num_timesteps, 6 * model_dim, dtype=torch.bfloat16) if baked_visual_modulation else None
        self.register_buffer("visual_modulation_table", table)
        self.self_attention_norm = _MPSSafeLayerNorm(model_dim)
        self.self_attention = Kandinsky5Attention(model_dim, head_dim)
        self.feed_forward_norm = _MPSSafeLayerNorm(model_dim)
        self.feed_forward = Kandinsky5FeedForward(model_dim, ff_dim)
        self.register_buffer("xattn_bias_table", torch.zeros(num_timesteps, model_dim, dtype=torch.float32))

    def forward(
        self,
        visual_embed: torch.Tensor,
        time_embed: torch.Tensor,
        rope: torch.Tensor,
        sparse_params: dict[str, Any] | None,
        timestep_indices: torch.Tensor,
    ) -> torch.Tensor:
        if self.visual_modulation_table is None:
            self_attn_params, _, ff_params = self.visual_modulation(time_embed).unsqueeze(1).chunk(3, dim=-1)
        else:
            modulation = self.visual_modulation_table.index_select(0, timestep_indices).unsqueeze(1)
            self_attn_params, ff_params = modulation.chunk(2, dim=-1)

        shift, scale, gate = torch.chunk(self_attn_params, 3, dim=-1)
        visual_out = (self.self_attention_norm(visual_embed.float()) * (scale.float() + 1.0) + shift.float()).type_as(
            visual_embed
        )
        visual_out = self.self_attention(visual_out, rotary_emb=rope, sparse_params=sparse_params)
        visual_embed = (visual_embed.float() + gate.float() * visual_out.float()).type_as(visual_embed)

        baked_bias = self.xattn_bias_table.index_select(0, timestep_indices).unsqueeze(1)
        visual_embed = (visual_embed.float() + baked_bias).type_as(visual_embed)

        shift, scale, gate = torch.chunk(ff_params, 3, dim=-1)
        visual_out = (self.feed_forward_norm(visual_embed.float()) * (scale.float() + 1.0) + shift.float()).type_as(
            visual_embed
        )
        visual_out = self.feed_forward(visual_out)
        return (visual_embed.float() + gate.float() * visual_out.float()).type_as(visual_embed)


class KandinskyImageSRBakedTransformer3DModel(ModelMixin, ConfigMixin):
    """Kandinsky 5 ImageSR DiT with zero-text conditioning baked for fixed timesteps.

    The text encoder, time/pooled-text encoders, and all visual cross-attention modules are
    absent. Their deterministic zero-text outputs are persistent safetensors buffers.
    """

    _supports_gradient_checkpointing = False
    _repeated_blocks: ClassVar[tuple[str, ...]] = ("KandinskyImageSRBakedBlock",)
    _keep_in_fp32_modules: ClassVar[list[str]] = [
        "modulation",
        "visual_modulation",
        "time_embed_table",
        "xattn_bias_table",
    ]

    @register_to_config
    def __init__(
        self,
        in_visual_dim: int = 16,
        out_visual_dim: int = 16,
        time_dim: int = 512,
        patch_size: tuple[int, int, int] = (1, 2, 2),
        model_dim: int = 2560,
        ff_dim: int = 10240,
        num_visual_blocks: int = 50,
        axes_dims: tuple[int, int, int] = (16, 24, 24),
        visual_cond: bool = False,
        attention_type: str = "regular",
        baked_timesteps: tuple[float, ...] | list[float] = (0.15, 0.244),
        baked_latent_size: int = 128,
        baked_visual_modulation: bool = False,
        flash_layout: list[list[int]] | None = None,
    ) -> None:
        super().__init__()
        if not baked_timesteps:
            raise ValueError("baked_timesteps must not be empty")
        if attention_type != "regular":
            raise ValueError("the baked ImageSR transformer currently supports regular attention only")

        head_dim = sum(axes_dims)
        visual_embed_dim = 2 * in_visual_dim + 1 if visual_cond else in_visual_dim
        self.in_visual_dim = in_visual_dim
        self.model_dim = model_dim
        self.patch_size = patch_size
        self.visual_cond = visual_cond
        self.attention_type = attention_type
        self.baked_timesteps = tuple(float(value) for value in baked_timesteps)
        self.baked_latent_size = int(baked_latent_size)

        self.visual_embeddings = Kandinsky5VisualEmbeddings(visual_embed_dim, model_dim, patch_size)
        self.visual_rope_embeddings = Kandinsky5RoPE3D(axes_dims)
        self.visual_transformer_blocks = nn.ModuleList(
            [
                KandinskyImageSRBakedBlock(
                    model_dim, time_dim, ff_dim, head_dim, len(self.baked_timesteps), baked_visual_modulation
                )
                for _ in range(num_visual_blocks)
            ]
        )
        if flash_layout is not None:
            if len(flash_layout) != num_visual_blocks or num_visual_blocks != 47 or not baked_visual_modulation:
                raise ValueError("Flash requires 47 blocks and baked visual modulation")
            self.bridge = nn.Linear(model_dim, model_dim, bias=False)
            self.register_buffer("bridge_bias", torch.zeros(model_dim, dtype=torch.float32))
            for block, (heads, width) in zip(self.visual_transformer_blocks, flash_layout, strict=True):
                attn = block.self_attention
                del attn.to_query, attn.to_key, attn.to_value
                inner = heads * head_dim
                attn.qkv = nn.Linear(model_dim, inner * 3)
                attn.out_layer = nn.Linear(inner, model_dim)
                block.feed_forward = Kandinsky5FeedForward(model_dim, width)
        self.out_layer = Kandinsky5OutLayer(model_dim, time_dim, out_visual_dim, patch_size)
        self.out_layer.norm = _MPSSafeLayerNorm(model_dim, eps=self.out_layer.norm.eps)
        self.register_buffer("time_embed_table", torch.zeros(len(self.baked_timesteps), time_dim, dtype=torch.float32))

    @torch.no_grad()
    def bake_visual_modulation(self) -> None:
        """Precompute the BF16 block modulation for every supported timestep on CPU or MPS."""
        if self.config.baked_visual_modulation:
            return
        device_type = self.time_embed_table.device.type
        visual_dtype = next(self.visual_embeddings.parameters()).dtype
        if device_type not in ("cpu", "mps") or visual_dtype != torch.bfloat16:
            raise ValueError("Load the ImageSR transformer in BF16 on CPU or MPS before baking modulation")
        tables = []
        for block in self.visual_transformer_blocks:
            # Evaluate one timestep at a time to match the normal one-tile path.
            with torch.autocast(device_type, dtype=torch.bfloat16):
                rows = [block.visual_modulation(embedding) for embedding in self.time_embed_table.split(1)]
            attention, _, feed_forward = torch.cat(rows).chunk(3, dim=-1)
            tables.append(torch.cat((attention, feed_forward), dim=-1))
        for block, table in zip(self.visual_transformer_blocks, tables, strict=True):
            block.visual_modulation_table = table
            block.visual_modulation = None
        self.register_to_config(baked_visual_modulation=True)

    def _timestep_indices(self, timestep: torch.Tensor) -> torch.Tensor:
        requested = timestep.float() / 1000.0
        available = torch.tensor(self.baked_timesteps, device=timestep.device, dtype=torch.float32)
        distance, indices = (requested[:, None] - available[None]).abs().min(dim=1)
        if bool((distance > 1e-6).any()):
            bad = requested[distance > 1e-6].detach().cpu().tolist()
            raise ValueError(f"timesteps {bad} are not baked; available values: {list(self.baked_timesteps)}")
        return indices

    def forward(
        self,
        hidden_states: torch.Tensor,
        encoder_hidden_states: torch.Tensor | None,
        timestep: torch.Tensor,
        pooled_projections: torch.Tensor | None,
        visual_rope_pos: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
        text_rope_pos: torch.Tensor | None,
        scale_factor: tuple[float, float, float] = (1.0, 1.0, 1.0),
        sparse_params: dict[str, Any] | None = None,
        return_dict: bool = True,
        baked_timestep_indices: torch.Tensor | None = None,
    ) -> Transformer2DModelOutput | torch.Tensor:
        del encoder_hidden_states, pooled_projections, text_rope_pos
        if self.config.flash_layout is None and hidden_states.shape[2:4] != (
            self.baked_latent_size,
            self.baked_latent_size,
        ):
            raise ValueError(
                f"baked transformer expects {self.baked_latent_size}x{self.baked_latent_size} latents, "
                f"got {tuple(hidden_states.shape[2:4])}"
            )
        if self.config.baked_visual_modulation:
            device_type = hidden_states.device.type
            if (
                device_type not in ("cpu", "mps")
                or hidden_states.dtype != torch.bfloat16
                or not torch.is_autocast_enabled(device_type)
                or torch.get_autocast_dtype(device_type) != torch.bfloat16
            ):
                raise ValueError("The baked modulation bundle requires BF16 autocast on CPU or MPS")
            if hidden_states.shape[0] != 1:
                raise ValueError("The baked modulation bundle requires one tile per transformer call")
        # The tiled pipeline resolves its scalar timestep on the host once.
        timestep_indices = (
            self._timestep_indices(timestep) if baked_timestep_indices is None else baked_timestep_indices
        )
        time_embed = self.time_embed_table.index_select(0, timestep_indices)
        if self.config.flash_layout is not None or getattr(self, "accelerated", False):
            from .fast import predict

            output = predict(self, hidden_states, timestep_indices, time_embed)
            return Transformer2DModelOutput(sample=output) if return_dict else output
        visual_embed = self.visual_embeddings(hidden_states)
        visual_shape = visual_embed.shape[:-1]
        visual_rope = self.visual_rope_embeddings(visual_shape, visual_rope_pos, scale_factor)
        to_fractal = sparse_params["to_fractal"] if sparse_params is not None else False
        visual_embed, visual_rope = fractal_flatten(visual_embed, visual_rope, visual_shape, block_mask=to_fractal)

        for block in self.visual_transformer_blocks:
            visual_embed = block(visual_embed, time_embed, visual_rope, sparse_params, timestep_indices)

        visual_embed = fractal_unflatten(visual_embed, visual_shape, block_mask=to_fractal)
        output = self.out_layer(visual_embed, None, time_embed)
        if not return_dict:
            return output
        return Transformer2DModelOutput(sample=output)
