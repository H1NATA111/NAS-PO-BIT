# Copyright 2024 Bytedance Ltd. and/or its affiliates
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Utilities for attention capture and q/rho attention summaries."""

import logging
import math
from typing import Dict, Optional, Tuple

import torch
import torch.nn.functional as F


logger = logging.getLogger(__name__)


_attention_capture_state = {
    "capture_enabled": False,
    "capture_detach": True,
    "last_attn_module": None,
}


def enable_attention_capture(detach: bool = True) -> None:
    """Enable Q/K capture on the patched attention module."""
    _attention_capture_state["capture_enabled"] = True
    _attention_capture_state["capture_detach"] = detach
    module = _attention_capture_state["last_attn_module"]
    if module is not None:
        module._attention_capture_query = None
        module._attention_capture_key = None


def disable_attention_capture() -> None:
    """Disable Q/K capture and clear cached states."""
    _attention_capture_state["capture_enabled"] = False
    module = _attention_capture_state["last_attn_module"]
    if module is not None:
        module._attention_capture_query = None
        module._attention_capture_key = None


def get_captured_attention_state() -> Dict[str, torch.Tensor]:
    """Return the captured post-RoPE Q/K tensors."""
    module = _attention_capture_state["last_attn_module"]
    if module is None:
        return {}

    query = getattr(module, "_attention_capture_query", None)
    key = getattr(module, "_attention_capture_key", None)
    if query is None or key is None:
        return {}

    return {"query": query, "key": key}


def find_last_attention_module(model: torch.nn.Module) -> torch.nn.Module:
    """Find the self_attn module in the last decoder layer."""
    last_attn = None
    last_layer_idx = -1

    for name, module in model.named_modules():
        if not name.endswith(".self_attn"):
            continue

        parts = name.split(".")
        for index, part in enumerate(parts):
            if part == "layers" and index + 1 < len(parts):
                try:
                    layer_idx = int(parts[index + 1])
                except ValueError:
                    continue

                if layer_idx > last_layer_idx:
                    last_layer_idx = layer_idx
                    last_attn = module

    if last_attn is None:
        raise RuntimeError("Cannot find the last self_attn module in the model.")

    return last_attn


def patch_attention_for_capture(attn_module: torch.nn.Module) -> None:
    """Patch the last attention layer to capture post-RoPE Q/K tensors."""
    if getattr(attn_module, "_attention_capture_patched", False):
        _attention_capture_state["last_attn_module"] = attn_module
        return

    _attention_capture_state["last_attn_module"] = attn_module
    attn_module._attention_capture_query = None
    attn_module._attention_capture_key = None

    original_forward = attn_module.forward
    state = _attention_capture_state

    has_qk_norm = hasattr(attn_module, "q_norm") and hasattr(attn_module, "k_norm")
    module_class = type(attn_module).__name__

    if has_qk_norm or "Qwen3" in module_class:
        from transformers.models.qwen3_vl.modeling_qwen3_vl import apply_rotary_pos_emb as rope_fn

        def apply_rope(query_states, key_states, cos, sin):
            return rope_fn(query_states, key_states, cos, sin)

    elif "Qwen2" in module_class:
        from transformers.models.qwen2_vl.modeling_qwen2_vl import apply_multimodal_rotary_pos_emb

        mrope_section = None
        if hasattr(attn_module, "rope_scaling") and attn_module.rope_scaling:
            mrope_section = attn_module.rope_scaling.get("mrope_section", None)
        if mrope_section is None:
            raise RuntimeError(
                "Qwen2-style attention capture requires rope_scaling.mrope_section on the attention module."
            )

        def apply_rope(query_states, key_states, cos, sin):
            return apply_multimodal_rotary_pos_emb(query_states, key_states, cos, sin, mrope_section)

    else:
        raise RuntimeError(f"Unsupported attention module type for capture: {module_class}")

    def patched_forward(
        hidden_states,
        position_embeddings,
        attention_mask,
        past_key_values=None,
        cache_position=None,
        **kwargs,
    ):
        if not state["capture_enabled"]:
            return original_forward(
                hidden_states,
                position_embeddings,
                attention_mask,
                past_key_values=past_key_values,
                cache_position=cache_position,
                **kwargs,
            )

        input_shape = hidden_states.shape[:-1]
        hidden_shape = (*input_shape, -1, attn_module.head_dim)

        if has_qk_norm:
            query_states = attn_module.q_norm(attn_module.q_proj(hidden_states).view(hidden_shape)).transpose(1, 2)
            key_states = attn_module.k_norm(attn_module.k_proj(hidden_states).view(hidden_shape)).transpose(1, 2)
        else:
            query_states = attn_module.q_proj(hidden_states).view(hidden_shape).transpose(1, 2)
            key_states = attn_module.k_proj(hidden_states).view(hidden_shape).transpose(1, 2)

        cos, sin = position_embeddings
        query_states_rope, key_states_rope = apply_rope(query_states, key_states, cos, sin)

        if state["capture_detach"]:
            attn_module._attention_capture_query = query_states_rope.transpose(1, 2).detach().clone()
            attn_module._attention_capture_key = key_states_rope.transpose(1, 2).detach().clone()
        else:
            attn_module._attention_capture_query = query_states_rope.transpose(1, 2)
            attn_module._attention_capture_key = key_states_rope.transpose(1, 2)

        return original_forward(
            hidden_states,
            position_embeddings,
            attention_mask,
            past_key_values=past_key_values,
            cache_position=cache_position,
            **kwargs,
        )

    attn_module.forward = patched_forward
    attn_module._attention_capture_patched = True
    logger.info("Patched %s for attention capture.", module_class)


def build_visual_token_mask(
    input_ids: torch.Tensor,
    image_token_id: Optional[int],
    video_token_id: Optional[int] = None,
) -> torch.Tensor:
    """Build a visual token mask from image and optional video token ids."""
    if image_token_id is None and video_token_id is None:
        raise RuntimeError("Attention coupling requires at least one visual token id.")

    visual_token_mask = torch.zeros_like(input_ids, dtype=torch.bool)
    if image_token_id is not None:
        visual_token_mask |= input_ids == image_token_id
    if video_token_id is not None:
        visual_token_mask |= input_ids == video_token_id
    return visual_token_mask


def compute_visual_attention_summary(
    query: torch.Tensor,
    key: torch.Tensor,
    response_length: int,
    visual_token_mask: torch.Tensor,
    attention_mask: Optional[torch.Tensor] = None,
    is_padding_free: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Return visual attention summaries aligned with the logits used for each response token."""
    batch_size, _, num_heads, head_dim = query.shape
    del batch_size
    num_kv_heads = key.shape[2]
    num_groups = num_heads // num_kv_heads
    scale = 1.0 / math.sqrt(head_dim)

    if is_padding_free and attention_mask is not None:
        return _compute_visual_summary_packed(
            query.squeeze(0),
            key.squeeze(0),
            attention_mask,
            visual_token_mask.squeeze(0) if visual_token_mask.dim() == 2 else visual_token_mask,
            response_length,
            num_heads,
            num_groups,
            scale,
        )

    return _compute_visual_summary_padded(query, key, visual_token_mask, response_length, num_heads, num_groups, scale)


def _compute_visual_summary_padded(
    query: torch.Tensor,
    key: torch.Tensor,
    visual_token_mask: torch.Tensor,
    response_length: int,
    num_heads: int,
    num_groups: int,
    scale: float,
) -> Tuple[torch.Tensor, torch.Tensor]:
    batch_size, seq_len = query.shape[:2]
    device = query.device
    dtype = query.dtype

    prompt_len = seq_len - response_length
    if prompt_len < 1:
        raise RuntimeError("Attention summary alignment requires at least one prefix token before the response.")

    # PG uses logits at positions [prompt_len - 1, seq_len - 2] to score the response tokens.
    q_response = query[:, prompt_len - 1 : seq_len - 1, :, :]
    num_vis_per_sample = visual_token_mask.sum(dim=1)
    max_vis = int(num_vis_per_sample.max().item())

    if max_vis == 0:
        zero_mass = torch.zeros(batch_size, response_length, device=device, dtype=dtype)
        zero_policy = torch.zeros(batch_size, response_length, 1, device=device, dtype=dtype)
        return zero_mass, zero_policy

    row_idx = torch.arange(response_length, device=device).unsqueeze(1) + (prompt_len - 1)
    col_idx = torch.arange(seq_len, device=device).unsqueeze(0)
    causal_mask = col_idx > row_idx
    mask_value = torch.finfo(dtype).min

    visual_mass = []
    visual_policy = []
    for batch_idx in range(batch_size):
        vis_positions = visual_token_mask[batch_idx].nonzero(as_tuple=True)[0]
        vis_count = vis_positions.shape[0]

        if vis_count == 0:
            visual_mass.append(torch.zeros(response_length, device=device, dtype=torch.float32))
            visual_policy.append(torch.zeros(response_length, max_vis, device=device, dtype=torch.float32))
            continue

        q_batch = q_response[batch_idx].permute(1, 0, 2)
        key_batch = key[batch_idx]
        if num_groups > 1:
            key_batch = key_batch.repeat_interleave(num_groups, dim=1)
        key_batch = key_batch.permute(1, 2, 0)

        scores = torch.bmm(q_batch, key_batch) * scale
        scores = scores.masked_fill(causal_mask.unsqueeze(0), mask_value)
        attn = F.softmax(scores.float(), dim=-1)

        avg_visual_slice = attn[:, :, vis_positions].mean(dim=0)
        avg_visual_mass = avg_visual_slice.sum(dim=-1)
        denom = avg_visual_mass.unsqueeze(-1).clamp(min=1e-10)
        policy = avg_visual_slice / denom
        policy = torch.where(avg_visual_mass.unsqueeze(-1) > 0, policy, torch.zeros_like(policy))

        if vis_count < max_vis:
            policy = F.pad(policy, (0, max_vis - vis_count), value=0.0)

        visual_mass.append(avg_visual_mass)
        visual_policy.append(policy)

    return torch.stack(visual_mass, dim=0).to(dtype), torch.stack(visual_policy, dim=0).to(dtype)


def _compute_visual_summary_packed(
    query: torch.Tensor,
    key: torch.Tensor,
    attention_mask: torch.Tensor,
    visual_token_mask: torch.Tensor,
    response_length: int,
    num_heads: int,
    num_groups: int,
    scale: float,
) -> Tuple[torch.Tensor, torch.Tensor]:
    device = query.device
    dtype = query.dtype
    batch_size, max_seq_len = attention_mask.shape

    sample_lengths = attention_mask.sum(dim=1).long()
    response_start = max_seq_len - response_length
    sample_response_lengths = attention_mask[:, response_start:].sum(dim=1).long().clamp(min=0)
    offsets = torch.zeros(batch_size + 1, dtype=torch.long, device=device)
    offsets[1:] = sample_lengths.cumsum(0)

    num_vis_per_sample = visual_token_mask.sum(dim=1)
    max_vis = int(num_vis_per_sample.max().item())
    if max_vis == 0:
        zero_mass = torch.zeros(batch_size, response_length, device=device, dtype=dtype)
        zero_policy = torch.zeros(batch_size, response_length, 1, device=device, dtype=dtype)
        return zero_mass, zero_policy

    visual_mass = []
    visual_policy = []
    for batch_idx in range(batch_size):
        start = offsets[batch_idx].item()
        end = offsets[batch_idx + 1].item()
        sample_len = end - start
        sample_resp_len = min(sample_response_lengths[batch_idx].item(), sample_len)
        sample_prompt_len = sample_len - sample_resp_len

        if sample_resp_len > 0 and sample_prompt_len < 1:
            raise RuntimeError("Attention summary alignment requires at least one prefix token before the response.")

        q_sample = query[start:end]
        key_sample = key[start:end]
        q_response = q_sample[sample_prompt_len - 1 : sample_len - 1]
        response_len = q_response.shape[0]

        valid_positions = attention_mask[batch_idx].bool()
        vis_positions_padded = visual_token_mask[batch_idx] & valid_positions
        valid_cumsum = valid_positions.long().cumsum(0) - 1
        vis_positions = valid_cumsum[vis_positions_padded].long()
        vis_count = vis_positions.shape[0]

        if vis_count == 0 or response_len == 0:
            visual_mass.append(torch.zeros(response_length, device=device, dtype=torch.float32))
            visual_policy.append(torch.zeros(response_length, max_vis, device=device, dtype=torch.float32))
            continue

        if num_groups > 1:
            key_sample = key_sample.repeat_interleave(num_groups, dim=1)

        q_batch = q_response.permute(1, 0, 2)
        key_batch = key_sample.permute(1, 2, 0)
        scores = torch.bmm(q_batch, key_batch) * scale

        row_idx = torch.arange(response_len, device=device).unsqueeze(1) + (sample_prompt_len - 1)
        col_idx = torch.arange(sample_len, device=device).unsqueeze(0)
        causal_mask = col_idx > row_idx
        mask_value = torch.finfo(dtype).min
        scores = scores.masked_fill(causal_mask.unsqueeze(0), mask_value)

        attn = F.softmax(scores.float(), dim=-1)
        avg_visual_slice = attn[:, :, vis_positions].mean(dim=0)
        avg_visual_mass = avg_visual_slice.sum(dim=-1)
        denom = avg_visual_mass.unsqueeze(-1).clamp(min=1e-10)
        policy = avg_visual_slice / denom
        policy = torch.where(avg_visual_mass.unsqueeze(-1) > 0, policy, torch.zeros_like(policy))

        pad_response = response_length - response_len
        pad_visual = max_vis - vis_count
        if pad_response > 0 or pad_visual > 0:
            policy = F.pad(policy, (0, pad_visual, 0, pad_response), value=0.0)
            avg_visual_mass = F.pad(avg_visual_mass, (0, pad_response), value=0.0)

        visual_mass.append(avg_visual_mass)
        visual_policy.append(policy)

    return torch.stack(visual_mass, dim=0).to(dtype), torch.stack(visual_policy, dim=0).to(dtype)


def build_visual_binary_policy(visual_mass: torch.Tensor) -> torch.Tensor:
    """Build the q policy = [p_vis, 1 - p_vis]."""
    visual_mass = visual_mass.float().clamp(min=0.0, max=1.0)
    return torch.stack((visual_mass, 1.0 - visual_mass), dim=-1)


def compute_jsd(p: torch.Tensor, q: torch.Tensor, eps: float = 1e-10) -> torch.Tensor:
    """Compute Jensen-Shannon divergence along the last dimension."""
    p = p.float().clamp(min=eps)
    q = q.float().clamp(min=eps)
    midpoint = 0.5 * (p + q)
    kl_p_m = (p * (p.log() - midpoint.log())).sum(dim=-1)
    kl_q_m = (q * (q.log() - midpoint.log())).sum(dim=-1)
    return (0.5 * (kl_p_m + kl_q_m)).clamp(min=0.0)


def compute_negative_divergence_penalty(
    divergence: torch.Tensor,
    target_divergence: float,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Return the lower-bound gap and a normalized linear hinge penalty."""
    target = max(target_divergence, 1e-8)
    target_tensor = divergence.new_tensor(target)
    gap = torch.clamp(target_tensor - divergence, min=0.0)
    penalty = gap / target_tensor
    return gap, penalty


def compute_positive_attention_divergence(
    q_divergence: torch.Tensor,
    rho_divergence: torch.Tensor,
    old_visual_mass: torch.Tensor,
    rho_active_mask: torch.Tensor,
    q_coef: float,
    rho_coef: float,
    old_visual_mass_floor: float,
    rho_weight_mode: str,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Return the positive-branch attention divergence and detached rho weights."""
    if rho_weight_mode not in {"fixed", "old_mass_linear", "old_mass_sqrt"}:
        raise NotImplementedError(f"Unsupported positive rho weight mode: {rho_weight_mode}")

    positive_rho_weights = torch.ones_like(rho_divergence)
    if rho_weight_mode != "fixed" and rho_active_mask.any():
        base_weights = torch.clamp(old_visual_mass.detach() - old_visual_mass_floor, min=0.0)
        if rho_weight_mode == "old_mass_sqrt":
            base_weights = torch.sqrt(base_weights + 1e-8)

        active_base_weights = base_weights[rho_active_mask]
        active_mean = active_base_weights.mean()
        if active_mean.item() > 1e-8:
            positive_rho_weights[rho_active_mask] = active_base_weights / active_mean

    positive_divergence = q_coef * q_divergence + rho_coef * positive_rho_weights * rho_divergence
    return positive_divergence, positive_rho_weights


def compute_masked_quantiles(
    values: torch.Tensor,
    mask: torch.Tensor,
    quantiles: Tuple[float, ...] = (0.5, 0.75, 0.9, 0.95),
) -> torch.Tensor:
    """Compute quantiles over masked values, returning zeros when the mask is empty."""
    bool_mask = mask.bool()
    if not bool_mask.any():
        return values.new_zeros((len(quantiles),), dtype=torch.float32)

    quantile_tensor = torch.tensor(quantiles, device=values.device, dtype=torch.float32)
    masked_values = values[bool_mask].float()
    return torch.quantile(masked_values, quantile_tensor)


def compute_attention_divergence(
    current_visual_mass: torch.Tensor,
    old_visual_mass: torch.Tensor,
    current_visual_policy: torch.Tensor,
    old_visual_policy: torch.Tensor,
    response_mask: torch.Tensor,
    summary_mode: str,
    divergence_type: str,
    q_coef: float,
    rho_coef: float,
    old_visual_mass_floor: float,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return total attention divergence with its q and rho components."""
    if summary_mode not in {"q_only", "q_rho"}:
        raise NotImplementedError(f"Unsupported attention summary mode: {summary_mode}")
    if divergence_type not in {"jsd", "jsd_sqrt"}:
        raise NotImplementedError(f"Unsupported attention divergence type: {divergence_type}")

    q_current = build_visual_binary_policy(current_visual_mass)
    q_old = build_visual_binary_policy(old_visual_mass)
    q_divergence = compute_jsd(q_current, q_old)

    if divergence_type == "jsd_sqrt":
        q_divergence = torch.sqrt(q_divergence + 1e-8)

    rho_divergence = torch.zeros_like(q_divergence)
    floor_mask = old_visual_mass > old_visual_mass_floor
    rho_active_mask = torch.zeros_like(response_mask, dtype=torch.bool)

    if summary_mode == "q_rho":
        # rho is only meaningful when the old policy allocates enough visual mass
        # and the current policy still has non-zero visual mass on the token.
        rho_active_mask = response_mask.bool() & floor_mask & (current_visual_mass > 1e-8)

    if summary_mode == "q_rho" and rho_active_mask.any():
        current_active = current_visual_policy[rho_active_mask]
        old_active = old_visual_policy[rho_active_mask]
        active_divergence = compute_jsd(current_active, old_active)
        if divergence_type == "jsd_sqrt":
            active_divergence = torch.sqrt(active_divergence + 1e-8)
        rho_divergence[rho_active_mask] = active_divergence.to(rho_divergence.dtype)

    total_divergence = q_coef * q_divergence + rho_coef * rho_divergence
    return total_divergence, q_divergence, rho_divergence, floor_mask, rho_active_mask