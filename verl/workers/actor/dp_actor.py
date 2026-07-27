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
"""
Implement Actor
"""

import os
from collections import defaultdict
from typing import Any, Optional

import torch
import torch.distributed as dist
import torch.nn.functional as F
from einops import rearrange
from ray.experimental.tqdm_ray import tqdm
from torch import nn
from torch.distributed.fsdp import FullyShardedDataParallel as FSDP

from ...protocol import DataProto, batch_collate
from ...trainer.attention_utils import (
    build_visual_token_mask,
    compute_attention_divergence,
    compute_masked_quantiles,
    compute_negative_divergence_penalty,
    compute_positive_attention_divergence,
    compute_visual_attention_summary,
    disable_attention_capture,
    enable_attention_capture,
    get_captured_attention_state,
)
from ...trainer.core_algos import average_loss, compute_kl, compute_policy_loss
from ...utils import torch_functional as VF
from ...utils.py_functional import append_to_dict
from ...utils.seqlen_balancing import prepare_dynamic_batch, restore_dynamic_batch
from ...utils.ulysses import gather_outputs_and_unpad, ulysses_pad_and_slice_inputs
from .base import BasePPOActor
from .config import ActorConfig

from torch.distributions import Categorical


try:
    from flash_attn.bert_padding import index_first_axis, pad_input, rearrange, unpad_input
except ImportError:
    pass


__all__ = ["DataParallelPPOActor"]


class DataParallelPPOActor(BasePPOActor):
    def __init__(
        self,
        config: ActorConfig,
        actor_module: nn.Module,
        actor_optimizer: Optional[torch.optim.Optimizer] = None,
    ):
        """
        When optimizer is None, it is Reference Policy
        """
        super().__init__(config)
        self.rank = int(os.getenv("RANK", "0"))
        self.world_size = int(os.getenv("WORLD_SIZE", "1"))
        self.actor_module = actor_module
        self.actor_optimizer = actor_optimizer
        if config.use_torch_compile:
            self.log_probs_from_logits = torch.compile(VF.log_probs_from_logits, dynamic=True)
        else:
            self.log_probs_from_logits = VF.log_probs_from_logits
        self._validate_attention_coupling_config()

    def _validate_attention_coupling_config(self) -> None:
        if getattr(self.config, "use_advantage_shaping", False):
            if self.config.advantage_shaping_source not in {"vppo", "ral_as"}:
                raise ValueError(
                    f"Unsupported advantage_shaping_source: {self.config.advantage_shaping_source}. "
                    "Supported sources are vppo and ral_as."
                )
            if self.config.advantage_shaping_source == "vppo" and not getattr(self.config, "use_vppo_on_perception", False):
                raise ValueError("advantage shaping with source=vppo requires use_vppo_on_perception=True.")
            if self.config.advantage_shaping_source == "ral_as" and not getattr(self.config, "use_attention_coupling", False):
                raise ValueError("advantage shaping with source=ral_as requires use_attention_coupling=True.")
            if self.config.advantage_shaping_ral_excess_mode not in {"linear", "sqrt"}:
                raise ValueError(
                    f"Unsupported advantage_shaping_ral_excess_mode: {self.config.advantage_shaping_ral_excess_mode}. "
                    "Supported modes are linear and sqrt."
                )
            if self.config.advantage_shaping_ral_coverage_pow <= 0.0:
                raise ValueError("advantage_shaping_ral_coverage_pow must be positive.")

        if getattr(self.config, "log_advantage_proxy_alignment", False):
            if not getattr(self.config, "use_vppo_on_perception", False):
                raise ValueError("log_advantage_proxy_alignment requires use_vppo_on_perception=True.")
            if not getattr(self.config, "use_attention_coupling", False):
                raise ValueError("log_advantage_proxy_alignment requires use_attention_coupling=True.")
            if not (0.0 < self.config.advantage_proxy_alignment_topk_ratio <= 1.0):
                raise ValueError("advantage_proxy_alignment_topk_ratio must be in (0, 1].")

        if not getattr(self.config, "use_attention_coupling", False):
            return

        if self.config.attention_token_mask_mode not in {"perception", "response"}:
            raise ValueError(
                f"Unsupported attention_token_mask_mode: {self.config.attention_token_mask_mode}. "
                "Supported modes are perception and response."
            )

        if self.config.attention_token_mask_mode == "perception" and not getattr(self.config, "use_vppo_on_perception", False):
            raise ValueError(
                "attention coupling with attention_token_mask_mode=perception requires use_vppo_on_perception=True."
            )

        if self.config.ulysses_size > 1:
            raise ValueError("attention coupling does not support ulysses_size > 1.")

        if self.config.loss_type == "cispo":
            raise NotImplementedError("attention coupling does not support cispo loss type.")

        if self.config.attention_summary_mode not in {"q_only", "q_rho"}:
            raise ValueError(
                f"Unsupported attention_summary_mode: {self.config.attention_summary_mode}. "
                "Supported modes are q_only and q_rho."
            )

        if self.config.attention_divergence_type not in {"jsd", "jsd_sqrt"}:
            raise ValueError(
                f"Unsupported attention_divergence_type: {self.config.attention_divergence_type}. "
                "Supported types are jsd and jsd_sqrt."
            )

        if self.config.attention_coef_mode not in {"fixed", "adaptive"}:
            raise ValueError(
                f"Unsupported attention_coef_mode: {self.config.attention_coef_mode}. "
                "Supported modes are fixed and adaptive."
            )

        if self.config.attention_positive_rho_weight_mode not in {"fixed", "old_mass_linear", "old_mass_sqrt"}:
            raise ValueError(
                f"Unsupported attention_positive_rho_weight_mode: {self.config.attention_positive_rho_weight_mode}. "
                "Supported modes are fixed, old_mass_linear and old_mass_sqrt."
            )

        if self.config.attention_old_visual_mass_floor < 0.0:
            raise ValueError("attention_old_visual_mass_floor must be non-negative.")

        if self.config.attention_negative_margin_delta <= 0.0:
            raise ValueError("attention_negative_margin_delta must be positive.")

    def _compute_attention_weight_multipliers(
        self,
        old_log_probs: torch.Tensor,
        log_probs: torch.Tensor,
        response_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        negative_approx_kl = log_probs - old_log_probs
        if self.config.loss_type in ["gspo", "gspo_token"]:
            negative_approx_kl_in_seq = VF.masked_mean(negative_approx_kl, response_mask, dim=-1)
            if self.config.loss_type == "gspo_token":
                log_importance_ratio = negative_approx_kl_in_seq.detach().unsqueeze(-1) + log_probs - log_probs.detach()
            else:
                log_importance_ratio = negative_approx_kl_in_seq * response_mask
        else:
            log_importance_ratio = negative_approx_kl

        ratio = torch.exp(torch.clamp(log_importance_ratio, -20.0, 20.0))
        clipped_ratio = torch.exp(
            torch.clamp(log_importance_ratio, torch.log(torch.tensor(1.0 - self.config.clip_ratio_low, device=log_probs.device)), torch.log(torch.tensor(1.0 + self.config.clip_ratio_high, device=log_probs.device)))
        )

        positive_multiplier = torch.minimum(ratio, clipped_ratio)
        return positive_multiplier.detach(), clipped_ratio.detach()

    def _compute_attention_coef(
        self,
        pg_loss: torch.Tensor,
        raw_attention_loss: torch.Tensor,
        target_rho_override: float | None = None,
    ) -> torch.Tensor:
        if self.config.attention_coef_mode == "fixed":
            return raw_attention_loss.new_tensor(self.config.attention_coef)

        raw_magnitude = raw_attention_loss.detach().abs()
        if raw_magnitude.item() <= 1e-12:
            return raw_attention_loss.new_zeros(())

        target_rho = self.config.attention_target_rho if target_rho_override is None else target_rho_override
        coef = target_rho * pg_loss.detach().abs() / (raw_magnitude + 1e-8)
        coef = coef.clamp(min=self.config.attention_coef_min, max=self.config.attention_coef_max)
        return coef

    def _compute_vppo_advantage_scores(
        self,
        old_log_probs: torch.Tensor,
        aug_log_probs: torch.Tensor,
        response_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        response_mask_float = response_mask.float()
        log_probs_diff = (aug_log_probs.float() - old_log_probs.float()).clamp(-20.0, 20.0)
        low_var_kl = (log_probs_diff.exp() - log_probs_diff - 1).contiguous()
        low_var_kl = torch.clamp(low_var_kl, min=0.0, max=10.0)

        num_valid_tokens = response_mask.sum(dim=1)
        num_valid_tokens_safe = torch.clamp(num_valid_tokens, min=1).to(low_var_kl.dtype)
        masked_low_var_kl = low_var_kl * response_mask_float
        sum_low_var_kl = masked_low_var_kl.sum(dim=1)
        scores = sum_low_var_kl / num_valid_tokens_safe
        scores = torch.where(num_valid_tokens > 0, scores, torch.zeros_like(scores))
        return low_var_kl, scores

    def _compute_ral_as_scores(
        self,
        old_visual_mass: torch.Tensor,
        response_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        old_visual_mass = old_visual_mass.float()
        num_valid_tokens = response_mask.sum(dim=1)
        num_valid_tokens_safe = torch.clamp(num_valid_tokens, min=1).to(old_visual_mass.dtype)

        active_mask = response_mask.bool() & (old_visual_mass > self.config.attention_old_visual_mass_floor)
        active_mask_float = active_mask.to(old_visual_mass.dtype)

        excess = torch.clamp(old_visual_mass - self.config.attention_old_visual_mass_floor, min=0.0)
        if self.config.advantage_shaping_ral_excess_mode == "sqrt":
            excess = torch.sqrt(excess + 1e-8)

        coverage = active_mask_float.sum(dim=1) / num_valid_tokens_safe
        active_count = active_mask_float.sum(dim=1)
        active_count_safe = torch.clamp(active_count, min=1.0)
        active_excess_mean = (excess * active_mask_float).sum(dim=1) / active_count_safe

        score = coverage.pow(self.config.advantage_shaping_ral_coverage_pow) * active_excess_mean
        valid_mask = num_valid_tokens > 0
        score = torch.where(valid_mask, score, torch.zeros_like(score))
        coverage = torch.where(valid_mask, coverage, torch.zeros_like(coverage))
        active_excess_mean = torch.where(active_count > 0, active_excess_mean, torch.zeros_like(active_excess_mean))
        return score, coverage, active_excess_mean

    def _compute_advantage_score_range(
        self,
        scores: torch.Tensor,
        valid_mask: torch.Tensor,
    ) -> tuple[torch.Tensor | None, torch.Tensor | None]:
        valid_scores = scores[valid_mask].float()
        if valid_scores.numel() <= 1:
            return None, None
        return valid_scores.amin(), valid_scores.amax()

    def _compute_correlation(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        x = x.float()
        y = y.float()
        x_centered = x - x.mean()
        y_centered = y - y.mean()
        denom = torch.sqrt((x_centered.square().sum()) * (y_centered.square().sum()))
        if denom.item() <= 1e-8:
            return x.new_zeros(())
        return (x_centered * y_centered).sum() / denom

    def _compute_rank_values(self, values: torch.Tensor) -> torch.Tensor:
        order = torch.argsort(values.float())
        ranks = torch.zeros_like(values, dtype=torch.float32)
        ranks[order] = torch.arange(values.numel(), device=values.device, dtype=torch.float32)
        return ranks

    def _log_proxy_alignment(
        self,
        metrics: defaultdict,
        vppo_scores: torch.Tensor,
        ral_as_scores: torch.Tensor,
        valid_mask: torch.Tensor,
    ) -> None:
        valid_vppo = vppo_scores[valid_mask].float()
        valid_ral = ral_as_scores[valid_mask].float()
        if valid_vppo.numel() <= 1:
            return

        pearson = self._compute_correlation(valid_vppo, valid_ral)
        spearman = self._compute_correlation(
            self._compute_rank_values(valid_vppo),
            self._compute_rank_values(valid_ral),
        )

        k = max(1, int(valid_vppo.numel() * self.config.advantage_proxy_alignment_topk_ratio))
        top_vppo = torch.topk(valid_vppo, k).indices
        top_ral = torch.topk(valid_ral, k).indices
        overlap = torch.isin(top_vppo, top_ral).float().mean()

        metrics["actor/proxy_alignment_pearson"].append(pearson.item())
        metrics["actor/proxy_alignment_spearman"].append(spearman.item())
        metrics["actor/proxy_alignment_topk_overlap"].append(overlap.item())
        metrics["actor/proxy_vppo_score_mean"].append(valid_vppo.mean().item())
        metrics["actor/proxy_ral_as_score_mean"].append(valid_ral.mean().item())

    def _apply_advantage_shaping(
        self,
        advantages: torch.Tensor,
        scores: torch.Tensor,
        valid_mask: torch.Tensor,
        global_min_score: torch.Tensor | None,
        global_max_score: torch.Tensor | None,
        metrics: defaultdict,
        metric_prefix: str,
    ) -> torch.Tensor:
        scaling_factor = torch.ones_like(scores, dtype=torch.float32)

        if global_min_score is not None and global_max_score is not None and (global_max_score - global_min_score) > 1e-6:
            valid_scores = scores[valid_mask].float()
            normalized_scores = (valid_scores - global_min_score) / (global_max_score - global_min_score)
            normalized_scores = torch.clamp(normalized_scores, 0.0, 1.0)

            target_min = self.config.advantage_scaling_min
            mu_norm = normalized_scores.mean()
            epsilon = 1e-8
            target_max = target_min + (1.0 - target_min) / (mu_norm + epsilon)
            metrics["actor/dynamic_scaling_max"].append(target_max.item())

            target_range = target_max - target_min
            scaling_factor[valid_mask] = target_min + normalized_scores * target_range

        if valid_mask.any():
            metrics[f"actor/{metric_prefix}_mean"].append(scores[valid_mask].float().mean().item())
        if global_min_score is not None:
            metrics[f"actor/global_{metric_prefix}_min"].append(global_min_score.item())
            metrics[f"actor/global_{metric_prefix}_max"].append(global_max_score.item())
        metrics["actor/scaling_factor_mean"].append(scaling_factor.mean().item())
        return advantages * scaling_factor.to(dtype=advantages.dtype).unsqueeze(1)

    def _forward_micro_batch(self, micro_batch: dict[str, torch.Tensor], temperature: float) -> torch.Tensor:
        """
        Returns:
            log_probs: # (bs, response_len)
        """
        input_ids = micro_batch["input_ids"]
        batch_size, seqlen = input_ids.shape
        attention_mask = micro_batch["attention_mask"]
        position_ids = micro_batch["position_ids"]
        responses = micro_batch["responses"]
        response_length = responses.size(-1)
        if position_ids.dim() == 3:  # qwen2vl mrope
            position_ids = position_ids.transpose(0, 1)  # (bsz, 4, seqlen) -> (4, bsz, seqlen)

        multi_modal_inputs = defaultdict(list)
        if "multi_modal_inputs" in micro_batch:
            multi_modal_inputs = batch_collate(micro_batch["multi_modal_inputs"])
            multi_modal_inputs = {key: torch.cat(value, dim=0) for key, value in multi_modal_inputs.items()}
        else:
            multi_modal_inputs = {}

        if self.config.padding_free:
            input_ids_rmpad, indices, *_ = unpad_input(input_ids.unsqueeze(-1), attention_mask)  # (total_nnz, 1)
            input_ids_rmpad = input_ids_rmpad.transpose(0, 1)  # (1, total_nnz)

            # unpad the position_ids to align the rotary
            if position_ids.dim() == 3:
                position_ids_rmpad = (
                    index_first_axis(rearrange(position_ids, "c b s ... -> (b s) c ..."), indices)
                    .transpose(0, 1)
                    .unsqueeze(1)
                )  # (4, bsz, seqlen) -> (4, 1, bsz * seqlen)
            else:
                position_ids_rmpad = index_first_axis(
                    rearrange(position_ids.unsqueeze(-1), "b s ... -> (b s) ..."), indices
                ).transpose(0, 1)

            # for compute the log_prob
            input_ids_rmpad_rolled = torch.roll(input_ids_rmpad, shifts=-1, dims=1)  # (1, total_nnz)

            # pad and slice the inputs if sp > 1
            if self.config.ulysses_size > 1:
                input_ids_rmpad, position_ids_rmpad, pad_size = ulysses_pad_and_slice_inputs(
                    input_ids_rmpad, position_ids_rmpad, sp_size=self.config.ulysses_size
                )
                input_ids_rmpad_rolled, _, _ = ulysses_pad_and_slice_inputs(
                    input_ids_rmpad_rolled, None, self.config.ulysses_size
                )

            input_ids_rmpad_rolled = input_ids_rmpad_rolled.squeeze(0)  # ((total_nnz / sp) + pad)

            # only pass input_ids and position_ids to enable flash_attn_varlen
            output = self.actor_module(
                input_ids=input_ids_rmpad,
                attention_mask=None,
                position_ids=position_ids_rmpad,
                **multi_modal_inputs,
                use_cache=False,
            )  # prevent model thinks we are generating
            logits_rmpad = output.logits.squeeze(0)  # (total_nnz, vocab_size)
            logits_rmpad.div_(temperature)
            # ((total_nnz / sp) + pad)
            log_probs = self.log_probs_from_logits(logits=logits_rmpad, labels=input_ids_rmpad_rolled)

            # gather log_prob if sp > 1
            if self.config.ulysses_size > 1:
                # gather and unpad for the ulysses sp
                log_probs = gather_outputs_and_unpad(log_probs, gather_dim=0, unpad_dim=0, padding_size=pad_size)

            # pad back to (bsz, seqlen)
            full_log_probs = pad_input(
                hidden_states=log_probs.unsqueeze(-1), indices=indices, batch=batch_size, seqlen=seqlen
            )
            log_probs = full_log_probs.squeeze(-1)[:, -response_length - 1 : -1]  # (bsz, response_length)

            if getattr(self.config, 'use_vppo_on_entropy', False):
                dist = Categorical(logits=logits_rmpad)
                entropy = dist.entropy()

                if self.config.ulysses_size > 1:
                    entropy = gather_outputs_and_unpad(entropy, gather_dim=0, unpad_dim=0, padding_size=pad_size)

                full_entropy = pad_input(
                    hidden_states=entropy.unsqueeze(-1), indices=indices, batch=batch_size, seqlen=seqlen
                )
                entropy = full_entropy.squeeze(-1)[:, -response_length - 1 : -1]
            else:
                entropy = torch.zeros_like(log_probs)
        else:
            output = self.actor_module(
                input_ids=input_ids,
                attention_mask=attention_mask,
                position_ids=position_ids,
                **multi_modal_inputs,
                use_cache=False,
            )
            logits: torch.Tensor = output.logits
            logits.div_(temperature)
            logits = logits[:, -response_length - 1 : -1, :]  # (bsz, response_length, vocab_size)
            log_probs = self.log_probs_from_logits(logits, responses)  # (bsz, response_length)

            if getattr(self.config, 'use_vppo_on_entropy', False):
                dist = Categorical(logits=logits)
                entropy = dist.entropy()
            else:
                entropy = torch.zeros_like(log_probs)

        # Use vppo based on entropy: Return a dictionary
        return {"log_probs": log_probs, "entropy": entropy}

    def _optimizer_step(self) -> torch.Tensor:
        if isinstance(self.actor_module, FSDP):
            grad_norm = self.actor_module.clip_grad_norm_(self.config.max_grad_norm)
        else:
            grad_norm = nn.utils.clip_grad_norm_(self.actor_module.parameters(), max_norm=self.config.max_grad_norm)

        if not torch.isfinite(grad_norm):
            print("Gradient norm is not finite. Skip update.")
        else:
            self.actor_optimizer.step()

        self.actor_optimizer.zero_grad()
        return grad_norm

    @torch.no_grad()
    def compute_log_prob(self, data: DataProto):
        """Compute the log probability of the responses given input_ids, attention_mask and position_ids

        Args:
            data (DataProto): a DataProto containing keys

                ``input_ids``: tensor of shape [batch_size, sequence_length]. torch.int64. Note that input_ids is the
                concatenation of prompt and response. Note that ``sequence_length = prompt_length + response_length``.

                ``attention_mask``: tensor of shape [batch_size, sequence_length]. torch.int64.

                ``position_ids``: tensor of shape [batch_size, sequence_length]. torch.int64.

                ``responses``:  tensor of shape [batch_size, response_length]. torch.int64.

        Returns:
            torch.Tensor: the log_prob tensor
        """
        self.actor_module.eval()

        use_attention_coupling = getattr(self.config, "use_attention_coupling", False)
        collect_attention_summary = use_attention_coupling and data.meta_info.get("collect_attention_summary", True)
        image_token_id = data.meta_info.get("image_token_id", None) if collect_attention_summary else None
        video_token_id = data.meta_info.get("video_token_id", None) if collect_attention_summary else None

        temperature = data.meta_info["temperature"]
        select_keys = ["input_ids", "attention_mask", "position_ids", "responses"]
        non_tensor_select_keys = ["multi_modal_inputs"]

        data = data.select(select_keys, non_tensor_select_keys)
        if self.config.dynamic_batching:
            max_token_len = self.config.micro_batch_size_per_device_for_experience * data.batch["input_ids"].size(-1)
            micro_batches, batch_idx_list = prepare_dynamic_batch(data, max_token_len=max_token_len)
        else:
            micro_batches = data.split(self.config.micro_batch_size_per_device_for_experience)

        log_probs_lst = []
        attn_visual_mass_lst = []
        attn_visual_policy_lst = []
        if self.rank == 0:
            micro_batches = tqdm(micro_batches, desc="Compute log probs", position=1)

        for micro_batch in micro_batches:
            model_inputs = {**micro_batch.batch, **micro_batch.non_tensor_batch}
            if collect_attention_summary:
                enable_attention_capture(detach=True)
            log_probs = self._forward_micro_batch(model_inputs, temperature=temperature)['log_probs']
            log_probs_lst.append(log_probs)

            if collect_attention_summary:
                captured = get_captured_attention_state()
                if not captured:
                    raise RuntimeError("Attention capture is enabled but no Q/K tensors were captured.")

                visual_token_mask = build_visual_token_mask(
                    model_inputs["input_ids"],
                    image_token_id=image_token_id,
                    video_token_id=video_token_id,
                )
                visual_mass, visual_policy = compute_visual_attention_summary(
                    query=captured["query"],
                    key=captured["key"],
                    response_length=model_inputs["responses"].size(-1),
                    visual_token_mask=visual_token_mask,
                    attention_mask=model_inputs["attention_mask"],
                    is_padding_free=self.config.padding_free,
                )
                attn_visual_mass_lst.append(visual_mass)
                attn_visual_policy_lst.append(visual_policy)
                disable_attention_capture()

        log_probs = torch.concat(log_probs_lst, dim=0)

        if self.config.dynamic_batching:
            log_probs = restore_dynamic_batch(log_probs, batch_idx_list)

        if collect_attention_summary:
            old_attn_visual_mass = torch.concat(attn_visual_mass_lst, dim=0)
            max_visual_tokens = max(policy.shape[-1] for policy in attn_visual_policy_lst)
            padded_attn_policies = []
            for policy in attn_visual_policy_lst:
                if policy.shape[-1] < max_visual_tokens:
                    policy = F.pad(policy, (0, max_visual_tokens - policy.shape[-1]), value=0.0)
                padded_attn_policies.append(policy)
            old_attn_visual_policy = torch.concat(padded_attn_policies, dim=0)

            if self.config.dynamic_batching:
                old_attn_visual_mass = restore_dynamic_batch(old_attn_visual_mass, batch_idx_list)
                old_attn_visual_policy = restore_dynamic_batch(old_attn_visual_policy, batch_idx_list)

            if torch.distributed.is_initialized() and self.world_size > 1:
                max_visual_tensor = torch.tensor(
                    [old_attn_visual_policy.shape[-1]],
                    device=old_attn_visual_policy.device,
                    dtype=torch.long,
                )
                torch.distributed.all_reduce(max_visual_tensor, op=torch.distributed.ReduceOp.MAX)
                global_max_visual_tokens = max_visual_tensor.item()
                if old_attn_visual_policy.shape[-1] < global_max_visual_tokens:
                    old_attn_visual_policy = F.pad(
                        old_attn_visual_policy,
                        (0, global_max_visual_tokens - old_attn_visual_policy.shape[-1]),
                        value=0.0,
                    )

            return log_probs, old_attn_visual_mass, old_attn_visual_policy

        return log_probs


    def _calibrate_attention_floor(self, data, global_step, metrics):
        """Auto-calibrate `attention_old_visual_mass_floor` from `old_attn_visual_mass`.

        If mode == 'manual', no-op. Otherwise compute the (1 - target_active_frac)-
        quantile of response-token old_attn_visual_mass per rank, weight-average
        across DP ranks, then EMA-smooth into self.config.attention_old_visual_mass_floor
        while global_step < warmup_steps. After warmup, the floor is frozen.
        """
        cfg = self.config
        if not getattr(cfg, "use_attention_coupling", False):
            return
        mode = getattr(cfg, "attention_floor_mode", "manual")
        if mode == "manual":
            return
        if mode not in ("auto_quantile", "per_batch_quantile"):
            raise ValueError(f"Unknown attention_floor_mode={mode!r}")
        if "old_attn_visual_mass" not in data.batch:
            return

        warmup = int(getattr(cfg, "attention_floor_warmup_steps", 5))
        target_frac = float(getattr(cfg, "attention_floor_target_active_frac", 0.6))
        target_frac = max(min(target_frac, 0.99), 0.01)
        # Allow explicit drop-quantile override (intuitive: drop bottom X%).
        drop_q = float(getattr(cfg, "attention_floor_drop_quantile", -1.0))
        if 0.0 <= drop_q < 1.0:
            q_level = max(min(drop_q, 0.99), 0.0)
        else:
            q_level = 1.0 - target_frac

        old_mass = data.batch["old_attn_visual_mass"].float()
        resp_mask = data.batch["response_mask"].bool()
        device = old_mass.device

        # --- choose which tokens contribute to the quantile estimate ---
        calib_mask_mode = getattr(cfg, "attention_floor_calib_mask", "response")
        calib_mask = resp_mask
        if calib_mask_mode == "perception":
            # Use perception-token mask if available; falls back to response otherwise.
            if "aug_log_probs" in data.batch and "old_log_probs" in data.batch:
                # Perception tokens are those where aug_log_probs differs notably
                # from old_log_probs (i.e. tokens VPPO actually re-weights).
                lp_diff = (data.batch["old_log_probs"].float()
                           - data.batch["aug_log_probs"].float()).abs()
                # Take top-`top_p_perception_tokens` quantile of |diff| within each sequence.
                top_p = float(getattr(cfg, "top_p_perception_tokens", 1.0))
                top_p = max(min(top_p, 1.0), 0.05)
                # Threshold = (1 - top_p) quantile of lp_diff over response tokens.
                _diff_resp = lp_diff[resp_mask]
                if _diff_resp.numel() > 0:
                    thr_diff = torch.quantile(_diff_resp, 1.0 - top_p)
                    perc_mask = (lp_diff >= thr_diff) & resp_mask
                    if perc_mask.any():
                        calib_mask = perc_mask
        elif calib_mask_mode == "high_mass":
            # Use response tokens above the median visual mass as a model-agnostic
            # proxy for "perception-relevant" tokens.
            _mass_resp = old_mass[resp_mask]
            if _mass_resp.numel() > 0:
                med = torch.quantile(_mass_resp, 0.5)
                hi_mask = (old_mass >= med) & resp_mask
                if hi_mask.any():
                    calib_mask = hi_mask
        elif calib_mask_mode != "response":
            raise ValueError(f"Unknown attention_floor_calib_mask={calib_mask_mode!r}")

        valid = old_mass[calib_mask]
        if valid.numel() > 200_000:
            idx = torch.randint(0, valid.numel(), (200_000,), device=device)
            valid = valid[idx]

        if valid.numel() == 0:
            local_thr = torch.tensor(float(cfg.attention_old_visual_mass_floor), device=device)
            local_count = torch.zeros((), device=device)
        else:
            local_thr = torch.quantile(valid, q_level)
            local_count = torch.tensor(float(valid.numel()), device=device)

        weighted = local_thr * local_count
        if dist.is_initialized():
            dist.all_reduce(weighted, op=dist.ReduceOp.SUM)
            dist.all_reduce(local_count, op=dist.ReduceOp.SUM)
        denom = local_count.clamp(min=1.0)
        new_thr = float((weighted / denom).item())

        floor_min = float(getattr(cfg, "attention_floor_min", 0.0))
        floor_max = float(getattr(cfg, "attention_floor_max", 1.0))

        # 'per_batch_quantile' mode: directly use this batch's quantile every step,
        # no warmup gate, no EMA. Always drops the bottom q_level fraction of tokens.
        if mode == "per_batch_quantile":
            new_thr_clamped = max(min(new_thr, floor_max), floor_min)
            cfg.attention_old_visual_mass_floor = new_thr_clamped
            metrics["attn/floor_value"].append(new_thr_clamped)
            metrics["attn/floor_proposed_q"].append(new_thr)
            metrics["attn/floor_drop_quantile"].append(q_level)
            return

        if global_step >= warmup:
            metrics["attn/floor_value"].append(float(cfg.attention_old_visual_mass_floor))
            metrics["attn/floor_proposed_q"].append(new_thr)
            metrics["attn/floor_warmup_active"].append(0.0)
            return

        beta = float(getattr(cfg, "attention_floor_ema_beta", 0.5))
        prev = getattr(self, "_calibrated_floor_state", None)
        if prev is None:
            smoothed = new_thr
        else:
            smoothed = beta * prev + (1.0 - beta) * new_thr
        smoothed = max(min(smoothed, floor_max), floor_min)

        self._calibrated_floor_state = smoothed
        cfg.attention_old_visual_mass_floor = smoothed

        metrics["attn/floor_value"].append(smoothed)
        metrics["attn/floor_proposed_q"].append(new_thr)
        metrics["attn/floor_warmup_active"].append(1.0)
        metrics["attn/floor_target_active_frac"].append(target_frac)

    def update_policy(self, data: DataProto) -> dict[str, Any]:
        self.actor_module.train()

        temperature = data.meta_info["temperature"]  # temperature must be in the data.meta_info to avoid slient error
        global_step = int(data.meta_info.get("global_step", 0))
        advantage_shaping_source = getattr(self.config, "advantage_shaping_source", "vppo")
        select_keys = ["input_ids", "attention_mask", "position_ids", "responses", "response_mask"]
        select_keys.extend(["old_log_probs", "ref_log_probs", "advantages"])
        non_tensor_select_keys = ["multi_modal_inputs"]

        use_attention_coupling = getattr(self.config, "use_attention_coupling", False)
        image_token_id = data.meta_info.get("image_token_id", None) if use_attention_coupling else None
        video_token_id = data.meta_info.get("video_token_id", None) if use_attention_coupling else None

        if use_attention_coupling:
            if image_token_id is None and video_token_id is None:
                raise RuntimeError("Attention coupling requires image_token_id or video_token_id in meta_info.")
            select_keys.extend(["old_attn_visual_mass", "old_attn_visual_policy"])

        if self.config.use_vppo_on_perception:
            select_keys.append("aug_log_probs")

        metrics = defaultdict(list)
        # Auto-calibrate attention_old_visual_mass_floor BEFORE any consumer
        # reads it (advantage shaping / divergence calls all read self.config).
        if use_attention_coupling:
            self._calibrate_attention_floor(data, global_step, metrics)

        # Split to make minibatch iterator for updating the actor
        # See PPO paper for details. https://arxiv.org/abs/1707.06347
        mini_batches = data.select(select_keys, non_tensor_select_keys).split(self.config.global_batch_size_per_device)

        for _ in range(self.config.ppo_epochs):
            if self.rank == 0:
                mini_batches = tqdm(mini_batches, desc="Train mini-batches", position=1)

            for mini_batch in mini_batches:
                total_response_tokens = torch.sum(mini_batch.batch["response_mask"])
                dist.all_reduce(total_response_tokens, op=dist.ReduceOp.SUM)

                # Pre-compute sensitivity score statistics over the entire mini-batch for stable normalization.
                global_min_score, global_max_score = None, None
                
                if self.config.use_advantage_shaping:
                    with torch.no_grad():
                        mb_response_mask = mini_batch.batch["response_mask"]
                        valid_scores_mask = mb_response_mask.sum(dim=1) > 0

                        if advantage_shaping_source == "vppo":
                            _, all_scores = self._compute_vppo_advantage_scores(
                                old_log_probs=mini_batch.batch["old_log_probs"],
                                aug_log_probs=mini_batch.batch["aug_log_probs"],
                                response_mask=mb_response_mask,
                            )
                        else:
                            all_scores, _, _ = self._compute_ral_as_scores(
                                old_visual_mass=mini_batch.batch["old_attn_visual_mass"],
                                response_mask=mb_response_mask,
                            )

                        global_min_score, global_max_score = self._compute_advantage_score_range(
                            all_scores,
                            valid_scores_mask,
                        )

                if self.config.dynamic_batching:
                    max_input_len = mini_batch.batch["input_ids"].size(-1)
                    max_token_len = self.config.micro_batch_size_per_device_for_update * max_input_len
                    micro_batches, _ = prepare_dynamic_batch(mini_batch, max_token_len=max_token_len)
                else:
                    micro_batches = mini_batch.split(self.config.micro_batch_size_per_device_for_update)

                if self.rank == 0:
                    micro_batches = tqdm(micro_batches, desc="Update policy", position=2)

                for micro_batch in micro_batches:
                    model_inputs = {**micro_batch.batch, **micro_batch.non_tensor_batch}
                    response_mask = model_inputs["response_mask"]
                    old_log_probs = model_inputs["old_log_probs"]
                    raw_advantages = model_inputs["advantages"]
                    policy_advantages = raw_advantages

                    # Outputs from the forward pass are shaped (bsz, response_length).
                    if use_attention_coupling:
                        enable_attention_capture(detach=False)
                    output = self._forward_micro_batch(model_inputs, temperature=temperature)
                    log_probs = output['log_probs']
                    entropy = output['entropy']

                    vppo_advantage_scores = None
                    ral_as_scores = None
                    ral_as_coverage = None
                    ral_as_active_excess_mean = None

                    current_attn_visual_mass = None
                    current_attn_visual_policy = None
                    if use_attention_coupling:
                        captured = get_captured_attention_state()
                        if not captured:
                            raise RuntimeError("Attention capture is enabled but no current Q/K tensors were captured.")

                        visual_token_mask = build_visual_token_mask(
                            model_inputs["input_ids"],
                            image_token_id=image_token_id,
                            video_token_id=video_token_id,
                        )
                        current_attn_visual_mass, current_attn_visual_policy = compute_visual_attention_summary(
                            query=captured["query"],
                            key=captured["key"],
                            response_length=model_inputs["responses"].size(-1),
                            visual_token_mask=visual_token_mask,
                            attention_mask=model_inputs["attention_mask"],
                            is_padding_free=self.config.padding_free,
                        )

                    loss_token_mask = None
                    perception_token_mask = None

                    if self.config.use_vppo_on_entropy:
                        # Use vppo based on entropy at the response level.
                        # For each response, select the top p% of tokens with the highest entropy.
                        top_p = self.config.top_p_entropy_tokens
                        
                        # Calculate the number of tokens to keep for each response in the batch.
                        # 'k' will be a tensor of shape (mini_batch_size,).
                        num_valid_tokens = response_mask.sum(dim=1)
                        k = torch.ceil(num_valid_tokens * top_p).int()

                        # To ensure padded tokens are not selected, we mask their entropy to a very low value.
                        masked_entropy = entropy.clone()
                        masked_entropy[~response_mask.bool()] = -float('inf')

                        # Sort entropies in descending order to find the top-k values and their original indices.
                        sorted_entropy_vals, sorted_indices = torch.sort(masked_entropy, dim=1, descending=True)
                        
                        # Create a tensor representing the rank of each token within its response.
                        range_tensor = torch.arange(entropy.size(1), device=entropy.device).expand_as(entropy)

                        # Create a mask to identify the top k ranked tokens for each response.
                        # k is unsqueezed to (mini_batch_size, 1) to enable broadcasting.
                        rank_mask = range_tensor < k.unsqueeze(1)

                        # Scatter the rank_mask back to the original token order to create the final mask.
                        top_p_mask = torch.zeros_like(entropy, dtype=torch.bool)
                        top_p_mask.scatter_(1, sorted_indices, rank_mask)
                        
                        loss_token_mask = top_p_mask.to(entropy.dtype)
                        
                        # The subsequent logging code expects a single `threshold` value.
                        # We will calculate the threshold for each response (the k-th largest entropy)
                        # and then average them for logging purposes.
                        
                        # To avoid index errors for responses where k=0, clamp k at 1 for indexing.
                        k_safe_for_indexing = k.clone().clamp(min=1)
                        threshold_indices = (k_safe_for_indexing - 1).unsqueeze(1)
                        
                        # Gather the threshold value for each response from the sorted entropy values.
                        threshold_per_response = torch.gather(sorted_entropy_vals, 1, threshold_indices.long()).squeeze(1)
                        
                        # For responses where k was originally 0, the threshold is not meaningful, so we ignore them.
                        valid_thresholds = threshold_per_response[k > 0]
                        if valid_thresholds.numel() > 0:
                            threshold = valid_thresholds.mean()
                        else:
                            # Fallback if no tokens are selected in any response.
                            threshold = torch.tensor(0.0, device=entropy.device)

                        # Add logging.
                        with torch.no_grad():
                            num_total_valid_tokens = response_mask.sum()
                            num_selected_tokens = top_p_mask.sum()
                            
                            if num_total_valid_tokens > 0:
                                # Log the actual fraction of tokens used.
                                actual_token_fraction = (num_selected_tokens / num_total_valid_tokens).item()
                                metrics["actor/entropy_token_fraction"].append(actual_token_fraction)
                                
                                # Log the entropy threshold to observe its changes during training.
                                metrics["actor/entropy_threshold"].append(threshold.item())

                                # Log mean entropy for selected tokens.
                                selected_entropies = torch.masked_select(entropy, top_p_mask.bool())
                                if selected_entropies.numel() > 0:
                                    metrics["actor/entropy_mean_selected"].append(selected_entropies.mean().item())
                                    
                                # Log mean entropy for rejected tokens for comparison.
                                rejected_mask = response_mask.bool() & ~top_p_mask.bool()
                                rejected_entropies = torch.masked_select(entropy, rejected_mask)
                                if rejected_entropies.numel() > 0:
                                    metrics["actor/entropy_mean_rejected"].append(rejected_entropies.mean().item())

                    if self.config.use_vppo_on_perception:
                        # Use vppo based on perception: Calculate the top p tokens based on perception.
                        top_p = self.config.top_p_perception_tokens
                        
                        aug_log_probs = model_inputs["aug_log_probs"]
                        low_var_kl, vppo_advantage_scores = self._compute_vppo_advantage_scores(
                            old_log_probs=old_log_probs,
                            aug_log_probs=aug_log_probs,
                            response_mask=response_mask,
                        )

                        low_var_kl_for_sort = low_var_kl.clone()
                        invalid_mask = ~response_mask.bool()
                        low_var_kl_for_sort[invalid_mask] = -torch.inf

                        # Calculate the number of tokens to keep for each response.
                        num_valid_tokens = response_mask.sum(dim=1)
                        k = torch.ceil(num_valid_tokens * top_p).int()

                        # Sort the perception differences in descending order to get values and original indices.
                        sorted_vals, sorted_indices = torch.sort(low_var_kl_for_sort, dim=1, descending=True)
                        
                        # Create a rank mask to identify the top k positions in each response.
                        range_tensor = torch.arange(low_var_kl_for_sort.size(1), device=low_var_kl_for_sort.device).expand_as(low_var_kl_for_sort)
                        rank_mask = range_tensor < k.unsqueeze(1)

                        # Use scatter to map the rank mask back to the original token order, creating the final perception mask.
                        top_p_mask = torch.zeros_like(low_var_kl_for_sort, dtype=torch.bool)
                        top_p_mask.scatter_(1, sorted_indices, rank_mask)
                        
                        top_p_mask = (top_p_mask.bool() & response_mask.bool()).to(log_probs.dtype)
                        perception_token_mask = top_p_mask

                        if loss_token_mask is not None:
                            loss_token_mask = (loss_token_mask.bool() | top_p_mask.bool()).to(log_probs.dtype)
                        else:
                            loss_token_mask = top_p_mask

                        # Calculate an average threshold for logging purposes.
                        # This is the mean of the k-th largest perception difference for each response.
                        k_safe_for_indexing = k.clone().clamp(min=1)
                        threshold_indices = (k_safe_for_indexing - 1).unsqueeze(1)
                        
                        threshold_per_response = torch.gather(sorted_vals, 1, threshold_indices.long()).squeeze(1)
                        
                        valid_thresholds = threshold_per_response[k > 0]
                        if valid_thresholds.numel() > 0:
                            threshold = valid_thresholds.mean()
                        else:
                            threshold = torch.tensor(0.0, device=low_var_kl_for_sort.device)

                        # Add logging.
                        with torch.no_grad():
                            num_total_valid_tokens = response_mask.sum()
                            num_selected_tokens = top_p_mask.sum()
                            
                            if num_total_valid_tokens > 0:
                                actual_token_fraction = (num_selected_tokens / num_total_valid_tokens).item()
                                metrics["actor/perception_token_fraction"].append(actual_token_fraction)
                                metrics["actor/low_var_kl_threshold"].append(threshold.item())

                                selected_low_var_kl = torch.masked_select(low_var_kl, top_p_mask.bool())
                                if selected_low_var_kl.numel() > 0:
                                    metrics["actor/low_var_kl_mean_selected"].append(selected_low_var_kl.mean().item())

                                rejected_mask = response_mask.bool() & ~top_p_mask.bool()
                                rejected_low_var_kl = torch.masked_select(low_var_kl, rejected_mask)
                                if rejected_low_var_kl.numel() > 0:
                                    metrics["actor/low_var_kl_mean_rejected"].append(rejected_low_var_kl.mean().item())

                    if use_attention_coupling and (self.config.use_advantage_shaping or self.config.log_advantage_proxy_alignment):
                        ral_as_scores, ral_as_coverage, ral_as_active_excess_mean = self._compute_ral_as_scores(
                            old_visual_mass=model_inputs["old_attn_visual_mass"],
                            response_mask=response_mask,
                        )

                    if self.config.log_advantage_proxy_alignment:
                        with torch.no_grad():
                            valid_proxy_mask = response_mask.sum(dim=1) > 0
                            self._log_proxy_alignment(
                                metrics,
                                vppo_scores=vppo_advantage_scores,
                                ral_as_scores=ral_as_scores,
                                valid_mask=valid_proxy_mask,
                            )

                    if self.config.use_vppo_on_entropy and self.config.use_vppo_on_perception:
                        # Add combined logging.
                        metrics["actor/combined_token_fraction"].append(
                            (loss_token_mask.sum() / response_mask.sum()).item()
                        )
                        metrics["actor/combined_entropy_mean_selected"].append(
                            torch.masked_select(entropy, loss_token_mask.bool()).mean().item()
                        )
                        metrics["actor/combined_entropy_mean_rejected"].append(
                            torch.masked_select(entropy, response_mask.bool() & ~loss_token_mask.bool()).mean().item()
                        )
                        metrics["actor/combined_perception_mean_selected"].append(
                            torch.masked_select(low_var_kl, loss_token_mask.bool()).mean().item()
                        )
                        metrics["actor/combined_perception_mean_rejected"].append(
                            torch.masked_select(low_var_kl, response_mask.bool() & ~loss_token_mask.bool()).mean().item()
                        )
                            
                    # Apply Advantage Shaping if enabled.
                    if self.config.use_advantage_shaping:
                        with torch.no_grad():
                            valid_scores_mask_micro = response_mask.sum(dim=1) > 0
                            if advantage_shaping_source == "vppo":
                                policy_advantages = self._apply_advantage_shaping(
                                    advantages=raw_advantages,
                                    scores=vppo_advantage_scores,
                                    valid_mask=valid_scores_mask_micro,
                                    global_min_score=global_min_score,
                                    global_max_score=global_max_score,
                                    metrics=metrics,
                                    metric_prefix="sensitivity_score",
                                )
                            else:
                                if valid_scores_mask_micro.any():
                                    metrics["actor/ral_as_coverage_mean"].append(
                                        ral_as_coverage[valid_scores_mask_micro].mean().item()
                                    )
                                    metrics["actor/ral_as_active_excess_mean"].append(
                                        ral_as_active_excess_mean[valid_scores_mask_micro].mean().item()
                                    )
                                policy_advantages = self._apply_advantage_shaping(
                                    advantages=raw_advantages,
                                    scores=ral_as_scores,
                                    valid_mask=valid_scores_mask_micro,
                                    global_min_score=global_min_score,
                                    global_max_score=global_max_score,
                                    metrics=metrics,
                                    metric_prefix="ral_as_score",
                                )

                    pg_loss, pg_metrics = compute_policy_loss(
                        old_log_probs=old_log_probs,
                        log_probs=log_probs,
                        advantages=policy_advantages,
                        response_mask=response_mask,
                        clip_ratio_low=self.config.clip_ratio_low,
                        clip_ratio_high=self.config.clip_ratio_high,
                        clip_ratio_dual=self.config.clip_ratio_dual,
                        loss_type=self.config.loss_type,
                        loss_avg_mode=self.config.loss_avg_mode,
                        loss_token_mask=loss_token_mask
                    )
                    if self.config.use_kl_loss and "ref_log_probs" in model_inputs:
                        ref_log_probs = model_inputs["ref_log_probs"]
                        # compute kl loss
                        kld = compute_kl(
                            log_probs=log_probs,
                            ref_log_probs=ref_log_probs,
                            kl_penalty=self.config.kl_penalty,
                        )
                        kl_loss = average_loss(kld, response_mask, mode=self.config.loss_avg_mode)
                        loss = pg_loss + kl_loss * self.config.kl_coef
                        metrics["actor/kl_loss"] = kl_loss.detach().item()
                        metrics["actor/kl_coef"] = self.config.kl_coef
                    else:
                        loss = pg_loss

                    if self.config.use_entropy_penalty:
                        # Use entropy penalty for training
                        entropy_loss = -VF.masked_mean(log_probs, response_mask)
                        loss = loss + entropy_loss * self.config.entropy_penalty_coef
                        metrics["actor/entropy_penalty_coef"] = self.config.entropy_penalty_coef

                    if use_attention_coupling:
                        if self.config.attention_token_mask_mode == "response":
                            attention_token_mask = response_mask.to(log_probs.dtype)
                        else:
                            attention_token_mask = perception_token_mask

                        if attention_token_mask is None:
                            raise RuntimeError("Attention coupling requires an attention token mask, but none was computed.")
                        if current_attn_visual_mass is None or current_attn_visual_policy is None:
                            raise RuntimeError("Current attention summary is missing while attention coupling is enabled.")
                        if "old_attn_visual_mass" not in model_inputs or "old_attn_visual_policy" not in model_inputs:
                            raise RuntimeError("Old attention summary is missing while attention coupling is enabled.")

                        old_attn_visual_mass = model_inputs["old_attn_visual_mass"]
                        old_attn_visual_policy = model_inputs["old_attn_visual_policy"]

                        if current_attn_visual_mass.shape != old_attn_visual_mass.shape:
                            raise RuntimeError(
                                f"Attention mass shape mismatch: current {tuple(current_attn_visual_mass.shape)} vs old {tuple(old_attn_visual_mass.shape)}."
                            )

                        if current_attn_visual_policy.shape[:2] != old_attn_visual_policy.shape[:2]:
                            raise RuntimeError(
                                "Attention policy batch/response dimensions do not match between current and old summaries."
                            )

                        if current_attn_visual_policy.shape[-1] < old_attn_visual_policy.shape[-1]:
                            current_attn_visual_policy = F.pad(
                                current_attn_visual_policy,
                                (0, old_attn_visual_policy.shape[-1] - current_attn_visual_policy.shape[-1]),
                                value=0.0,
                            )
                        elif current_attn_visual_policy.shape[-1] > old_attn_visual_policy.shape[-1]:
                            raise RuntimeError(
                                "Current attention policy has more visual positions than the cached old attention policy."
                            )

                        total_attn_divergence, q_divergence, rho_divergence, floor_mask, rho_active_mask = compute_attention_divergence(
                            current_visual_mass=current_attn_visual_mass,
                            old_visual_mass=old_attn_visual_mass,
                            current_visual_policy=current_attn_visual_policy,
                            old_visual_policy=old_attn_visual_policy,
                            response_mask=response_mask,
                            summary_mode=self.config.attention_summary_mode,
                            divergence_type=self.config.attention_divergence_type,
                            q_coef=self.config.attention_q_coef,
                            rho_coef=self.config.attention_rho_coef,
                            old_visual_mass_floor=self.config.attention_old_visual_mass_floor,
                        )
                        positive_attn_divergence, positive_rho_weights = compute_positive_attention_divergence(
                            q_divergence=q_divergence,
                            rho_divergence=rho_divergence,
                            old_visual_mass=old_attn_visual_mass,
                            rho_active_mask=rho_active_mask,
                            q_coef=self.config.attention_q_coef,
                            rho_coef=self.config.attention_rho_coef,
                            old_visual_mass_floor=self.config.attention_old_visual_mass_floor,
                            rho_weight_mode=self.config.attention_positive_rho_weight_mode,
                        )

                        valid_response_mask = response_mask.bool()
                        attention_bool_mask = attention_token_mask.bool()
                        has_rho_summary = self.config.attention_summary_mode == "q_rho"
                        rho_candidate_mask = (
                            valid_response_mask & floor_mask if has_rho_summary else torch.zeros_like(valid_response_mask)
                        )

                        positive_multiplier, negative_multiplier = self._compute_attention_weight_multipliers(
                            old_log_probs=old_log_probs,
                            log_probs=log_probs,
                            response_mask=response_mask,
                        )
                        positive_advantages = raw_advantages.clamp(min=0.0)
                        negative_advantages = (-raw_advantages).clamp(min=0.0)
                        negative_candidate_mask = valid_response_mask & attention_bool_mask & (negative_advantages > 0)
                        negative_rho_candidate_mask = (
                            negative_candidate_mask & rho_active_mask if has_rho_summary else torch.zeros_like(valid_response_mask)
                        )
                        negative_target_gap, negative_penalty = compute_negative_divergence_penalty(
                            divergence=rho_divergence,
                            target_divergence=self.config.attention_negative_margin_delta,
                        )

                        positive_attention_terms = positive_advantages * positive_multiplier * positive_attn_divergence
                        positive_attention_terms = positive_attention_terms * attention_token_mask
                        positive_raw_attention_loss = average_loss(
                            positive_attention_terms,
                            response_mask,
                            mode=self.config.loss_avg_mode,
                        )
                        positive_attention_coef = self._compute_attention_coef(pg_loss, positive_raw_attention_loss)
                        weighted_positive_attention_loss = positive_raw_attention_loss * positive_attention_coef

                        negative_raw_attention_loss = positive_raw_attention_loss.new_zeros(())
                        negative_attention_coef = positive_raw_attention_loss.new_zeros(())
                        weighted_negative_attention_loss = positive_raw_attention_loss.new_zeros(())
                        negative_active = False
                        if self.config.attention_use_negative_margin and global_step >= self.config.attention_negative_start_step:
                            negative_attention_terms = (
                                negative_multiplier
                                * negative_penalty
                                * negative_rho_candidate_mask.float()
                            )
                            negative_raw_attention_loss = average_loss(
                                negative_attention_terms,
                                response_mask,
                                mode=self.config.loss_avg_mode,
                            )
                            negative_attention_coef = self._compute_attention_coef(
                                pg_loss,
                                negative_raw_attention_loss,
                                target_rho_override=self.config.attention_negative_target_rho,
                            )
                            weighted_negative_attention_loss = (
                                negative_raw_attention_loss
                                * negative_attention_coef
                                * self.config.attention_negative_coef
                            )
                            negative_active = True

                        raw_attention_loss = positive_raw_attention_loss + negative_raw_attention_loss
                        weighted_attention_loss = weighted_positive_attention_loss + weighted_negative_attention_loss
                        loss = loss + weighted_attention_loss

                        response_token_count = response_mask.sum().clamp(min=1.0)
                        selected_token_fraction = (attention_token_mask.sum() / response_token_count).item()
                        positive_active_mask = valid_response_mask & attention_bool_mask & (positive_advantages > 0)
                        negative_active_mask = negative_rho_candidate_mask if negative_active else torch.zeros_like(valid_response_mask)
                        floor_fraction = ((floor_mask.float() * response_mask).sum() / response_token_count).item()
                        rho_candidate_fraction = (rho_candidate_mask.float().sum() / response_token_count).item()
                        rho_active_fraction = (rho_active_mask.float().sum() / response_token_count).item()
                        old_mass_quantiles = compute_masked_quantiles(old_attn_visual_mass, valid_response_mask)
                        current_mass_quantiles = compute_masked_quantiles(current_attn_visual_mass, valid_response_mask)
                        positive_weight_quantiles = compute_masked_quantiles(positive_rho_weights, rho_active_mask)

                        metrics["attn/q_div_mean"].append(VF.masked_mean(q_divergence, response_mask).item())
                        if rho_active_mask.any():
                            metrics["attn/rho_div_mean"].append(rho_divergence[rho_active_mask].mean().item())
                            metrics["attn/positive_rho_weight_mean"].append(positive_rho_weights[rho_active_mask].mean().item())
                            metrics["attn/positive_rho_weight_p90"].append(positive_weight_quantiles[2].item())
                            metrics["attn/positive_rho_weight_p95"].append(positive_weight_quantiles[3].item())
                        else:
                            metrics["attn/rho_div_mean"].append(0.0)
                            metrics["attn/positive_rho_weight_mean"].append(0.0)
                            metrics["attn/positive_rho_weight_p90"].append(0.0)
                            metrics["attn/positive_rho_weight_p95"].append(0.0)
                        if negative_rho_candidate_mask.any():
                            negative_div_mean = rho_divergence[negative_rho_candidate_mask].mean().item()
                            metrics["attn/negative_div_mean"].append(negative_div_mean)
                            metrics["attn/negative_target_gap_mean"].append(
                                negative_target_gap[negative_rho_candidate_mask].mean().item()
                            )
                            metrics["attn/negative_penalty_mean"].append(
                                negative_penalty[negative_rho_candidate_mask].mean().item()
                            )
                            metrics["attn/negative_margin_saturation_frac"].append(
                                (rho_divergence[negative_rho_candidate_mask] >= self.config.attention_negative_margin_delta)
                                .float()
                                .mean()
                                .item()
                            )
                        else:
                            metrics["attn/negative_div_mean"].append(0.0)
                            metrics["attn/negative_target_gap_mean"].append(0.0)
                            metrics["attn/negative_penalty_mean"].append(0.0)
                            metrics["attn/negative_margin_saturation_frac"].append(0.0)
                        metrics["attn/visual_mass_old_mean"].append(VF.masked_mean(old_attn_visual_mass, response_mask).item())
                        metrics["attn/visual_mass_curr_mean"].append(VF.masked_mean(current_attn_visual_mass, response_mask).item())
                        metrics["attn/visual_mass_old_p50"].append(old_mass_quantiles[0].item())
                        metrics["attn/visual_mass_old_p75"].append(old_mass_quantiles[1].item())
                        metrics["attn/visual_mass_old_p90"].append(old_mass_quantiles[2].item())
                        metrics["attn/visual_mass_old_p95"].append(old_mass_quantiles[3].item())
                        metrics["attn/visual_mass_curr_p50"].append(current_mass_quantiles[0].item())
                        metrics["attn/visual_mass_curr_p75"].append(current_mass_quantiles[1].item())
                        metrics["attn/visual_mass_curr_p90"].append(current_mass_quantiles[2].item())
                        metrics["attn/visual_mass_curr_p95"].append(current_mass_quantiles[3].item())
                        metrics["attn/token_fraction"].append(selected_token_fraction)
                        metrics["attn/positive_active_frac"].append(
                            positive_active_mask.float().sum().item() / response_token_count.item()
                        )
                        metrics["attn/negative_candidate_frac"].append(
                            negative_rho_candidate_mask.float().sum().item() / response_token_count.item()
                        )
                        metrics["attn/negative_active_frac"].append(
                            negative_active_mask.float().sum().item() / response_token_count.item()
                        )
                        metrics["attn/old_visual_floor_frac"].append(floor_fraction)
                        metrics["attn/rho_candidate_frac"].append(rho_candidate_fraction)
                        metrics["attn/rho_active_frac"].append(rho_active_fraction)
                        metrics["attn/coef"].append(positive_attention_coef.detach().item())
                        metrics["attn/negative_coef"].append(negative_attention_coef.detach().item())
                        metrics["attn/positive_raw_loss"].append(positive_raw_attention_loss.detach().item())
                        metrics["attn/positive_weighted_loss"].append(weighted_positive_attention_loss.detach().item())
                        metrics["attn/raw_loss"].append(raw_attention_loss.detach().item())
                        metrics["attn/negative_raw_loss"].append(negative_raw_attention_loss.detach().item())
                        metrics["attn/weighted_loss"].append(weighted_attention_loss.detach().item())
                        metrics["attn/negative_weighted_loss"].append(weighted_negative_attention_loss.detach().item())
                        metrics["attn/positive_pg_ratio"].append(
                            (weighted_positive_attention_loss.detach().abs() / (pg_loss.detach().abs() + 1e-8)).item()
                        )
                        metrics["attn/pg_ratio"].append(
                            (weighted_attention_loss.detach().abs() / (pg_loss.detach().abs() + 1e-8)).item()
                        )
                        metrics["attn/negative_pg_ratio"].append(
                            (weighted_negative_attention_loss.detach().abs() / (pg_loss.detach().abs() + 1e-8)).item()
                        )

                    loss = loss * torch.sum(response_mask) * self.world_size / total_response_tokens
                    loss.backward()

                    if use_attention_coupling:
                        disable_attention_capture()

                    batch_metrics = {f"actor/{k}": v for k, v in pg_metrics.items()}
                    batch_metrics["actor/pg_loss"] = pg_loss.detach().item()
                    append_to_dict(metrics, batch_metrics)

                grad_norm = self._optimizer_step()
                append_to_dict(metrics, {"actor/grad_norm": grad_norm.detach().item()})

        return metrics
