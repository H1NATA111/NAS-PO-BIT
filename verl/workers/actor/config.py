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
Actor config
"""

import os
from dataclasses import dataclass, field
from typing import Any, Optional


@dataclass
class ModelConfig:
    model_path: Optional[str] = None
    tokenizer_path: Optional[str] = None
    override_config: dict[str, Any] = field(default_factory=dict)
    enable_gradient_checkpointing: bool = True
    trust_remote_code: bool = True
    freeze_vision_tower: bool = False

    def post_init(self):
        if self.tokenizer_path is None:
            self.tokenizer_path = self.model_path

        if self.model_path is not None and os.path.exists(self.model_path):  # ray job uses absolute path
            self.model_path = os.path.abspath(self.model_path)

        if self.tokenizer_path is not None and os.path.exists(self.tokenizer_path):
            self.tokenizer_path = os.path.abspath(self.tokenizer_path)


@dataclass
class OptimConfig:
    lr: float = 1e-6
    betas: tuple[float, float] = (0.9, 0.999)
    weight_decay: float = 1e-2
    strategy: str = "adamw"
    lr_warmup_ratio: float = 0.0
    lr_warmup_steps: Optional[int] = None
    min_lr_ratio: Optional[float] = None
    warmup_style: str = "constant"
    # below are auto keys
    training_steps: int = field(default=-1, init=False)


@dataclass
class FSDPConfig:
    enable_full_shard: bool = True
    enable_cpu_offload: bool = False
    enable_rank0_init: bool = True
    use_orig_params: bool = False
    torch_dtype: Optional[str] = None
    fsdp_size: int = -1
    mp_param_dtype: str = "bf16"
    mp_reduce_dtype: str = "fp32"
    mp_buffer_dtype: str = "fp32"


@dataclass
class OffloadConfig:
    offload_params: bool = False
    offload_optimizer: bool = False


@dataclass
class ActorConfig:
    strategy: str = "fsdp"
    global_batch_size: int = 256
    """number of samples per minibatch for updating actor"""
    micro_batch_size_per_device_for_update: int = 4
    """number of samples per forward pass for updating actor"""
    micro_batch_size_per_device_for_experience: int = 16
    """number of samples per forward pass for computing log probs"""
    max_grad_norm: float = 1.0
    """number to clip grad norm"""
    clip_ratio_low: float = 0.2
    """clip ratio in PPO & DAPO"""
    clip_ratio_high: float = 0.3
    """clip ratio in PPO & DAPO"""
    clip_ratio_dual: float = 3.0
    """constant C in dual-clip PPO, clips when advantage < -C"""
    loss_avg_mode: str = "token"
    """loss average mode: `token`, `seq`"""
    loss_type: str = "default"
    """loss type: `default`, `gspo`, `cispo`"""
    ppo_epochs: int = 1
    """number of ppo epochs for each rollout batch"""
    padding_free: bool = True
    """use padding-free training"""
    dynamic_batching: bool = True
    """enable dynamic batching"""
    ulysses_size: int = 1
    """ulysses sequence parallel size"""
    use_torch_compile: bool = True
    """enable torch compile"""
    model: ModelConfig = field(default_factory=ModelConfig)
    optim: OptimConfig = field(default_factory=OptimConfig)
    fsdp: FSDPConfig = field(default_factory=FSDPConfig)
    offload: OffloadConfig = field(default_factory=OffloadConfig)
    # below are auto keys
    global_batch_size_per_device: int = field(default=-1, init=False)
    disable_kl: bool = field(default=False, init=False)
    use_kl_loss: bool = field(default=False, init=False)
    kl_penalty: str = field(default="kl", init=False)
    kl_coef: float = field(default=0.0, init=False)

    use_vppo_on_entropy: bool = False
    top_p_entropy_tokens: float = 0.2
    """use vppo based on entropy"""

    use_vppo_on_perception: bool = False
    top_p_perception_tokens: float = 0.2
    """use vppo based on perception"""

    use_entropy_penalty: bool = False
    entropy_penalty_coef: float = 0.06
    """use entropy penalty for training"""

    use_advantage_shaping: bool = False
    advantage_shaping_source: str = "vppo"
    advantage_scaling_min: float = 0.8
    advantage_shaping_ral_excess_mode: str = "sqrt"
    advantage_shaping_ral_coverage_pow: float = 1.0
    log_advantage_proxy_alignment: bool = False
    advantage_proxy_alignment_topk_ratio: float = 0.25

    use_attention_coupling: bool = False
    attention_token_mask_mode: str = "perception"
    attention_summary_mode: str = "q_rho"
    attention_divergence_type: str = "jsd"
    attention_coef_mode: str = "adaptive"
    attention_coef: float = 0.1
    attention_target_rho: float = 0.3
    attention_coef_min: float = 0.0
    attention_coef_max: float = 10.0
    attention_q_coef: float = 1.0
    attention_rho_coef: float = 1.0
    attention_positive_rho_weight_mode: str = "fixed"
    attention_use_negative_margin: bool = False
    attention_negative_start_step: int = 0
    attention_negative_margin_delta: float = 0.003
    attention_negative_coef: float = 1.0
    attention_negative_target_rho: float = 0.01
    attention_old_visual_mass_floor: float = 0.008
    # --- Auto-calibration of attention_old_visual_mass_floor (autofloor) ---
    # When attention_floor_mode != 'manual', the floor tau is set per step
    # to the (1 - target_active_frac)-quantile of `old_attn_visual_mass`
    # over response tokens (DP-averaged), EMA-smoothed during the warmup
    # window and frozen afterwards. Avoids per-model manual tuning.
    attention_floor_mode: str = "manual"
    attention_floor_target_active_frac: float = 0.6
    attention_floor_warmup_steps: int = 5
    attention_floor_ema_beta: float = 0.5
    attention_floor_min: float = 0.0
    attention_floor_max: float = 1.0
    # Which tokens contribute to the quantile estimate for autofloor.
    # 'response'    -> all response tokens (legacy, may be diluted by CoT think).
    # 'perception'  -> only perception tokens (top_p_perception_tokens or aug_log_probs).
    # 'high_mass'   -> response tokens whose old_attn_visual_mass exceeds the median
    #                  (model-agnostic, no perception scoring required).
    attention_floor_calib_mask: str = "response"
    # If >= 0, overrides (1 - attention_floor_target_active_frac) as the
    # quantile level used for floor calibration (intuitive: drop bottom X%).
    # Used by both 'auto_quantile' and 'per_batch_quantile' modes.
    attention_floor_drop_quantile: float = -1.0


@dataclass
class RefConfig:
    strategy: str = "fsdp"
    fsdp: FSDPConfig = field(default_factory=FSDPConfig)
    offload: OffloadConfig = field(default_factory=OffloadConfig)
    # below are auto keys
    micro_batch_size_per_device_for_experience: int = field(default=-1, init=False)
    padding_free: bool = field(default=False, init=False)
    dynamic_batching: bool = field(default=False, init=False)
    ulysses_size: int = field(default=1, init=False)
    use_torch_compile: bool = field(default=True, init=False)
