# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""GR00T-N1.7 *specialist*: DINOv3 image encoder + a ~50M action expert.

The stock Gr00tN1d7 is a 3.46B VLA: a ~1.83B Cosmos-Reason2-2B (Qwen3-VL) VLM
backbone + a ~1.62B flow-matching action head. This specialist keeps the GR00T
input contract (video + state) and output contract (40-step action chunk),
**drops the language input**, and swaps both halves for something tiny:

  * Backbone: DINOv3 small_plus (ViT-S+/16, ~28.7M, embed_dim 384) instead of the VLM.
  * Action head: a ~50M flow-matching DiT "action expert" — shrunk via hidden_size,
    input_embedding_dim, DiT depth, and (critically) `max_num_embodiments=1`.

Why E=1 matters: the state/action encoders+decoder hold *per-embodiment* weights
(CategorySpecificLinear, MultiEmbodimentActionEncoder), scaling ×max_num_embodiments
(32 in the stock model). At E=1 those become a single small MLP set (~1.5M total),
so the DiT itself is the ~50M expert. The embodiment_id input is still accepted and
used (always 0) — the I/O contract is unchanged.

Sizing (measured): action head = 50.1M  (DiT 44.5M + VL self-attn 3.5M + encoders ~2M),
DINOv3 encoder 28.7M  ->  full specialist ~78.8M params (vs 3.46B).
"""

import logging

import torch
from transformers import PreTrainedModel
import tree

from gr00t.configs.model.gr00t_n1d7 import Gr00tN1d7Config
from gr00t.model.gr00t_n1d7.gr00t_n1d7 import Gr00tN1d7, Gr00tN1d7ActionHead, get_backbone_cls


logger = logging.getLogger(__name__)


def make_specialist_config(
    dinov3_model: str = "vit_small_plus_patch16_dinov3",
    backbone_embedding_dim: int = 384,  # DINOv3 small_plus embed_dim (no projection)
    hidden_size: int = 512,
    input_embedding_dim: int = 512,
    dit_num_layers: int = 12,  # -> ~50.1M action head (DiT 44.5M)
    dit_num_heads: int = 8,
    dit_head_dim: int = 64,  # inner_dim = 8 * 64 = 512
    vl_self_attention_layers: int = 2,
    image_size: int = 256,
    pretrained_backbone: bool = False,
    dinov3_weights: str | None = None,
    **overrides,
) -> Gr00tN1d7Config:
    """Build a Gr00tN1d7Config for the DINOv3 + ~50M-action-expert specialist.

    Input/output contract is preserved: max_state_dim/max_action_dim=132,
    action_horizon=40, state_history_length=1. Pass `**overrides` to tweak any field.
    """
    cfg = Gr00tN1d7Config(
        # --- route the backbone to DINOv3 (image-only, no VLM) ---
        model_name=dinov3_model,
        backbone_model_type="dinov3",
        backbone_embedding_dim=backbone_embedding_dim,
        tune_visual=True,  # DINOv3 trunk trained by default (init from local/official weights, then fine-tuned)
        tune_llm=False,
        use_flash_attention=False,  # sdpa; flash-attn wheel optional
        load_bf16=False,
        image_target_size=(image_size, image_size),
        image_crop_size=None,
        # --- ~50M action expert ---
        hidden_size=hidden_size,
        input_embedding_dim=input_embedding_dim,
        use_alternate_vl_dit=False,  # plain DiT: no text stream to interleave
        use_vlln=True,
        diffusion_model_cfg={
            "positional_embeddings": None,
            "num_layers": dit_num_layers,
            "num_attention_heads": dit_num_heads,
            "attention_head_dim": dit_head_dim,
            "norm_type": "ada_norm",
            "dropout": 0.2,
            "final_dropout": True,
            "output_dim": hidden_size,
            "interleave_self_attention": True,
        },
        # --- single embodiment so the DiT is the real expert ---
        max_num_embodiments=1,
        # --- unchanged I/O contract ---
        max_state_dim=132,
        max_action_dim=132,
        action_horizon=40,
        state_history_length=1,
        num_inference_timesteps=4,
        **overrides,
    )
    # VL self-attention refiner over the DINOv3 tokens (operates at backbone_embedding_dim).
    if vl_self_attention_layers and vl_self_attention_layers > 0:
        cfg.vl_self_attention_cfg = {
            "num_layers": vl_self_attention_layers,
            "num_attention_heads": dit_num_heads,
            "attention_head_dim": backbone_embedding_dim // dit_num_heads,
            # DINOv3 small_plus = 261 tokens/view; allow up to ~3 concatenated views (multi-cam)
            "max_num_positional_embeddings": 1024,
        }
    else:
        cfg.vl_self_attention_cfg = None
    # Remember whether to actually fetch DINOv3 pretrained weights (gated on HF).
    cfg.backbone_pretrained = pretrained_backbone
    cfg.dinov3_weights = dinov3_weights   # local official .pth to init the DINOv3 encoder (optional)
    return cfg


class Gr00tN1d7Specialist(Gr00tN1d7):
    """Gr00tN1d7 with a DINOv3 image backbone and no Qwen text collator.

    Reuses Gr00tN1d7's forward / get_action; overrides construction (DINOv3 backbone,
    no VLM collator) and prepare_input (no text/vlm_content path — the backbone
    consumes `pixel_values` directly).
    """

    config_class = Gr00tN1d7Config

    def __init__(self, config: Gr00tN1d7Config, transformers_loading_kwargs: dict = {}):
        # Skip Gr00tN1d7.__init__ (it builds the Qwen backbone + Qwen collator).
        PreTrainedModel.__init__(self, config)
        self.config = config

        backbone_cls = get_backbone_cls(config)  # -> DinoV3Backbone
        img = config.image_target_size[0] if config.image_target_size else 256
        self.backbone = backbone_cls(
            model_name=config.model_name,
            tune_visual=config.tune_visual,
            use_flash_attention=config.use_flash_attention,
            load_bf16=config.load_bf16,
            backbone_embedding_dim=config.backbone_embedding_dim,
            image_size=img,
            pretrained=getattr(config, "backbone_pretrained", False),
            weights_path=getattr(config, "dinov3_weights", None),
        )
        self.action_head = Gr00tN1d7ActionHead(config)
        self.collator = None  # DINOv3 needs no Qwen processor / text tokenization

    def prepare_input(self, inputs: dict):
        """Split inputs for backbone (pixel_values) vs action head (state/action/...).

        No vlm_content / collator path — language is dropped for the specialist.
        """
        backbone_inputs = self.backbone.prepare_input(inputs)
        action_inputs = self.action_head.prepare_input(inputs)

        def to_device_with_dtype(x):
            if torch.is_floating_point(x):
                return x.to(self.device, dtype=self.dtype)
            return x.to(self.device)

        backbone_inputs = tree.map_structure(to_device_with_dtype, backbone_inputs)
        action_inputs = tree.map_structure(to_device_with_dtype, action_inputs)
        return backbone_inputs, action_inputs
