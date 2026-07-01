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

"""DINOv3 image-only backbone for the GR00T-N1.7 *specialist* model.

This is a drop-in replacement for the ~1.8B-param Qwen3/Cosmos VLM backbone
(`qwen3_backbone.Qwen3Backbone`). It encodes the camera image with a DINOv3
ViT (default: small_plus, ViT-S+/16, ~28.7M params, embed_dim=384) and exposes
the *exact same* backbone contract the action head expects:

    forward(vl_input) -> BatchFeature{
        "backbone_features":       [B, N, backbone_embedding_dim],
        "backbone_attention_mask": [B, N]  (all valid),
        "image_mask":              [B, N]  (all image tokens),
    }

There is no language stream — the specialist drops the text input entirely, so
every output token is a vision token (`image_mask` is all-True). The action head
must therefore be configured with `use_alternate_vl_dit=False` (a plain DiT that
cross-attends to all vision tokens every block; the alternate VL-DiT's text/image
interleaving is meaningless without text).

`pixel_values` are expected to be already preprocessed (resized to the encoder's
`image_size` and ImageNet-normalized) — the same division of labor as the Qwen
backbone, where resize/normalize live in the data transform / collator.
"""

import logging

import torch
from torch import nn
from transformers.feature_extraction_utils import BatchFeature


logger = logging.getLogger(__name__)


class DinoV3Backbone(torch.nn.Module):
    """Image-only DINOv3 backbone matching the Qwen3Backbone interface."""

    def __init__(
        self,
        model_name: str = "vit_small_plus_patch16_dinov3",
        tune_visual: bool = False,
        use_flash_attention: bool = False,  # noqa: ARG002 - kept for signature parity
        load_bf16: bool = False,
        backbone_embedding_dim: int = 384,
        image_size: int = 256,
        pretrained: bool = False,
        weights_path: str | None = None,
        drop_prefix_tokens: bool = False,
        transformers_loading_kwargs: dict = {},  # noqa: ARG002 - signature parity
        **kwargs,  # swallow Qwen-only kwargs (tune_llm, select_layer, reproject_vision, ...)
    ):
        """
        Args:
            model_name: timm DINOv3 model id (e.g. "vit_small_plus_patch16_dinov3").
            tune_visual: whether the DINOv3 trunk is trainable (default: frozen).
            backbone_embedding_dim: feature dim the action head expects. If it differs
                from the ViT embed_dim, a linear projection is added; for small_plus
                (384) and backbone_embedding_dim=384 this is an Identity (no params).
            image_size: square input resolution (resizes the ViT pos-embed grid).
            pretrained: load DINOv3 weights from timm's hub (downloads).
            weights_path: load DINOv3 weights from a LOCAL official `.pth` (Meta format:
                cls_token/storage_tokens/rope_embed/blocks.*.mlp.w1-3). timm's
                checkpoint_filter_fn remaps the official keys -> timm. Takes precedence.
            drop_prefix_tokens: drop the CLS + register tokens, keeping only patch tokens.
        """
        super().__init__()
        try:
            import timm
        except ImportError as e:  # pragma: no cover
            raise ImportError(
                "DinoV3Backbone requires timm (>=1.0.20 for DINOv3). pip install timm"
            ) from e

        overlay = {"pretrained_cfg_overlay": dict(file=weights_path)} if weights_path else {}
        self.model = timm.create_model(
            model_name, pretrained=(pretrained or weights_path is not None),
            num_classes=0, img_size=image_size, **overlay,
        ).eval()
        if weights_path:
            logger.info("DinoV3Backbone: initialized from local weights %s", weights_path)
        self.embed_dim = self.model.embed_dim
        self.num_prefix_tokens = getattr(self.model, "num_prefix_tokens", 0)
        self.drop_prefix_tokens = drop_prefix_tokens
        self.image_size = image_size

        if self.embed_dim != backbone_embedding_dim:
            self.proj = nn.Linear(self.embed_dim, backbone_embedding_dim)
            logger.info(
                "DinoV3Backbone: projecting %d -> %d", self.embed_dim, backbone_embedding_dim
            )
        else:
            self.proj = nn.Identity()

        self.tune_visual = tune_visual
        self.set_trainable_parameters(tune_visual)

        if load_bf16:
            self.model.to(torch.bfloat16)

    def set_trainable_parameters(self, tune_visual: bool):
        self.tune_visual = tune_visual
        for p in self.model.parameters():
            p.requires_grad = tune_visual
        for p in self.proj.parameters():
            p.requires_grad = True  # the projection (if any) is always trainable
        if not any(p.requires_grad for p in self.parameters()):
            logger.warning("No backbone trainable parameters found (frozen DINOv3, Identity proj).")

    def set_frozen_modules_to_eval_mode(self):
        """Keep the frozen trunk in eval mode (dropout/droppath off) during training."""
        if self.training and not self.tune_visual:
            self.model.eval()

    def prepare_input(self, batch: dict) -> BatchFeature:
        return BatchFeature(data=batch)

    def forward(self, vl_input: BatchFeature) -> BatchFeature:
        self.set_frozen_modules_to_eval_mode()
        px = vl_input["pixel_values"]  # [B,3,H,W] (single view) OR [B,V,3,H,W] (multi-view), preprocessed
        if px.dim() == 5:  # multi-view: encode each view with the shared DINOv3, concat tokens
            bsz, V = px.shape[0], px.shape[1]
            px = px.reshape(bsz * V, *px.shape[2:])
        else:
            bsz, V = px.shape[0], 1
        feats = self.model.forward_features(px)  # [B*V, N, embed_dim]
        if self.drop_prefix_tokens and self.num_prefix_tokens > 0:
            feats = feats[:, self.num_prefix_tokens :]
        feats = self.proj(feats)  # [B*V, N, backbone_embedding_dim]
        feats = feats.reshape(bsz, V * feats.shape[1], feats.shape[-1])  # [B, V*N, D] -- views concatenated

        mask = torch.ones(bsz, feats.shape[1], dtype=torch.bool, device=feats.device)
        return BatchFeature(
            data={
                "backbone_features": feats,
                "backbone_attention_mask": mask,
                "image_mask": mask,  # every token is a vision token (no text stream)
            }
        )
