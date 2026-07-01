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

"""Keypoint backbone for a STATE-BASED GR00T-N1.7 specialist.

A drop-in replacement for the DINOv3 image backbone (`dinov3_backbone.DinoV3Backbone`): instead of
encoding camera images, it encodes a small set of 3D object-centric KEYPOINTS — the manipulated
tool's keypoints + the target screw's keypoints (the object-centric abstraction the SimToolReal RL
expert uses). Everything downstream (the flow-matching action head: vlln + VL self-attention + DiT)
is identical.

Each keypoint becomes one token: `token = Linear(xyz) + type_embed(tool|screw) + pos_embed(i)`, so
the action head cross-attends to N = n_tool + n_screw keypoint tokens exactly like it cross-attends
to vision tokens. Output matches the backbone contract:

    forward(vl_input{"keypoints": [B, N, 3]}) -> BatchFeature{
        "backbone_features":       [B, N, backbone_embedding_dim],
        "backbone_attention_mask": [B, N]  (all valid),
        "image_mask":              [B, N],
    }

No language stream (use a plain DiT, `use_alternate_vl_dit=False`).
"""

import logging

import torch
from torch import nn
from transformers.feature_extraction_utils import BatchFeature


logger = logging.getLogger(__name__)


class KeypointBackbone(torch.nn.Module):
    """Encodes tool + screw keypoints into per-keypoint tokens (matches the DinoV3Backbone interface)."""

    def __init__(
        self,
        n_tool_keypoints: int = 4,
        n_screw_keypoints: int = 4,
        kp_dim: int = 3,
        out_dim: int = 384,        # = backbone_embedding_dim (the action head's cross-attn dim)
        **kwargs,                  # swallow image/qwen-only kwargs (image_size, pretrained, ...)
    ):
        super().__init__()
        self.n_tool = n_tool_keypoints
        self.n_screw = n_screw_keypoints
        self.n_kp = self.n_tool + self.n_screw
        self.embed = nn.Linear(kp_dim, out_dim)
        self.type_embed = nn.Embedding(2, out_dim)        # 0 = tool, 1 = screw/target
        self.pos_embed = nn.Embedding(self.n_kp, out_dim)  # per-keypoint identity
        nn.init.normal_(self.type_embed.weight, std=0.02)
        nn.init.normal_(self.pos_embed.weight, std=0.02)
        # fixed per-token type / position ids (tool keypoints first, then screw keypoints)
        self.register_buffer(
            "type_ids", torch.cat([torch.zeros(self.n_tool, dtype=torch.long),
                                   torch.ones(self.n_screw, dtype=torch.long)]),
            persistent=False)
        self.register_buffer("pos_ids", torch.arange(self.n_kp, dtype=torch.long), persistent=False)
        logger.info("KeypointBackbone: %d tool + %d screw keypoints -> %d-dim tokens",
                    self.n_tool, self.n_screw, out_dim)

    # --- parity with the image backbones (the trainer / action head call these) ---
    def set_trainable_parameters(self, tune_visual: bool = True):  # the keypoint encoder always trains
        for p in self.parameters():
            p.requires_grad = True

    def set_frozen_modules_to_eval_mode(self):
        pass

    def prepare_input(self, batch: dict) -> BatchFeature:
        return BatchFeature(data=batch)

    def forward(self, vl_input: BatchFeature) -> BatchFeature:
        kp = vl_input["keypoints"]  # [B, N, 3] (tool keypoints then screw keypoints)
        bsz, n, _ = kp.shape
        assert n == self.n_kp, f"expected {self.n_kp} keypoints, got {n}"
        tok = (self.embed(kp)
               + self.type_embed(self.type_ids).unsqueeze(0)
               + self.pos_embed(self.pos_ids).unsqueeze(0))  # [B, N, out_dim]
        mask = torch.ones(bsz, n, dtype=torch.bool, device=kp.device)
        return BatchFeature(
            data={
                "backbone_features": tok,
                "backbone_attention_mask": mask,
                "image_mask": mask,
            }
        )
