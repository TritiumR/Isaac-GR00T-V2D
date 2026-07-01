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

"""State-based GR00T-N1.7 specialist: object-centric KEYPOINTS instead of RGB images.

Same flow-matching action head (~50M DiT, E=1) and same I/O (proprio state in, 40-step action
chunk out) as the DINOv3 image specialist ([[gr00t-specialist-model]]) — only the perception
input changes: the image + DINOv3 encoder are replaced by the tool keypoints + screw keypoints
(the SimToolReal RL expert's object-centric abstraction) fed through a tiny KeypointBackbone.

Input dict: {"keypoints": [B, N, 3]  (n_tool tool keypoints then n_screw screw keypoints),
             "state": [B, 1, max_state_dim], "embodiment_id": [B]}.
Suggested env sources: tool = `object_keypoints` (4 bbox corners); screw = `goal_keypoints` /
the screw pose (`screw_nom_pos`/`screw_head_world`). Use a consistent frame (e.g. robot-base- or
palm-relative), the same as the expert observation.
"""

import torch
from transformers import PreTrainedModel
import tree

from gr00t.configs.model.gr00t_n1d7 import Gr00tN1d7Config
from gr00t.model.gr00t_n1d7.gr00t_n1d7 import Gr00tN1d7, Gr00tN1d7ActionHead, get_backbone_cls
from gr00t.model.gr00t_n1d7.gr00t_n1d7_specialist import make_specialist_config


def make_keypoint_config(
    n_tool_keypoints: int = 4,
    n_screw_keypoints: int = 4,
    backbone_embedding_dim: int = 384,
    **overrides,
) -> Gr00tN1d7Config:
    """Config for the keypoint policy: identical ~50M action head to the DINOv3 specialist,
    with the backbone routed to KeypointBackbone (no images, no DINOv3 weights)."""
    cfg = make_specialist_config(backbone_embedding_dim=backbone_embedding_dim, **overrides)
    cfg.model_name = "keypoint_policy"
    cfg.backbone_model_type = "keypoint"
    cfg.dinov3_weights = None
    cfg.backbone_pretrained = False
    cfg.n_tool_keypoints = n_tool_keypoints
    cfg.n_screw_keypoints = n_screw_keypoints
    return cfg


def make_simtoolreal_config(
    n_tool_keypoints: int = 4,
    n_screw_keypoints: int = 4,
    backbone_embedding_dim: int = 384,
    **overrides,
) -> Gr00tN1d7Config:
    """Config for the SimToolReal specialist: same keypoint-token backbone + ~50M flow head as the
    keypoint policy, but fed a richer, expert-faithful observation -- PALM-RELATIVE keypoints (tokens)
    plus a 109-dim proprio state (joint_pos + joint_vel + prev_targets + palm pose + fingertips).

    Architecturally identical to make_keypoint_config (the larger state just uses more of the fixed
    max_state_dim=132 budget); only model_name differs, for checkpoint/identity clarity."""
    cfg = make_keypoint_config(n_tool_keypoints=n_tool_keypoints,
                               n_screw_keypoints=n_screw_keypoints,
                               backbone_embedding_dim=backbone_embedding_dim, **overrides)
    cfg.model_name = "simtoolreal_policy"
    return cfg


class Gr00tN1d7KeypointPolicy(Gr00tN1d7):
    """Gr00tN1d7 with a keypoint backbone (tool + screw keypoints) and no Qwen text collator.

    Reuses Gr00tN1d7's forward / get_action; overrides construction (KeypointBackbone, no collator)
    and prepare_input (no text/vlm_content path — the backbone consumes `keypoints` directly).
    """

    config_class = Gr00tN1d7Config

    def __init__(self, config: Gr00tN1d7Config, transformers_loading_kwargs: dict = {}):
        PreTrainedModel.__init__(self, config)
        self.config = config
        backbone_cls = get_backbone_cls(config)  # -> KeypointBackbone
        self.backbone = backbone_cls(
            n_tool_keypoints=getattr(config, "n_tool_keypoints", 4),
            n_screw_keypoints=getattr(config, "n_screw_keypoints", 4),
            out_dim=config.backbone_embedding_dim,
        )
        self.action_head = Gr00tN1d7ActionHead(config)
        self.collator = None  # keypoints need no Qwen processor / text tokenization

    def prepare_input(self, inputs: dict):
        backbone_inputs = self.backbone.prepare_input(inputs)
        action_inputs = self.action_head.prepare_input(inputs)

        def to_device_with_dtype(x):
            if torch.is_floating_point(x):
                return x.to(self.device, dtype=self.dtype)
            return x.to(self.device)

        backbone_inputs = tree.map_structure(to_device_with_dtype, backbone_inputs)
        action_inputs = tree.map_structure(to_device_with_dtype, action_inputs)
        return backbone_inputs, action_inputs
