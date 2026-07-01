#!/usr/bin/env python
"""Build + sanity-test the GR00T-N1.7 specialist (DINOv3 encoder + ~50M action expert).

Instantiates the specialist, prints the param breakdown, and runs both a training
forward (flow-matching loss) and an inference get_action() on dummy inputs, asserting
the output action chunk has the unchanged [B, action_horizon=40, action_dim=132] shape.

    cd Isaac-GR00T && source .venv/bin/activate
    python scripts/build_gr00t_specialist.py
"""

import torch

from gr00t.model.gr00t_n1d7.gr00t_n1d7_specialist import (
    Gr00tN1d7Specialist,
    make_specialist_config,
)


def millions(n):
    return f"{n / 1e6:.2f}M"


def count(module, only_trainable=False):
    return sum(p.numel() for p in module.parameters() if (p.requires_grad or not only_trainable))


def main():
    torch.manual_seed(0)
    cfg = make_specialist_config()
    print("=== specialist config (key fields) ===")
    print(f"  model_name           : {cfg.model_name}  (backbone_model_type={cfg.backbone_model_type})")
    print(f"  backbone_embedding_dim: {cfg.backbone_embedding_dim}")
    print(f"  hidden_size / in_emb  : {cfg.hidden_size} / {cfg.input_embedding_dim}")
    print(f"  DiT                   : {cfg.diffusion_model_cfg}")
    print(f"  vl_self_attention_cfg : {cfg.vl_self_attention_cfg}")
    print(f"  use_alternate_vl_dit  : {cfg.use_alternate_vl_dit}")
    print(f"  max_num_embodiments   : {cfg.max_num_embodiments}")
    print(f"  I/O contract          : state={cfg.max_state_dim} action={cfg.max_action_dim} "
          f"horizon={cfg.action_horizon} hist={cfg.state_history_length}")

    model = Gr00tN1d7Specialist(cfg).eval()

    bb = count(model.backbone)
    head = count(model.action_head)
    dit = count(model.action_head.model)
    vlsa = count(model.action_head.vl_self_attention)
    enc = (count(model.action_head.state_encoder)
           + count(model.action_head.action_encoder)
           + count(model.action_head.action_decoder))
    total = count(model)
    print("\n=== parameter breakdown ===")
    print(f"  DINOv3 backbone        : {millions(bb)}")
    print(f"  action head (expert)   : {millions(head)}   <- target ~50M")
    print(f"     - DiT               : {millions(dit)}")
    print(f"     - VL self-attention : {millions(vlsa)}")
    print(f"     - state/act encoders: {millions(enc)}  (E={cfg.max_num_embodiments})")
    print(f"  TOTAL specialist       : {millions(total)}   (vs stock GR00T-N1.7 = 3.46B)")
    print(f"  trainable (DINOv3 froz): {millions(count(model, only_trainable=True))}")

    # ---- dummy batch (unchanged I/O contract; language dropped) ----
    B, S, A, H, T = 2, cfg.max_state_dim, cfg.max_action_dim, cfg.action_horizon, cfg.state_history_length
    img = cfg.image_target_size[0]
    inputs = {
        "pixel_values": torch.randn(B, 3, img, img),          # preprocessed camera image
        "state": torch.randn(B, T, S),                         # proprio state (history=1)
        "action": torch.randn(B, H, A),                        # GT action chunk (training)
        "action_mask": torch.ones(B, H, A),
        "embodiment_id": torch.zeros(B, dtype=torch.long),     # always 0 (single embodiment)
    }

    print("\n=== training forward (flow-matching loss) ===")
    model.train()
    out = model(inputs)
    print(f"  loss = {out['loss'].item():.4f}  (finite: {torch.isfinite(out['loss']).item()})")

    print("\n=== inference get_action() ===")
    model.eval()
    # inference does not take the GT action (passing it would trigger RTC inpainting mode)
    infer_inputs = {k: v for k, v in inputs.items() if k not in ("action", "action_mask")}
    act = model.get_action(infer_inputs)["action_pred"]
    print(f"  action_pred shape = {tuple(act.shape)}  dtype={act.dtype}")
    assert tuple(act.shape) == (B, H, A), f"expected {(B, H, A)}, got {tuple(act.shape)}"
    assert torch.isfinite(act).all(), "non-finite actions"
    print(f"  OK: output chunk is [B={B}, horizon={H}, action_dim={A}] and finite")

    print("\nSUCCESS: specialist instantiates, forwards, and samples actions.")


if __name__ == "__main__":
    main()
