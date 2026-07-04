#!/usr/bin/env python
"""Offline grounding diagnostic for the VLA-JEPA bimanual transfer-cube checkpoint.

Goal: determine *why* the deployed policy produces near-random "mean motion" instead of
grasping. It answers two questions without touching the robot:

1. Open-loop fidelity  — on the policy's own training frames, how close are predicted
   action chunks to ground truth? (Is the in-distribution mapping even learned?)
2. Vision vs. state reliance — how much does the predicted action change when we blank the
   camera images vs. when we blank the proprioceptive state? If blanking the images barely
   changes the output, the policy is NOT grounding on vision (it is replaying a
   state/prior-driven average) — which matches the observed "arms wander to the middle and
   wiggle" behavior.

Run (needs the GPU + the trained checkpoint + the local dataset):

    uv run python tools/diagnose_vla_jepa_grounding.py \
        --ckpt ./outputs/train/vla_jepa_bimanual_cube_transfer/checkpoints/last/pretrained_model \
        --dataset-root /home/trossen/.cache/huggingface/lerobot/datasets/trossen-bimanual-transfer-cube-external-effort-no-cam-low \
        --repo-id local/trossen-bimanual-transfer-cube-external-effort-no-cam-low \
        --task "Grab and handover the Rubiks cube to the other arm" \
        --num-samples 24

Interpretation printed at the end. This is a diagnostic, not training code; it loads the
exact saved pre/post-processors so the policy sees inputs identically to the rollout.
"""

from __future__ import annotations

import argparse
import logging

import numpy as np
import torch

from lerobot.configs.policies import PreTrainedConfig
from lerobot.datasets.lerobot_dataset import LeRobotDataset
from lerobot.policies.factory import get_policy_class, make_pre_post_processors

logging.basicConfig(level=logging.INFO, format="%(message)s")
logger = logging.getLogger("grounding_diag")

OBS_STATE = "observation.state"
ACTION = "action"


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--ckpt", required=True, help="Path to the pretrained_model checkpoint dir")
    p.add_argument("--dataset-root", required=True, help="Local LeRobot dataset root")
    p.add_argument("--repo-id", required=True, help="Dataset repo id (e.g. local/...)")
    p.add_argument("--task", required=True, help="Task instruction string (must match training)")
    p.add_argument("--num-samples", type=int, default=24, help="Number of frames to probe")
    p.add_argument("--device", default="cuda")
    p.add_argument("--seed", type=int, default=0)
    return p.parse_args()


def build_obs(item: dict, image_keys: list[str], task: str) -> dict:
    """Assemble a single-frame observation dict the way the rollout would (pre-rename)."""
    obs: dict = {}
    for k in image_keys:
        obs[k] = item[k]
    obs[OBS_STATE] = item[OBS_STATE]
    obs["task"] = task
    return obs


@torch.inference_mode()
def predict_chunk(policy, preprocessor, postprocessor, obs: dict, task: str) -> np.ndarray:
    """Run the full deploy pipeline; return the post-processed action chunk [chunk, action_dim]."""
    processed = preprocessor(dict(obs))
    # `task` can be dropped/altered by batching steps; force a length-1 batch list.
    processed["task"] = [task]
    actions = policy.predict_action_chunk(processed)  # [B=1, chunk, action_dim]
    actions = postprocessor(actions)
    return actions.squeeze(0).detach().float().cpu().numpy()


def main() -> None:
    args = parse_args()
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    device = args.device

    logger.info("Loading policy config + weights from %s ...", args.ckpt)
    policy_cfg = PreTrainedConfig.from_pretrained(args.ckpt)
    policy_cfg.pretrained_path = args.ckpt
    policy_cfg.device = device
    policy_class = get_policy_class(policy_cfg.type)
    policy = policy_class.from_pretrained(args.ckpt, config=policy_cfg)
    policy.to(device)
    policy.eval()

    chunk = policy_cfg.chunk_size
    # Raw dataset image keys (pre-rename): what the rollout feeds in.
    rename_map = {
        "observation.images.cam_high": "observation.images.exterior_1_left",
        "observation.images.cam_right_wrist": "observation.images.exterior_2_left",
    }
    raw_image_keys = list(rename_map.keys())

    logger.info("Loading dataset %s (chunk=%d) ...", args.repo_id, chunk)
    fps = 30
    delta_timestamps = {ACTION: [t / fps for t in range(chunk)]}
    ds = LeRobotDataset(args.repo_id, root=args.dataset_root, delta_timestamps=delta_timestamps)

    logger.info("Building pre/post processors from checkpoint ...")
    preprocessor, postprocessor = make_pre_post_processors(
        policy_cfg,
        pretrained_path=args.ckpt,
        preprocessor_overrides={"device_processor": {"device": device}},
    )

    n = len(ds)
    # Sample interior frames so the [i : i+chunk] GT window is valid.
    idxs = rng.choice(np.arange(0, max(1, n - chunk)), size=min(args.num_samples, n - chunk), replace=False)

    openloop_err = []          # raw-unit RMSE between pred and GT chunk
    vision_deltas = []         # ||pred(real img) - pred(blank img)||  per action step
    state_deltas = []          # ||pred(real state) - pred(blank state)||
    gt_actions = []            # to estimate natural action variability (reference scale)
    pred_first_actions = []    # first predicted action per sample (for spread)

    for j, i in enumerate(idxs):
        item = ds[int(i)]
        obs = build_obs(item, raw_image_keys, args.task)
        gt_chunk = item[ACTION].detach().float().cpu().numpy()  # [chunk, action_dim]
        gt_actions.append(gt_chunk[0])

        pred = predict_chunk(policy, preprocessor, postprocessor, obs, args.task)
        m = min(len(pred), len(gt_chunk))
        openloop_err.append(float(np.sqrt(np.mean((pred[:m] - gt_chunk[:m]) ** 2))))
        pred_first_actions.append(pred[0])

        # --- vision ablation: blank both images ---
        obs_blank_img = dict(obs)
        for k in raw_image_keys:
            obs_blank_img[k] = torch.zeros_like(obs[k])
        pred_bi = predict_chunk(policy, preprocessor, postprocessor, obs_blank_img, args.task)
        vision_deltas.append(float(np.sqrt(np.mean((pred[:m] - pred_bi[:m]) ** 2))))

        # --- state ablation: blank the proprioceptive state ---
        obs_blank_state = dict(obs)
        obs_blank_state[OBS_STATE] = torch.zeros_like(obs[OBS_STATE])
        pred_bs = predict_chunk(policy, preprocessor, postprocessor, obs_blank_state, args.task)
        state_deltas.append(float(np.sqrt(np.mean((pred[:m] - pred_bs[:m]) ** 2))))

        logger.info(
            "[%2d/%2d] frame %6d | openloop_rmse=%.4f | blank-img Δ=%.4f | blank-state Δ=%.4f",
            j + 1, len(idxs), int(i), openloop_err[-1], vision_deltas[-1], state_deltas[-1],
        )

    gt_actions = np.stack(gt_actions)
    pred_first_actions = np.stack(pred_first_actions)
    # Natural action scale: per-dim std across sampled frames, averaged.
    gt_scale = float(np.mean(np.std(gt_actions, axis=0)))
    pred_spread = float(np.mean(np.std(pred_first_actions, axis=0)))

    ol = float(np.mean(openloop_err))
    vd = float(np.mean(vision_deltas))
    sd = float(np.mean(state_deltas))

    logger.info("\n==================== SUMMARY ====================")
    logger.info("samples probed              : %d", len(idxs))
    logger.info("open-loop RMSE (raw units)  : %.4f", ol)
    logger.info("GT action variability (std) : %.4f   <- natural scale of action differences", gt_scale)
    logger.info("predicted-action spread     : %.4f   <- how much predictions vary across frames", pred_spread)
    logger.info("Δ when images blanked       : %.4f   (%.0f%% of GT scale)", vd, 100 * vd / (gt_scale + 1e-9))
    logger.info("Δ when state blanked        : %.4f   (%.0f%% of GT scale)", sd, 100 * sd / (gt_scale + 1e-9))
    logger.info("vision/state reliance ratio : %.2f   (>1 = leans on vision, <1 = leans on state)",
                vd / (sd + 1e-9))

    logger.info("\n---------------- INTERPRETATION ----------------")
    if ol > 1.5 * gt_scale:
        logger.info("• Open-loop error is LARGE vs the action scale → the model didn't even learn the")
        logger.info("  in-distribution mapping well (undertrained / wrong inputs / overfit elsewhere).")
    else:
        logger.info("• Open-loop error is reasonable vs action scale → in-distribution mapping is OK;")
        logger.info("  the failure is closed-loop (compounding / grounding / distribution shift).")
    if vd < 0.25 * gt_scale:
        logger.info("• Blanking the IMAGES barely changes the output → the policy is essentially")
        logger.info("  IGNORING VISION (not grounding on the cube). This explains the random mean motion.")
        logger.info("  Fix is data/recipe: more episodes w/ varied cube positions, augmentation ON,")
        logger.info("  unfreeze the backbone, and add closed-loop eval.")
    elif vd < sd:
        logger.info("• The policy depends MORE on state than on vision → weak visual grounding.")
    else:
        logger.info("• The policy does respond to vision → look at precision/dynamics/state-shift instead.")
    if pred_spread < 0.25 * gt_scale:
        logger.info("• Predictions barely vary across different frames → strong sign of mode-collapse to")
        logger.info("  a single average trajectory.")
    logger.info("=================================================")


if __name__ == "__main__":
    main()
