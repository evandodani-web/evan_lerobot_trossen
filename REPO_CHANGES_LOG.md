# Repo Changes Log

A complete log of everything currently changed in this repository relative to the
last commit (`ca54910 feat: require lerobot>=0.5.1 / Python 3.12 and document async inference`).

This reflects the **actual current working tree** (`git diff` / `git status`), which is the
source of truth. Where it differs from the narrative in `VLA_JEPA_ROLLOUT_NOTES.md`, the values
here win (the notes describe intermediate values that were later changed).

Generated: 2026-07-03.

---

## 0. How to see / undo any of this

```bash
git status                 # overview of what changed
git diff                   # full diff of tracked changes
git stash                  # temporarily shelve ALL tracked changes (recoverable via git stash pop)
git checkout -- <file>     # discard changes to ONE tracked file (destructive)
```

Nothing here has been committed yet — every change below lives only in the working tree.

---

## 1. Tracked files modified

### 1.1 `packages/lerobot_robot_trossen/src/lerobot_robot_trossen/config_bi_widowxai_follower.py`

Bimanual follower robot config.

- **Added import:** `import numpy as np`.
- **Per-step safety clamp added** (was previously disabled):
  - `left_arm_max_relative_target`: `None` → `1.0`
  - `right_arm_max_relative_target`: `None` → `1.0`
  - Rationale (in-code comment): prevents the arm from lurching when a policy's first action
    target is far from the current pose, which can trip a motor/CAN over-speed fault.
- **Smoother motion:** `min_time_to_move_multiplier`: `3.0` → `5.0`.
- **New configurable staged positions** (per arm), applied on connect before the sleep pose:
  - `left_arm_staged_positions` — default `[0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]`
  - `right_arm_staged_positions` — default `[0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]`
  - Order = `[joint_0, joint_1, joint_2, joint_3, joint_4, joint_5, left_carriage_joint]`
    (joints in rad, gripper carriage in m).
  - An alternate "perch" start pose (`[0, np.pi/3, np.pi/6, np.pi/5, 0, 0, 0]`) is present but
    **commented out**.

### 1.2 `packages/lerobot_robot_trossen/src/lerobot_robot_trossen/config_widowxai_follower.py`

Single-arm follower robot config.

- **Tighter safety clamp:** `max_relative_target`: `5.0` → `2.0`.
- **Smoother motion:** `min_time_to_move_multiplier`: `3.0` → `5.0`.
- **Staged positions changed to neutral zero pose:**
  - `staged_positions`: `[0, np.pi/3, np.pi/6, np.pi/5, 0, 0, 0]` → `[0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]`
  - The old perch pose is preserved as a commented-out alternate.
  - Comment updated to describe the joint order.

### 1.3 `packages/lerobot_robot_trossen/src/lerobot_robot_trossen/bi_widowxai_follower.py`

Bimanual follower robot implementation.

- Passes the new staged positions into each sub-arm's `WidowXAIFollowerConfig`:
  - left sub-arm: `staged_positions=config.left_arm_staged_positions`
  - right sub-arm: `staged_positions=config.right_arm_staged_positions`

### 1.4 `pyproject.toml`

- **New dependency:** `lerobot[vla_jepa,dataset,training,intelrealsense]`.
- **New `[tool.uv]` section:** `constraint-dependencies = ["trossen-arm==1.9.3"]`.
- **New source pin:** `lerobot = { git = "https://github.com/huggingface/lerobot.git", branch = "main" }`.

### 1.5 `uv.lock`

- Regenerated to resolve the new `lerobot` git dependency and the `trossen-arm==1.9.3`
  constraint (~998 lines changed). This is a machine-generated lockfile; it tracks the
  `pyproject.toml` changes above.

---

## 2. New (untracked) files

### 2.1 `VLA_JEPA_ROLLOUT_NOTES.md`
Detailed debugging log for running the VLA-JEPA bimanual transfer-cube policy via
`lerobot-rollout` (working commands, problem→cause→fix history, durable-fix notes).
NOTE: some numeric values in this file describe intermediate states and no longer match the
current code — see the header note above.

### 2.2 `tools/`
- `diagnose_vla_jepa_grounding.py` — VLA-JEPA grounding diagnostic script.
- `plot_joint_torque.py` — joint torque plotting script.
- `joint_torque_episode_0.png` — generated plot output.
- `apply_lerobot_patches.sh` — re-applies the `patches/lerobot/*.patch` files to the installed
  `lerobot` package (idempotent). Run after every `uv sync`. See Section 3.

### 2.4 `patches/lerobot/`
Durable patches for the installed `lerobot` package (see Section 3):
- `0001-rollout-context-state-filter.patch`
- `0002-vla_jepa-config-gripper-defaults.patch`
- `0003-vla_jepa-processor-multi-gripper.patch`
- `0004-vla_jepa-modeling-lr-and-rtc.patch`

### 2.3 `_train_view_samples/`
Sample training camera frames:
- `train_cam_high_first.png`, `train_cam_high_t2s.png`
- `train_cam_right_wrist_first.png`, `train_cam_right_wrist_t2s.png`

---

## 3. Patches to the installed `lerobot` package (now durable)

`lerobot` is installed into `.venv` from git `main` (commit
`536b9621b2d8b0193be71508140701a18f79c953` at time of writing — see
`pyproject.toml` `[tool.uv.sources]`). Several fixes/features were hand-edited **inside that
installed package**, so any `uv sync` / reinstall / upgrade wipes them.

These edits are now captured as durable patch files under **`patches/lerobot/`** and re-applied
by **`tools/apply_lerobot_patches.sh`**. Run that script after every `uv sync`.

```bash
./tools/apply_lerobot_patches.sh            # apply (idempotent; skips already-applied)
./tools/apply_lerobot_patches.sh --check    # report applied/missing, no writes
./tools/apply_lerobot_patches.sh --revert   # undo the patches
```

The patches were generated by diffing the edited `.venv` files against the exact pristine
upstream source in the uv git cache, so they are a faithful, minimal record of the changes.

### What each patch does

**`0001-rollout-context-state-filter.patch`** → `lerobot/rollout/context.py`
- The rollout state filter previously kept only `.pos` motor channels for the policy-facing
  state. It now keeps **all** scalar motor channels the robot emits (`.pos` and, when enabled,
  `.vel` / `.eff` / `.ext_eff`). This lets a model trained with e.g. 28-dim state (position +
  external effort) receive the full state at rollout instead of a truncated 14-dim vector.
  Action target stays `.pos`-only.

**`0002-vla_jepa-config-gripper-defaults.patch`** → `lerobot/policies/vla_jepa/configuration_vla_jepa.py`
- `binarize_gripper_action`: `True` → **`False`**
- `pre_snap_gripper_action`: `True` → **`False`**
  (Position-controlled gripper carriages in meters must stay continuous; with these off, newly
  trained/saved checkpoints get a clean postprocessor and don't bake in gripper-snapping steps.)
- `gripper_dim`: `int` → **`int | list[int]`** (single arm `6`; bimanual 7-DoF `[6, 13]`).

**`0003-vla_jepa-processor-multi-gripper.patch`** → `lerobot/policies/vla_jepa/processor_vla_jepa.py`
- Added `_normalize_gripper_dims()` helper.
- `PreSnapGripperProcessorStep` and `BinarizeGripperProcessorStep` now iterate over **all**
  gripper dimensions (bounds-checked). Previously only the single index `6` (left gripper) was
  touched, silently corrupting only the left gripper on bimanual robots.

**`0004-vla_jepa-modeling-lr-and-rtc.patch`** → `lerobot/policies/vla_jepa/modeling_vla_jepa.py`
Two changes:
- **Two-group LR schedule** in `get_optim_params()` (this was NOT in the original notes):
  Qwen VLM backbone + JEPA world-model predictor train at `optimizer_lr`; the DiT action head
  (`action_model.*`) trains at `optimizer_lr * 10`, matching the VLA-JEPA paper.
- **`predict_action_chunk()`** now accepts (and intentionally ignores) `inference_delay` and
  `prev_chunk_left_over` kwargs, so the async RTC engine (`--inference.type=rtc`) can call it.
  Gives plain async chunking (no RTC inpainting yet). Use RTC **replace** mode.

### Checkpoint edits (data, not code — not patch-able)

Also documented in `VLA_JEPA_ROLLOUT_NOTES.md`, made to trained checkpoints (each with a `.bak`):
- `outputs/train/vla_jepa_bimanual_cube_transfer/.../policy_postprocessor.json` — removed
  `pre_snap` + `binarize` gripper steps.
- `outputs/train/vla_jepa_solo_cube_pnp/.../policy_postprocessor.json` — same fix.

These are per-checkpoint JSON files (not part of the `lerobot` package), so they are not covered
by the patch script. With patch `0002` in place, **newly trained** checkpoints no longer bake in
those steps, so this manual surgery is only needed for the older checkpoints above.

---

## 4. Summary table (git-tracked)

| File | Type | Summary |
|------|------|---------|
| `config_bi_widowxai_follower.py` | modified | numpy import; clamp `None`→`1.0` both arms; multiplier `3.0`→`5.0`; add per-arm staged positions (default zeros) |
| `config_widowxai_follower.py` | modified | clamp `5.0`→`2.0`; multiplier `3.0`→`5.0`; staged positions → zero pose |
| `bi_widowxai_follower.py` | modified | pass staged positions into both sub-arm configs |
| `pyproject.toml` | modified | add `lerobot[...]` dep, `trossen-arm==1.9.3` constraint, lerobot git source |
| `uv.lock` | modified | regenerated for new deps |
| `VLA_JEPA_ROLLOUT_NOTES.md` | new | VLA-JEPA rollout debugging notes |
| `tools/` | new | diagnostic + plotting scripts, plot, and `apply_lerobot_patches.sh` |
| `_train_view_samples/` | new | sample training camera frames |
| `patches/lerobot/` | new | durable patches for the installed lerobot package |
| `REPO_CHANGES_LOG.md` | new | this log |
