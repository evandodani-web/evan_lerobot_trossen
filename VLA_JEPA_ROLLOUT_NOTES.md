# VLA-JEPA Bimanual Transfer-Cube — Rollout Debugging Notes

Running a trained **VLA-JEPA** policy on the **bimanual WidowX AI** (Trossen) follower arms via
`lerobot-rollout`, recording an eval/rollout dataset. This file captures every problem hit, the
root cause, and the exact change made to fix it, so the work can be resumed or reverted cleanly.

- Checkpoint: `outputs/train/vla_jepa_bimanual_cube_transfer/checkpoints/last/pretrained_model`
- Training dataset: `trossen-bimanual-transfer-cube-external-effort-no-cam-low`
  (state = **28-dim**: per arm `7 pos + 7 ext_eff`; action = **14-dim** joint positions incl. gripper carriage in meters)
- Task string (must match training EXACTLY): `Grab and handover the Rubiks cube to the other arm`
  (note: "Rubiks", no apostrophe).

---

## Working command (current)

Use `lerobot-rollout` (NOT `lerobot-record`). No `--teleop.*` (autonomous). Repo id must start
with `rollout_`. `--strategy.type=episodic` is required to record.

```bash
uv run lerobot-rollout \
    --robot.type=bi_widowxai_follower_robot \
    --robot.left_arm_ip_address=$FOLLOWER_LEFT_IP_ADDR \
    --robot.right_arm_ip_address=$FOLLOWER_RIGHT_IP_ADDR \
    --robot.id=bimanual_follower \
    --robot.include_effort=false \
    --robot.include_external_effort=true \
    --robot.include_velocity=false \
    --robot.cameras="{
        cam_high: {type: intelrealsense, serial_number_or_name: $CAM_HIGH_SN, width: 640, height: 480, fps: 30},
        cam_right_wrist: {type: intelrealsense, serial_number_or_name: $CAM_RIGHT_WRIST_SN, width: 640, height: 480, fps: 30},
        }" \
    --display_data=true \
    --strategy.type=episodic \
    --inference.type=rtc \
    --inference.rtc.enabled=true \
    --fps=8 \
    --interpolation_multiplier=4 \
    --dataset.repo_id=rollout/rollout_vla-jepa-trossen-bimanual-transfer-cube \
    --dataset.episode_time_s=120 \
    --dataset.push_to_hub=false \
    --dataset.single_task="Grab and handover the Rubiks cube to the other arm" \
    --policy.path=./outputs/train/vla_jepa_bimanual_cube_transfer/checkpoints/last/pretrained_model \
    --policy.device=cuda \
    --policy.num_inference_timesteps=4 \
    --policy.binarize_gripper_action=false \
    --policy.pre_snap_gripper_action=false \
    --rename_map="{\"observation.images.cam_high\": \"observation.images.exterior_1_left\", \"observation.images.cam_right_wrist\": \"observation.images.exterior_2_left\"}"
```

**Smoothness/cadence knobs (added for the choppy-rollout fix — see #9):**
- `--inference.type=rtc --inference.rtc.enabled=true` — async chunking in **replace mode**.
  IMPORTANT: use `enabled=true` (replace), NOT `enabled=false` (append). VLA-JEPA re-predicts the
  *same* future horizon `[t, t+chunk)` from the current obs on every call, and the RTC thread fires
  continuously (chunk=7 ≤ queue_threshold=30). In **append** mode the queue balloons to ~30 actions
  (~2 s of stale plan at 15 Hz) → robot runs open-loop on a stale plan → huge, constant relative-
  target clamps and visible stop/go. **Replace** mode discards the part of the old chunk already
  spent during inference and installs the fresh prediction, keeping the queue bounded and current.
- `--fps=8` — the **slowing / headroom** knob (heavy-slowdown profile, chosen for now in lieu of
  implementing seam-blending). Replace mode leaves `chunk − delay` actions per inference, where
  `delay = ceil(latency × fps)`. At fps=8 with latency ≈ 0.25 s: delay=2 → 5 actions left, lasting
  5/8 ≈ 0.62 s ≫ 0.25 s inference → big queue headroom (no drain) AND chunk seams occur only every
  ~7/8 ≈ 0.88 s. Slowing also makes each replace-seam jump gentler in velocity. Trajectory plays
  ~3-4× slower than demo; policy feedback at 8 Hz (fine for this Markovian, position-conditioned
  policy — see the n_obs_steps=1 note in #9).
- `--interpolation_multiplier=4` — the **smoothing** knob. Runs the control loop at fps×4 = 32 Hz
  and linearly interpolates between consecutive policy actions, so robot commands stay dense/smooth.
  NOTE: interpolation alone does **not** slow the trajectory or add queue headroom (it raises the
  loop rate to keep wall-clock constant); it only smooths. Use `--fps` for headroom, this for smoothness.
- Robot `loop_rate=30` (in the Trossen config) is FIXED and independent of `--fps`: it only sets the
  per-send `min_time_to_move = ln_multiplier/loop_rate = 5/30 ≈ 0.167 s`. So `--fps` changes only how
  often new targets arrive. Keep effective command rate (fps × interp) near 30 Hz (e.g. 8×4=32,
  6×5=30, 10×3=30) so motion stays well-conditioned.
- **Clamp:** `max_relative_target` was raised 0.2 → 0.4 (both arms, in `config_bi_widowxai_follower.py`)
  because 0.2 truncated the fast-approach demo targets every step → clamp-induced zig-zag. 0.4 lets
  the arm track demonstrated speed; safe given the in-distribution staged start + low-fps goal time.
- Tuning: if still seamy/gappy, push slower (`--fps=6 --interpolation_multiplier=5`). If a hard
  periodic pause is more annoying than seam jumps, try plain `--inference.type=sync` at low fps
  (smooth *within* a chunk, no seam skip, but a ~0.25 s stall per chunk). The only true fix for the
  seams is RTC **inpainting** (condition the DiT denoise on `prev_chunk_left_over`) — a model change
  in `action_head.py` / `predict_action_chunk`, currently NOT implemented (RTC prefix kwargs are
  accepted but ignored). Deferred in favor of the heavy-slowdown profile above.

---

## Problem → cause → fix (chronological)

### 1. Alias did "nothing" / `unrecognized arguments`
- **Cause:** the eval command was a single-line bash **alias** using `\ ` line-continuations.
  In a one-line alias, `\ ` becomes a literal escaped space prepended to each arg, so every flag
  arrived as `\ --robot.type=...` and failed to parse.
- **Fix:** use a real multi-line command (or a shell **function**, not an alias). When pasted as a
  true multi-line command with newlines after `\`, it parses correctly.

### 2. `lerobot-record: error: unrecognized arguments: --policy.* --rename_map`
- **Cause:** `lerobot-record` is **data-collection only**. It explicitly rejects `--policy.*`,
  `--rename_map`, and `eval_`-prefixed repo ids (see its `__post_init__`: "use lerobot-rollout").
- **Fix:** switch to **`lerobot-rollout`**, which supports `--policy.*` and `--rename_map`.
  Also removed all `--teleop.*` args (rollout is autonomous; no leader arm).

### 3. Task string mismatch
- **Cause:** alias used `Rubik's` (apostrophe); the dataset task is `Rubiks` (none).
  Language-conditioned policy is sensitive to the exact instruction string.
- **Fix:** use exactly `Grab and handover the Rubiks cube to the other arm`.

### 4. `ValueError: Base strategy does not record data`
- **Cause:** passing `--dataset.*` with the default base strategy, which doesn't record.
- **Fix:** add `--strategy.type=episodic` (mirrors `lerobot-record` behavior; records episodes).

### 5. `ValueError: Dataset names for rollout must start with 'rollout_'`
- **Cause:** rollout enforces a `rollout_` repo-name prefix for deployment datasets.
- **Fix:** `--dataset.repo_id=rollout/rollout_vla-jepa-trossen-bimanual-transfer-cube`.

### 6. `RuntimeError: mat1 and mat2 shapes cannot be multiplied (1x14 and 28x1024)`
- **Cause:** model was trained with **state_dim=28** (per arm `7 pos + 7 ext_eff`), but
  `lerobot-rollout` hard-filtered the policy-facing state to **`.pos` only** (14), dropping the
  external-effort channels. The state encoder expects 28.
- **File changed:** `.venv/lib/python3.12/site-packages/lerobot/rollout/context.py`
  (installed package — see durable-fix note; may be overwritten on reinstall).
- **Change:** in the `observation_features_hw` filter (~line 282), route **all scalar float
  channels** the robot emits (not just `.pos`):
  ```python
  # before
  if isinstance(v, tuple) or (v is float and k.endswith(".pos"))
  # after
  if isinstance(v, tuple) or v is float
  ```
- **Why correct & ordered:** state vector order = `robot.observation_features` insertion order =
  left(`7 pos` → `7 ext_eff`) then right(`7 pos` → `7 ext_eff`), which **exactly** matches the
  dataset's 28-dim `observation.state` names. Default observation processor is identity (passes
  `.ext_eff` through). Action side still filters `.pos` only (action stays 14-dim). The robot
  config flags (`include_velocity/effort/external_effort`) determine which channels exist, so the
  state self-matches whatever was recorded.

### 7. Arms lurched, then `CAN interface failed ... motor 6` (1st time, no clamp)
- **Cause:** the **bimanual** robot config defaulted `*_max_relative_target = None` (NO per-step
  clamp), unlike the single-arm config (`5.0`). Combined with short goal time
  (`min_time_to_move = multiplier/fps = 3/30 = 0.1s`) and a start pose far from the policy's
  expected distribution, the first action was a huge jump executed too fast → motor over-speed →
  CAN fault.
- **Files changed:**
  - `packages/lerobot_robot_trossen/src/lerobot_robot_trossen/config_bi_widowxai_follower.py`
    - `left_arm_max_relative_target`: `None` → **`0.2`**
    - `right_arm_max_relative_target`: `None` → **`0.2`**
    - `min_time_to_move_multiplier`: `3.0` → **`5.0`** (smoother, longer goal time)
    - Added configurable **`left_arm_staged_positions`** / **`right_arm_staged_positions`**,
      defaulting to the dataset's resting "perch" start pose (extracted from all 50 episodes;
      std was tiny, so it's consistent):
      - left:  `[0.066, 0.0743, 0.0104, 0.0152, -0.0032, -0.1287, 0.0]`
      - right: `[0.0103, 0.1194, 0.0069, 0.0443, 0.0551, 0.1395, 0.0002]`
      - order = `[joint_0..joint_5, left_carriage_joint]`; joints rad, gripper carriage m.
  - `packages/lerobot_robot_trossen/src/lerobot_robot_trossen/bi_widowxai_follower.py`
    - pass `staged_positions=config.left_arm_staged_positions` / `..right..` into each sub-arm
      `WidowXAIFollowerConfig`.
- **Effect:** on connect both arms move to the perch pose (in-distribution), and each control step
  is clamped so the policy can't slam the arm.
- **Note:** these defaults also apply to the `record-trossen-bimanual` data-collection alias since
  they live on the shared config. If teleop recording feels laggy, that's why — can scope later.

### 8. Still lurched + `motor 6` fault (2nd time, clamp active) — GRIPPER BUG
- **Symptom:** clamp logs showed `left_carriage_joint: original goal_pos: 1.0` on **every** tick
  (a constant `1.0`). The gripper carriage is in **meters** (dataset range ~`0–0.041`), so a
  command of `1.0` (or clamped `0.2`) is ~25x past its physical limit → motor 6 fault.
  Arm joints (`joint_1=1.24`, etc.) were correctly un-normalized radians; only the **left**
  gripper (index 6) was wrong.
- **Cause:** the saved `policy_postprocessor.json` in the checkpoint contained a
  **`vla_jepa_binarize_gripper`** step (and `vla_jepa_pre_snap_gripper`) — baked in from VLA-JEPA
  config DEFAULTS (`binarize/pre_snap = True`), even though `train_config.json` has both `false`.
  `BinarizeGripperProcessorStep` runs AFTER un-normalization:
  `a[gripper_dim] = 1.0 - 2.0*(a > 0.5)`. The un-normalized gripper (~0.04 m) is always `< 0.5`,
  so it became `1.0` every tick. `gripper_dim=6` also means it only corrupts the LEFT gripper.
  The `--policy.binarize_gripper_action=false` CLI flag did NOT help, because loading from a
  checkpoint rebuilds the pipeline from the saved JSON (`PolicyProcessorPipeline.from_pretrained`)
  and ignores that flag.
- **File changed:** `outputs/train/vla_jepa_bimanual_cube_transfer/checkpoints/last/pretrained_model/policy_postprocessor.json`
  (backup: `policy_postprocessor.json.bak`)
- **Change:** removed the `vla_jepa_pre_snap_gripper` and `vla_jepa_binarize_gripper` steps.
  Pipeline is now `vla_jepa_clip_actions → unnormalizer_processor → device_processor`, so the
  gripper flows `clip → unnormalize → meters` like the arm joints. Verified it loads:
  `['ClipActionsProcessorStep', 'UnnormalizerProcessorStep', 'DeviceProcessorStep']`.
- **Matches training:** `train_config.json` had `binarize_gripper_action=false`,
  `pre_snap_gripper_action=false`, and `normalization_mapping.ACTION=MIN_MAX`.

### 9. Choppy "start–go–start–go" rollout — SYNCHRONOUS CHUNKING
- **Symptom:** robot runs a chunk, freezes ~0.2 s, runs the next chunk, freezes, etc.
  Terminal log shows a steady 21–28 Hz loop punctuated by isolated 4–5 Hz ticks
  (e.g. `4.3 Hz`, `5.1 Hz`, `4.1 Hz` ≈ 0.2–0.24 s) recurring ~every 7 frames.
- **Cause:** the rollout used the **default `sync` inference engine** (no `--inference.type`).
  Sync runs `policy.select_action` inline on the control thread. VLA-JEPA only runs the heavy
  forward (`predict_action_chunk`: Qwen3-VL-2B + VJEPA2 + DiT) when its internal action queue
  drains — i.e. once per `n_action_steps` (= `chunk_size` = 7). So 6/7 ticks just `popleft()`
  a cached action (fast) and the 7th tick **blocks the loop** for the full inference (~0.2 s) →
  the arm gets no new goal during that tick → "stop", then 6 cached actions → "go".
  (Confirmed in `modeling_vla_jepa.py::select_action` lines 576-583 and `inference/sync.py`.)
- **Also seen in the log:**
  - Baseline is already < 30 Hz because `sync.get_action` re-runs the *full* image
    preprocessor (both 640×480 frames → GPU) **and** postprocessor on **every** tick even when
    only popping a cached action; `--display_data=true` (rerun) adds more per-tick cost.
  - "Relative goal position magnitude had to be clamped" fires almost every tick: the 0.2-rad
    clamp trips because each post-stall target is far from the arm's actual position (a big jump),
    which itself amplifies the jerky feel.
- **File changed:** `.venv/.../lerobot/policies/vla_jepa/modeling_vla_jepa.py`
  - `predict_action_chunk(self, batch, noise=None)` →
    `predict_action_chunk(self, batch, noise=None, inference_delay=None, prev_chunk_left_over=None)`.
    The two RTC-only kwargs are accepted and **ignored** (VLA-JEPA has no RTC inpainting yet), so
    the async **RTC engine** (`--inference.type=rtc`) can call it instead of crashing. This gives
    plain **async chunking**: the next chunk is computed in a background thread while the current
    one streams to the robot.
- **How to use:** add to the rollout command:
  ```
  --inference.type=rtc --inference.rtc.enabled=true --fps=12 --interpolation_multiplier=2
  ```
  Use **replace mode** (`enabled=true`), NOT append. VLA-JEPA re-predicts the same horizon each call,
  so **append** (`enabled=false`) balloons the queue (~2 s of stale plan) → big constant clamps +
  stop/go. **Replace** discards the spent prefix and installs the fresh chunk, staying bounded/current.
  See the "Smoothness/cadence knobs" block at the top for the full rationale and headroom math.
  (CORRECTION: an earlier revision of these notes recommended `enabled=false` — that was wrong.)
- **IMPORTANT throughput caveat:** async only *hides* the stall if the policy can produce a chunk
  **faster than the robot executes it**. Here a 7-step chunk @ 30 Hz = ~0.23 s of motion, and one
  inference also ≈ 0.23 s → production ≈ consumption (break-even), so the queue hovers near empty
  and gaps can persist. To get real headroom, pair RTC with one of:
  - **slow consumption (the real headroom knob):** lower `--fps` (e.g. 30 → 15). At 15 Hz a
    7-action chunk lasts ~0.47 s wall-clock > ~0.23 s inference → queue stays ahead, gap closes.
    Trade-off: trajectory plays ~2× slower and policy feedback drops to 15 Hz.
  - **smoothing (NOT headroom):** `--interpolation_multiplier=2` raises the control loop to
    fps×2 and interpolates between policy actions for dense/smooth robot commands. It does **not**
    slow the trajectory or change the queue drain rate (consumption stays at `fps` actions/s), so
    it alone does not close the gap — combine it with the lower `--fps` above. Recommended pairing:
    `--fps=15 --interpolation_multiplier=2` → 30 Hz smooth commands, 2× slow-mo, gap headroom.
  - lower DiT cost: `--policy.num_inference_timesteps=3` (or 2) — backbone (Qwen/VJEPA) cost is
    fixed though, so gains are limited;
  - `--use_torch_compile` is unlikely to help much: `predict_action_chunk` has PIL/numpy in the
    path and will graph-break.
- **Status:** adapter implemented; tune the knobs above on-robot to taste.

---

## Files changed — quick index

| File | Change | Persists across pkg reinstall? |
|------|--------|-------------------------------|
| `.venv/.../lerobot/rollout/context.py` | state filter: keep all scalar floats (pos+ext_eff), not just `.pos` | ❌ (installed pkg) |
| `packages/lerobot_robot_trossen/.../config_bi_widowxai_follower.py` | clamp `0.2`, multiplier `5.0`, add staged positions (perch) | ✅ (workspace pkg) |
| `packages/lerobot_robot_trossen/.../bi_widowxai_follower.py` | pass staged positions to sub-arms | ✅ |
| `outputs/train/vla_jepa_bimanual_cube_transfer/.../policy_postprocessor.json` | remove pre_snap + binarize gripper steps (`.bak` saved) | ✅ (checkpoint; but re-export may regen) |
| `outputs/train/vla_jepa_solo_cube_pnp/.../policy_postprocessor.json` | same fix — remove pre_snap + binarize gripper steps (`.bak` saved) | ✅ (checkpoint; but re-export may regen) |
| `.venv/.../lerobot/policies/vla_jepa/configuration_vla_jepa.py` | flip `binarize`/`pre_snap` gripper defaults → `False`; `gripper_dim` → `int \| list[int]` | ❌ (installed pkg) |
| `.venv/.../lerobot/policies/vla_jepa/processor_vla_jepa.py` | gripper steps handle one OR many gripper dims (1- and 2-arm) | ❌ (installed pkg) |
| `.venv/.../lerobot/policies/vla_jepa/modeling_vla_jepa.py` | `predict_action_chunk` accepts/ignores RTC kwargs → enables `--inference.type=rtc` async chunking | ❌ (installed pkg) |

---

### 10. Solo pick-and-place rollout — camera KeyError + gripper OOB fault

**Context:** testing `vla_jepa_solo_cube_pnp` checkpoint (single-arm, `action_dim=7`, `state_dim=7`,
no external effort) via `lerobot-rollout`.

**Sub-issue A — `KeyError: 'observation.images.exterior_2_left'`**
- **Cause:** the robot camera was configured as `cam_right_wrist` but the rename_map used the
  training-time key `cam_wrist`. The rename never fires, so `exterior_2_left` is never produced.
  Both cameras (`exterior_1_left` from `cam_high`, `exterior_2_left` from the wrist) are required
  by this model — removing the wrist camera is NOT the fix.
- **Fix:** update the rename_map key to match the camera name in the robot config:
  `\"observation.images.cam_right_wrist\": \"observation.images.exterior_2_left\"`.

**Sub-issue B — gripper OOB fault (`position goal 16.88, valid range [-12.5, 12.5]`)**
- **Cause:** same baked-in binarize/pre_snap bug as Issue #8 — every new checkpoint trained from
  the base VLA-JEPA pretrain inherits `binarize_gripper_action=True` defaults in the saved
  `policy_postprocessor.json`, regardless of what `train_config.json` says.
- **File changed:** `outputs/train/vla_jepa_solo_cube_pnp/checkpoints/last/pretrained_model/policy_postprocessor.json`
  (backup: `policy_postprocessor.json.bak`)
- **Change:** removed `vla_jepa_pre_snap_gripper` and `vla_jepa_binarize_gripper` steps.
  Pipeline is now `vla_jepa_clip_actions → unnormalizer_processor → device_processor`.
  The `state_file` key still points to `policy_postprocessor_step_2_unnormalizer_processor.safetensors`
  (the file name doesn't need to match the new step index; the file is loaded by name and still
  exists on disk).

**Rule of thumb:** every new checkpoint trained from the base VLA-JEPA pretrain needs this same
`policy_postprocessor.json` surgery. Apply it immediately after training completes.

**Sub-issue C — bimanual robot type with single-arm model**
- **Cause:** the solo model has `action_dim=7` / `state_dim=7` but `bi_widowxai_follower_robot`
  emits 14 action keys and 14 state dims → shape mismatch in state encoder (same class as Issue #6).
- **Fix:** use `--robot.type=widowxai_follower_robot --robot.ip_address=<ONE_ARM_IP>` (single-arm
  robot type). This gives `action_dim=7` / `state_dim=7` that matches the checkpoint.
  `include_external_effort=false` is correct here — `state_dim=7` means position-only.

**Working solo rollout command:**
```bash
uv run lerobot-rollout \
    --robot.type=widowxai_follower_robot \
    --robot.ip_address=$FOLLOWER_RIGHT_IP_ADDR \
    --robot.id=solo_follower \
    --robot.include_effort=false \
    --robot.include_external_effort=false \
    --robot.include_velocity=false \
    --robot.cameras="{
        cam_high: {type: intelrealsense, serial_number_or_name: $CAM_HIGH_SN, width: 640, height: 480, fps: 30},
        cam_right_wrist: {type: intelrealsense, serial_number_or_name: $CAM_RIGHT_WRIST_SN, width: 640, height: 480, fps: 30},
        }" \
    --display_data=false \
    --strategy.type=episodic \
    --inference.type=sync \
    --fps=15 \
    --dataset.repo_id=rollout/rollout_vla-jepa-trossen-solo-pick-place-cube \
    --dataset.episode_time_s=120 \
    --dataset.push_to_hub=false \
    --dataset.single_task="Grab and handover the Rubiks cube to the other arm" \
    --policy.path=./outputs/train/vla_jepa_solo_cube_pnp/checkpoints/last/pretrained_model \
    --policy.device=cuda \
    --policy.num_inference_timesteps=4 \
    --policy.binarize_gripper_action=false \
    --policy.pre_snap_gripper_action=false \
    --rename_map="{\"observation.images.cam_high\": \"observation.images.exterior_1_left\", \"observation.images.cam_right_wrist\": \"observation.images.exterior_2_left\"}"
```

---

## Open question answered: Do I need to collect a new dataset?

**No.** Every fix is on the **deployment / inference** side (which command, state plumbing, robot
safety/start-pose config, and the checkpoint's post-processing pipeline). The **training dataset is
correct and unchanged** — 28-dim state (pos + ext_eff), 14-dim action with the gripper carriage in
meters. The trained model is fine. The `rollout/rollout_...` dataset that `lerobot-rollout` creates
is just an eval recording for logging the rollout episodes; it is not training data and does not
require re-collection.

---

## Durable fix — IMPLEMENTED (option 3 + multi-gripper)

Done so the gripper steps never get baked into future checkpoints and so gripper handling is
correct for one OR two arms:

1. **Flipped VLA-JEPA config defaults to continuous gripper** in
   `.venv/.../lerobot/policies/vla_jepa/configuration_vla_jepa.py`:
   - `binarize_gripper_action: True → False`
   - `pre_snap_gripper_action: True → False`
   - Rationale: our grippers are position-controlled carriages in meters and must stay continuous
     (clip → unnormalize). With these `False`, `make_vla_jepa_pre_post_processors` will NOT add the
     pre_snap/binarize steps, so a newly trained/saved checkpoint gets a clean postprocessor
     automatically. The continuous path un-normalizes ALL action dims generically, so **both
     grippers are handled correctly for any arm count with no extra config**.
   - The `--policy.binarize_gripper_action=false --policy.pre_snap_gripper_action=false` CLI flags
     are now redundant (still harmless to pass).

2. **Generalized `gripper_dim` to support multiple grippers** so the optional binarize/pre_snap
   path is correct for bimanual too:
   - Config: `gripper_dim: int = 6` → `gripper_dim: int | list[int] = 6`
     (one arm: `6`; bimanual 7-DoF: `[6, 13]`).
   - `processor_vla_jepa.py`: added `_normalize_gripper_dims()`; `PreSnapGripperProcessorStep` and
     `BinarizeGripperProcessorStep` now iterate over all gripper dims present in the action vector
     (bounds-checked per dim). Previously only the single `gripper_dim=6` (left) was touched, which
     silently corrupted only the left gripper on bimanual.
   - Verified: `BinarizeGripperProcessorStep([6,13])` modifies both indices; single-arm default
     still only touches index 6.

NOTE: both vla_jepa files live in the installed package (`.venv`), so a `lerobot` reinstall/upgrade
reverts them (same caveat as `context.py`). Port upstream or keep a local patch/post-install step.

---

## Original durable-fix proposal (kept for reference)

**Goal:** make the checkpoint's saved processors reflect `binarize_gripper_action=false` and
`pre_snap_gripper_action=false`, so the gripper steps never get baked into
`policy_postprocessor.json` (and we don't have to hand-edit checkpoints).

Why it happens: `make_vla_jepa_pre_post_processors` only appends the pre_snap/binarize steps when
`config.pre_snap_gripper_action` / `config.binarize_gripper_action` are True (the VLA-JEPA
DEFAULTS). The saved postprocessor had them despite `train_config.json` showing false — i.e. the
processor was created/saved from a config where these were still at their `True` defaults (likely
the base pretrain config) rather than the resolved training config.

Proposed approaches (pick one):
1. **Fix at save time (preferred):** ensure the training/save path builds processors from the
   *resolved* policy config (with `binarize/pre_snap = false`) so the steps are never written.
   Investigate where the processor is constructed/saved during `lerobot-train` for VLA-JEPA and
   confirm it uses the trained `VLAJEPAConfig`, not defaults.
2. **Re-save processors from a corrected config:** load the checkpoint, rebuild pre/post
   processors via `make_vla_jepa_pre_post_processors(config_with_flags_false, dataset_stats)`,
   and `save_pretrained` over the checkpoint — producing a clean `policy_postprocessor.json`.
3. **Change the VLA-JEPA config defaults** to `binarize_gripper_action=false` /
   `pre_snap_gripper_action=false` IF position-controlled grippers in meters (like WidowX) are the
   common case for this stack. (Has broader implications — only if intended.)

Also reconcile the bimanual gripper handling: `gripper_dim=6` is single-arm logic and only ever
touches index 6, ignoring the right gripper at index 13. If binarize/pre_snap are ever wanted for
this bimanual robot, they'd need to handle BOTH gripper dims (6 and 13).

For the `context.py` state-filter change (installed package): port it upstream or keep a local
patch/post-install step, since a `lerobot` reinstall/upgrade will revert it.
