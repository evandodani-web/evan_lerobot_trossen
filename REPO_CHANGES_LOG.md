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

- **Core lerobot dependency** (always installed):
  ```
  lerobot[vla_jepa,dataset,training,intelrealsense,viz,hardware,matplotlib-dep]
  ```
  - `vla_jepa` — VLA-JEPA policy (transformers, diffusers, qwen-vl-utils).
  - `dataset` + `training` — dataset tooling and wandb/accelerate for training.
  - `intelrealsense` — Intel RealSense camera support.
  - `viz` — `rerun-sdk`, required for `--display_data=true` in rollout commands.
  - `hardware` — `pynput`, `pyserial`, `deepdiff` for keyboard teleop and calibration.
  - `matplotlib-dep` — `matplotlib` + `contourpy` for `tools/plot_joint_torque.py`.
  - These three were added to stop `uv sync` from silently uninstalling packages that had
    drifted into the venv without being explicitly tracked.

- **New `[project.optional-dependencies]` section:**
  ```toml
  [project.optional-dependencies]
  molmoact2 = ["lerobot[molmoact2]"]
  ```
  Defines a root-level `molmoact2` extra so `uv sync --locked --extra molmoact2` resolves.
  `lerobot[molmoact2]` pulls `peft` + `scipy` (plus `transformers`, which is already
  installed via `vla_jepa`). Without this, uv errors with "Extra `molmoact2` is not defined
  in the project's `optional-dependencies` table" because `--extra` always looks at the
  *root* project, not at lerobot's own extras.

- **New `[tool.uv]` section:** `constraint-dependencies = ["trossen-arm==1.9.3"]`.
- **New source pin:** `lerobot = { git = "https://github.com/huggingface/lerobot.git", branch = "main" }`.

### 1.5 `uv.lock`

- Regenerated to resolve all of the above. Currently pins lerobot at git commit
  `536b9621b2d8b0193be71508140701a18f79c953` (HuggingFace `main` as of ~2026-06-24).
- **Important:** a future `uv lock` that pulls a newer `main` will bump the lerobot commit,
  which means a subsequent `uv sync` will reinstall lerobot and **wipe the 4 hand-edits**
  documented in Section 3. Re-apply them from the diffs in that section after any such sync.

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

### 2.3 `_train_view_samples/`
Sample training camera frames:
- `train_cam_high_first.png`, `train_cam_high_t2s.png`
- `train_cam_right_wrist_first.png`, `train_cam_right_wrist_t2s.png`

---

## 3. Changes to the installed `lerobot` package (apply manually after each `uv sync`)

`lerobot` is installed into `.venv` from git `main` (commit
`536b9621b2d8b0193be71508140701a18f79c953` at time of writing — see
`pyproject.toml` `[tool.uv.sources]`). The changes below were made **inside that installed
package**, so any `uv sync` / reinstall / upgrade wipes them and they must be re-applied.

All paths below are relative to the installed package root, i.e.
`.venv/lib/python3.12/site-packages/lerobot/`. Each change is given as a unified diff (lines
starting with `-` are removed, `+` are added). To find the current package location:

```bash
.venv/bin/python -c "import lerobot, os; print(os.path.dirname(lerobot.__file__))"
```

You can hand-edit each file to match, or save a diff block to a file and apply it with
`patch -p1 -d <lerobot_dir> < the_diff.patch`.

---

### 3.1 `rollout/context.py` — route all motor channels to policy state

**Why:** the rollout state filter kept only `.pos` channels, truncating the policy-facing state
to 14-dim. A model trained with 28-dim state (position + external effort) needs all scalar motor
channels. This keeps **every** scalar channel the robot emits (`.pos`, and when enabled
`.vel` / `.eff` / `.ext_eff`); the action target stays `.pos`-only.

```diff
--- a/rollout/context.py
+++ b/rollout/context.py
@@ -269,9 +269,12 @@
     #         )
 
     # --- 4. Features + action-key reconciliation ---------------------
-    # TODO(Steven):Only ``.pos`` joint features are routed to the policy as state and as the
-    # action target; velocity and torque channels (when present) are kept in
-    # the raw observation but excluded from the policy-facing tensors.
+    # All scalar motor channels the robot is configured to emit (``.pos`` and,
+    # when enabled, ``.vel`` / ``.eff`` / ``.ext_eff``) are routed to the policy
+    # as state. The robot's ``observation_features`` already reflects exactly
+    # which channels are enabled, so the resulting state matches the dataset that
+    # was recorded with the same robot configuration (e.g. position + external
+    # effort). The action target remains ``.pos``-only (see below).
     all_obs_features = robot.observation_features
     # ``observation_features`` values are either a tuple (camera shape) or the
     # ``float`` type itself used as a sentinel for scalar motor features —
@@ -279,7 +282,7 @@
     observation_features_hw = {
         k: v
         for k, v in all_obs_features.items()
-        if isinstance(v, tuple) or (v is float and k.endswith(".pos"))
+        if isinstance(v, tuple) or v is float
     }
     action_features_hw = {k: v for k, v in robot.action_features.items() if k.endswith(".pos")}
```

---

### 3.2 `policies/vla_jepa/configuration_vla_jepa.py` — gripper defaults + multi-gripper dim

**Why:** position-controlled gripper carriages (meters) must stay continuous. Turning the
binarize/pre-snap defaults off means newly trained/saved checkpoints get a clean postprocessor
(no baked-in gripper-snapping). `gripper_dim` is widened to accept a list for bimanual robots
(single arm `6`; bimanual 7-DoF `[6, 13]`).

```diff
--- a/policies/vla_jepa/configuration_vla_jepa.py
+++ b/policies/vla_jepa/configuration_vla_jepa.py
@@ -84,10 +84,17 @@
     repeated_diffusion_steps: int = 8  # independent noise draws per batch item (CogACT-style)
 
     resize_images_to: tuple[int, int] | None = None
-    binarize_gripper_action: bool = True
-    pre_snap_gripper_action: bool = True
+    # Gripper post-processing is OFF by default: most embodiments (e.g. Trossen WidowX AI) use a
+    # position-controlled gripper carriage measured in meters, which must stay continuous and be
+    # un-normalized like any other action dim. Enable these only for embodiments whose gripper
+    # expects a binary/normalized open-close command.
+    binarize_gripper_action: bool = False
+    pre_snap_gripper_action: bool = False
     clip_normalized_actions: bool = True
-    gripper_dim: int = 6
+    # Index (or indices) of the gripper dimension(s) within the action vector. Use a single int
+    # for a one-arm robot (e.g. 6) or a list for multi-arm robots (e.g. [6, 13] for a 7-DoF
+    # bimanual setup). Only used when binarize/pre_snap gripper processing is enabled.
+    gripper_dim: int | list[int] = 6
     gripper_threshold: float = 0.5
     torch_dtype: str = "bfloat16"
```

---

### 3.3 `policies/vla_jepa/processor_vla_jepa.py` — multi-gripper processor steps

**Why:** the gripper steps previously only touched the single index `6` (left gripper), silently
corrupting only the left gripper on bimanual robots. They now iterate over all gripper dimensions
(bounds-checked), via a new `_normalize_gripper_dims()` helper.

```diff
--- a/policies/vla_jepa/processor_vla_jepa.py
+++ b/policies/vla_jepa/processor_vla_jepa.py
@@ -51,28 +51,45 @@
         return features
 
 
+def _normalize_gripper_dims(gripper_dim: int | list[int]) -> list[int]:
+    """Normalize the ``gripper_dim`` config (int or list) to a list of indices.
+
+    Supports one-arm (e.g. ``6``) and multi-arm (e.g. ``[6, 13]``) robots so the
+    gripper steps apply to every gripper dimension present in the action vector.
+    """
+    if isinstance(gripper_dim, int):
+        return [gripper_dim]
+    return list(gripper_dim)
+
+
 @ProcessorStepRegistry.register(name="vla_jepa_pre_snap_gripper")
 class PreSnapGripperProcessorStep(ProcessorStep):
-    """Snaps a gripper dimension to {0, 1} BEFORE unnormalization.
+    """Snaps gripper dimension(s) to {0, 1} BEFORE unnormalization.
 
     Mirrors the original starVLA LIBERO eval:
       normalized[:, gripper_dim] = np.where(normalized[:, gripper_dim] < threshold, 0, 1)
     This ensures the unnormalizer receives an exact binary value, which is
     required when the model was trained with gripper in identity (mask=False)
     space where 0=open and 1=close.
+
+    Accepts a single ``gripper_dim`` (one arm) or a list (multi-arm, e.g. [6, 13]).
+    Each dimension is only modified when present in the action vector.
     """
 
-    def __init__(self, gripper_dim: int = 6, threshold: float = 0.5):
+    def __init__(self, gripper_dim: int | list[int] = 6, threshold: float = 0.5):
         self.gripper_dim = gripper_dim
         self.threshold = threshold
 
     def __call__(self, transition: EnvTransition) -> EnvTransition:
         action = transition.get(TransitionKey.ACTION)
-        if action is not None and action.shape[-1] > self.gripper_dim:
-            transition = dict(transition)
-            a = action.clone()
-            a[..., self.gripper_dim] = (a[..., self.gripper_dim] >= self.threshold).float()
-            transition[TransitionKey.ACTION] = a
+        if action is not None:
+            dims = [d for d in _normalize_gripper_dims(self.gripper_dim) if action.shape[-1] > d]
+            if dims:
+                transition = dict(transition)
+                a = action.clone()
+                for d in dims:
+                    a[..., d] = (a[..., d] >= self.threshold).float()
+                transition[TransitionKey.ACTION] = a
         return transition
 
     def transform_features(self, features):
@@ -81,23 +98,27 @@
 
 @ProcessorStepRegistry.register(name="vla_jepa_binarize_gripper")
 class BinarizeGripperProcessorStep(ProcessorStep):
-    """Binarizes a gripper dimension after unnormalization.
+    """Binarizes gripper dimension(s) after unnormalization.
 
     Maps continuous value to {-1, 1}: > threshold → -1, <= threshold → 1 (matches starVLA convention).
-    Only applied when action has more dimensions than gripper_dim.
+    Accepts a single ``gripper_dim`` (one arm) or a list (multi-arm, e.g. [6, 13]).
+    Each dimension is only modified when present in the action vector.
     """
 
-    def __init__(self, gripper_dim: int = 6, threshold: float = 0.5):
+    def __init__(self, gripper_dim: int | list[int] = 6, threshold: float = 0.5):
         self.gripper_dim = gripper_dim
         self.threshold = threshold
 
     def __call__(self, transition: EnvTransition) -> EnvTransition:
         action = transition.get(TransitionKey.ACTION)
-        if action is not None and action.shape[-1] > self.gripper_dim:
-            transition = dict(transition)
-            a = action.clone()
-            a[..., self.gripper_dim] = 1.0 - 2.0 * (a[..., self.gripper_dim] > self.threshold).float()
-            transition[TransitionKey.ACTION] = a
+        if action is not None:
+            dims = [d for d in _normalize_gripper_dims(self.gripper_dim) if action.shape[-1] > d]
+            if dims:
+                transition = dict(transition)
+                a = action.clone()
+                for d in dims:
+                    a[..., d] = 1.0 - 2.0 * (a[..., d] > self.threshold).float()
+                transition[TransitionKey.ACTION] = a
         return transition
 
     def transform_features(self, features):
```

---

### 3.4 `policies/vla_jepa/modeling_vla_jepa.py` — two-group LR + RTC-compatible signature

**Two independent changes here.** Note the first one (LR schedule) was NOT in the original notes —
it affects **training**, so keep it in mind if you retrain.

1. **Two-group learning-rate schedule** in `get_optim_params()`: Qwen VLM backbone + JEPA
   world-model predictor at `optimizer_lr`; DiT action head (`action_model.*`) at
   `optimizer_lr * 10`, matching the VLA-JEPA paper.
2. **`predict_action_chunk()`** accepts (and ignores) `inference_delay` and
   `prev_chunk_left_over` kwargs so the async RTC engine (`--inference.type=rtc`) can call it.
   Gives plain async chunking (no RTC inpainting yet). Use RTC **replace** mode.

```diff
--- a/policies/vla_jepa/modeling_vla_jepa.py
+++ b/policies/vla_jepa/modeling_vla_jepa.py
@@ -552,12 +552,66 @@
         logs["loss"] = total_loss.detach().item()
         return total_loss, logs
 
-    def get_optim_params(self) -> dict:
-        return self.model.parameters()
+    def get_optim_params(self) -> list[dict]:
+        """
+        Two-group LR schedule matching the VLA-JEPA paper:
+          - Qwen VLM backbone + JEPA world-model predictor: optimizer_lr       (e.g. 1e-5)
+          - DiT action head (action_model.*):                optimizer_lr * 10  (e.g. 1e-4)
+
+        ``optimizer_lr`` is set via --policy.optimizer_lr and flows into AdamWConfig.
+        PyTorch AdamW uses each group's own ``lr`` key, so the global lr in AdamWConfig
+        serves as a fallback only (never reached here since both groups set it explicitly).
+        """
+        backbone_lr = self.config.optimizer_lr
+        action_head_lr = self.config.optimizer_lr * 10
+
+        backbone_params: list = []
+        action_head_params: list = []
+
+        for name, p in self.model.named_parameters():
+            if not p.requires_grad:
+                continue
+            # Qwen VLM backbone and JEPA world-model predictor train at the low LR.
+            # video_encoder is frozen (requires_grad=False) so it never reaches here.
+            if name.startswith("qwen") or name.startswith("video_predictor"):
+                backbone_params.append(p)
+            else:
+                # action_model.* (DiT, action_encoder, action_decoder, state_encoder)
+                action_head_params.append(p)
+
+        return [
+            {"params": backbone_params, "lr": backbone_lr, "name": "backbone"},
+            {"params": action_head_params, "lr": action_head_lr, "name": "action_head"},
+        ]
 
     @torch.no_grad()
-    def predict_action_chunk(self, batch: dict[str, Tensor], noise: Tensor | None = None) -> Tensor:
-        """LeRobot inference: convert → native predict → return as Tensor."""
+    def predict_action_chunk(
+        self,
+        batch: dict[str, Tensor],
+        noise: Tensor | None = None,
+        inference_delay: int | None = None,
+        prev_chunk_left_over: Tensor | None = None,
+    ) -> Tensor:
+        """LeRobot inference: convert → native predict → return as Tensor.
+
+        ``inference_delay`` and ``prev_chunk_left_over`` are accepted so the async
+        RTC inference engine (``--inference.type=rtc``) can call this method, but
+        they are intentionally ignored here: VLA-JEPA does not (yet) implement the
+        real-time-chunking inpainting that blends the previous chunk's leftover
+        prefix into the new chunk. Under RTC this gives plain async chunking — the
+        next chunk is computed in a background thread while the current one streams
+        to the robot — without the soft-masked boundary blending.
+
+        Use RTC **replace** mode (``--inference.rtc.enabled=true``), NOT append. This
+        policy re-predicts the same future horizon ``[t, t+chunk)`` from the current
+        observation on every call, and the RTC thread fires continuously, so append
+        mode balloons the queue with stale overlapping re-predictions (robot runs
+        open-loop on a ~seconds-old plan → large relative-target clamps and stop/go).
+        Replace mode discards the spent prefix and installs the fresh chunk, keeping
+        the queue bounded and current. Give it headroom by lowering ``--fps`` so
+        ``chunk - ceil(latency*fps) >= ceil(latency*fps)`` (e.g. fps=12 for a 7-step
+        chunk at ~0.25 s latency).
+        """
         self.eval()
         self._queues = populate_queues(self._queues, batch, exclude_keys=[ACTION])
```

---

### 3.5 Checkpoint edits (data, not package code)

Also documented in `VLA_JEPA_ROLLOUT_NOTES.md`, made to trained checkpoints (each with a `.bak`):
- `outputs/train/vla_jepa_bimanual_cube_transfer/.../policy_postprocessor.json` — removed
  `pre_snap` + `binarize` gripper steps.
- `outputs/train/vla_jepa_solo_cube_pnp/.../policy_postprocessor.json` — same fix.

These are per-checkpoint JSON files (not part of the `lerobot` package). With change 3.2 in place,
**newly trained** checkpoints no longer bake in those steps, so this manual surgery is only needed
for the older checkpoints above.

---

## 4. Summary table (git-tracked)

| File | Type | Summary |
|------|------|---------|
| `config_bi_widowxai_follower.py` | modified | numpy import; clamp `None`→`1.0` both arms; multiplier `3.0`→`5.0`; add per-arm staged positions (default zeros) |
| `config_widowxai_follower.py` | modified | clamp `5.0`→`2.0`; multiplier `3.0`→`5.0`; staged positions → zero pose |
| `bi_widowxai_follower.py` | modified | pass staged positions into both sub-arm configs |
| `pyproject.toml` | modified | lerobot git dep with viz/hardware/matplotlib extras; `molmoact2` optional-dep; trossen-arm constraint |
| `uv.lock` | modified | regenerated; pins lerobot at `536b9621`; adds peft, scipy, rerun-sdk, pynput, matplotlib, etc. |
| `VLA_JEPA_ROLLOUT_NOTES.md` | new | VLA-JEPA rollout debugging notes |
| `tools/` | new | diagnostic + plotting scripts and a plot |
| `_train_view_samples/` | new | sample training camera frames |
| `REPO_CHANGES_LOG.md` | new | this log |
