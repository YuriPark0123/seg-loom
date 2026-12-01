# seg-loom vs. "Masked Visual Actions" (arXiv 2607.19343) robot-mask baselines

Frames: eval + eval_real/i000 + eval_real2/i000, every 20th step, scale 0.5. Each frame is rendered twice, once by MuJoCo (the training renderer) and once by SAPIEN 3 (a renderer the model never saw). The SAPIEN set comes from `scripts/sapien_eval_set.py` and is stored on HF `yrpark/seg-loom` under `xsim/`. That gives 10,165 frames × 3 cameras per renderer. Metric: pixel-pooled IoU over the valid pixels, as in `train_stage1.evaluate`.

Baselines (`scripts/baseline_mva.py`; the mesh renderer is `scripts/mva_render.py`):

| Method | Needs |
|---|---|
| `sam3` | Image only. SAM 3 with the text prompt "robotic arm" (paper option a). |
| `render_calib` | Exact robot model, encoder joints, calibration-size camera error (0.2°, 3 mm, ChArUco-like lens). This is the paper's option (b). |
| `render_calib_approx` | Same as `render_calib`, but with the approximate URDF. |
| `render_rough` | Approximate URDF and an uncalibrated camera (3°, 3 cm). This is the stage-1 input. |
| seg-loom | Approximate URDF and an uncalibrated camera. Uses `stage1_ft_r2`; the evaluation was run on the B200 (HF `yrpark/seg-loom-models`). |

`render_oracle` (true model, true camera) is the renderer check. On the MuJoCo frames its amodal IoU is 1.000. On the SAPIEN frames it is 0.97, because the two renderers tessellate the meshes slightly differently.

## Visible IoU (all / real robots / procedural robots)

| Method | MuJoCo | SAPIEN |
|---|---|---|
| SAM 3 | 0.603 / 0.613 / 0.529 | 0.506 / 0.500 / 0.555 |
| Exact model + calibrated camera | 0.880 / 0.893 / 0.776 | 0.881 / 0.894 / 0.778 |
| Approx URDF + calibrated camera | 0.497 / 0.499 / 0.471 | 0.498 / 0.501 / 0.473 |
| Approx URDF, no calibration | 0.342 / 0.361 / 0.184 | 0.344 / 0.363 / 0.185 |
| **seg-loom** (step 339k; per-camera rows: 247k) | **0.897 / 0.901 / 0.865** | **0.842 / 0.843 / 0.838** |

## Visible IoU per camera, real robots (top / front / wrist)

| Method | MuJoCo | SAPIEN |
|---|---|---|
| SAM 3 | 0.706 / 0.760 / 0.496 | 0.613 / 0.714 / 0.338 |
| Exact model + calibrated camera | 0.868 / 0.862 / 0.922 | 0.868 / 0.859 / 0.925 |
| seg-loom (247k) | 0.886 / 0.898 / 0.902 | 0.875 / 0.882 / 0.816 |

## Amodal IoU (all)

| Method | MuJoCo | SAPIEN |
|---|---|---|
| Exact model + calibrated camera | 0.887 | 0.885 |
| seg-loom (339k) | 0.854 | 0.803 |

## Reading

- **Visible masks, MuJoCo:** seg-loom has neither the exact model nor a calibrated camera, yet it matches the paper's setting (exact model plus calibrated camera) overall (0.897 vs 0.880). It is clearly better on procedural robots (0.865 vs 0.776) and on the top and front cameras.
- **SAPIEN:** seg-loom drops to 0.842, below the calibrated exact-model render (0.881). Almost all of the drop is on the wrist camera (real-robot wrist 0.902 → 0.816). The top and front cameras lose only about 0.01.
- **Calibration without an exact model:** with only the approximate URDF, a well-calibrated camera does not help much (0.50). The URDF error, not the camera, dominates.
- **SAM 3:** it does not need a robot model, but it reaches only 0.5–0.6 and largely misses the gripper in wrist views. It also cannot draw a motion that has not happened yet.
- **Amodal masks:** the calibrated exact-model render is better (0.887 vs 0.854 / 0.803).
- **Open problems:** wrist-camera robustness to the renderer, and the real-robot wrist offsets (skeleton-point error of about 7 px on the real-robot wrist cameras of `eval_real2`).

Files: `xsim_{mujoco,sapien}.json` (merged), `xsim_<renderer>__<split>.json[.sums]` (per split, raw intersection/union sums).
