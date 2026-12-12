# Q1 Motion Filtering, Dual-XML Arm Cleaning & Subset Balancing Methodology

This document details the unified `q1-pipeline` workflow that transforms **4,449** semantically curated UMR clips (`source`, **1,131** official BONES-SEED classes) into **2,108** hardware-feasible 50 Hz clips (`full`, **774** official classes, `0` uncategorized `other` clips) and the **1,090-clip** domain-balanced main training split (`companion`: `965 train / 125 val`, **764** official classes).

## 0. Upfront Semantic Pre-Curation (`q1_pipeline.curator`)

Before physics screening, raw retargeted pools are filtered on exact word boundaries (`q1-pipeline curate`) without modifying source files:

- **Physically infeasible acrobatics**: `handstand` (Q1 has fixed fist hands, no wrist DoF, and 22 Nm arms)
- **Invisible props, furniture & sitting poses**: `box`, `rope`, `table`, `wall`, `door`, `binoculars`, `ball`, `push`, `hole`, `bump`, `sit`, `sitting`
- **Unsuitable semantics for a children's companion robot**: `itching`, `scratch`, `scratching`, `buttock`, `fire`, `rage`, `angry`, `surrender`, `punch`, `slap`, `kozakiewicz`, `trash`

Exact word-boundary matching preserves benign dance moves and fitness actions (`flip`, `shadow_boxing`, `dance_hiphop`, `dance_pull_up`, `jog_butt_kick`, `cheering`).

## 1. Dual-XML Strategy

- **Primary cleaning model (`assets/q1_v3/xml/q1_v3_collision.xml`)**: Official Q1 V3 STL convex-hull shell with `1.0°` inward soft joint limits, ensuring real physical clearance (`8.0 mm`) against torso, head, and thighs.
- **Verification & training model (`assets/q1_v3/xml/q1_v3_mc.xml`)**: Simplified capsule collision model used by MuJoCo-Warp in SuperMimic. The export gate checks candidate upper-body collision pairs on both XMLs; the separate 50 Hz audit below measures the delivered clips.
- **Zero-pose baseline deduction**: Static overlaps at `qpos0` are measured once and deducted (`d_eff = dist + pair_baseline`) so nominal tolerances never trigger false collisions.

## 2. Unified Hardware Feasibility & Physical Screening (`q1_pipeline.screening`)

All surviving actors per class are evaluated without arbitrary top-K truncation (`--top-k 0`). Automated air-pose balance and automated prop gates are disabled by default (`--min-balance-ratio 0.0`, `--exclude-props` off) because prop and sitting exclusions are handled explicitly at semantic pre-curation.

| Gate | Default Threshold | Purpose |
| :-: | :-: | :-: |
| Single-frame joint velocity | `max_joint_vel <= 20.0 rad/s`, `max_arm_vel <= 18.0 rad/s` | Rejects IK singularity flips exceeding Q1 actuator speed (`32 rad/s` URDF limit) |
| Raw arm collision | `arm_coll_max_mm <= 70.0 mm` | Rejects poses buried deep inside torso/head beyond Q1 short-arm reachability |
| Arm limit saturation | `arm_limit_ratio <= 0.35` | Rejects motions constantly pressed against URDF joint stops |
| Severe physics corruption | `lower_coll > 25 mm & > 5%`, `unphysical_floating RMSE > 4.5 cm`, `root_teleport > 0.15 m` | Drops broken retargeting trajectories |

## 3. Frozen-Lower-Body 8 mm Arm Projection (`q1_pipeline.arm_cleaner`)

- **Strict lower-body invariance**: Root pose (7 DoF), legs (12 DoF), and waist (2 DoF) remain strictly unchanged (`lower_body_max_diff <= 1e-12`), preserving gait and balance.
- **Active windowing**: Only frames with effective arm clearance `< 12 mm` (padded `0.24 s` on both sides) enter L-BFGS-B (`max_iters = 45`).
- **Objective**: Joint tracking (`shoulder_roll = 0.35`, `pitch/yaw = 1.0`, `elbow = 1.2`) + delta velocity (`w_vel = 12`) + delta acceleration (`w_acc = 40`) + quadratic 8 mm clearance penalty (`w_coll = 4000`) with analytic MuJoCo Jacobians (`mj_jac`).
- **Strict caps**: Pass 1 (45 Hz subsampled), Pass 2 (120 Hz full-rate polish), and Savitzky-Golay smoothing are anchored to original `q_orig` (`max_arm_delta_deg <= 25.0°`), followed by a post-clean arm velocity check (`<= 18.0 rad/s`).

## 4. 50 Hz SLERP Export & Domain-Balanced Subsets (`q1_pipeline.exporter`, `q1_pipeline.subset_builder`)

- Resamples accepted clips to 50 Hz with hemisphere-aligned quaternion SLERP (`float32`, `(T, 29)`), verified against SuperMimic's NPY/NPZ contract and re-checked for 50 Hz joint velocity compliance.
- Classifies motions via official BONES-SEED `category` (`--metadata-csv`, with calibrated word-boundary fallback for `Baseline` and unmapped stems), eliminating `other` ambiguity (`0` clips in `other`).
- Splits `train` / `val` (`val_ratio = 0.1`, `seed = 0`) strictly by **actor ID** (`__(A\d+)`) to prevent cross-split leakage.
- Outputs two actor-grouped subsets under `work/q1_cleaned/splits/` when running the README commands:
  - **`full` (2,108 clips, 774 official classes, `1,856 train / 252 val`)**: complete hardware-feasible 50 Hz pool (`82` hidden structural-prop / final exclusion clips filtered cleanly via official metadata, `0` 50 Hz velocity rejections).
  - **`companion` (1,090 clips, 764 official classes, `965 train / 125 val`)**: keeps all feasible actors for `companion_gesture` (**34.3%**, 374 clips), plus Top-1 per class for `locomotion` (**35.4%**, 386), `dance` (**21.2%**, 231, uncapped), `high_dynamic` (**7.1%**, 77), and `floor_motion` (**2.0%**, 22), using the group names in the published CSV.

### Original Pipeline Summary for `manifests/companion.csv` (1,090 clips)

The collision rows below come from the original cleaning and export reports. The separate audit immediately after this table re-evaluates the delivered 50 Hz files.

| Metric | Median | p95 | Max | Gate / Target |
| :-: | :-: | :-: | :-: | :-: |
| Raw arm collision (`q1_v3_collision.xml`) | 13.66 mm | 45.27 mm | 69.94 mm | `<= 70.0 mm` |
| Cleaned arm collision (`q1_v3_collision.xml`) | **0.00 mm** | **0.00 mm** | **0.94 mm** | `<= 1.0 mm` |
| Dual-XML verification (`q1_v3_mc.xml`) | **0.00 mm** | **0.00 mm** | **0.89 mm** | `<= 1.0 mm` |
| Max arm joint delta vs. raw UMR | 7.69° | 16.42° | 25.00° | `<= 25.0°` |
| Horizontal CoM XY shift | **0.76 mm** | 2.10 mm | 3.62 mm | Frozen lower body |
| 50 Hz max joint velocity (all 22 DoF) | 10.21 rad/s | 16.44 rad/s | 18.84 rad/s | `<= 20.0 rad/s` |
| 50 Hz max arm velocity (8 arm DoF) | 7.29 rad/s | 15.57 rad/s | 17.80 rad/s | `<= 18.0 rad/s` |

The independent audit of the delivered 50 Hz NPZ files found **1,078/1,090** clips within the 1 mm candidate arm-collision limit on both XMLs. The other 12 clips reached at most **3.40 mm** (11 train, 1 val); no clip exceeded the joint-velocity limits. These figures describe candidate upper-body pairs, not all possible robot contacts. The audit did not modify the fixed training or validation splits.
