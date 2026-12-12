# SuperMimic

**English** | [简体中文](README_zh.md)

End-to-end whole-body motion retargeting, hardware-feasible collision cleaning, SuperMimic world-model training, ONNX export, and 3D web visualization for the **Primebot Q1** humanoid robot (88 cm, 22 DoF).

```text
BONES-SEED Human BVH (external private dataset)
  │
  ├─ 1. Retargeting (retargeting/)  Semantically curated 4,449 BONES-SEED clips (1,131 classes) -> UMR on q1_v3_mc.xml (120 Hz)
  ├─ 2. Filter & Clean (pipeline/)  Official metadata + hardware physics gates + 8 mm dual-XML arm clean + 50 Hz SLERP -> 1,090 clips (2,108 feasible, 774 classes)
  ├─ 3. Train & Eval (training/)    SuperMimic world-model training, split evaluation & ONNX export
  └─ 4. Web Viewer (demo/)          Three.js 3D Live Imagination viewer (World model / Goal / MuJoCo)
```

---

## Why This Pipeline?

Primebot Q1 is an 88 cm companion humanoid with short forearms, fixed fist hands, no waist pitch, and narrow shoulder adduction (`shoulder_roll` ~5° inward). Direct retargeting from full-size human mocap produces three major failure modes:

1. **Severe arm self-collision**: Over 90% of raw UMR clips penetrate Q1's real STL torso/head/thigh shell (median 20.3 mm, up to 112.8 mm).
2. **Hardware-infeasible IK flips**: Frame-wise IK near shoulder singularities triggers > 32 rad/s instantaneous arm jumps (exceeding Q1's URDF actuator velocity limit).
3. **Unsuitable semantics & class imbalance**: Acrobatics (`handstand`), invisible props/sitting poses, and companion-unsuitable motions pollute training, while locomotion + dance account for ~70% of raw clips vs. only ~10% companion gestures.

### Data Summary: From 4,449 Curated Source Clips to 1,090 Main-Split Clips

Starting from **4,449** semantically curated UMR clips (**1,131** official BONES-SEED classes, filtered via `q1-pipeline curate` and official BONES-SEED `category` / structural-prop metadata), our unified filtering, 8 mm dual-XML arm cleaning, and balancing pipeline (`q1-pipeline run`, `--top-k 0` keeping all feasible actors) yields a clean three-tier dataset funnel (`0` uncategorized `other` clips, `0` post-gate velocity rejections):

| Dataset | Clips | Train / Val | Official Classes | Composition & Key Guarantees |
| :-: | :-: | :-: | :-: | :-: |
| Curated Source (`manifests/source.csv`) | 4,449 | — | 1,131 | Official BONES-SEED schema (`move_name`, `content_name`, `category`, `actor_uid`, `move_soma_uniform_path`); excludes `handstand`, official structural props, sitting poses, and companion-unsuitable actions |
| Cleaned Full Pool (`manifests/full.csv`) | 2,108 | 1,856 / 252 | 774 | Complete hardware-feasible 50 Hz pool (Companion 17.7%, Locomotion 47.0%, Dance 24.2%, High-Dynamic+Floor 11.0%) |
| **Main Split: `companion` (`manifests/companion.csv`)** | **1,090** | **965 / 125** | **764** | Companion Gestures **34.3%** (374 clips), Locomotion **35.4%** (386), Dance **21.2%** (231), High-Dynamic+Floor **9.1%** (99); 50 Hz audit: **1,078/1,090** clips within the 1 mm arm-collision limit on both XMLs, **0** clips above the joint-velocity limits |

Algorithm details, mathematical formulation, and gate thresholds are documented in [docs/DATA_SCREENING_REPORT.md](docs/DATA_SCREENING_REPORT.md).

Model evaluation uses the fixed **125-clip** `companion` validation split. Keep this split unchanged when comparing checkpoints or training settings.

---

## Repository Layout

| Directory | Purpose |
| :-: | :-: |
| `assets/q1_v3/` | Single source of truth for Q1 V3 MuJoCo XMLs (`q1_v3_mc.xml`, `q1_v3_collision.xml`) and 24 STL meshes |
| `manifests/` | Published motion manifests |
| `retargeting/` | Q1 UMR config & resumable batch launcher (does not vendor upstream UMR) |
| `pipeline/` | Installable `q1-pipeline` Python package (`run`, `curate`, `screen`, `clean`, `export`, `subset`, `audit-50hz`, `export-manifests`, `render`) |
| `training/` | `SuperMimic` training code, 1-GPU/8-GPU configs, split evaluator (`supermimic eval-splits`), ONNX exporter (`supermimic export-onnx`) |
| `demo/` | Three.js `Live Imagination` 3D comparison viewer & cross-platform `serve.py` |
| `tests/` | Unit tests for pipeline gates, training tools, and release hygiene scanner |
| `docs/` | Filtering methodology and technical report |

---

## Quickstart

### 1. Retarget Curated BONES-SEED BVH with UMR

Set up a separate [UMR environment](https://github.com/hanyang9/UMR) and obtain BONES-SEED BVH and SOMA assets under their terms. Stage the exact clips in `source.csv` under `motions_uniform/bvh`, preserving their date folders. The preparation command uses hard links when available and copies across volumes. The launcher skips completed clips by default. Resume with `WORKERS=1` when GPU memory is limited.

The paths below assume BONES-SEED, UMR, and SOMA assets are in sibling directories. Adjust them for your installation.

```bash
python retargeting/scripts/prepare_inputs.py \
  --manifest manifests/source.csv \
  --source-root ../BONES-SEED \
  --output-root work/umr_input

export UMR_REPO_DIR=../UMR
export BONES_SEED_BVH_DIR=work/umr_input/motions_uniform/bvh
export UMR_SOMA_ASSETS_PATH=../soma_assets
export UMR_OUTPUT_ROOT=work/umr

bash retargeting/scripts/run_umr_batch.sh
```

The default Q1 configuration writes clips to `work/umr/q1_v3/`, using filenames like `230101__walk_loop_001__A001_q1_v3.npz`. When processing an existing run, point the pipeline at that run's robot directory.

### 2. Semantic Pre-Curation, Dual-XML Cleaning, 50 Hz Export & Balancing

Place the separately obtained BONES-SEED metadata at `work/input/seed_metadata_v004.csv` before running the pipeline.

```bash
pip install -e ./pipeline

# Optional: exclude handstand, invisible props/sitting, and companion-unsuitable actions
q1-pipeline curate \
  --input-dir work/umr/q1_v3 \
  --output-manifest work/curated_source.csv \
  --excluded-manifest work/curated_excluded.csv

# End-to-end hardware screening (all actors), 8 mm dual-XML clean, 50 Hz export & subsets
q1-pipeline run \
  --manifest work/curated_source.csv \
  --output-dir work/q1_cleaned \
  --metadata-csv work/input/seed_metadata_v004.csv \
  --jobs 16
```

This unified pipeline screens hardware feasibility (`<= 20/18 rad/s`, raw arm pen `<= 70 mm`), runs frozen-lower-body 8 mm dual-XML arm cleaning (`<= 25°` cap), resamples to 50 Hz SLERP NPZ, and writes actor-grouped train/val manifests under `work/q1_cleaned/splits/`.

By default, the pipeline splits `full` by actor and carries the same assignments into `companion`. When pretraining on `full` and fine-tuning on `companion`, add `--lock-val-manifest manifests/companion.csv` to `q1-pipeline run` or `q1-pipeline subset` to keep the historical validation actors out of training. Use the original validation clip list to reproduce the exact 125-clip evaluation.

To regenerate the manifests, write the results to `work/manifests/`.

```bash
q1-pipeline export-manifests \
  --seed-metadata work/input/seed_metadata_v004.csv \
  --curated-manifest work/curated_source.csv \
  --pipeline-dir work/q1_cleaned \
  --output-dir work/manifests
```

### 3. Train, Evaluate Unseen Splits & Export ONNX

Training and evaluation can read the path lists generated by the pipeline. Set either `motion_list` or `motion_dir` in the TOML file; the launcher's `--motion-list` option also overrides the motion source in the existing configs. Generated motion-list entries are relative to the list file, so the `work/` directory can be moved as a unit.

```bash
cd training
uv sync --python 3.13 --group dev --extra onnx

# 20-iteration smoke check, then full single-GPU RTX 4090 run
CUDA_VISIBLE_DEVICES=0 uv run --no-sync supermimic launch --config configs/smoke.toml --gpus 1
CUDA_VISIBLE_DEVICES=0 uv run --no-sync supermimic launch --config configs/train_1gpu.toml --gpus 1

# Evaluate on held-out actors with per-category Markdown report
uv run --no-sync supermimic eval-splits \
  --checkpoint ../work/runs/q1_companion_1gpu/checkpoint_250000.pt \
  --motion-list ../work/q1_cleaned/splits/companion_val.txt \
  --manifest-csv ../manifests/companion.csv \
  --split-name val \
  --device cpu \
  --output-dir ../work/eval_val

# Export deployment policy.onnx + policy.meta.json with numerical parity check
uv run --no-sync supermimic export-onnx \
  --checkpoint ../work/runs/q1_companion_1gpu/checkpoint_250000.pt \
  --output ../work/onnx/q1_companion_250000.onnx
```

#### Tracking Diagnostics

From `training/`, evaluate or compare checkpoints on the same 50 Hz motion list. The CPU tool writes `tracking.json` and `tracking.md`.

```bash
uv run --no-sync supermimic diagnose-tracking \
  --checkpoint ../work/runs/q1_companion_1gpu/checkpoint_250000.pt \
  --motion-list ../work/q1_cleaned/splits/companion_val.txt \
  --manifest-csv ../manifests/companion.csv \
  --eval-mode both --seed 0 --output-dir ../work/runs/q1_companion_1gpu/tracking_250k
```

The report compares a reference-frame start with a standing start and includes a direct reference PD rollout under the same conditions. The post-motion hold measures the ability to settle after the clip. Fine-tuning runs can warm-start from an existing checkpoint via `warm_start` in a TOML config.

From the repo root, audit existing 50 Hz NPZ files and save JSON and Markdown reports. The audit exits with status 1 if a file is invalid or exceeds the arm collision threshold.

```bash
q1-pipeline audit-50hz --input-dir work/q1_cleaned/supermimic_50hz/npz \
  --output-json work/q1_cleaned/audit_50hz.json \
  --output-md work/q1_cleaned/audit_50hz.md
```

### 4. 3D Live Imagination Web Viewer

Generate rollout data with the commands below, then run `python demo/serve.py`. The page reads the local `demo/data/index.json`; without exported data, it shows a setup message.

Replace `clip_name` with the stem of a validation clip. The viewer compares the world model prediction, reference motion, and MuJoCo rollout.

```bash
uv run --project training --no-sync supermimic live-demo \
  --checkpoint work/runs/q1_companion_1gpu/checkpoint_250000.pt \
  --motion work/q1_cleaned/supermimic_50hz/npz/clip_name.npz \
  --output work/live_demo/clip_name.npz \
  --device cuda:0 --max-steps 500

uv run --project training --no-sync python demo/tools/build_demo_dataset.py \
  --robot-xml assets/q1_v3/xml/q1_v3_mc.xml \
  --input-dir work/live_demo

python demo/serve.py --port 8765
```

### 5. Run Tests & Release Hygiene Check

Linux / macOS / Git Bash:

```bash
make test
```

Windows PowerShell (uses `pythonpath` from the root `pyproject.toml`):

```powershell
python -m pytest -p no:cacheprovider tests/pipeline -v
$env:CUDA_VISIBLE_DEVICES = ""
training\.venv\Scripts\python.exe -m pytest -p no:cacheprovider tests/training -v
python tests/check_release_hygiene.py
```

---

## License

- Original code in this repository is licensed under **Apache-2.0** ([LICENSE](LICENSE)); upstream attributions are recorded in [NOTICE](NOTICE).
- Motion manifests use BONES-SEED field names and include split and audit fields where applicable. Raw motion, retargeted trajectories, demo data, and weights are excluded and managed locally under their applicable terms.
- Training data includes Motion Data by [Bones Studio](https://bones.studio/). Use of the underlying dataset is subject to the [BONES-SEED Dataset License Agreement](https://bones.studio/info/seed-license).

| Component | Location / Role | License / Terms |
| :-: | :-: | :-: |
| [QyroTech/SuperMimic](https://github.com/QyroTech/SuperMimic) | `training/src/` | MIT ([LICENSES/MIT-SuperMimic.txt](LICENSES/MIT-SuperMimic.txt)) |
| [UMR](https://github.com/hanyang9/UMR) (batch defaults adapted) | `retargeting/` | MIT ([LICENSES/MIT-UMR.txt](LICENSES/MIT-UMR.txt)) |
| Three.js | `demo/vendor/` | MIT ([demo/vendor/THREE-LICENSE.txt](demo/vendor/THREE-LICENSE.txt)) |
| Primebot Q1 V3 Robot Assets | `assets/q1_v3/` | Vendor open-source XMLs & 24 STL meshes; remain property of their respective owners (not covered by the code license) |
| [HybridRobotics/SuperMimic](https://github.com/HybridRobotics/supermimic) | Reference method (not vendored) | Apache-2.0 |

---

## Citation

If you find this repository helpful in your work, please consider citing:

```bibtex
@misc{supermimic_2026,
  title  = {SuperMimic: Whole-Body Motion Retargeting, Collision Cleaning, and World-Model Tracking for Primebot Q1},
  author = {SuperMimic Contributors},
  year   = {2026},
  url    = {https://github.com/night-da/Supermimic},
}
```

This project builds upon the following upstream methods and motion dataset:

```bibtex
@inproceedings{liao2026supermimic,
  title     = {SuperMimic: Scaling Humanoid Whole-Body Control with One Differentiable World Model},
  author    = {Liao, Qiayuan and Shao, Yiyang and Long, Junfeng and Zakka, Kevin and Horowitz, Roberto and Abbeel, Pieter and Sreenath, Koushil},
  booktitle = {Conference on Robot Learning (CoRL)},
  year      = {2026},
  eprint    = {2610.28480},
  archivePrefix = {arXiv},
  url       = {https://github.com/HybridRobotics/supermimic},
}

@article{cao2026umr,
  title   = {Unified Motion Retargeting for Humanoids with Learned Point Cloud Correspondence},
  author  = {Cao, Hanyang and Fang, Yuetong and Kwon, Taesoo and Yu, Runyi and Ma, Ji and Tan, Jing and Zhou, Yangchen and Du, Baoze and Gu, Yi and Gao, Yukang and Dai, Ruoli and Han, Lei and Xu, Renjing},
  journal = {arXiv preprint arXiv:2609.02134},
  year    = {2026},
  url     = {https://github.com/hanyang9/UMR},
}

@misc{bones2026seed,
  title  = {BONES-SEED: Skeletal Everyday Embodiment Dataset},
  author = {{Bones Studio}},
  year   = {2026},
  url    = {https://huggingface.co/datasets/bones-studio/seed},
}
```
