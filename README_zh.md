# SuperMimic

[English](README.md) | **简体中文**

面向 **启元（Primebot）Q1** 人形机器人（88 cm、22 自由度）的端到端全身动作学习工程仓库：涵盖 **UMR 批量重定向 → 一体化真机门控与 8 mm 双 XML 清洗 → 50 Hz 均衡训练集 → SuperMimic 世界模型训练 / 验证集分大类评估 / ONNX 导出 → 3D Live Imagination 网页演示台**。

```text
BONES-SEED 人体动捕 BVH（外部私有数据，本仓库不含原始数据）
  │
  ├─ 1. 动作重定向 (retargeting/)   语义初筛 4,449 条 BONES-SEED（1,131 类）-> UMR 重定向至 Q1（120 Hz）
  ├─ 2. 筛选与清洗 (pipeline/)      官方元数据 + 真机物理门控 + 冻结下肢 8 mm 双 XML 清理 + 50 Hz SLERP -> 1,090 条（全合格 2,108 条 / 774 类）
  ├─ 3. 训练与导出 (training/)      SuperMimic 单卡/多卡训练、外部验证集分大类评估、ONNX 导出
  └─ 4. 网页演示台 (demo/)          Three.js 3D 三层轨迹对比演示台（World model / Goal / MuJoCo）
```

---

## 为什么需要这套筛选与清洗流水线？

启元 Q1 身高 88 cm、前臂偏短、固定拳形手、无腰部 pitch 且肩部内收空间极窄（`shoulder_roll` 仅约 5° 内收）。直接将成人动捕重定向到 Q1 存在三大典型问题：

1. **手臂自碰撞普遍严重**：真实 STL 外壳（`q1_v3_collision.xml`）下，超过 90% 的原始 UMR 动作存在手臂穿进胸口/头部/大腿（中位穿深 20.3 mm，最深达 112.8 mm）；
2. **肩部 IK 翻跳超电机极限**：逐帧 IK 在奇异点附近产生 `> 32 rad/s` 的瞬时甩臂（超出 Q1 官方 URDF 电机极限，真机无法执行）；
3. **非陪伴语义与大类失衡**：倒立特技、空气道具/空气椅子坐姿及不适宜儿童陪伴的动作会污染策略学习；同时原始初筛池里舞蹈（35.6%）+ 走跑（34.3%）占近 70%，日常陪学手势仅占 9.7%。

### 数据集总览：从 4,449 条初筛源池到 1,090 条终版主训练集

从语义初筛与官方 `category` / 结构道具过滤后的 **4,449 条**（**1,131** 个 BONES-SEED 官方动作类）UMR 源池出发，通过统一物理筛选、8 mm 双 XML 清理与均衡采样流水线（`q1-pipeline run`，全保留合格演员 `--top-k 0`），沉淀出清晰的三层数据集（`other` 零残余，50 Hz 速度复检 0 拒收）：

| 数据集 | 条数 | Train / Val | 官方动作类 | 构成与核心质量保障 |
| :-: | :-: | :-: | :-: | :-: |
| 精选源池：`source`（`manifests/source.csv`） | 4,449 | — | 1,131 | 完全沿用 BONES-SEED 官方列名（`move_name`、`content_name`、`category`、`actor_uid`、`move_soma_uniform_path`） |
| 清洗全集：`full`（`manifests/full.csv`） | 2,108 | 1,856 / 252 | 774 | 全部通过硬件物理与双 XML 门控的 50 Hz 动作（陪学 17.7%、走跑 47.0%、舞蹈 24.2%、高动态+地面 11.0%） |
| **主力训练集：`companion`（`manifests/companion.csv`）** | **1,090** | **965 / 125** | **764** | 陪学手势 **34.3%**（374 条）、走跑 **35.4%**（386）、舞蹈 **21.2%**（231）、高动态+地面 **9.1%**（99）；50 Hz 复检中 **1,078/1,090** 条的双 XML 上肢穿透均不超过 1 mm，**0** 条超过关节速度阈值 |

完整数学公式与门控阈值详见 [docs/DATA_SCREENING_REPORT.md](docs/DATA_SCREENING_REPORT.md)。

模型评估使用 `companion` 中固定的 **125 条验证动作**。比较 checkpoint 或训练配置时保持这份验证集不变。

---

## 目录结构

| 目录 | 作用 |
| :-: | :-: |
| `assets/q1_v3/` | Q1 V3 机器人资产唯一真相源（`q1_v3_mc.xml`、`q1_v3_collision.xml` 与 24 个 STL 网格） |
| `manifests/` | 发布的动作清单 |
| `retargeting/` | Q1 专属 UMR 配置与支持断点续跑的批量脚本（不捆绑上游 UMR 源码） |
| `pipeline/` | 可安装的标准 Python 包 `q1-pipeline`（统一入口：`run / curate / screen / clean / export / subset / audit-50hz / export-manifests / render`） |
| `training/` | `SuperMimic` 训练代码、单卡 4090 / 8 卡配置、外部验证集分大类评估器与 ONNX 导出器 |
| `demo/` | Three.js `Live Imagination` 3D 网页演示台与跨平台启动脚本 `serve.py` |
| `tests/` | 管线真机门控单测、评估/ONNX 工具单测、发布前合规体检脚本 |
| `docs/` | 技术原理与筛选方法报告 |

---

## 快速开始

### 1. UMR 批量重定向

按 [UMR 文档](https://github.com/hanyang9/UMR) 配置独立环境，再用已获授权的 BONES-SEED BVH 和 SOMA 资产运行。先按 `source.csv` 准备片段，脚本会保留日期子目录，将片段硬链接到 `motions_uniform/bvh`，跨盘时自动复制。批处理默认跳过已完成片段，显存不足时可用 `WORKERS=1` 续跑。

下方示例假定 BONES-SEED、UMR 和 SOMA 资产位于仓库的同级目录；实际位置不同请调整相对路径。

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

默认 Q1 配置将片段写到 `work/umr/q1_v3/`，文件名如 `230101__walk_loop_001__A001_q1_v3.npz`。处理已有结果时，输入指向那次重定向的机器人子目录即可。

### 2. 语义初筛、8 mm 双 XML 清洗、50 Hz 导出与均衡切集

运行前将另外获取的 BONES-SEED 元数据放到 `work/input/seed_metadata_v004.csv`。

```bash
pip install -e ./pipeline

# 可选：源头整词语义初筛（剔除倒立、空气道具/坐姿与不适宜陪伴动作，不删源文件）
q1-pipeline curate \
  --input-dir work/umr/q1_v3 \
  --output-manifest work/curated_source.csv \
  --excluded-manifest work/curated_excluded.csv

# 一键完成全演员物理体检 -> 冻结下肢 8 mm 双 XML 清理 -> 50 Hz SLERP -> 均衡切集
q1-pipeline run \
  --manifest work/curated_source.csv \
  --output-dir work/q1_cleaned \
  --metadata-csv work/input/seed_metadata_v004.csv \
  --jobs 16
```

单条命令自动完成：真机硬件速度/穿模体检（全保留演员 `--top-k 0`）→ 冻结下肢 8 mm 双 XML 手臂清理（严格 `<= 25°`）→ 50 Hz SLERP 契约导出 → 在 `work/q1_cleaned/splits/` 下输出按演员分组的 `full` 与 `companion` 训练/验证清单。

默认先对 `full` 按演员切分，`companion` 继承同一划分。若先用 `full` 预训练、再用 `companion` 微调，可在 `q1-pipeline run` 或 `q1-pipeline subset` 加上 `--lock-val-manifest manifests/companion.csv`，锁定历史验证演员。要逐条复现原 125 条验证动作，请继续使用原验证片段清单。

需要复现清单时，可以将本地重建结果写到 `work/manifests/`。

```bash
q1-pipeline export-manifests \
  --seed-metadata work/input/seed_metadata_v004.csv \
  --curated-manifest work/curated_source.csv \
  --pipeline-dir work/q1_cleaned \
  --output-dir work/manifests
```

### 3. SuperMimic 训练、验证集分大类评估与 ONNX 导出

训练和评估直接读取流水线生成的路径清单。配置文件可指定 `motion_list` 或 `motion_dir`，二选一；启动器的 `--motion-list` 选项也可覆盖配置中的动作来源。新生成的动作清单以清单文件所在目录为相对路径基准，整个 `work/` 目录可以一起移动。

```bash
cd training
uv sync --python 3.13 --group dev --extra onnx

# 先 20 轮冒烟，再单卡 RTX 4090 正式开训
CUDA_VISIBLE_DEVICES=0 uv run --no-sync supermimic launch --config configs/smoke.toml --gpus 1
CUDA_VISIBLE_DEVICES=0 uv run --no-sync supermimic launch --config configs/train_1gpu.toml --gpus 1

# 在未见演员验证集上跑分大类评估
uv run --no-sync supermimic eval-splits \
  --checkpoint ../work/runs/q1_companion_1gpu/checkpoint_250000.pt \
  --motion-list ../work/q1_cleaned/splits/companion_val.txt \
  --manifest-csv ../manifests/companion.csv \
  --split-name val \
  --device cpu \
  --output-dir ../work/eval_val

# 离线导出部署用 policy.onnx + 元信息 + 数值误差自检
uv run --no-sync supermimic export-onnx \
  --checkpoint ../work/runs/q1_companion_1gpu/checkpoint_250000.pt \
  --output ../work/onnx/q1_companion_250000.onnx
```

#### 跟踪诊断

在 `training/` 下，用同一份 50 Hz 动作清单评估或对比一个或多个 checkpoint。诊断在 CPU 上运行，输出 `tracking.json` 与 `tracking.md`。

```bash
uv run --no-sync supermimic diagnose-tracking \
  --checkpoint ../work/runs/q1_companion_1gpu/checkpoint_250000.pt \
  --motion-list ../work/q1_cleaned/splits/companion_val.txt \
  --manifest-csv ../manifests/companion.csv \
  --eval-mode both --seed 0 --output-dir ../work/runs/q1_companion_1gpu/tracking_250k
```

诊断比较参考首帧起跑与站姿切入，并记录同工况下参考关节角直送 PD 的结果。末尾站稳指标使用最后一帧之后的保持阶段。如需基于已有 checkpoint 微调，可在 TOML 配置中通过 `warm_start` 热启动。

在仓库根目录审计已有 50 Hz NPZ，JSON 与 Markdown 报告写入指定路径。发现无效轨迹或上肢穿透超阈值时退出码为 1。

```bash
q1-pipeline audit-50hz --input-dir work/q1_cleaned/supermimic_50hz/npz \
  --output-json work/q1_cleaned/audit_50hz.json \
  --output-md work/q1_cleaned/audit_50hz.md
```

### 4. 3D Live Imagination 网页演示台

按下方命令生成回放数据，再运行 `python demo/serve.py`。页面读取本地的 `demo/data/index.json`；没有导出数据时会显示准备提示。

把 `clip_name` 换成验证集中已有的动作文件名（不含扩展名）。网页对比世界模型预测、参考动作和 MuJoCo 回放。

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

### 5. 运行测试与发布前合规体检

Linux / macOS / Git Bash：

```bash
make test
```

Windows PowerShell（自动读取根目录 `pyproject.toml` 中的 `pythonpath`）：

```powershell
python -m pytest -p no:cacheprovider tests/pipeline -v
$env:CUDA_VISIBLE_DEVICES = ""
training\.venv\Scripts\python.exe -m pytest -p no:cacheprovider tests/training -v
python tests/check_release_hygiene.py
```

---

## 许可证

- 本仓库原创代码采用 **Apache-2.0** 协议（见 [LICENSE](LICENSE)），上游来源与版权归属见 [NOTICE](NOTICE)；
- 动作清单沿用 BONES-SEED 官方字段并附带切分与质量指标；原始轨迹、重定向轨迹、演示数据和模型权重均不包含在仓库内，由用户在获授权的环境中本地管理；
- Training data includes Motion Data by [Bones Studio](https://bones.studio/). Use of the underlying dataset is subject to the [BONES-SEED Dataset License Agreement](https://bones.studio/info/seed-license).

| 组件 / 资产 | 位置 / 说明 | 许可与条款 |
| :-: | :-: | :-: |
| [QyroTech/SuperMimic](https://github.com/QyroTech/SuperMimic) | `training/src/` | MIT（[LICENSES/MIT-SuperMimic.txt](LICENSES/MIT-SuperMimic.txt)） |
| [UMR](https://github.com/hanyang9/UMR)（批处理默认参数适配） | `retargeting/` | MIT（[LICENSES/MIT-UMR.txt](LICENSES/MIT-UMR.txt)） |
| Three.js | `demo/vendor/` | MIT（[demo/vendor/THREE-LICENSE.txt](demo/vendor/THREE-LICENSE.txt)） |
| 启元（Primebot）Q1 V3 机器人资产 | `assets/q1_v3/` | 厂商开源 XML 与 24 个 STL 网格，版权归原权利方所有（不适用本仓库代码许可） |
| [HybridRobotics/SuperMimic](https://github.com/HybridRobotics/supermimic) | 参考方法（未捆绑源码） | Apache-2.0 |

---

## 引用

如果本仓库对你的研究或工程有所帮助，欢迎引用：

```bibtex
@misc{supermimic_2026,
  title  = {SuperMimic: Whole-Body Motion Retargeting, Collision Cleaning, and World-Model Tracking for Primebot Q1},
  author = {SuperMimic Contributors},
  year   = {2026},
  url    = {https://github.com/night-da/Supermimic},
}
```

本项目基于以下上游方法与人体动作数据集构建：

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
