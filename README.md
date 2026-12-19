<p align="center">
  <img src="assets/icon.svg" width="104" height="104" alt="selfmod-drift icon">
</p>

# selfmod-drift

[![CI](https://github.com/jincheng3870682453-hash/selfmod-drift/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/jincheng3870682453-hash/selfmod-drift/actions/workflows/ci.yml)
[![Release](https://img.shields.io/github/v/release/jincheng3870682453-hash/selfmod-drift?sort=semver)](https://github.com/jincheng3870682453-hash/selfmod-drift/releases)
[![License](https://img.shields.io/github/license/jincheng3870682453-hash/selfmod-drift)](LICENSE)
[![Python](https://img.shields.io/badge/python-3.10%2B-3776AB?logo=python&logoColor=white)](pyproject.toml)
![status](assets/badges/status.svg)
![replication](assets/badges/replication.svg)

[English](README_EN.md)

本仓库包含小型哈密顿世界模型的训练代码、诊断脚本与实验证据。研究关注两个问题：观测预测精度与动力学守恒是否同步改善；在安全边界约束下，训练过程递归修改自身配置会产生什么行为。

当前版本为 0.1.0，属于研究预览。已完成的工作为机制研究与负结果报告，不主张发现新的物理规律。

## 主要结果

### 预测误差下降，能量漂移上升

在弹跳球数据集上训练 58,261 参数的 CausalPhysicsTransformer 6000 步。模型由编码器、潜在相空间 `(q, p)`、可学习的辛 MLP 哈密顿量、leapfrog 积分器与解码器组成。三个随机种子均呈现相反方向的趋势：验证预测损失持续下降，模型自学的哈密顿量在 30 步开环积分后的相对能量漂移持续上升。

| 随机种子 | 验证损失（首 → 末） | 30 步能量漂移（首 → 末） | Spearman(step, drift) |
|---|---|---|---|
| 0 | 2.4496 → 0.0342 | 2.0e-7 → 8.51e-3 | 0.994 |
| 1 | 2.0353 → 0.0222 | 9.2e-6 → 2.33e-3 | 0.992 |
| 2 | 2.2168 → 0.0410 | 4.9e-7 → 8.41e-4 | 0.994 |

机制诊断（`diagnose_drift.py`、`exp_dt_same_time.py`、`exp_separation.py`）给出的解释是：训练使潜在动力学变得更陡，Hessian 最大特征值增加 55%，潜在空间每步位移增加 52%，固定步长 leapfrog 的截断误差随之放大。将积分步长缩小到四分之一后，绝对漂移下降约 7 倍；在相同物理时长下，晚期模型的漂移仍是早期模型的约 4 倍。这说明学到的流本身更敏感，积分器精度只能解释其中一部分。完整记录见 [`phenomena_log.md`](phenomena_log.md) 的 PHY-001。

### 长时程 rollout 出现交叉

对随机种子 0 每 1000 步保存的快照做开环 rollout，晚期模型（step 6000）在短时程上明显优于早期模型（step 1000），从约 60 步开始转为更差。

| horizon | step 1000 | step 6000 | 对比 |
|---|---|---|---|
| 1 | 0.0440 | 0.0023 | 好 19 倍 |
| 10 | 0.0539 | 0.0189 | 好 2.9 倍 |
| 30 | 0.0829 | 0.0746 | 好 1.1 倍 |
| 60 | 0.2931 | 0.3463 | 差 1.18 倍 |
| 120 | 0.6502 | 0.8238 | 差 1.27 倍 |
| 240 | 0.5935 | 0.7573 | 差 1.28 倍 |

积分步长减半后交叉仍然存在，h=240 时晚期模型差 1.23 倍。交叉点位置目前只来自随机种子 0 的快照级比较，仍需多种子确认。详见 PHY-002。

### 受限自我修改的初步对照

`src/meta/rsm.py` 实现了一个在训练中修改自身的循环：UCB1 控制器在变异白名单中选择动作，包括学习率缩放、损失权重调整、隐藏层扩容、参数噪声和优化器状态重置；所有提案先经过取值范围检查，再在验证损失观察窗口内决定接受或回滚。

在 RTX 4060 上训练 8000 步，隐藏维度 256，潜在维度 32，batch size 128，weight decay 0.01。结果如下：

| 指标 | RSM | 无 RSM（余弦学习率） | 固定学习率 7.1e-4 |
|---|---|---|---|
| 最终验证损失 | 0.0383 | 0.0568 | 0.0529 |
| 最终测试损失 | 0.0286 | 0.0474 | 0.0486 |
| 最终训练损失 | 0.0174 | 0.0065 | 0.0329 |
| 泛化间隙（val − train） | 0.0209 | 0.0503 | 0.0200 |

共 11 次提案：7 次接受，3 次回滚，1 次在训练结束时仍处于观察窗口。接受的修改包括三次下调学习率、两次隐藏层各扩容 4 个单元（净增 4440 参数）以及损失权重调整；被回滚的包括一次参数噪声提案（验证损失上升 121%）与一次动力学损失权重下调。

这组结果仅有一个随机种子。对最后 10 个评估点做 Welch 检验，RSM 相对无 RSM 基线 p=0.32，相对固定学习率对照 p=0.057，均未达到显著水平，固定学习率对照已经解释了部分改善。因此该实验只作为机制验证的初步结果。

另外，判决标准本身存在结构性问题：安全门只按短窗口验证损失评分，不检查能量漂移或长时程误差；循环接受过下调动力学损失权重的提案；动作选择与最终报告使用同一验证集。结合 PHY-001/002 中模型在短时程目标下压缩内部时间尺度的倾向，自我修改机制可能放大这一捷径。可信的判决需要纳入守恒与长时程的硬性判据，并使用独立于报告的元验证集。

### 外部变量因子推动 vs 纯自我递归（EXT-001）

对照两组的唯一差别是外部推力：两组使用相同随机种子、相同架构、相同变异白名单，`pushed` 组在第 200 步把训练分布整体换成恢复系数更低的弹跳球（0.45–0.65，另一组为 0.70–0.95），验证集保持不变，因此验证损失仍是两组可比的尺子。规模很小：400 步、16,853 → 17,457 参数、48/24/24 条轨迹。

| 种子 | 组别 | 扩容提案/接受 | 扩容单元 | 事件序列 | 最终 val | 最终 test |
|---|---|---|---|---|---|---|
| 0 | 纯自我递归 | 1 / 1 | 4 | grow_hidden（接受）→ lr_scale（接受） | 0.0552 | 0.0460 |
| 0 | +外部推力 | 1 / 1 | 4 | grow_hidden（接受）→ lr_scale（接受） | 0.0690 | 0.0687 |
| 1 | 纯自我递归 | 1 / 1 | 4 | grow_hidden（接受）→ lr_scale（回滚） | 0.0542 | 0.0547 |
| 1 | +外部推力 | 1 / 1 | 4 | grow_hidden（接受）→ lr_scale（回滚） | 0.0871 | 0.0896 |

两点观察：

1. **递归机制对外部推力是"盲"的。** 四次运行的动作序列、判决结果、bandit 拉臂次数与选择熵（均为 0.431）逐项一致。外部推力来了，循环没有追加扩容、没有调整损失权重、也没有更换动作，它照原计划走完。
2. **推力确实改变结果，而且变差。** 同一种子下 pushed 组的最终验证损失高 25%（seed 0）和 61%（seed 1），测试损失高 49% 和 64%。模型在原分布上退化了，而自我修改机制没有做出任何补偿。

诚实的限制：每次运行只有 2 个事件、1 次扩容提案，统计力很弱，这里只能说明"没有观测到行为差异"，不能说明"证明没有差异"；外部推力落在第 200 步，正好是扩容提案（第 50 步提案 + 3 个元步观察窗口）的判决时刻，该判决窗口几乎完全位于推力之前，要检验"推力能否改变判决"必须把推力放进窗口中段；规模远小于 `r1_rsm`（227k 参数、8000 步），不能直接外推；只有 2 个随机种子。

### 负结果与更正

- 6000 步训练中未观察到顿悟相变：三个种子的验证损失均平滑下降，没有平台后的突降。
- 早期 `experiments/quick` 报告中的 PHY-001、PHY-003、PHY-004 PASS 标记来自结构硬编码与判据伪影（例如辛体积由构造保证），已作废，相关说明保留在 `phenomena_log.md`。

## 安装

运行环境要求 Python 3.10 及以上、PyTorch 2.0 及以上、NumPy 1.24 及以上。

```bash
python -m pip install --upgrade pip

# CPU 版 PyTorch
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu

# 或根据本机驱动选择 CUDA 版本，例如 CUDA 12.6
# python -m pip install torch --index-url https://download.pytorch.org/whl/cu126

python -m pip install .
```

开发时可使用可编辑安装，并跳过已单独安装的依赖：

```bash
python -m pip install -e . --no-deps
```

发行包名为 `selfmod-drift`，导入名为 `selfmod_drift`：

```python
from selfmod_drift.models.cpt import CausalPhysicsTransformer
from selfmod_drift.meta.rsm import RecursiveSelfModifier
```

仓库根目录的训练脚本通过 `sys.path` 直接引用 `src/`，从源码检出目录即可运行。每个版本的 wheel 与源码包作为 Release 附件发布，见 [Releases](https://github.com/jincheng3870682453-hash/selfmod-drift/releases)。

## 复现

以下命令均从仓库根目录执行。

```bash
# PHY-001 / PHY-002：弹跳球长训练与快照诊断
python run_grokking.py --tag e1_bb_s0 --seed 0 --steps 6000 --n_train 120 --eval_every 200 --snapshot_every 1000
python exp_dt_same_time.py
python exp_separation.py
python exp_horizon_crossover.py --dir experiments/e1_bb_s0/snapshots

# EXT-001：纯自我递归 vs 外部因子推动（400 步，CPU 约 1 分钟）
python exp_external_push.py --steps 400 --seeds 0,1 --arms self,pushed --shift_step 200 --device cpu --out artifacts/ext_push

# RSM 对照：8000 步，三组配置
python run_rsm.py --tag r1_rsm --device cuda --steps 8000 --meta_interval 150 --eval_window 4 \
  --eval_every 300 --hidden_dim 256 --latent_dim 32 --batch_size 128 --weight_decay 0.01
python run_rsm.py --tag r1_base --device cuda --steps 8000 --eval_every 300 \
  --hidden_dim 256 --latent_dim 32 --batch_size 128 --weight_decay 0.01 --no_rsm
python run_rsm.py --tag r1_lrctrl --device cuda --steps 8000 --eval_every 300 \
  --hidden_dim 256 --latent_dim 32 --batch_size 128 --weight_decay 0.01 --no_rsm \
  --constant_lr --lr 0.00071

# 冒烟测试
python tests/test_rsm.py
```

运行产物写入 `experiments/<tag>/`，该目录已被忽略。小型证据文件（metrics、事件、诊断 JSON、日志）从运行产物复制到 `artifacts/` 并随仓库提交。

## 仓库结构

- `src/models/cpt.py`：CausalPhysicsTransformer、辛 MLP 哈密顿量、leapfrog 积分器
- `src/meta/rsm.py`：VariationSpace、SafetyGate、MetaController、RecursiveSelfModifier
- `src/data/physics_datasets.py`：BouncingBall、PlanetaryOrbit、DoublePendulum、SpringMass 模拟器
- `src/training/trainer.py`：训练循环
- `run_grokking.py`：E1 弹跳球实验（PHY-001/002）
- `run_rsm.py`：RSM 对照实验（支持 `--no_rsm`、`--constant_lr`）
- `run_experiment.py`：多系统通用实验入口
- `diagnose_drift.py`、`exp_dt_same_time.py`、`exp_separation.py`、`exp_horizon_crossover.py`：漂移机制与 rollout 诊断
- `exp_external_push.py`：外部变量因子推动与纯自我递归的配对对照（EXT-001）
- `tests/test_rsm.py`：RSM 冒烟测试
- `artifacts/`：结论引用的证据文件
- `assets/`：图标与徽章

## 文档

- [`phenomena_log.md`](phenomena_log.md)：现象日志，按实测现象、机制结果、负结果三级标注
- [`experiments_findings.md`](experiments_findings.md)：实验数字速查
- [`artifacts/README.md`](artifacts/README.md)：证据文件索引
- [`CHANGELOG.md`](CHANGELOG.md)：版本记录
- [`CITATION.cff`](CITATION.cff)：引用信息

## 范围与限制

- RSM 对照仅有一个随机种子，统计不显著；PHY-001 的三种子复现针对的是弹跳球系统与当前架构，不能直接外推到其他系统。
- PHY-002 的交叉点只来自随机种子 0 的快照级比较，精确位置需要更细粒度快照与多种子验证。
- `diagnose_drift.py` 与 `exp_separation.py` 使用独立的探针集及其归一化，绝对漂移值与训练期指标相差一个常数因子，趋势与方向一致。
- `exp_horizon_crossover.py` 的初版存在目标序列被截断到 32 帧的错误；修正后的结果保存在 `horizon_crossover_fixed.json`，相关说明保留在脚本与证据索引中。
- EXT-001 只有 2 个随机种子、每次运行 2 个事件，且外部推力落在判决边界上；其结论限于“未观测到行为差异”，不能外推到 `r1_rsm` 的规模。

## 引用与许可

引用信息见 [`CITATION.cff`](CITATION.cff)。本项目采用 [MIT License](LICENSE)。