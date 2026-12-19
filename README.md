# selfmod-drift

> 小物理模型越练越会预测，却越来越不守自己学到的能量守恒；附带一个有边界的"自我修改"训练循环。
> 英文速查见 `README_EN.md`，全部结论与证据见 `phenomena_log.md` 与 `artifacts/`。

## 一句话结论
**没有发现新物理定律。** 找到的是一个可复现的负/机制结果：预测精度与动力学守恒在固定积分步长下背离，以及一个有安全门约束的自我修改机制（单 seed，不显著）。

## 研究目标
训练一个小模型，让它能够**真实地学会/发现物理规律**，而不是像 Transformer 那样仅仅预测下一个 token。探索在训练过程中出现的**全新特性/现象**。

## 当前进展摘要 (2026-12-20)
详见 `phenomena_log.md` 与 `experiments_findings.md`。

### 已确认的实测现象（3 seed 复现）
- **PHY-001 预测–守恒分离**：随训练，预测误差单调下降，但模型自学的哈密顿量在开环积分中的相对能量漂移单调上升（Spearman 0.99+，p<1e-26）。机制是学到的潜在流越来越"快/陡"（Hessian ↑55%，每步位移 ↑52%），固定步长 leapfrog 截断误差随之放大。
- **PHY-002 长时程交叉**：晚期模型在 h≤30 短时程更准（好 2.9–19x），但在 h≥120 长时程反而更差（差 1.27–1.39x）；缩小 dt 后交叉仍在，说明是表示层面的问题而不仅是积分器太粗。

### 机制结果（不构成新物理现象）
- **RSM 递归自修改**（`src/meta/rsm.py`，带安全边界/验证回滚/UCB1 bandit）：在 RTX 4060 GPU 上完成 8000 步对照，自动学会降 lr + 扩容 + 调权重，最终 val 0.0383 vs 基线 0.0568 vs 固定 lr 对照 0.0529。**单 seed，统计不显著**（p=0.32 / 0.057），不能声称显著优于基线。
  **且机制本身可疑**：安全门只按短窗口 val 判决，不看守恒/长时程；它接受过"调低动力学损失权重"（reward +0.447），并用同一验证集选动作——这正是 PHY-001/002 里模型走捷径的目标函数。详见 `phenomena_log.md` PHY-003 的批评段。

### 负结果
- **NEG-001 无顿悟相变**：6000 步验证损失平滑下降，无 grokking。
- **早期 quick 报告**的 PHY-001/003/004 PASS 是结构硬编码/判据伪影，已作废。

## 运行方式（RTX 4060）
CUDA 版 PyTorch 位于 `C:\torchcu\site`（wheel 备份 `C:\torchcu\Torch_wheel.whl`），运行时：
```powershell
$env:PYTHONPATH='C:\torchcu\site'
python run_rsm.py --tag <name> --device cuda --steps 8000 --meta_interval 150 --eval_every 300 --hidden_dim 256 --latent_dim 32 --batch_size 128 --weight_decay 0.01
```

## 文件结构
- `phenomena_log.md` - 发现的现象（实测/机制/负结果三级）、证据链接、实验追踪表
- `experiments_findings.md` - 实验数字速查表
- `experiment_design.md` - 实验设计
- `theory.md` - 理论框架与假设
- `run_grokking.py` / `run_rsm.py` / `run_experiment.py` - 训练入口
- `diagnose_drift.py` / `exp_dt_same_time.py` / `exp_separation.py` / `exp_horizon_crossover.py` - 现象诊断实验
- `src/models/cpt.py` - CausalPhysicsTransformer（辛 MLP 哈密顿量 + leapfrog）
- `src/meta/rsm.py` - 递归自修改机制（安全边界、SafetyGate、MetaController、RecursiveSelfModifier）
- `experiments/` - 运行产物（已 gitignore，含 metrics/events/快照）
