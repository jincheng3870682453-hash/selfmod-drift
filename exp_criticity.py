#!/usr/bin/env python
"""
实验 CRITICITY: 检验"临界尖锐性"是否是训练中涌现出来的。

对 step_1000 ... step_6000 每个快照, 只改一个标量 alpha:
  1) h_scale: 哈密顿量输出层权重 * alpha
  2) w_scale: 全模型权重 * alpha
测量 16 步预测误差, 定义尖锐度:
  sharp = log10( err(alpha=1.15) / err(alpha=1.0) )
     和  log10( err(alpha=0.85) / err(alpha=1.0) )
若尖锐度随训练步数上升 -> 该特性是训练中涌现/自发形成的, 而非架构固有。
另加一个"随机初始化"基线 (同种子, 未训练) 作为对照。

产物: artifacts/lever_scan/criticity.json
"""
import sys, os, json, math
import numpy as np
import torch
from pathlib import Path

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(ROOT, 'src'))
from exp_simple_lever import (set_seed, make_val_loader, build_model,
                              measure, apply_intervention)

torch.set_num_threads(2)
set_seed(0)
cfg = json.load(open(os.path.join(ROOT, 'experiments/e1_bb_s0/config.json')))
loader, _ = make_val_loader(seed=0)
SNAP = Path(ROOT) / 'experiments/e1_bb_s0/snapshots'
alphas = [0.85, 1.0, 1.15]

results = []

def evaluate(model, label, step):
    row = {'label': label, 'step': step}
    for kind in ('h_scale', 'w_scale'):
        errs = {}
        for a in alphas:
            restore = apply_intervention(model, kind, a)
            try:
                errs[a] = measure(model, loader, max_batches=8)['short_err']
            finally:
                restore()
        base = errs[1.0]
        row[kind] = {str(a): errs[a] for a in alphas}
        row[kind + '_up_dex'] = math.log10(errs[1.15] / base) if base > 0 else float('nan')
        row[kind + '_down_dex'] = math.log10(errs[0.85] / base) if base > 0 else float('nan')
    results.append(row)
    print(f"{label:>12s} step={step:>5} | "
          f"h_scale up {row['h_scale_up_dex']:+.2f} dex down {row['h_scale_down_dex']:+.2f} dex | "
          f"w_scale up {row['w_scale_up_dex']:+.2f} dex down {row['w_scale_down_dex']:+.2f} dex | "
          f"base_err {row['h_scale']['1.0']:.2e}")

# 随机初始化对照
set_seed(0)
m0 = build_model(cfg)
evaluate(m0, 'random_init', 0)

# 各训练快照
for step in range(1000, 7000, 1000):
    ckpt = torch.load(SNAP / f'step_{step:05d}.pt', map_location='cpu')
    m = build_model(cfg)
    m.load_state_dict(ckpt['state_dict'])
    evaluate(m, f'trained', step)

outdir = Path(ROOT) / 'artifacts/lever_scan'
outdir.mkdir(parents=True, exist_ok=True)
json.dump(results, open(outdir / 'criticity.json', 'w', encoding='utf-8'), indent=2)
print(f"\nsaved -> artifacts/lever_scan/criticity.json")
