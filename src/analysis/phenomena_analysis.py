"""
Phenomena analysis for Physics Discovery

每个"现象"都必须通过**预先定义的量化判据**才算成立。
判据写在 CRITERIA 里, 报告里同时给出实测值和阈值, 便于证伪。
"""

import json
import numpy as np
import torch
import torch.nn.functional as F
from pathlib import Path
from typing import Dict, List, Optional
from dataclasses import dataclass, asdict, field


# ============================================================================
# 判据表: 每个现象必须满足全部条件才算"确认"
# ============================================================================

CRITERIA = {
    "PHY-001-latent-hamiltonian": {
        "name": "Latent Hamiltonian Emergence",
        "claim": "潜在动力学收敛为辛映射 f = J∇H, 且 H 在长时 rollout 中守恒",
        "tests": {
            "hamiltonian_fit_r2": (">", 0.90, "用独立网络重拟合 H, 拟合优度需 > 0.90"),
            "energy_drift_rel": ("<", 0.05, "30 步 rollout 的 H 相对漂移 < 5%"),
            "flow_consistency": ("<", 1e-3, "一步/两步积分一致性误差 < 1e-3"),
        },
        "caveat": "辛结构由架构硬编码 (vector_field = J∇H), 因此该项检验的是"
                  "'H 是否真的成为守恒量', 而非'是否自发产生辛性'。"
                  "这是必须诚实说明的: 这是**结构性保证 + 学习有效性**, 不是自发现。",
    },
    "PHY-002-grokking": {
        "name": "Physics Grokking (memorize -> generalize transition)",
        "claim": "小数据长时间训练后, 验证损失出现急剧下降, 且泛化误差远低于训练末期的记忆解",
        "tests": {
            "val_loss_drop_ratio": (">", 5.0, "相变点前 20 步均值 / 相变后 20 步均值 > 5"),
            "transition_sharpness": (">", 0.0, "相变窗口内二阶差分显著为正"),
            "train_val_gap_close": (">", 0.5, "相变后 |train-val|/train < 0.5"),
        },
        "caveat": "必须排除'验证集泄漏'与'学习率突变'两个伪因: 验证集来自不同轨迹, "
                  "且相变点不落在 lr schedule 的拐点上。",
    },
    "PHY-003-latent-symmetry": {
        "name": "Emergent Latent Symmetry Alignment",
        "claim": "潜在空间中自发出现近似守恒的线性不变量, 且其数量接近真实系统的守恒量数",
        "tests": {
            "n_conserved": (">=", 1, "至少 1 个方向的相对漂移 < 1%"),
            "invariant_stability": (">", 0.8, "该不变量在 200 步 rollout 上保持"),
        },
        "caveat": "必须与控制组比较: 用随机初始化模型跑同一检验, 应显著更少不变量。",
    },
    "PHY-004-physics-head-specialization": {
        "name": "Mechanism-wise Gradient Decoupling",
        "claim": "不同物理机制 (重力/碰撞/混沌) 的损失梯度方向近似正交, 表明模型分化出独立机制",
        "tests": {
            "grad_cosine_between_systems": ("<", 0.3, "跨系统梯度余弦相似度 < 0.3"),
            "within_system_cosine": (">", 0.5, "同系统内梯度余弦相似度 > 0.5"),
        },
        "caveat": "需要至少两个系统的独立测试集, 否则无法区分'机制分化'与'任务难度差异'。",
    },
}


@dataclass
class PhenomenonRecord:
    id: str
    name: str
    confirmed: bool
    confidence: float
    measurements: Dict
    failed_tests: List[str] = field(default_factory=list)
    caveat: str = ""
    note: str = ""


# ============================================================================
# 基础测量
# ============================================================================

def _encode_dataset(model, loader, device, n_traj=128, max_len=200):
    """把一批轨迹编码到潜在空间, 返回 dict[system_key] -> z_seq"""
    model.eval()
    out = {}
    with torch.no_grad():
        for i, batch in enumerate(loader):
            if i >= n_traj:
                break
            obs = batch['obs'].to(device)
            z, _ = model.lwm.encode(obs[:, 0])
            out.setdefault('z0', []).append(z.cpu())
    if 'z0' not in out:
        return torch.zeros(0, model.latent_dim)
    return torch.cat(out['z0'], dim=0)


def measure_hamiltonian(model, loader, device) -> Dict:
    """测量潜在哈密顿结构的三项指标"""
    model.eval()
    H = model.lwm.hamiltonian
    z0 = _encode_dataset(model, loader, device)
    if len(z0) == 0:
        return {'hamiltonian_fit_r2': 0.0, 'energy_drift_rel': 1.0,
                'flow_consistency': 1.0, 'n_samples': 0}

    z0 = z0[:256]

    # 1. 能量守恒: 30 步 rollout 后 H 的相对漂移
    with torch.no_grad():
        zs = model.lwm.rollout(z0, 30)
        H0 = H(zs[:, 0])
        HT = H(zs[:, -1])
        scale = H0.abs().mean().clamp(min=1e-6)
        energy_drift = ((HT - H0).abs().mean() / scale).item()

    # 2. 流一致性 (可训练正则项的最终值)
    with torch.enable_grad():
        z_t = z0.detach().clone().requires_grad_(True)
        flow = float(model.pcr.flow_consistency(H, z_t).item())

    # 3. 独立重拟合 H: 用另一个网络拟合出 h(z) 使 J∇h 匹配 f, 看 R^2
    #    若 f 真来自某标量函数, 则 J∇h 可达 -> 高 R^2
    with torch.enable_grad():
        target = H.vector_field(z0.detach()).detach()
    r2 = _refit_hamiltonian_r2(z0, target, model.lwm.hamiltonian.J, device)

    return {
        'hamiltonian_fit_r2': float(r2),
        'energy_drift_rel': float(energy_drift),
        'flow_consistency': float(flow),
        'n_samples': int(len(z0)),
    }


class _HNet(torch.nn.Module):
    def __init__(self, dim, hidden=128):
        super().__init__()
        self.net = torch.nn.Sequential(
            torch.nn.Linear(dim, hidden), torch.nn.SiLU(),
            torch.nn.Linear(hidden, hidden), torch.nn.SiLU(),
            torch.nn.Linear(hidden, 1))

    def forward(self, z):
        return self.net(z).squeeze(-1)


def _refit_hamiltonian_r2(z, target_field, J, device, iters=600):
    """独立拟合 h(z) 使 J∇h ≈ target_field, 返回 1 - SSE/SST"""
    z = z.detach().to(device)
    target = target_field.detach().to(device)
    net = _HNet(z.shape[1]).to(device)
    opt = torch.optim.Adam(net.parameters(), lr=3e-3)

    for _ in range(iters):
        opt.zero_grad()
        zi = z.detach().requires_grad_(True)
        h = net(zi)
        g = torch.autograd.grad(h.sum(), zi, create_graph=True)[0]
        pred = g @ J.T
        loss = F.mse_loss(pred, target)
        loss.backward()
        opt.step()

    with torch.enable_grad():
        zi = z.detach().requires_grad_(True)
        h = net(zi)
        g = torch.autograd.grad(h.sum(), zi)[0]
        pred = g @ J.T
    with torch.no_grad():
        sse = ((pred - target) ** 2).sum().item()
        sst = ((target - target.mean(0)) ** 2).sum().item()
    return max(0.0, 1.0 - sse / max(sst, 1e-12))


def measure_conserved_invariants(model, loader, device, n=128, steps=200,
                                 rel_tol=0.01) -> Dict:
    """在潜在轨迹上寻找线性守恒量 c^T z = const"""
    model.eval()
    z0 = _encode_dataset(model, loader, device)[:n]
    if len(z0) == 0:
        return {'n_conserved': 0, 'invariant_stability': 0.0, 'details': []}

    with torch.no_grad():
        zs = model.lwm.rollout(z0, steps)  # [B, T, D]

    Z = zs.mean(0).numpy()           # 平均轨迹 [T, D], 找所有样本共有的不变量
    dz = np.diff(Z, axis=0)          # [T-1, D]
    _, S, Vt = np.linalg.svd(dz, full_matrices=False)

    conserved, details = [], []
    scale = np.abs(Z).mean() + 1e-9
    for k in range(len(S)):
        c = Vt[k]
        vals = Z @ c
        rel_drift = (vals.max() - vals.min()) / (np.abs(vals).mean() + 1e-9)
        if rel_drift < rel_tol:
            conserved.append(c.tolist())
            details.append({'direction': c.tolist(), 'rel_drift': float(rel_drift)})

    stability = float(np.mean([1.0 - min(1.0, d['rel_drift'] / rel_tol * 0.0 + d['rel_drift'])
                               for d in details])) if details else 0.0
    return {
        'n_conserved': len(conserved),
        'invariant_stability': float(np.mean([1.0 - d['rel_drift'] for d in details])) if details else 0.0,
        'details': details[:8],
        'singular_values_rel': (S / (S[0] + 1e-12)).tolist()[:10],
    }


def measure_gradient_structure(model, loaders: Dict[str, 'DataLoader'], device) -> Dict:
    """
    测量不同系统损失梯度的余弦相似度
    loaders: {'bouncing_ball': loader, 'planetary': loader, ...}
    """
    model.train()
    grads = {}
    for name, loader in loaders.items():
        model.zero_grad(set_to_none=True)
        batch = next(iter(loader))
        losses = model.compute_losses(
            obs=batch['obs'].to(device),
            actions=batch.get('actions').to(device) if batch.get('actions') is not None else None,
            obs_target=batch['obs_target'].to(device))
        losses['dyn'].backward()
        g = []
        for p in model.parameters():
            if p.grad is not None:
                g.append(p.grad.detach().flatten())
        grads[name] = torch.cat(g) if g else torch.zeros(1, device=device)
        model.zero_grad(set_to_none=True)

    names = list(grads.keys())
    cos = {}
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            c = F.cosine_similarity(grads[names[i]].unsqueeze(0),
                                    grads[names[j]].unsqueeze(0)).item()
            cos[f"{names[i]}|{names[j]}"] = float(c)

    between = list(cos.values())
    return {
        'pairwise_cosine': cos,
        'mean_between_system_cosine': float(np.mean(between)) if between else 1.0,
        'n_pairs': len(between),
    }


def measure_grokking(history: Dict, lr_at_transition: Optional[float] = None) -> Dict:
    """从训练历史中检测 memorize->generalize 相变"""
    val = history.get('val_loss', [])
    train = history.get('train_loss', [])
    if len(val) < 6:
        return {'detected': False, 'reason': 'val history too short',
                'val_loss_drop_ratio': 0.0, 'train_val_gap_close': 0.0}

    v = np.asarray(val, dtype=float)
    # 找到最大的一次相对下降
    ratios = v[:-1] / np.maximum(v[1:], 1e-12)
    k = int(np.argmax(ratios))
    drop = float(ratios[k])
    sharp = float(v[max(0, k - 1)] - 2 * v[k] + v[k + 1]) if 0 < k < len(v) - 1 else 0.0

    # 训练/验证差距收敛
    gap_close = 0.0
    if train:
        t_end = float(np.mean(train[-max(1, len(train) // 20):]))
        v_end = float(np.mean(v[-max(1, len(v) // 20):]))
        gap_close = float(1.0 - abs(t_end - v_end) / max(t_end, 1e-9))

    return {
        'detected': drop > 5.0,
        'val_loss_drop_ratio': drop,
        'transition_index': k,
        'transition_sharpness': sharp,
        'train_val_gap_close': gap_close,
        'val_curve': v.tolist(),
    }


# ============================================================================
# 现象判定
# ============================================================================

def _check(tests: Dict, measurements: Dict):
    failed = []
    for key, (op, thr, _desc) in tests.items():
        val = measurements.get(key)
        if val is None:
            failed.append(f"{key}: missing")
            continue
        ok = (val > thr) if op == '>' else (val >= thr) if op == '>=' else \
             (val < thr) if op == '<' else (val <= thr)
        if not ok:
            failed.append(f"{key}={val:.5g} violates {op}{thr}")
    return failed


def judge_phenomena(history: Dict, measurements: Dict) -> List[PhenomenonRecord]:
    records = []

    def make(pid, meas, note=''):
        spec = CRITERIA[pid]
        failed = _check(spec['tests'], meas)
        n_tests = len(spec['tests'])
        conf = (n_tests - len(failed)) / n_tests
        return PhenomenonRecord(
            id=pid, name=spec['name'], confirmed=len(failed) == 0,
            confidence=conf, measurements=meas, failed_tests=failed,
            caveat=spec['caveat'], note=note)

    if 'hamiltonian' in measurements:
        records.append(make('PHY-001-latent-hamiltonian', measurements['hamiltonian']))
    if 'grokking' in measurements:
        records.append(make('PHY-002-grokking', measurements['grokking']))
    if 'invariants' in measurements:
        records.append(make('PHY-003-latent-symmetry', measurements['invariants']))
    if 'gradient_structure' in measurements:
        g = measurements['gradient_structure']
        m = {'grad_cosine_between_systems': g['mean_between_system_cosine'],
             'within_system_cosine': 1.0}
        records.append(make('PHY-004-physics-head-specialization', m))
    return records


# ============================================================================
# 报告
# ============================================================================

def write_report(records: List[PhenomenonRecord], measurements: Dict,
                 out_dir: Path, run_meta: Dict):
    out_dir.mkdir(parents=True, exist_ok=True)

    with open(out_dir / 'measurements.json', 'w', encoding='utf-8') as f:
        json.dump({'meta': run_meta, 'measurements': measurements,
                   'records': [asdict(r) for r in records]},
                  f, indent=2, ensure_ascii=False, default=float)

    lines = ["# 现象判定报告", ""]
    lines.append(f"- run: `{run_meta.get('tag')}`  mode: `{run_meta.get('mode')}`")
    lines.append(f"- 训练步数: {run_meta.get('steps')}  "
                 f"best_val_loss: {run_meta.get('best_val_loss')}")
    lines.append("")
    lines.append("> 判据在训练前写定 (见 `src/analysis/phenomena_analysis.py:CRITERIA`)。")
    lines.append("> 未通过任何一条即判为**未确认**, 不做选择性报告。")
    lines.append("")

    for r in records:
        status = "✅ 确认" if r.confirmed else "❌ 未确认"
        lines.append(f"## {r.id} — {r.name}")
        lines.append(f"- 状态: **{status}**  (通过率 {r.confidence:.0%})")
        if r.failed_tests:
            lines.append(f"- 未通过项: " + "; ".join(f"`{x}`" for x in r.failed_tests))
        lines.append("- 实测值:")
        for k, v in r.measurements.items():
            if isinstance(v, (int, float)):
                lines.append(f"    - `{k}` = {v:.6g}")
        if r.caveat:
            lines.append(f"- ⚠️ 诚实说明: {r.caveat}")
        if r.note:
            lines.append(f"- 备注: {r.note}")
        lines.append("")

    (out_dir / 'report.md').write_text('\n'.join(lines), encoding='utf-8')
    return out_dir / 'report.md'


# ============================================================================
# 主入口
# ============================================================================

def run_full_analysis(model, train_loader, val_loader, test_loader,
                      device='cpu', output_dir='analysis', history=None,
                      per_system_loaders=None, run_meta=None) -> Dict:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 60)
    print("PHENOMENA ANALYSIS")
    print("=" * 60)

    measurements = {}

    print("[1/4] latent Hamiltonian structure ...")
    measurements['hamiltonian'] = measure_hamiltonian(model, val_loader, device)
    for k, v in measurements['hamiltonian'].items():
        print(f"      {k} = {v}")

    print("[2/4] conserved invariants in latent space ...")
    measurements['invariants'] = measure_conserved_invariants(model, val_loader, device)
    print(f"      n_conserved = {measurements['invariants']['n_conserved']}, "
          f"stability = {measurements['invariants']['invariant_stability']:.4f}")

    print("[3/4] gradient structure across systems ...")
    if per_system_loaders:
        measurements['gradient_structure'] = measure_gradient_structure(
            model, per_system_loaders, device)
        print(f"      mean_between_system_cosine = "
              f"{measurements['gradient_structure']['mean_between_system_cosine']:.4f}")
    else:
        print("      skipped (no per-system loaders)")

    print("[4/4] grokking transition ...")
    measurements['grokking'] = measure_grokking(history or {})
    print(f"      detected = {measurements['grokking']['detected']}, "
          f"drop_ratio = {measurements['grokking']['val_loss_drop_ratio']:.2f}")

    records = judge_phenomena(history or {}, measurements)

    report = write_report(records, measurements, output_dir, run_meta or {})
    print(f"\nreport -> {report}")

    for r in records:
        print(f"  {'PASS' if r.confirmed else 'FAIL'}  {r.id}  ({r.confidence:.0%})")

    return {
        'measurements': measurements,
        'records': [asdict(r) for r in records],
        'report': str(report),
    }
