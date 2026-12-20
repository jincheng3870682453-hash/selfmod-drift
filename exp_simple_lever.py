#!/usr/bin/env python
"""
探索实验 LEVER: 寻找"简单标量干预 -> 全局行为巨变"的临界特性。

不预设机制, 只做扫描: 拿训练好的快照, 每次只改一个数, 测量三个全局指标
  - short_err : 16 步预测 MSE (预测能力)
  - drift30   : 30 步开环相对能量漂移 (守恒能力)
  - blowup120 : 120 步开环 rollout 后潜在范数 (系统是否发散)
然后对每条曲线计算"相邻采样点之间的最大跳变" (sharpness), 让数据自己
指出哪一个简单干预在哪个位置出现了相变式的突变。

单标量干预 (每种只动一个乘数 alpha):
  h_scale : 缩放哈密顿量输出层的权重/偏置  -> 向量场时间尺度
  dt_scale: 只改积分步长 dt               -> 数值积分时间尺度
  z_scale : 只改编码后潜在状态的范数       -> 状态尺度
  w_scale : 缩放整个模型的所有权重         -> 参数范数

产物: artifacts/lever_scan/{step6000,step1000}.json + 控制台表格
"""
import sys, os, json, math, argparse
import numpy as np
import torch
from pathlib import Path

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(ROOT, 'src'))

from models.cpt import CausalPhysicsTransformer
from data.physics_datasets import generate_bouncing_ball_data, PhysicsDataset
from torch.utils.data import DataLoader


def set_seed(seed):
    torch.manual_seed(seed); np.random.seed(seed)


def make_val_loader(seed=0, n_train=120, n_val=60, n_test=40,
                    traj_len=200, window=32, predict=16, batch_size=64):
    rng = np.random.RandomState(seed)
    all_traj = generate_bouncing_ball_data(
        n_trajectories=n_train + n_val + n_test, traj_length=traj_len, dt=0.02,
        g_range=(9.8, 9.8), restitution_range=(0.7, 0.95), drag_range=(0.0, 0.02))
    idx = rng.permutation(len(all_traj))
    va_traj = all_traj[n_train:n_train + n_val]
    va = PhysicsDataset(va_traj, window, stride=10, predict_steps=predict)
    tr = PhysicsDataset(all_traj[:n_train], window, stride=10, predict_steps=predict)
    va.obs_mean, va.obs_std = tr.obs_mean, tr.obs_std
    return DataLoader(va, batch_size=batch_size, shuffle=False), tr


def build_model(cfg):
    m = CausalPhysicsTransformer(
        obs_dim=4, action_dim=0,
        latent_dim=cfg['latent_dim'], hidden_dim=cfg['hidden_dim'],
        encoder_layers=3, decoder_layers=3, hamiltonian_layers=3,
        lambda_recon=1.0, lambda_dyn=1.0, lambda_causal=0.0,
        lambda_energy=cfg.get('lambda_energy', 1.0),
        lambda_momentum=0.0, lambda_angular=0.0,
        lambda_symplectic=cfg.get('lambda_symplectic', 0.5), lambda_dag=0.0, lambda_kl=0.0,
    )
    return m


@torch.no_grad()
def measure(model, loader, z_scale=1.0, dt=1.0, drift_steps=30, blowup_steps=120,
            max_batches=4):
    """三个指标。z_scale 在编码后、rollout 前乘一次; dt 传给积分器。"""
    model.eval()
    H = model.lwm.hamiltonian
    short, drift, blow = [], [], []
    for i, b in enumerate(loader):
        obs = b['obs']; tgt = b['obs_target']
        z0, _ = model.lwm.encode(obs[:, 0])
        z0 = z0 * z_scale
        B = z0.shape[0]

        # 短程预测: 16 步 rollout -> decode -> 和 target 比
        zs = model.lwm.rollout(z0, tgt.shape[1], dt)
        pred = model.lwm.decode(zs[:, 1:].reshape(-1, z0.shape[1])).view(B, tgt.shape[1], -1)
        short.append(float(((pred - tgt) ** 2).mean()))

        # 能量漂移: 开环 drift_steps 步
        zl = model.lwm.rollout(z0, drift_steps, dt)
        H0, HT = H(zl[:, 0]), H(zl[:, -1])
        scale = H0.abs().mean().clamp(min=1e-6)
        drift.append(float(((HT - H0).abs().mean() / scale).item()))

        # 发散程度: 长程 rollout 后的潜在范数
        zb = model.lwm.rollout(z0, blowup_steps, dt)[:, -1]
        nrm = zb.abs().mean()
        blow.append(float(nrm.item()) if math.isfinite(float(nrm)) else 1e9)

        if i + 1 >= max_batches:
            break
    return {'short_err': float(np.mean(short)),
            'drift30': float(np.mean(drift)),
            'blowup120': float(np.mean(blow))}


def apply_intervention(model, kind, alpha):
    """返回 (restore_callable)。只改一个乘数, 测完必须恢复。"""
    H = model.lwm.hamiltonian
    if kind == 'h_scale':
        last = H.net[-1]
        w0, b0 = last.weight.data.clone(), last.bias.data.clone()
        last.weight.data.mul_(alpha)
        if last.bias is not None:
            last.bias.data.mul_(alpha)
        def restore():
            last.weight.data.copy_(w0)
            if last.bias is not None:
                last.bias.data.copy_(b0)
        return restore
    if kind == 'w_scale':
        params = list(model.parameters())
        orig = [p.data.clone() for p in params]
        for p in params:
            p.data.mul_(alpha)
        def restore():
            for p, o in zip(params, orig):
                p.data.copy_(o)
        return restore
    if kind in ('dt_scale', 'z_scale'):
        return lambda: None
    raise ValueError(kind)


def scan(model, loader, kind, alphas):
    rows = []
    for a in alphas:
        restore = apply_intervention(model, kind, a)
        try:
            kw = {}
            if kind == 'dt_scale':
                kw['dt'] = a
            elif kind == 'z_scale':
                kw['z_scale'] = a
            m = measure(model, loader, **kw)
        finally:
            restore()
        rows.append({'alpha': a, **m})
    return rows


def sharpness(rows, key):
    """相邻采样点 log 空间最大跳变 (比值), 以及发生位置。"""
    best, where = 0.0, None
    for i in range(len(rows) - 1):
        a, b = rows[i][key], rows[i + 1][key]
        if a <= 0 or b <= 0:
            continue
        jump = abs(math.log10(b) - math.log10(a))  # 数量级跳变
        if jump > best:
            best = jump
            where = (rows[i]['alpha'], rows[i + 1]['alpha'])
    return best, where


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ckpt', default='experiments/e1_bb_s0/snapshots/step_06000.pt')
    ap.add_argument('--tag', default='step6000')
    ap.add_argument('--out', default='artifacts/lever_scan')
    ap.add_argument('--kinds', default='h_scale,dt_scale,z_scale,w_scale')
    args = ap.parse_args()

    torch.set_num_threads(2)
    set_seed(0)
    cfg = json.load(open(os.path.join(ROOT, 'experiments/e1_bb_s0/config.json')))
    ckpt = torch.load(os.path.join(ROOT, args.ckpt), map_location='cpu')
    model = build_model(cfg)
    model.load_state_dict(ckpt['state_dict'])
    loader, _ = make_val_loader(seed=0)

    alphas = [0.5, 0.7, 0.85, 1.0, 1.15, 1.3, 1.5, 1.75, 2.0, 2.5, 3.0]
    kinds = args.kinds.split(',')
    result = {'ckpt': args.ckpt, 'step': ckpt.get('step'), 'alphas': alphas, 'scans': {}}

    print(f"\n=== LEVER scan | {args.ckpt} (step {ckpt.get('step')}) ===")
    print(f"{'kind':10s} {'alpha':>6s} {'short_err':>11s} {'drift30':>11s} {'blowup120':>11s}")
    for kind in kinds:
        rows = scan(model, loader, kind, alphas)
        result['scans'][kind] = rows
        for r in rows:
            print(f"{kind:10s} {r['alpha']:6.2f} {r['short_err']:11.3e} "
                  f"{r['drift30']:11.3e} {r['blowup120']:11.3e}")
        print()

    print("=== sharpest jumps (orders of magnitude between adjacent alphas) ===")
    findings = []
    for kind, rows in result['scans'].items():
        for key in ('short_err', 'drift30', 'blowup120'):
            s, where = sharpness(rows, key)
            findings.append((s, kind, key, where))
            print(f"{kind:10s} {key:11s} jump={s:6.2f} dex  at {where}")
    findings.sort(reverse=True)
    result['most_sharp'] = [
        {'jump_dex': s, 'kind': k, 'metric': m, 'between_alpha': w}
        for s, k, m, w in findings[:5]
    ]
    print("\n=== TOP 3 'small change -> big effect' ===")
    for s, k, m, w in findings[:3]:
        print(f"  {k} on {m}: {s:.2f} orders of magnitude across alpha {w}")

    outdir = os.path.join(ROOT, args.out)
    os.makedirs(outdir, exist_ok=True)
    with open(os.path.join(outdir, f'{args.tag}.json'), 'w', encoding='utf-8') as f:
        json.dump(result, f, indent=2)
    print(f"\nsaved -> {args.out}/{args.tag}.json")


if __name__ == '__main__':
    main()
