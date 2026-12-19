"""
诊断: E1 中 energy_drift 随训练上升的原因是什么?

三种候选解释:
  H1 潜在尺度膨胀: z 的范数变大, 相同相对误差下绝对漂移变大
  H2 哈密顿量变"陡": H 的曲率(刚度)随拟合变好而增大, leapfrog 的稳定域被突破
  H3 潜在轨迹变长/更分散: 同样步数覆盖更大相空间区域, 截断误差累积更多

测量:
  - ||z|| 均值, 潜在维度标准差
  - H 的梯度范数 ||∇H(z)|| (速度尺度)
  - H 的 Hessian 最大特征值 (局部频率 ω, leapfrog 稳定要求 dt*ω < 2)
  - 漂移 vs dt: 用同一 snapshot 扫 dt, 若小 dt 下漂移消失则确认是积分器截断误差
  - 一步积分前后 H 的变化 (局部误差) vs 30 步 (全局累积)
"""
import sys, os, json, argparse
import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), 'src'))
from models.cpt import CausalPhysicsTransformer
from data.physics_datasets import generate_bouncing_ball_data, PhysicsDataset
from torch.utils.data import DataLoader


def load_snapshot(path, device, latent_dim=16, hidden_dim=128):
    ck = torch.load(path, map_location=device, weights_only=False)
    m = CausalPhysicsTransformer(
        obs_dim=4, action_dim=0,
        latent_dim=latent_dim, hidden_dim=hidden_dim,
        encoder_layers=3, decoder_layers=3, hamiltonian_layers=3,
        lambda_causal=0.0, lambda_momentum=0.0, lambda_angular=0.0,
        lambda_dag=0.0, lambda_kl=0.0).to(device)
    m.load_state_dict(ck['state_dict'])
    m.eval()
    return m, ck


@torch.no_grad()
def latent_stats(model, loader, device, n_batch=4):
    H = model.lwm.hamiltonian
    zn, hs, hgrad, disp = [], [], [], []
    for i, b in enumerate(loader):
        obs = b['obs'].to(device)
        z0, _ = model.lwm.encode(obs[:, 0])
        zs = model.lwm.rollout(z0, 30)
        zn.append(float(zs.norm(dim=-1).mean()))
        disp.append(float(zs[:, 0].std(0).mean()))
        hv = H(zs.reshape(-1, zs.shape[-1]))
        hs.append(float(hv.abs().mean()))
        if i + 1 >= n_batch:
            break
    return {'latent_norm': float(np.mean(zn)), 'latent_dispersion': float(np.mean(disp)),
            'H_scale': float(np.mean(hs))}


def hessian_eigs(model, z, device, k=4):
    """H 在若干点上的 Hessian 最大特征值 (局部频率平方)"""
    H = model.lwm.hamiltonian
    z = z.detach().clone()[:k]
    out = []
    for i in range(z.shape[0]):
        zi = z[i:i + 1].clone().requires_grad_(True)
        with torch.enable_grad():
            h = H(zi).sum()
            g = torch.autograd.grad(h, zi, create_graph=True)[0]
            Hm = torch.zeros(zi.shape[1], zi.shape[1], device=device)
            for j in range(zi.shape[1]):
                gj = torch.autograd.grad(g[0, j], zi, retain_graph=True)[0][0]
                Hm[j] = gj
        ev = torch.linalg.eigvalsh(Hm.detach())
        out.append(float(ev.abs().max()))
    return float(np.mean(out))


@torch.no_grad()
def drift_vs_dt(model, loader, device, dts, steps=30, n_batch=3):
    H = model.lwm.hamiltonian
    res = {}
    for dt in dts:
        ds = []
        for i, b in enumerate(loader):
            obs = b['obs'].to(device)
            z0, _ = model.lwm.encode(obs[:, 0])
            zs = model.lwm.rollout(z0, steps, dt=dt)
            H0, HT = H(zs[:, 0]), H(zs[:, -1])
            ds.append(float((HT - H0).abs().mean() / H0.abs().mean().clamp(min=1e-6)))
            if i + 1 >= n_batch:
                break
        res[dt] = float(np.mean(ds))
    return res


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--dir', default='experiments/e1_bb_s0')
    p.add_argument('--device', default='cpu')
    args = p.parse_args()
    device = torch.device(args.device)

    traj = generate_bouncing_ball_data(n_trajectories=60, traj_length=200, dt=0.02,
                                       g_range=(9.8, 9.8), restitution_range=(0.7, 0.95),
                                       drag_range=(0.0, 0.02))
    ds = PhysicsDataset(traj, 32, stride=10, predict_steps=16)
    loader = DataLoader(ds, batch_size=32, shuffle=False)

    rows = []
    for f in sorted(os.listdir(args.dir)):
        if not (f.startswith('step_') and f.endswith('.pt')):
            continue
        model, ck = load_snapshot(os.path.join(args.dir, f), device)
        st = latent_stats(model, loader, device)
        z0, _ = model.lwm.encode(next(iter(loader))['obs'].to(device)[:, 0])
        hess = hessian_eigs(model, z0, device)
        dv = drift_vs_dt(model, loader, device, [0.25, 0.5, 1.0])
        row = {'snapshot': f, 'step': ck.get('step'), **st, 'hessian_max': hess,
               'drift_dt025': dv[0.25], 'drift_dt05': dv[0.5], 'drift_dt1': dv[1.0]}
        rows.append(row)
        print(f"{f} step={row['step']} |z|={st['latent_norm']:.3f} H={st['H_scale']:.3f} "
              f"hess={hess:.3f} drift(dt=.25/.5/1)={dv[0.25]:.2e}/{dv[0.5]:.2e}/{dv[1.0]:.2e}")

    out = os.path.join(args.dir, 'diagnosis.json')
    with open(out, 'w', encoding='utf-8') as fh:
        json.dump(rows, fh, indent=2)
    print('wrote', out)

    # 关键对照: 漂移是否随 dt 二次下降 (截断误差签名) 还是保持不变 (结构/尺度问题)
    print('\n=== dt scaling test (last snapshot) ===')
    r = rows[-1]
    print(f"  dt=0.25: drift={r['drift_dt025']:.3e}")
    print(f"  dt=0.50: drift={r['drift_dt05']:.3e}")
    print(f"  dt=1.00: drift={r['drift_dt1']:.3e}")
    ratio = r['drift_dt05'] / max(r['drift_dt025'], 1e-30)
    print(f"  ratio drift(dt=.5)/drift(dt=.25) = {ratio:.2f}  (leapfrog 截断误差预期 ~2-4x)")


if __name__ == '__main__':
    main()
