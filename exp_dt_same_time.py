"""
修正后的 dt 测试: 保持"物理总时长"相同 (30 帧), 只改变积分步长。
  dt=1.0 -> 30 步
  dt=0.5 -> 60 步
  dt=0.25 -> 120 步
如果漂移随 dt 减小而显著下降, 才能归因于积分器截断误差;
之前版本 dt 减半但步数不变, 实际只推进了一半时长, 是混淆的。
"""
import sys, os, json
import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), 'src'))
from models.cpt import CausalPhysicsTransformer
from data.physics_datasets import generate_bouncing_ball_data


def load_model(path, device, latent_dim=16, hidden_dim=128):
    ck = torch.load(path, map_location=device, weights_only=False)
    m = CausalPhysicsTransformer(
        obs_dim=4, action_dim=0, latent_dim=latent_dim, hidden_dim=hidden_dim,
        encoder_layers=3, decoder_layers=3, hamiltonian_layers=3,
        lambda_causal=0.0, lambda_momentum=0.0, lambda_angular=0.0,
        lambda_dag=0.0, lambda_kl=0.0).to(device)
    m.load_state_dict(ck['state_dict']); m.eval()
    return m, ck.get('step', -1)


@torch.no_grad()
def drift_same_time(model, loader, device, dt, steps):
    H = model.lwm.hamiltonian
    ds = []
    for i, b in enumerate(loader):
        obs = b['obs'].to(device)
        z0, _ = model.lwm.encode(obs[:, 0])
        zs = model.lwm.rollout(z0, steps, dt=dt)
        H0, HT = H(zs[:, 0]), H(zs[:, -1])
        ds.append(float((HT - H0).abs().mean() / H0.abs().mean().clamp(min=1e-6)))
        if i + 1 >= 8:
            break
    return float(np.mean(ds))


def main():
    device = torch.device('cpu')
    traj = generate_bouncing_ball_data(n_trajectories=60, traj_length=200, dt=0.02,
                                       g_range=(9.8, 9.8), restitution_range=(0.7, 0.95),
                                       drag_range=(0.0, 0.02))
    from data.physics_datasets import PhysicsDataset
    from torch.utils.data import DataLoader
    ds = PhysicsDataset(traj, 32, stride=10, predict_steps=16)
    loader = DataLoader(ds, batch_size=32, shuffle=False)

    sdir = 'experiments/e1_bb_s0/snapshots'
    files = sorted(f for f in os.listdir(sdir) if f.startswith('step_') and f.endswith('.pt'))
    rows = []
    for f in files:
        m, step = load_model(os.path.join(sdir, f), device)
        r = {'step': step}
        for dt, steps in ((1.0, 30), (0.5, 60), (0.25, 120)):
            r[f'drift_dt{str(dt).replace(".","")}'] = drift_same_time(m, loader, device, dt, steps)
        rows.append(r)
        print(f"step {step:>5}: dt=1.0 {r['drift_dt10']:.3e} | dt=0.5 {r['drift_dt05']:.3e} | dt=0.25 {r['drift_dt025']:.3e}")
    with open(os.path.join(sdir, 'dt_same_time.json'), 'w', encoding='utf-8') as fh:
        json.dump(rows, fh, indent=2)

    print('\n=== 同物理时长下, 晚期/早期 漂移比 ===')
    a, b = rows[0], rows[-1]
    for k in ('drift_dt10', 'drift_dt05', 'drift_dt025'):
        print(f"  {k}: early {a[k]:.3e} -> late {b[k]:.3e}  ({b[k]/a[k]:.1f}x)")
    print('\n如果晚期漂移仍然远大于早期, 即使 dt 缩小, 说明不只是"老积分器太粗"——')
    print('而是模型学到的哈密顿量本身更陡/更敏感, dt=1 只是把它放大。')


if __name__ == '__main__':
    main()
