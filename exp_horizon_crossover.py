"""
E3 (corrected): 长时程开环 rollout 交叉测试

上一版 bug: PhysicsDataset 的窗口只有 32 帧, 对 h>=31 的目标被截断到 32 帧,
导致 h=60/120/240 与 h=30 实际比较的是同一段, MSE 自然"不变"。

本版做法: 取完整轨迹 (T=260 帧), 编码第 0 帧, 开环 rollout 240 步,
逐帧解码与真实轨迹比较, 得到真正的误差-时程曲线。

同时记录:
  - 潜在轨迹是否收敛到不动点 (||z_h - z_{h-1}|| -> 0)
  - 能量漂移随 horizon 的累积
  - one-step MSE (表示质量标尺)
"""
import sys, os, json, argparse
import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), 'src'))
from models.cpt import CausalPhysicsTransformer
from data.physics_datasets import generate_bouncing_ball_data


def load_model(path, device, latent_dim, hidden_dim):
    ck = torch.load(path, map_location=device, weights_only=False)
    m = CausalPhysicsTransformer(
        obs_dim=4, action_dim=0, latent_dim=latent_dim, hidden_dim=hidden_dim,
        encoder_layers=3, decoder_layers=3, hamiltonian_layers=3,
        lambda_causal=0.0, lambda_momentum=0.0, lambda_angular=0.0,
        lambda_dag=0.0, lambda_kl=0.0).to(device)
    m.load_state_dict(ck['state_dict'])
    m.eval()
    return m, ck.get('step', -1)


@torch.no_grad()
def open_loop_curve(model, trajs, device, horizons, dt, obs_mean, obs_std):
    """
    trajs: list of PhysicsTrajectory (未归一化)
    obs_mean/obs_std: 训练集的归一化统计量 (必须与训练一致)
    返回逐 horizon 的 MSE (在归一化空间, 与训练损失同尺度)
    """
    out = {h: [] for h in horizons}
    step_moves = []
    H = model.lwm.hamiltonian
    energy = {h: [] for h in horizons}
    for tr in trajs:
        raw = torch.tensor(tr.observations, dtype=torch.float32, device=device)
        x = (raw - torch.tensor(obs_mean, dtype=torch.float32, device=device)) / \
            torch.tensor(obs_std, dtype=torch.float32, device=device)
        z0, _ = model.lwm.encode(x[0:1])
        zs = model.lwm.rollout(z0, max(horizons), dt=dt)          # [1,H+1,lat]
        pred = model.lwm.decode(zs.reshape(-1, zs.shape[-1])).reshape(1, -1, x.shape[-1])
        pred = pred[0]                                            # [H+1,4]
        tgt = x[:pred.shape[0]]
        for h in horizons:
            out[h].append(float(((pred[:h + 1] - tgt[:h + 1]) ** 2).mean()))
            Hv = H(zs[0, :h + 1])
            energy[h].append(float((Hv - Hv[0]).abs().mean() / Hv[0].abs().clamp(min=1e-6)))
        # 潜在轨迹每步位移, 判断是否收敛到不动点
        step_moves.append(float((zs[0, 1:] - zs[0, :-1]).norm(dim=-1).mean()))
    return ({h: float(np.mean(v)) for h, v in out.items()},
            {h: float(np.mean(v)) for h, v in energy.items()},
            float(np.mean(step_moves)))


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--dir', default='experiments/e1_bb_s0/snapshots')
    p.add_argument('--latent_dim', type=int, default=16)
    p.add_argument('--hidden_dim', type=int, default=128)
    p.add_argument('--device', default='cpu')
    p.add_argument('--n_traj', type=int, default=16)
    p.add_argument('--out', default='')
    args = p.parse_args()
    device = torch.device(args.device)

    rng = np.random.RandomState(7)
    trajs = generate_bouncing_ball_data(
        n_trajectories=args.n_traj, traj_length=260, dt=0.02,
        g_range=(9.8, 9.8), restitution_range=(0.7, 0.95), drag_range=(0.0, 0.02))
    all_obs = np.concatenate([t.observations for t in trajs], axis=0)
    obs_mean = all_obs.mean(axis=0)
    obs_std = all_obs.std(axis=0) + 1e-8

    horizons = [10, 30, 60, 120, 240]
    rows = []
    files = sorted(f for f in os.listdir(args.dir) if f.startswith('step_') and f.endswith('.pt'))
    for f in files:
        model, step = load_model(os.path.join(args.dir, f), device, args.latent_dim, args.hidden_dim)
        row = {'snapshot': f, 'step': step}
        for dt in (1.0, 0.5):
            tag = str(dt).replace('.', '')
            mse, en, mv = open_loop_curve(model, trajs, device, horizons, dt, obs_mean, obs_std)
            for h in horizons:
                row[f'mse_dt{tag}_h{h}'] = mse[h]
                row[f'edrift_dt{tag}_h{h}'] = en[h]
            row[f'latent_step_dt{tag}'] = mv
        rows.append(row)
        print(f"{f} step={step}")
        for dt in (1.0, 0.5):
            tag = str(dt).replace('.', '')
            curve = ' '.join(f"h{h}={row[f'mse_dt{tag}_h{h}']:.4f}" for h in horizons)
            print(f"   dt={dt}: {curve} | |dz|={row[f'latent_step_dt{tag}']:.4f} "
                  f"| edrift(h240)={row[f'edrift_dt{tag}_h240']:.2e}")

    out = args.out or os.path.join(args.dir, 'horizon_crossover_fixed.json')
    with open(out, 'w', encoding='utf-8') as fh:
        json.dump(rows, fh, indent=2)
    print('wrote', out)

    print('\n=== 早期 vs 晚期模型, 逐 horizon (dt=1.0) ===')
    a, b = rows[0], rows[-1]
    for h in horizons:
        x, y = a[f'mse_dt10_h{h}'], b[f'mse_dt10_h{h}']
        print(f"  h={h:>3}: early({a['step']}) {x:.4f} -> late({b['step']}) {y:.4f}  "
              f"{'WORSE %.2fx' % (y/x) if y > x else 'better %.2fx' % (y/x)}")
    print('\n=== 同一比较, dt=0.5 (截断误差机制若成立, 差距应显著缩小) ===')
    for h in horizons:
        x, y = a[f'mse_dt05_h{h}'], b[f'mse_dt05_h{h}']
        print(f"  h={h:>3}: early {x:.4f} -> late {y:.4f}  "
              f"{'WORSE %.2fx' % (y/x) if y > x else 'better %.2fx' % (y/x)}")


if __name__ == '__main__':
    main()
