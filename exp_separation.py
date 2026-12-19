"""
E4: 能量守恒 vs 预测精度的分离 (E1 现象的结构验证) + 短时程开环扫描

背景 (E1, experiments/e1_bb_s0):
  随训练, val_total 0.198 -> 0.034 (-5.8x), 但 energy_drift_rel 2.2e-4 -> 8.5e-3 (+38x),
  Spearman(step, drift)=0.994, 且 drift 随 dt 超线性下降 (dt: 1 -> .5 降 ~9x)。

本脚本回答: 这个漂移是不是"一步 H 误差"在 30/240 步上的随机游走累积?
  若累积是随机的, 则漂移幅度 ∝ sqrt(N_steps) * sigma_step,
  且减小 dt 应该同时减小 sigma_step (已验证) 与累积幅度。
  同时测量: 每一步 H 变化的均方根 (sigma_step) 与 30 步净漂移的比值,
  判断积分误差是随机游走还是系统性漂移 (若系统性, 净漂移 >> sqrt(N)*sigma_step)。

此外做短时程开环 MSE 扫描 h=1..40, 定位早期/晚期模型交叉点 h*。
"""
import sys, os, json, argparse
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
def single_step_stats(model, obs_batch, dt, steps=60):
    """从 z0 开环 rollout; 返回每步 dH = H_{t+1}-H_t 的 RMS 与 30/60 步净漂移"""
    H = model.lwm.hamiltonian
    z0, _ = model.lwm.encode(obs_batch[:, 0])
    zs = model.lwm.rollout(z0, steps, dt=dt)
    Hv = H(zs.reshape(-1, zs.shape[-1])).reshape(zs.shape[0], steps + 1)
    dH = Hv[:, 1:] - Hv[:, :-1]
    scale = Hv[:, 0].abs().mean().clamp(min=1e-6)
    return {'rms_step': float(dH.pow(2).mean().sqrt() / scale),
            'net30': float((Hv[:, 30] - Hv[:, 0]).abs().mean() / scale),
            'net60': float((Hv[:, 60] - Hv[:, 0]).abs().mean() / scale),
            'max_absH30': float(Hv[:, :31].sub(Hv[:, :1]).abs().max() / scale)}


@torch.no_grad()
def short_horizon_mse(model, trajs, device, obs_mean, obs_std, dt, horizons):
    out = {h: [] for h in horizons}
    for tr in trajs:
        raw = torch.tensor(tr.observations, dtype=torch.float32, device=device)
        x = (raw - torch.tensor(obs_mean, dtype=torch.float32, device=device)) / \
            torch.tensor(obs_std, dtype=torch.float32, device=device)
        z0, _ = model.lwm.encode(x[0:1])
        zs = model.lwm.rollout(z0, max(horizons), dt=dt)
        pred = model.lwm.decode(zs.reshape(-1, zs.shape[-1])).reshape(1, -1, x.shape[-1])[0]
        for h in horizons:
            out[h].append(float(((pred[:h + 1] - x[:h + 1]) ** 2).mean()))
    return {h: float(np.mean(v)) for h, v in out.items()}


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--dir', default='experiments/e1_bb_s0/snapshots')
    p.add_argument('--device', default='cpu')
    p.add_argument('--out', default='experiments/e1_bb_s0/snapshots/separation.json')
    args = p.parse_args()
    device = torch.device(args.device)
    trajs = generate_bouncing_ball_data(n_trajectories=16, traj_length=260, dt=0.02,
                                        g_range=(9.8, 9.8), restitution_range=(0.7, 0.95),
                                        drag_range=(0.0, 0.02))
    all_obs = np.concatenate([t.observations for t in trajs], axis=0)
    om, os_ = all_obs.mean(0), all_obs.std(0) + 1e-8
    obs0 = torch.tensor(((trajs[0].observations[:32] - om) / os_), dtype=torch.float32, device=device).unsqueeze(0)
    obs0 = obs0.expand(8, -1, -1).contiguous()
    horizons = list(range(1, 41)) + [60, 80, 100, 120, 160, 200, 240]

    rows = []
    files = sorted(f for f in os.listdir(args.dir) if f.startswith('step_') and f.endswith('.pt'))
    for f in files:
        m, step = load_model(os.path.join(args.dir, f), device)
        row = {'step': step}
        for dt in (1.0, 0.5):
            tag = str(dt).replace('.', '')
            s = single_step_stats(m, obs0, dt)
            row[f'rms_step_dt{tag}'] = s['rms_step']
            row[f'net30_dt{tag}'] = s['net30']
            row[f'net60_dt{tag}'] = s['net60']
        mse = short_horizon_mse(m, trajs, device, om, os_, 1.0, horizons)
        for h, v in mse.items():
            row[f'mse_h{h}'] = v
        rows.append(row)
        print(f"step {step}: rms_step(dt1)={row['rms_step_dt10']:.2e} net30={row['net30_dt10']:.2e} "
              f"ratio={row['net30_dt10']/max(row['rms_step_dt10'],1e-30):.1f}")
    with open(args.out, 'w', encoding='utf-8') as fh:
        json.dump({'rows': rows, 'horizons': horizons}, fh, indent=2)
    print('wrote', args.out)

    # 累积模式: 若随机游走, net30 ≈ sqrt(30)*rms_step ≈ 5.48*rms_step
    print('\n=== 累积模式 (dt=1.0) ===')
    for r in rows:
        ratio = r['net30_dt10'] / max(r['rms_step_dt10'], 1e-30)
        print(f"  step {r['step']}: net30/rms_step = {ratio:.2f}  (随机游走预期 5.48)")
    print('\n=== 早期 vs 晚期 MSE 交叉点 ===')
    first, last = rows[0], rows[-1]
    print('  h : early(1000) -> late(6000)')
    for h in horizons:
        a, b = first[f'mse_h{h}'], last[f'mse_h{h}']
        flag = ' <-- late worse' if b > a else ''
        print(f"  {h:>3}: {a:.4f} -> {b:.4f} ({b/a:.2f}x){flag}")


if __name__ == '__main__':
    main()
