#!/usr/bin/env python
"""
实验 E1: 单系统 (弹跳球) 小数据长训练
目的:
  1) 观察是否存在 memorize -> generalize 的顿悟相变 (grokking)
  2) 记录"守恒误差"与"预测误差"各自随训练步数的下降时间线
     -> 检验"守恒先于预测"(conservation-before-prediction) 假说
  3) 每 snapshot_every 步保存权重, 供事后轨迹分析 (潜在空间几何等)

产物:
  experiments/grokking_bb/
    metrics.jsonl   每 eval_every 步一行全部指标
    snapshots/step_XXXX.pt
    config.json
"""

import sys, os, json, time, argparse
import numpy as np
import torch
import torch.nn.functional as F
from pathlib import Path

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), 'src'))

from models.cpt import CausalPhysicsTransformer
from data.physics_datasets import (
    generate_bouncing_ball_data, PhysicsDataset, PhysicsSimulator,
)
from torch.utils.data import DataLoader


def set_seed(seed):
    torch.manual_seed(seed)
    np.random.seed(seed)


def make_loaders(n_train, n_val, n_test, traj_len, window, predict, batch_size, seed=0):
    rng = np.random.RandomState(seed)
    all_traj = generate_bouncing_ball_data(
        n_trajectories=n_train + n_val + n_test,
        traj_length=traj_len, dt=0.02,
        g_range=(9.8, 9.8), restitution_range=(0.7, 0.95), drag_range=(0.0, 0.02))
    idx = rng.permutation(len(all_traj))
    tr_traj = [all_traj[i] for i in idx[:n_train]]
    va_traj = [all_traj[i] for i in idx[n_train:n_train + n_val]]
    te_traj = [all_traj[i] for i in idx[n_train + n_val:]]

    tr = PhysicsDataset(tr_traj, window, stride=10, predict_steps=predict)
    va = PhysicsDataset(va_traj, window, stride=10, predict_steps=predict)
    te = PhysicsDataset(te_traj, window, stride=10, predict_steps=predict)
    for d in (va, te):
        d.obs_mean, d.obs_std = tr.obs_mean, tr.obs_std
    return (DataLoader(tr, batch_size=batch_size, shuffle=True),
            DataLoader(va, batch_size=batch_size, shuffle=False),
            DataLoader(te, batch_size=batch_size, shuffle=False),
            tr_traj, va_traj, te_traj)


@torch.no_grad()
def quick_eval(model, loader, device, max_batches=12):
    model.eval()
    tot, n = {}, 0
    for i, b in enumerate(loader):
        obs = b['obs'].to(device); tgt = b['obs_target'].to(device)
        losses = model.compute_losses(obs=obs, obs_target=tgt)
        for k, v in losses.items():
            tot[k] = tot.get(k, 0.0) + float(v) * obs.shape[0]
        n += obs.shape[0]
        if i + 1 >= max_batches:
            break
    return {k: v / max(1, n) for k, v in tot.items()}


def physics_metrics(model, loader, device, n_batch=4):
    """轻量物理指标: 能量漂移(相对) + 流一致性 + 潜在轨迹方差"""
    model.eval()
    H = model.lwm.hamiltonian
    drifts, flows, disp = [], [], []
    with torch.no_grad():
        for i, b in enumerate(loader):
            obs = b['obs'].to(device)
            z0, _ = model.lwm.encode(obs[:, 0])
            zs = model.lwm.rollout(z0, 30)
            H0, HT = H(zs[:, 0]), H(zs[:, -1])
            scale = H0.abs().mean().clamp(min=1e-6)
            drifts.append(float(((HT - H0).abs().mean() / scale)))
            disp.append(float(zs[:, 0].std(0).mean()))
            if i + 1 >= n_batch:
                break
    with torch.enable_grad():
        z = z0.detach().clone().requires_grad_(True)
        flows.append(float(model.pcr.flow_consistency(H, z)))
    return {'energy_drift_rel': float(np.mean(drifts)),
            'flow_consistency': float(np.mean(flows)),
            'latent_dispersion': float(np.mean(disp))}


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--tag', default='grokking_bb')
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--n_train', type=int, default=120)
    p.add_argument('--n_val', type=int, default=60)
    p.add_argument('--n_test', type=int, default=40)
    p.add_argument('--traj_len', type=int, default=200)
    p.add_argument('--window', type=int, default=32)
    p.add_argument('--predict', type=int, default=16)
    p.add_argument('--batch_size', type=int, default=64)
    p.add_argument('--latent_dim', type=int, default=16)
    p.add_argument('--hidden_dim', type=int, default=128)
    p.add_argument('--steps', type=int, default=6000)
    p.add_argument('--lr', type=float, default=3e-3)
    p.add_argument('--weight_decay', type=float, default=0.0)
    p.add_argument('--eval_every', type=int, default=200)
    p.add_argument('--snapshot_every', type=int, default=1000)
    p.add_argument('--lambda_energy', type=float, default=1.0)
    p.add_argument('--lambda_symplectic', type=float, default=0.5)
    p.add_argument('--device', default='cpu')
    p.add_argument('--out', default='experiments')
    args = p.parse_args()

    set_seed(args.seed)
    device = torch.device(args.device)
    out_dir = Path(args.out) / args.tag
    (out_dir / 'snapshots').mkdir(parents=True, exist_ok=True)

    print(f"[E1] tag={args.tag} seed={args.seed} steps={args.steps} lr={args.lr} wd={args.weight_decay}")
    t0 = time.time()

    train_loader, val_loader, test_loader, tr_traj, va_traj, te_traj = make_loaders(
        args.n_train, args.n_val, args.n_test, args.traj_len,
        args.window, args.predict, args.batch_size, args.seed)
    print(f"batches train={len(train_loader)} val={len(val_loader)} test={len(test_loader)} "
          f"({time.time()-t0:.1f}s)")

    model = CausalPhysicsTransformer(
        obs_dim=4, action_dim=0,
        latent_dim=args.latent_dim, hidden_dim=args.hidden_dim,
        encoder_layers=3, decoder_layers=3, hamiltonian_layers=3,
        lambda_recon=1.0, lambda_dyn=1.0, lambda_causal=0.0,
        lambda_energy=args.lambda_energy,
        lambda_momentum=0.0, lambda_angular=0.0,
        lambda_symplectic=args.lambda_symplectic, lambda_dag=0.0, lambda_kl=0.0,
    ).to(device)
    nparams = sum(x.numel() for x in model.parameters())
    print(f"model params={nparams:,}")

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay,
                            betas=(0.9, 0.95))
    warmup = min(200, args.steps // 20)

    metrics_path = out_dir / 'metrics.jsonl'
    metrics_file = open(metrics_path, 'w', encoding='utf-8')

    def lr_at(step):
        if step < warmup:
            return args.lr * (step + 1) / warmup
        prog = min(1.0, (step - warmup) / max(1, args.steps - warmup))
        return 1e-5 + 0.5 * (args.lr - 1e-5) * (1 + np.cos(np.pi * prog))

    running = []
    step = 0
    while step < args.steps:
        for batch in train_loader:
            if step >= args.steps:
                break
            model.train()
            lr = lr_at(step)
            for g in opt.param_groups:
                g['lr'] = lr
            obs = batch['obs'].to(device); tgt = batch['obs_target'].to(device)
            losses = model.compute_losses(obs=obs, obs_target=tgt)
            loss = losses['total']
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            running.append({k: float(v) for k, v in losses.items()})
            step += 1

            if step % args.eval_every == 0 or step == 1:
                tr_m = {k: float(np.mean([r[k] for r in running])) for k in running[0]}
                running = []
                va_m = quick_eval(model, val_loader, device)
                te_m = quick_eval(model, test_loader, device)
                ph = physics_metrics(model, val_loader, device)
                row = {
                    'step': step, 'lr': lr,
                    'train_total': tr_m['total'], 'train_recon': tr_m['recon'], 'train_dyn': tr_m['dyn'],
                    'val_total': va_m['total'], 'val_recon': va_m['recon'], 'val_dyn': va_m['dyn'],
                    'test_total': te_m['total'], 'test_dyn': te_m['dyn'],
                    **ph,
                    'elapsed': time.time() - t0,
                }
                metrics_file.write(json.dumps(row) + '\n'); metrics_file.flush()
                print(f"step {step:>5} | train total {row['train_total']:.4f} dyn {row['train_dyn']:.4f} "
                      f"| val total {row['val_total']:.4f} dyn {row['val_dyn']:.4f} "
                      f"| drift {ph['energy_drift_rel']:.2e} | t={row['elapsed']:.0f}s")

            if step % args.snapshot_every == 0 or step == args.steps:
                torch.save({'step': step, 'state_dict': model.state_dict()},
                           out_dir / 'snapshots' / f'step_{step:05d}.pt')

    metrics_file.close()
    with open(out_dir / 'config.json', 'w', encoding='utf-8') as f:
        json.dump(vars(args), f, indent=2)
    print(f"done in {time.time()-t0:.1f}s -> {out_dir}")


if __name__ == '__main__':
    main()
