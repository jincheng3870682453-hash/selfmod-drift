"""
E2: Recursive Self-Modification (RSM) experiment

While the model trains in an inner loop, a meta-controller periodically
mutates the model itself (learning rate, loss weights, plasticity reset,
capacity growth, parameter noise). Every mutation is bounded by a safety
gate: out-of-bounds proposals are rejected before application, and any
mutation that degrades validation loss during the observation window is
rolled back. Rewards from the gate drive a UCB1 bandit, so the model is in
effect editing itself continuously.

Artifacts (experiments/rsm_<tag>/):
  events.jsonl      every mutation event with accept/reject and reward
  metrics.jsonl     inner-loop metrics per eval window
  mutations.json    final bandit statistics and selection entropy
  config.json
"""

import sys, os, json, time, argparse
import numpy as np
import torch
from pathlib import Path

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), 'src'))

from models.cpt import CausalPhysicsTransformer
from data.physics_datasets import generate_bouncing_ball_data, PhysicsDataset
from torch.utils.data import DataLoader
from meta.rsm import (VariationSpace, RecursiveSelfModifier, total_params)


def set_seed(seed):
    torch.manual_seed(seed)
    np.random.seed(seed)


def make_loaders(n_train, n_val, n_test, traj_len, window, predict, batch_size, seed=0):
    rng = np.random.RandomState(seed)
    all_traj = generate_bouncing_ball_data(
        n_trajectories=n_train + n_val + n_test, traj_length=traj_len, dt=0.02,
        g_range=(9.8, 9.8), restitution_range=(0.7, 0.95), drag_range=(0.0, 0.02))
    idx = rng.permutation(len(all_traj))
    tr = [all_traj[i] for i in idx[:n_train]]
    va = [all_traj[i] for i in idx[n_train:n_train + n_val]]
    te = [all_traj[i] for i in idx[n_train + n_val:]]
    dtr = PhysicsDataset(tr, window, stride=10, predict_steps=predict)
    dva = PhysicsDataset(va, window, stride=10, predict_steps=predict)
    dte = PhysicsDataset(te, window, stride=10, predict_steps=predict)
    dva.obs_mean, dva.obs_std = dtr.obs_mean, dtr.obs_std
    dte.obs_mean, dte.obs_std = dtr.obs_mean, dtr.obs_std
    return (DataLoader(dtr, batch_size=batch_size, shuffle=True),
            DataLoader(dva, batch_size=batch_size, shuffle=False),
            DataLoader(dte, batch_size=batch_size, shuffle=False))


@torch.no_grad()
def quick_eval(model, loader, device, max_batches=8):
    model.eval()
    tot, n = {}, 0
    for i, b in enumerate(loader):
        losses = model.compute_losses(obs=b['obs'].to(device),
                                      obs_target=b['obs_target'].to(device))
        for k, v in losses.items():
            tot[k] = tot.get(k, 0.0) + float(v.item()) * b['obs'].shape[0]
        n += b['obs'].shape[0]
        if i + 1 >= max_batches:
            break
    return {k: v / max(1, n) for k, v in tot.items()}


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--tag', default='rsm')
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
    p.add_argument('--meta_interval', type=int, default=200)
    p.add_argument('--eval_window', type=int, default=4)
    p.add_argument('--val_tol', type=float, default=0.05)
    p.add_argument('--no_rsm', action='store_true')
    p.add_argument('--constant_lr', action='store_true',
                   help='disable cosine decay; hold lr at --lr (control for RSM lr selection)')
    p.add_argument('--device', default='cpu')
    p.add_argument('--out', default='experiments')
    args = p.parse_args()

    set_seed(args.seed)
    device = torch.device(args.device)
    out_dir = Path(args.out) / args.tag
    out_dir.mkdir(parents=True, exist_ok=True)

    train_loader, val_loader, test_loader = make_loaders(
        args.n_train, args.n_val, args.n_test, args.traj_len,
        args.window, args.predict, args.batch_size, args.seed)

    model = CausalPhysicsTransformer(
        obs_dim=4, action_dim=0, latent_dim=args.latent_dim, hidden_dim=args.hidden_dim,
        encoder_layers=3, decoder_layers=3, hamiltonian_layers=3,
        lambda_recon=1.0, lambda_dyn=1.0, lambda_causal=0.0,
        lambda_energy=1.0, lambda_momentum=0.0, lambda_angular=0.0,
        lambda_symplectic=0.5, lambda_dag=0.0, lambda_kl=0.0).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay,
                            betas=(0.9, 0.95))

    space = VariationSpace(eval_window=args.eval_window,
                           val_degradation_tol=args.val_tol)
    arms = ['lr_scale', 'weight', 'noise', 'reset_opt', 'grow_hidden']
    rsm = None if args.no_rsm else RecursiveSelfModifier(
        model, opt, meta_interval=args.meta_interval, space=space, arms=arms,
        seed=args.seed, lr0=args.lr)

    print(f"[RSM] tag={args.tag} rsm={'on' if rsm else 'off'} steps={args.steps} "
          f"meta_interval={args.meta_interval} eval_window={args.eval_window} "
          f"params0={total_params(model):,} device={device}")
    t0 = time.time()
    evf = open(out_dir / 'events.jsonl', 'w', encoding='utf-8')
    metf = open(out_dir / 'metrics.jsonl', 'w', encoding='utf-8')

    running = []
    step = 0
    last_val = None
    logged_events = 0
    warmup = min(200, args.steps // 20)
    while step < args.steps:
        for batch in train_loader:
            if step >= args.steps:
                break
            model.train()
            # lr: 微调阶段后由 RSM state 接管 (若启用)
            prog = min(1.0, max(0.0, (step - warmup) / max(1, args.steps - warmup)))
            if args.constant_lr or step < warmup:
                base_lr = args.lr
            else:
                base_lr = 1e-4 + 0.5 * (args.lr - 1e-4) * (1 + np.cos(np.pi * prog))
            if rsm is not None and 'lr_override' in rsm.state:
                lr = rsm.state['lr_override']
            else:
                lr = base_lr
            active_opt = rsm.opt if rsm is not None else opt
            if rsm is None:
                for g in active_opt.param_groups:
                    g['lr'] = lr
            else:
                # RSM 内部自己维护 lr: 只在没有 override 时跟随 base schedule
                if 'lr_override' not in rsm.state:
                    for g in active_opt.param_groups:
                        g['lr'] = lr
            losses = model.compute_losses(obs=batch['obs'].to(device),
                                          obs_target=batch['obs_target'].to(device))
            loss = losses['total']
            active_opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            active_opt.step()

            running.append({k: float(v.detach()) for k, v in losses.items()})
            step += 1

            # --- meta loop: 每个 meta_interval 让模型有机会改自己 ---
            if rsm is not None and step >= warmup and step % args.meta_interval == 0:
                last_val = quick_eval(model, val_loader, device, max_batches=6)['total']
                new_ev = rsm.maybe_mutate(step, last_val)
                # 日志: 任何新事件 (边界拒绝或最终判决) 都落盘
                while logged_events < len(rsm.events):
                    ev = rsm.events[logged_events]
                    logged_events += 1
                    row = {'step': ev.step, 'kind': ev.kind, 'desc': ev.desc,
                           'accepted': ev.accepted, 'reward': ev.reward,
                           'reason': ev.reason, 'before': ev.before, 'after': ev.after}
                    evf.write(json.dumps(row) + '\n'); evf.flush()
                    print(f"  [meta {step}] {ev.kind} {ev.desc} -> "
                          f"{ {True:'ACCEPT', False:'REJECT/ROLLBACK', None:'pending'}[ev.accepted] } ({ev.reason})")
                if new_ev is not None and new_ev.accepted is None:
                    print(f"  [meta {step}] PROPOSE {new_ev.kind}: {new_ev.desc} "
                          f"(watch {rsm.pending[3] if rsm.pending else '?'} meta steps)")

            if step % args.eval_every == 0 or step == 1:
                tr_m = {k: float(np.mean([r[k] for r in running])) for k in running[0]}
                running = []
                va = quick_eval(model, val_loader, device)
                row = {'step': step, 'lr': lr,
                       'train_total': tr_m['total'], 'train_dyn': tr_m['dyn'],
                       'val_total': va['total'], 'val_dyn': va['dyn'],
                       'params': total_params(model), 'elapsed': time.time() - t0}
                metf.write(json.dumps(row) + '\n'); metf.flush()
                print(f"step {step:>5} | train {row['train_total']:.4f} | val {row['val_total']:.4f} "
                      f"| params {row['params']} | lr {lr:.2e} | t {row['elapsed']:.0f}s")

    evf.close(); metf.close()
    if rsm is not None:
        # 收尾: 把仍在观察窗内的那次修改也记为 pending
        if rsm.pending is not None:
            ev = rsm.pending[0]
            ev.reason = 'pending at end of run'
            rsm.events.append(ev)
        rsm.export(out_dir / 'mutations.json')
        # 导出完整事件 (含最终判决)
        with open(out_dir / 'events_final.json', 'w', encoding='utf-8') as f:
            from dataclasses import asdict
            json.dump({'events': [asdict(e) for e in rsm.events],
                       'bandit': rsm.ctl.summary(),
                       'selection_entropy': rsm.ctl.selection_entropy()}, f, indent=2)
        print(f"RSM events: {len(rsm.events)}  accepted: "
              f"{sum(1 for e in rsm.events if e.accepted)}  "
              f"entropy: {rsm.ctl.selection_entropy():.3f}")
    te = quick_eval(model, test_loader, device)
    print(f"final test total {te['total']:.4f} dyn {te['dyn']:.4f}")
    with open(out_dir / 'config.json', 'w', encoding='utf-8') as f:
        json.dump(vars(args), f, indent=2)
    with open(out_dir / 'final_test.json', 'w', encoding='utf-8') as f:
        json.dump({'step': step, 'test_total': te['total'], 'test_dyn': te['dyn'],
                   'params': total_params(model)}, f, indent=2)
    print(f"done in {time.time()-t0:.1f}s -> {out_dir}")


if __name__ == '__main__':
    main()
