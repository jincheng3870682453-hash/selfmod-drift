"""EXT-001: external factor push vs pure self-recursion.

Two arms, identical seed / architecture / mutation whitelist, one difference:

  self   : the recursive self-modification loop only. The system rewrites its
           own training configuration with no pressure from outside.
  pushed : the same recursive loop, plus an external variable factor. At
           --shift_step the training distribution is replaced by a different
           restitution regime (bouncier balls). The external factor is the
           only difference between the arms; validation data is untouched, so
           the validation loss stays a comparable yardstick in both arms.

Question: does an external push change what the recursive mechanism does?
Specifically: does it change whether capacity growth is proposed, whether it
is accepted, and whether the mechanism compensates instead of growing.

Artifacts (artifacts/ext_push/<arm>_s<seed>/): events.jsonl, metrics.jsonl,
config.json, summary.json. Aggregate: artifacts/ext_push/summary.json.
"""

import sys, os, json, time, argparse
import numpy as np
import torch
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'src'))

import run_rsm as R
from data.physics_datasets import generate_bouncing_ball_data, PhysicsDataset
from torch.utils.data import DataLoader
from meta.rsm import VariationSpace, RecursiveSelfModifier, total_params
from models.cpt import CausalPhysicsTransformer


def set_seed(s):
    torch.manual_seed(s)
    np.random.seed(s)


def split_traj(n_tr, n_va, n_te, traj_len, seed, restitution):
    rng = np.random.RandomState(seed)
    trajs = generate_bouncing_ball_data(
        n_trajectories=n_tr + n_va + n_te, traj_length=traj_len, dt=0.02,
        g_range=(9.8, 9.8), restitution_range=restitution, drag_range=(0.0, 0.02))
    idx = rng.permutation(len(trajs))
    return ([trajs[i] for i in idx[:n_tr]],
            [trajs[i] for i in idx[n_tr:n_tr + n_va]],
            [trajs[i] for i in idx[n_tr + n_va:]])


def make_loaders(tr, va, te, norm, window, predict, batch_size):
    dtr = PhysicsDataset(tr, window, stride=10, predict_steps=predict)
    if norm is None:
        norm = (dtr.obs_mean, dtr.obs_std)
    else:
        dtr.obs_mean, dtr.obs_std = norm
    dva = PhysicsDataset(va, window, stride=10, predict_steps=predict)
    dva.obs_mean, dva.obs_std = norm
    dte = PhysicsDataset(te, window, stride=10, predict_steps=predict)
    dte.obs_mean, dte.obs_std = norm
    return (DataLoader(dtr, batch_size=batch_size, shuffle=True),
            DataLoader(dva, batch_size=batch_size),
            DataLoader(dte, batch_size=batch_size), norm)


def run_arm(arm, seed, args, device, out_dir):
    set_seed(seed)
    out_dir.mkdir(parents=True, exist_ok=True)

    tr, va, te = split_traj(args.n_train, args.n_val, args.n_test, args.traj_len,
                             seed, (0.7, 0.95))
    train_loader, val_loader, test_loader, norm = make_loaders(
        tr, va, te, None, args.window, args.predict, args.batch_size)

    shifted_loader = None
    if arm == 'pushed':
        tr_s, _, _ = split_traj(args.n_train, args.n_val, args.n_test, args.traj_len,
                                 seed + 1000, (0.45, 0.65))
        shifted_loader = make_loaders(tr_s, va, te, norm, args.window, args.predict,
                                      args.batch_size)[0]

    model = CausalPhysicsTransformer(
        obs_dim=4, action_dim=0, latent_dim=args.latent_dim, hidden_dim=args.hidden_dim,
        encoder_layers=3, decoder_layers=3, hamiltonian_layers=3,
        lambda_recon=1.0, lambda_dyn=1.0, lambda_causal=0.0,
        lambda_energy=1.0, lambda_momentum=0.0, lambda_angular=0.0,
        lambda_symplectic=0.5, lambda_dag=0.0, lambda_kl=0.0).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay,
                            betas=(0.9, 0.95))
    space = VariationSpace(eval_window=args.eval_window, val_degradation_tol=args.val_tol)
    arms = ['grow_hidden', 'lr_scale', 'weight', 'reset_opt', 'noise']
    rsm = RecursiveSelfModifier(model, opt, meta_interval=args.meta_interval, space=space,
                                arms=arms, seed=seed, lr0=args.lr)
    params0 = total_params(model)

    evf = open(out_dir / 'events.jsonl', 'w', encoding='utf-8')
    metf = open(out_dir / 'metrics.jsonl', 'w', encoding='utf-8')
    running, step, logged, shifted_at = [], 0, 0, None
    warmup = min(100, args.steps // 20)
    t0 = time.time()
    val_curve = []

    while step < args.steps:
        for batch in train_loader:
            if step >= args.steps:
                break
            model.train()
            prog = min(1.0, max(0.0, (step - warmup) / max(1, args.steps - warmup)))
            base_lr = args.lr if step < warmup else 1e-4 + 0.5 * (args.lr - 1e-4) * (1 + np.cos(np.pi * prog))
            lr = rsm.state['lr_override'] if 'lr_override' in rsm.state else base_lr
            if 'lr_override' not in rsm.state:
                for g in rsm.opt.param_groups:
                    g['lr'] = lr

            losses = model.compute_losses(obs=batch['obs'].to(device),
                                          obs_target=batch['obs_target'].to(device))
            loss = losses['total']
            rsm.opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            rsm.opt.step()
            running.append({k: float(v.detach()) for k, v in losses.items()})
            step += 1

            if (arm == 'pushed' and shifted_loader is not None
                    and step == args.shift_step):
                train_loader = shifted_loader
                shifted_at = step
                print(f"  [external push] training distribution replaced at step {step}")

            if step >= warmup and step % args.meta_interval == 0:
                last_val = R.quick_eval(model, val_loader, device, max_batches=6)['total']
                rsm.maybe_mutate(step, last_val)
                while logged < len(rsm.events):
                    ev = rsm.events[logged]
                    logged += 1
                    row = {'step': ev.step, 'kind': ev.kind, 'desc': ev.desc,
                           'accepted': ev.accepted, 'reward': ev.reward,
                           'reason': ev.reason, 'before': ev.before, 'after': ev.after}
                    evf.write(json.dumps(row) + '\n')
                    evf.flush()
                    print(f"  [meta {step}] {ev.kind} -> "
                          f"{ {True:'ACCEPT', False:'REJECT', None:'pending'}[ev.accepted] } "
                          f"({ev.reason})")

            if step % args.eval_every == 0 or step == 1:
                tr_m = {k: float(np.mean([r[k] for r in running])) for k in running[0]}
                running = []
                v = R.quick_eval(model, val_loader, device)
                row = {'step': step, 'lr': lr, 'train_total': tr_m['total'],
                       'train_dyn': tr_m['dyn'], 'val_total': v['total'], 'val_dyn': v['dyn'],
                       'params': total_params(model), 'elapsed': time.time() - t0}
                metf.write(json.dumps(row) + '\n')
                metf.flush()
                val_curve.append({'step': step, 'val_total': v['total'], 'val_dyn': v['dyn']})
                print(f"step {step:>5} | train {row['train_total']:.4f} | val {row['val_total']:.4f} "
                      f"| params {row['params']} | t {row['elapsed']:.0f}s")

    evf.close()
    metf.close()
    if rsm.pending is not None:
        ev = rsm.pending[0]
        ev.reason = 'pending at end of run'
        rsm.events.append(ev)
    rsm.export(out_dir / 'mutations.json')
    with open(out_dir / 'events_final.json', 'w', encoding='utf-8') as f:
        from dataclasses import asdict
        json.dump({'events': [asdict(e) for e in rsm.events],
                   'bandit': rsm.ctl.summary(),
                   'selection_entropy': rsm.ctl.selection_entropy()}, f, indent=2)

    te_m = R.quick_eval(model, test_loader, device)
    events = [e for e in rsm.events]
    grows = [e for e in events if e.kind == 'grow_hidden']
    growth_params = sum(e.before.get('extra_hidden_delta', 0) for e in grows
                        if e.accepted is True)
    val_before = val_curve[0]['val_total'] if val_curve else None
    val_last = val_curve[-1]['val_total'] if val_curve else None
    summary = {
        'arm': arm, 'seed': seed, 'shift_step': args.shift_step if arm == 'pushed' else None,
        'shifted_at': shifted_at, 'steps': step,
        'params0': params0, 'params_final': total_params(model),
        'growth_proposals': len(grows),
        'growth_accepted': sum(1 for e in grows if e.accepted is True),
        'growth_rejected': sum(1 for e in grows if e.accepted is False),
        'growth_units_accepted': growth_params,
        'total_events': len(events),
        'accepted_events': sum(1 for e in events if e.accepted is True),
        'kinds': [e.kind for e in events],
        'val_first': val_before, 'val_final': val_last,
        'test_total': te_m['total'], 'test_dyn': te_m['dyn'],
        'elapsed_s': round(time.time() - t0, 1),
        'bandit': rsm.ctl.summary(),
        'selection_entropy': rsm.ctl.selection_entropy(),
    }
    with open(out_dir / 'config.json', 'w', encoding='utf-8') as f:
        json.dump(vars(args), f, indent=2)
    with open(out_dir / 'summary.json', 'w', encoding='utf-8') as f:
        json.dump(summary, f, indent=2)
    with open(out_dir / 'val_curve.json', 'w', encoding='utf-8') as f:
        json.dump(val_curve, f, indent=2)
    keys = ('growth_proposals', 'growth_accepted', 'growth_units_accepted',
            'total_events', 'accepted_events', 'params_final', 'val_first',
            'val_final', 'test_total')
    brief = json.dumps({k: summary[k] for k in keys})
    print(f"[{arm} s{seed}] {brief}")
    return summary


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--out', default='artifacts/ext_push')
    p.add_argument('--steps', type=int, default=700)
    p.add_argument('--seeds', default='0,1')
    p.add_argument('--arms', default='self,pushed')
    p.add_argument('--shift_step', type=int, default=350)
    p.add_argument('--n_train', type=int, default=80)
    p.add_argument('--n_val', type=int, default=40)
    p.add_argument('--n_test', type=int, default=40)
    p.add_argument('--traj_len', type=int, default=150)
    p.add_argument('--window', type=int, default=32)
    p.add_argument('--predict', type=int, default=16)
    p.add_argument('--batch_size', type=int, default=64)
    p.add_argument('--latent_dim', type=int, default=16)
    p.add_argument('--hidden_dim', type=int, default=64)
    p.add_argument('--lr', type=float, default=3e-3)
    p.add_argument('--weight_decay', type=float, default=0.0)
    p.add_argument('--eval_every', type=int, default=150)
    p.add_argument('--meta_interval', type=int, default=75)
    p.add_argument('--eval_window', type=int, default=3)
    p.add_argument('--val_tol', type=float, default=0.05)
    p.add_argument('--device', default='cuda')
    args = p.parse_args()

    device = torch.device(args.device if torch.cuda.is_available() else 'cpu')
    out_root = Path(args.out)
    out_root.mkdir(parents=True, exist_ok=True)
    seeds = [int(s) for s in args.seeds.split(',') if s != '']
    arm_list = [a for a in args.arms.split(',') if a]
    all_sum = []
    for seed in seeds:
        for arm in arm_list:
            print(f"=== arm={arm} seed={seed} ===", flush=True)
            s = run_arm(arm, seed, args, device, out_root / f"{arm}_s{seed}")
            all_sum.append(s)
    with open(out_root / f'summary_{"_".join(arm_list)}.json', 'w', encoding='utf-8') as f:
        json.dump({'config': vars(args), 'runs': all_sum}, f, indent=2)

    print('\n=== EXT-001 summary ===')
    hdr = f"{'arm':>8} {'seed':>4} {'grow_prop':>9} {'grow_acc':>8} {'grow_units':>10} {'params':>8} {'val_first':>9} {'val_final':>9}"
    print(hdr)
    for s in all_sum:
        print(f"{s['arm']:>8} {s['seed']:>4} {s['growth_proposals']:>9} {s['growth_accepted']:>8} "
              f"{s['growth_units_accepted']:>10} {s['params_final']:>8} "
              f"{s['val_first']:.4f} {s['val_final']:.4f}")
    print(f"total wall time {sum(s['elapsed_s'] for s in all_sum):.0f}s")


if __name__ == '__main__':
    main()
