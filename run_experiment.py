#!/usr/bin/env python
"""
Physics Discovery - main experiment entry point

用法:
  python run_experiment.py --mode quick_test
  python run_experiment.py --mode train --max_steps 30000
  python run_experiment.py --mode grokking --max_steps 60000
  python run_experiment.py --mode analyze --checkpoint checkpoints/final.pt
"""

import sys
import os
import argparse
import json
import numpy as np
import torch
from pathlib import Path

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), 'src'))

from models.cpt import CausalPhysicsTransformer
from data.physics_datasets import (
    generate_bouncing_ball_data,
    generate_planetary_orbit_data,
    generate_double_pendulum_data,
    create_dataloaders,
)
from training.trainer import PhysicsTrainer, TrainingConfig
from analysis.phenomena_analysis import run_full_analysis


def set_seed(seed=42):
    torch.manual_seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def build_trajectories(n_bb, n_po, n_dp, traj_len):
    """三个数据集观测维度统一为 4D"""
    print("Generating physics datasets...")
    trajs = []

    print("  - Bouncing Ball (gravity + inelastic collision)")
    bb = generate_bouncing_ball_data(
        n_trajectories=n_bb, traj_length=traj_len, dt=0.02,
        g_range=(9.8, 9.8), restitution_range=(0.7, 0.95),
        drag_range=(0.0, 0.02))
    trajs.extend(bb)

    print("  - Planetary Orbits (1/r^2 gravity, Kepler)")
    po = generate_planetary_orbit_data(
        n_trajectories=n_po, traj_length=traj_len, dt=0.01,
        energy_range=(-0.5, -0.1), angular_momentum_range=(0.3, 2.0))
    trajs.extend(po)

    print("  - Double Pendulum (chaotic Hamiltonian system)")
    dp = generate_double_pendulum_data(
        n_trajectories=n_dp, traj_length=traj_len, dt=0.01)
    trajs.extend(dp)

    print(f"Total trajectories: {len(trajs)}")
    return trajs


def build_model(cfg):
    return CausalPhysicsTransformer(
        obs_dim=cfg.obs_dim,
        action_dim=cfg.action_dim,
        latent_dim=cfg.latent_dim,
        hidden_dim=cfg.hidden_dim,
        encoder_layers=cfg.encoder_layers,
        decoder_layers=cfg.decoder_layers,
        hamiltonian_layers=cfg.hamiltonian_layers,
        lambda_recon=cfg.lambda_recon,
        lambda_dyn=cfg.lambda_dyn,
        lambda_causal=cfg.lambda_causal,
        lambda_energy=cfg.lambda_energy,
        lambda_momentum=cfg.lambda_momentum,
        lambda_angular=cfg.lambda_angular,
        lambda_symplectic=cfg.lambda_symplectic,
        lambda_dag=cfg.lambda_dag,
        lambda_kl=cfg.lambda_kl,
    )


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--mode', default='quick_test',
                   choices=['quick_test', 'train', 'grokking', 'analyze'])
    p.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--batch_size', type=int, default=32)
    p.add_argument('--latent_dim', type=int, default=16)
    p.add_argument('--hidden_dim', type=int, default=128)
    p.add_argument('--max_steps', type=int, default=20000)
    p.add_argument('--lr', type=float, default=1e-3)
    p.add_argument('--weight_decay', type=float, default=1e-4)
    p.add_argument('--window', type=int, default=32)
    p.add_argument('--predict', type=int, default=16)
    p.add_argument('--n_bb', type=int, default=300)
    p.add_argument('--n_po', type=int, default=300)
    p.add_argument('--n_dp', type=int, default=50)
    p.add_argument('--traj_len', type=int, default=200)
    p.add_argument('--lambda_energy', type=float, default=1.0)
    p.add_argument('--lambda_momentum', type=float, default=0.1)
    p.add_argument('--lambda_angular', type=float, default=0.1)
    p.add_argument('--lambda_symplectic', type=float, default=0.5)
    p.add_argument('--tag', default='run')
    p.add_argument('--checkpoint', default=None)
    args = p.parse_args()

    set_seed(args.seed)
    device = torch.device(args.device)
    print(f"device={device} torch={torch.__version__}")

    trajs = build_trajectories(args.n_bb, args.n_po, args.n_dp, args.traj_len)
    train_loader, val_loader, test_loader = create_dataloaders(
        trajs, batch_size=args.batch_size,
        window_size=args.window, predict_steps=args.predict,
        train_split=0.8, val_split=0.1)
    print(f"batches: train={len(train_loader)} val={len(val_loader)} test={len(test_loader)}")

    is_quick = args.mode == 'quick_test'
    run_dir = Path('experiments') / args.tag
    run_dir.mkdir(parents=True, exist_ok=True)

    cfg = TrainingConfig(
        obs_dim=4, action_dim=0,
        latent_dim=args.latent_dim,
        hidden_dim=args.hidden_dim,
        batch_size=args.batch_size,
        learning_rate=args.lr,
        weight_decay=args.weight_decay,
        max_steps=500 if is_quick else args.max_steps,
        eval_every=100 if is_quick else 1000,
        save_every=500 if is_quick else 5000,
        log_every=20 if is_quick else 100,
        warmup_steps=50 if is_quick else 500,
        device=args.device,
        use_amp=(device.type == 'cuda'),
        use_ema=True,
        checkpoint_dir=str(run_dir / 'checkpoints'),
        lambda_energy=args.lambda_energy,
        lambda_momentum=args.lambda_momentum,
        lambda_angular=args.lambda_angular,
        lambda_symplectic=args.lambda_symplectic,
    )

    # grokking 模式: 极小数据 + 极长训练 + 弱权重衰减, 促使记忆→泛化相变
    if args.mode == 'grokking':
        cfg.weight_decay = 1e-2
        cfg.learning_rate = args.lr
        cfg.eval_every = 500

    model = build_model(cfg)
    print(f"model params: {sum(x.numel() for x in model.parameters()):,}")

    trainer = PhysicsTrainer(model, cfg, train_loader, val_loader, test_loader)
    if args.checkpoint:
        trainer.load_checkpoint(args.checkpoint)

    history = trainer.train()

    # 保存 history
    def ser(o):
        if isinstance(o, dict):
            return {k: ser(v) for k, v in o.items()}
        if isinstance(o, (list, tuple)):
            return [ser(v) for v in o]
        if isinstance(o, (np.integer, np.floating)):
            return float(o)
        if isinstance(o, np.ndarray):
            return o.tolist()
        if torch.is_tensor(o):
            return o.item() if o.numel() == 1 else o.tolist()
        return o

    with open(run_dir / 'history.json', 'w', encoding='utf-8') as f:
        json.dump(ser(history), f, indent=2)
    with open(run_dir / 'config.json', 'w', encoding='utf-8') as f:
        json.dump(ser(cfg.__dict__), f, indent=2)

    print("\nRunning phenomena analysis...")
    from data.physics_datasets import create_dataloaders as _cdl
    per_sys = {}
    for name, subset in [('ball', trajs[:args.n_bb]),
                         ('orbit', trajs[args.n_bb:args.n_bb + args.n_po]),
                         ('pendulum', trajs[args.n_bb + args.n_po:])]:
        if len(subset) >= 2:
            tr, _, _ = _cdl(subset, batch_size=args.batch_size,
                            window_size=args.window, predict_steps=args.predict,
                            train_split=0.8, val_split=0.1)
            per_sys[name] = tr

    results = run_full_analysis(
        model, train_loader, val_loader, test_loader,
        args.device, output_dir=str(run_dir / 'analysis'),
        history=history, per_system_loaders=per_sys,
        run_meta={'tag': args.tag, 'mode': args.mode, 'steps': trainer.step,
                  'best_val_loss': trainer.best_val_loss})

    summary = {
        'tag': args.tag,
        'mode': args.mode,
        'best_val_loss': trainer.best_val_loss,
        'final_train_loss': history['train_loss'][-1] if history['train_loss'] else None,
        'final_val_loss': history['val_loss'][-1] if history.get('val_loss') else None,
        'test_losses': history.get('test_losses', {}),
        'grokking_detected': bool(trainer.grokking.transition_detected) if trainer.grokking else False,
        'grokking_step': trainer.grokking.transition_step if trainer.grokking else None,
        'analysis': results,
    }
    with open(run_dir / 'summary.json', 'w', encoding='utf-8') as f:
        json.dump(ser(summary), f, indent=2)

    print(f"\nAll artifacts written to {run_dir}")
    print(json.dumps(ser({k: summary[k] for k in
                          ('best_val_loss', 'final_train_loss', 'final_val_loss',
                           'grokking_detected')}), indent=2))


if __name__ == '__main__':
    main()
