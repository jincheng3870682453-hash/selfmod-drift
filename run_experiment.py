#!/usr/bin/env python
"""
Main entry point for Physics Discovery Experiments

运行完整实验流程：
1. 生成物理数据集
2. 创建 CPT 模型
3. 训练并监控 Physics Grokking
4. 分析涌现现象
5. 记录发现到 phenomena_log.md
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src'))

import torch
import numpy as np
import argparse
from pathlib import Path

# 导入模块
from models.cpt import CausalPhysicsTransformer
from data.physics_datasets import (
    generate_bouncing_ball_data,
    generate_planetary_orbit_data,
    generate_double_pendulum_data,
    generate_spring_mass_data,
    create_dataloaders,
    generate_counterfactual_data,
)
from training.trainer import PhysicsTrainer, TrainingConfig, ExperimentRunner
from analysis.phenomena_analysis import (
    run_full_analysis,
    PhysicsGrokkingAnalyzer,
    PhenomenonLogger,
    PhenomenonRecord,
)


def set_seed(seed: int = 42):
    torch.manual_seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def create_mixed_dataset(config) -> list:
    """创建混合物理数据集"""
    print("Generating physics datasets...")
    
    all_trajectories = []
    
    # Bouncing Ball
    print("  - Bouncing Ball...")
    bb = generate_bouncing_ball_data(
        n_trajectories=config.get('n_bb', 200),
        traj_length=config.get('traj_len', 200),
        dt=0.02,
        g_range=(9.8, 9.8),
        restitution_range=(0.7, 0.95),
        drag_range=(0.0, 0.02),
    )
    all_trajectories.extend(bb)
    print(f"    Generated {len(bb)} trajectories")
    
    # Planetary Orbits
    print("  - Planetary Orbits...")
    po = generate_planetary_orbit_data(
        n_trajectories=config.get('n_po', 200),
        traj_length=config.get('traj_len', 500),
        dt=0.01,
        energy_range=(-0.5, -0.1),
        angular_momentum_range=(0.3, 2.0),
    )
    all_trajectories.extend(po)
    print(f"    Generated {len(po)} trajectories")
    
    # Spring Mass
    print("  - Spring Mass...")
    sm = generate_spring_mass_data(
        n_trajectories=config.get('n_sm', 100),
        traj_length=config.get('traj_len', 200),
        dt=0.02,
        n_masses=3,
        k_range=(5.0, 20.0),
    )
    all_trajectories.extend(sm)
    print(f"    Generated {len(sm)} trajectories")
    
    # Double Pendulum (少量，计算重)
    print("  - Double Pendulum...")
    dp = generate_double_pendulum_data(
        n_trajectories=config.get('n_dp', 50),
        traj_length=config.get('traj_len', 300),
        dt=0.01,
    )
    all_trajectories.extend(dp)
    print(f"    Generated {len(dp)} trajectories")
    
    print(f"Total trajectories: {len(all_trajectories)}")
    return all_trajectories


def main():
    parser = argparse.ArgumentParser(description='Physics Discovery Experiment')
    parser.add_argument('--mode', choices=['train', 'analyze', 'quick_test'], default='quick_test')
    parser.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--batch_size', type=int, default=32)
    parser.add_argument('--latent_dim', type=int, default=32)
    parser.add_argument('--hidden_dim', type=int, default=256)
    parser.add_argument('--max_steps', type=int, default=50000)
    parser.add_argument('--lr', type=float, default=1e-3)
    parser.add_argument('--lambda_energy', type=float, default=10.0)
    parser.add_argument('--lambda_momentum', type=float, default=5.0)
    parser.add_argument('--lambda_angular', type=float, default=5.0)
    parser.add_argument('--lambda_symplectic', type=float, default=1.0)
    parser.add_argument('--checkpoint', type=str, default=None, help='Resume from checkpoint')
    args = parser.parse_args()
    
    set_seed(args.seed)
    
    device = torch.device(args.device)
    print(f"Using device: {device}")
    print(f"PyTorch: {torch.__version__}")
    
    # 数据配置
    data_config = {
        'n_bb': 300,
        'n_po': 300,
        'n_sm': 150,
        'n_dp': 50,
        'traj_len': 200,
    }
    
    # 生成数据
    trajectories = create_mixed_dataset(data_config)
    
    # 创建数据加载器
    print("\nCreating dataloaders...")
    train_loader, val_loader, test_loader = create_dataloaders(
        trajectories,
        batch_size=args.batch_size,
        window_size=50,
        predict_steps=20,
        train_split=0.8,
        val_split=0.1,
    )
    print(f"Train batches: {len(train_loader)}, Val: {len(val_loader)}, Test: {len(test_loader)}")
    
    # 观测维度 (所有数据集都是 4 维观测)
    obs_dim = 4
    action_dim = 0  # 目前无控制输入
    
    if args.mode == 'quick_test':
        # 快速测试：小模型、少步数
        print("\n" + "="*60)
        print("QUICK TEST MODE")
        print("="*60)
        
        config = TrainingConfig(
            obs_dim=obs_dim,
            action_dim=action_dim,
            latent_dim=16,
            hidden_dim=128,
            batch_size=args.batch_size,
            learning_rate=args.lr,
            max_steps=1000,
            eval_every=200,
            save_every=500,
            lambda_energy=args.lambda_energy,
            lambda_momentum=args.lambda_momentum,
            lambda_angular=args.lambda_angular,
            lambda_symplectic=args.lambda_symplectic,
            device=args.device,
            use_amp=(device.type == 'cuda'),
        )
        
        model = CausalPhysicsTransformer(
            obs_dim=config.obs_dim,
            action_dim=config.action_dim,
            latent_dim=config.latent_dim,
            hidden_dim=config.hidden_dim,
        ).to(device)
        
        print(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}")
        
        trainer = PhysicsTrainer(model, config, train_loader, val_loader, test_loader)
        
        # 运行几步
        print("\nRunning test training steps...")
        for i in range(10):
            batch = next(iter(train_loader))
            losses = trainer.train_step(batch)
            if i % 2 == 0:
                print(f"  Step {trainer.step}: total={losses['total']:.4f}, "
                      f"recon={losses.get('recon', 0):.4f}, "
                      f"energy={losses.get('energy', 0):.4f}")
        
        # 快速评估
        print("\nQuick validation...")
        val_losses = trainer.evaluate(val_loader, max_batches=20)
        print(f"Val losses: {val_losses}")
        
        physics_metrics = trainer.evaluate_physics(val_loader)
        print(f"Physics metrics: {physics_metrics}")
        
        # 现象分析
        print("\nRunning phenomenon analysis...")
        results = run_full_analysis(model, train_loader, val_loader, test_loader, args.device)
        
        print("\n✅ Quick test completed successfully!")
        
    elif args.mode == 'train':
        # 完整训练
        print("\n" + "="*60)
        print("FULL TRAINING MODE")
        print("="*60)
        
        config = TrainingConfig(
            obs_dim=obs_dim,
            action_dim=action_dim,
            latent_dim=args.latent_dim,
            hidden_dim=args.hidden_dim,
            batch_size=args.batch_size,
            learning_rate=args.lr,
            weight_decay=1e-4,
            max_steps=args.max_steps,
            eval_every=1000,
            save_every=5000,
            lambda_energy=args.lambda_energy,
            lambda_momentum=args.lambda_momentum,
            lambda_angular=args.lambda_angular,
            lambda_symplectic=args.lambda_symplectic,
            lambda_dag=0.1,
            device=args.device,
            use_amp=(device.type == 'cuda'),
            use_ema=True,
            checkpoint_dir='checkpoints',
        )
        
        model = CausalPhysicsTransformer(
            obs_dim=config.obs_dim,
            action_dim=config.action_dim,
            latent_dim=config.latent_dim,
            hidden_dim=config.hidden_dim,
            hamiltonian_layers=4,
            encoder_layers=4,
            decoder_layers=4,
        ).to(device)
        
        print(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}")
        
        # 恢复检查点
        if args.checkpoint:
            print(f"Resuming from {args.checkpoint}")
            # 需要先创建 trainer 再 load
            trainer = PhysicsTrainer(model, config, train_loader, val_loader, test_loader)
            trainer.load_checkpoint(args.checkpoint)
        else:
            trainer = PhysicsTrainer(model, config, train_loader, val_loader, test_loader)
        
        # 训练
        history = trainer.train()
        
        # 最终分析
        print("\n" + "="*60)
        print("FINAL PHENOMENA ANALYSIS")
        print("="*60)
        results = run_full_analysis(model, train_loader, val_loader, test_loader, args.device)
        
        # 记录现象
        logger = PhenomenonLogger('phenomena_log.md')
        
        # 检查是否检测到 Grokking
        if trainer.grokking and trainer.grokking.transition_detected:
            record = PhenomenonRecord(
                id=f"PHY-GROK-{trainer.grokking.transition_step}",
                name="Physics Grokking Transition",
                description=f"Model discovered physical laws at step {trainer.grokking.transition_step}. "
                            f"Test loss dropped sharply, conservation laws emerged.",
                detected_at_step=trainer.grokking.transition_step,
                confidence=0.95,
                evidence={
                    'transition_step': trainer.grokking.transition_step,
                    'best_val_loss': trainer.best_val_loss,
                    'physics_metrics': results.get('hamiltonian', {}),
                },
                metadata={'theory': 'Overparameterized model on small data undergoes phase transition to learn physical laws', 'category': 'grokking'}
            )
            logger.add_phenomenon(record)
            
        # 检查哈密顿涌现
        ham = results.get('hamiltonian', {})
        if ham.get('hamiltonian_exists', False):
            record = PhenomenonRecord(
                id=f"PHY-HAM-{trainer.step}",
                name="Latent Hamiltonian Emergence",
                description="Latent dynamics converged to symplectic map with learnable Hamiltonian function.",
                detected_at_step=trainer.step,
                confidence=0.85,
                evidence=ham,
                metadata={'theory': 'Implicit regularization toward symplectic structure minimizes long-term prediction error', 'category': 'hamiltonian_emergence'}
            )
            logger.add_phenomenon(record)
            
        # 检查因果结晶
        causal = results.get('causal_crystallization', {})
        ortho = causal.get('gradient_orthogonality', {}).get('orthogonality_score', 0)
        if ortho > 0.5:
            record = PhenomenonRecord(
                id=f"PHY-CAUSAL-{trainer.step}",
                name="Causal Crystallization",
                description=f"Gradient orthogonality score {ortho:.3f} indicates modular specialization for different physical mechanisms.",
                detected_at_step=trainer.step,
                confidence=0.7,
                evidence=causal,
                metadata={'theory': 'Causal intervention loss induces gradient separation for distinct physical mechanisms', 'category': 'causal_crystallization'}
            )
            logger.add_phenomenon(record)
            
        print("\n✅ Training and analysis completed!")
        
    elif args.mode == 'analyze':
        # 分析现有检查点
        if not args.checkpoint:
            print("Error: --checkpoint required for analyze mode")
            return
            
        print("\n" + "="*60)
        print("ANALYSIS MODE")
        print("="*60)
        
        config = TrainingConfig(
            obs_dim=obs_dim,
            action_dim=action_dim,
            latent_dim=args.latent_dim,
            hidden_dim=args.hidden_dim,
            device=args.device,
        )
        
        model = CausalPhysicsTransformer(
            obs_dim=config.obs_dim,
            action_dim=config.action_dim,
            latent_dim=config.latent_dim,
            hidden_dim=config.hidden_dim,
        ).to(device)
        
        trainer = PhysicsTrainer(model, config, train_loader, val_loader, test_loader)
        trainer.load_checkpoint(args.checkpoint)
        
        results = run_full_analysis(model, train_loader, val_loader, test_loader, args.device)
        
        print("\n✅ Analysis completed!")


if __name__ == '__main__':
    main()