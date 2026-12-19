"""
Training Infrastructure for CPT

包含：
- 训练循环、验证、检查点
- 学习率调度、梯度裁剪、EMA
- Grokking 监控集成
- 实验追踪 (TensorBoard/W&B 可选)
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torch.cuda.amp import GradScaler, autocast
from typing import Dict, Optional, Callable, List
import numpy as np
import os
import json
import time
from pathlib import Path
from dataclasses import dataclass, asdict
from contextlib import nullcontext
import math


@dataclass
class TrainingConfig:
    """训练配置"""
    # 模型
    obs_dim: int = 4
    action_dim: int = 0
    latent_dim: int = 32
    hidden_dim: int = 256
    
    # 训练
    batch_size: int = 64
    learning_rate: float = 1e-3
    weight_decay: float = 1e-4
    max_epochs: int = 1000
    max_steps: int = 100000
    grad_clip: float = 1.0
    
    # 学习率调度
    lr_schedule: str = 'cosine'  # 'cosine', 'constant', 'warmup_cosine'
    warmup_steps: int = 1000
    min_lr: float = 1e-5
    
    # 混合精度
    use_amp: bool = True
    
    # EMA
    use_ema: bool = True
    ema_decay: float = 0.999
    
    # 检查点
    checkpoint_dir: str = 'checkpoints'
    save_every: int = 5000
    keep_best: int = 3
    
    # 评估
    eval_every: int = 1000
    eval_steps: int = 100
    
    # Grokking 监控
    grokking_window: int = 100
    grokking_threshold: float = 2.0
    
    # 设备
    device: str = 'cuda' if torch.cuda.is_available() else 'cpu'
    
    # 日志
    log_every: int = 100
    use_tensorboard: bool = False
    use_wandb: bool = False
    project_name: str = 'physics-discovery'
    
    # 种子
    seed: int = 42


class EMACallback:
    """Exponential Moving Average of model weights"""
    
    def __init__(self, model: nn.Module, decay: float = 0.999):
        self.decay = decay
        self.shadow = {}
        self.backup = {}
        self._init(model)
        
    def _init(self, model: nn.Module):
        for name, param in model.named_parameters():
            if param.requires_grad:
                self.shadow[name] = param.data.clone()
                
    def update(self, model: nn.Module):
        for name, param in model.named_parameters():
            if param.requires_grad and name in self.shadow:
                self.shadow[name] = self.decay * self.shadow[name] + (1 - self.decay) * param.data
                
    def apply_shadow(self, model: nn.Module):
        """将 EMA 权重应用到模型 (用于评估)"""
        self.backup = {}
        for name, param in model.named_parameters():
            if param.requires_grad and name in self.shadow:
                self.backup[name] = param.data.clone()
                param.data.copy_(self.shadow[name])
                
    def restore(self, model: nn.Module):
        """恢复原始权重"""
        for name, param in model.named_parameters():
            if name in self.backup:
                param.data.copy_(self.backup[name])
        self.backup = {}


class CosineLRScheduler:
    """余弦退火学习率调度器，支持 warmup"""
    
    def __init__(self, optimizer, max_steps: int, warmup_steps: int = 0, 
                 min_lr: float = 1e-5, base_lr: float = None):
        self.optimizer = optimizer
        self.max_steps = max_steps
        self.warmup_steps = warmup_steps
        self.min_lr = min_lr
        self.base_lr = base_lr or optimizer.param_groups[0]['lr']
        self.step_count = 0
        
    def step(self):
        self.step_count += 1
        if self.step_count <= self.warmup_steps:
            # Linear warmup
            lr = self.base_lr * (self.step_count / self.warmup_steps)
        else:
            # Cosine decay
            progress = (self.step_count - self.warmup_steps) / (self.max_steps - self.warmup_steps)
            progress = min(progress, 1.0)
            lr = self.min_lr + 0.5 * (self.base_lr - self.min_lr) * (1 + math.cos(math.pi * progress))
            
        for param_group in self.optimizer.param_groups:
            param_group['lr'] = lr
        return lr


class PhysicsTrainer:
    """
    CPT 训练器
    
    核心功能：
    - 标准训练循环 + 混合精度 + 梯度累积
    - EMA 模型用于评估
    - Grokking 检测器集成
    - 详细的物理一致性评估
    - 检查点管理
    """
    
    def __init__(
        self,
        model: nn.Module,
        config: TrainingConfig,
        train_loader: DataLoader,
        val_loader: DataLoader,
        test_loader: Optional[DataLoader] = None,
    ):
        self.model = model
        self.config = config
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.test_loader = test_loader
        
        # 设备
        self.device = torch.device(config.device)
        self.model.to(self.device)
        
        # 优化器
        self.optimizer = optim.AdamW(
            model.parameters(),
            lr=config.learning_rate,
            weight_decay=config.weight_decay,
            betas=(0.9, 0.95),  # 类似 Transformer 论文
        )
        
        # 学习率调度
        steps_per_epoch = len(train_loader)
        max_steps = min(config.max_steps, config.max_epochs * steps_per_epoch)
        self.scheduler = CosineLRScheduler(
            self.optimizer, max_steps, config.warmup_steps, config.min_lr
        )
        
        # 混合精度
        self.scaler = GradScaler() if config.use_amp and self.device.type == 'cuda' else None
        self.amp_context = autocast if config.use_amp and self.device.type == 'cuda' else nullcontext
        
        # EMA
        self.ema = EMACallback(model, config.ema_decay) if config.use_ema else None
        
        # Grokking 检测器
        self.grokking = model.gd if hasattr(model, 'gd') else None
        
        # 检查点目录
        self.checkpoint_dir = Path(config.checkpoint_dir)
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        
        # 状态
        self.step = 0
        self.epoch = 0
        self.best_val_loss = float('inf')
        self.best_checkpoints: List[Path] = []
        self.history = {
            'train_loss': [], 'val_loss': [], 'lr': [],
            'physics_metrics': [], 'grokking': [],
        }
        
        # 设置随机种子
        self._set_seed(config.seed)
        
    def _set_seed(self, seed: int):
        torch.manual_seed(seed)
        np.random.seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
            
    def train_step(self, batch: Dict) -> Dict[str, float]:
        """单步训练"""
        self.model.train()
        
        obs = batch['obs'].to(self.device)           # [B, W, D]
        obs_target = batch['obs_target'].to(self.device)  # [B, W+P, D]
        actions = batch['actions']
        if actions is not None:
            actions = actions.to(self.device)
            
        with self.amp_context():
            losses = self.model.compute_losses(
                obs=obs,
                actions=actions,
                obs_target=obs_target,
            )
            loss = losses['total']
            
        # 反向传播
        if self.scaler:
            self.scaler.scale(loss).backward()
            self.scaler.unscale_(self.optimizer)
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.config.grad_clip)
            self.scaler.step(self.optimizer)
            self.scaler.update()
        else:
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.config.grad_clip)
            self.optimizer.step()
            
        self.optimizer.zero_grad()
        self.scheduler.step()
        
        # EMA 更新
        if self.ema:
            self.ema.update(self.model)
            
        # 返回标量损失
        return {k: v.item() if torch.is_tensor(v) else v for k, v in losses.items()}
    
    @torch.no_grad()
    def evaluate(self, loader: DataLoader, max_batches: int = None) -> Dict[str, float]:
        """评估模型"""
        # 使用 EMA 权重评估
        if self.ema:
            self.ema.apply_shadow(self.model)
            
        self.model.eval()
        
        total_losses = {}
        total_samples = 0
        batches = 0
        
        for batch in loader:
            obs = batch['obs'].to(self.device)
            obs_target = batch['obs_target'].to(self.device)
            actions = batch['actions']
            if actions is not None:
                actions = actions.to(self.device)
                
            with self.amp_context():
                losses = self.model.compute_losses(
                    obs=obs,
                    actions=actions,
                    obs_target=obs_target,
                )
                
            for k, v in losses.items():
                val = v.item() if torch.is_tensor(v) else v
                total_losses[k] = total_losses.get(k, 0) + val * obs.shape[0]
            total_samples += obs.shape[0]
            
            batches += 1
            if max_batches and batches >= max_batches:
                break
                
        # 恢复权重
        if self.ema:
            self.ema.restore(self.model)
            
        # 平均
        avg_losses = {k: v / total_samples for k, v in total_losses.items()}
        return avg_losses
    
    @torch.no_grad()
    def evaluate_physics(self, loader: DataLoader) -> Dict[str, float]:
        """评估物理一致性指标"""
        if self.ema:
            self.ema.apply_shadow(self.model)
            
        self.model.eval()
        metrics = self.model.evaluate_physics_consistency(loader, self.device)
        
        if self.ema:
            self.ema.restore(self.model)
            
        return metrics
    
    def save_checkpoint(self, name: str, metrics: Dict = None, is_best: bool = False):
        """保存检查点"""
        ckpt = {
            'step': self.step,
            'epoch': self.epoch,
            'model_state': self.model.state_dict(),
            'optimizer_state': self.optimizer.state_dict(),
            'scheduler_state': self.scheduler.__dict__,
            'config': asdict(self.config),
            'best_val_loss': self.best_val_loss,
            'metrics': metrics or {},
            'history': self.history,
        }
        
        if self.ema:
            ckpt['ema_shadow'] = self.ema.shadow
            
        path = self.checkpoint_dir / f'{name}.pt'
        torch.save(ckpt, path)
        
        if is_best:
            self.best_checkpoints.append(path)
            # 只保留最好的 K 个
            if len(self.best_checkpoints) > self.config.keep_best:
                old = self.best_checkpoints.pop(0)
                if old.exists():
                    old.unlink()
                    
        print(f"  Saved checkpoint: {path}")
        
    def load_checkpoint(self, path: str, load_optimizer: bool = True):
        """加载检查点"""
        ckpt = torch.load(path, map_location=self.device)
        self.model.load_state_dict(ckpt['model_state'])
        
        if load_optimizer:
            self.optimizer.load_state_dict(ckpt['optimizer_state'])
            self.scheduler.__dict__.update(ckpt['scheduler_state'])
            self.step = ckpt['step']
            self.epoch = ckpt['epoch']
            self.best_val_loss = ckpt.get('best_val_loss', float('inf'))
            self.history = ckpt.get('history', self.history)
            
        if self.ema and 'ema_shadow' in ckpt:
            self.ema.shadow = ckpt['ema_shadow']
            
        print(f"Loaded checkpoint from {path} (step={self.step})")
        
    def train(self):
        """主训练循环"""
        print(f"Starting training on {self.device}")
        print(f"Model parameters: {sum(p.numel() for p in self.model.parameters()):,}")
        print(f"Max steps: {self.config.max_steps}, Eval every: {self.config.eval_every}")
        
        steps_per_epoch = len(self.train_loader)
        max_steps = min(self.config.max_steps, self.config.max_epochs * steps_per_epoch)
        
        while self.step < max_steps:
            self.epoch = self.step // steps_per_epoch
            
            for batch in self.train_loader:
                if self.step >= max_steps:
                    break
                    
                # 训练步
                train_losses = self.train_step(batch)
                
                # 记录历史
                for k, v in train_losses.items():
                    if k not in self.history:
                        self.history[k] = []
                    self.history[k].append(v)
                self.history['lr'].append(self.optimizer.param_groups[0]['lr'])
                
                # 日志
                if self.step % self.config.log_every == 0:
                    loss_str = ', '.join(f'{k}={v:.4f}' for k, v in train_losses.items() if k != 'total')
                    print(f"Step {self.step}/{max_steps} | Epoch {self.epoch} | "
                          f"Total: {train_losses['total']:.4f} | {loss_str} | "
                          f"LR: {self.optimizer.param_groups[0]['lr']:.2e}")
                    
                # Grokking 监控
                if self.grokking and self.step % 10 == 0:
                    val_losses = self.evaluate(self.val_loader, max_batches=10)
                    self.grokking.update(
                        self.step,
                        train_losses['total'],
                        val_losses.get('total', float('inf')),
                    )
                    grok_metrics = self.grokking.get_metrics()
                    self.history['grokking'].append(grok_metrics)
                    
                    if grok_metrics['transition_detected']:
                        print(f"🎉 PHYSICS GROKKING DETECTED at step {grok_metrics['transition_step']}!")
                        self.save_checkpoint(f'grokking_transition_step_{grok_metrics["transition_step"]}', 
                                           grok_metrics, is_best=True)
                        
                # 验证
                if self.step % self.config.eval_every == 0 and self.step > 0:
                    val_losses = self.evaluate(self.val_loader, max_batches=self.config.eval_steps)
                    self.history['val_loss'].append(val_losses.get('total', float('inf')))
                    
                    print(f"\n  Validation at step {self.step}:")
                    for k, v in val_losses.items():
                        print(f"    {k}: {v:.6f}")
                    
                    # 物理一致性评估
                    physics_metrics = self.evaluate_physics(self.val_loader)
                    self.history['physics_metrics'].append(physics_metrics)
                    print(f"  Physics metrics:")
                    for k, v in physics_metrics.items():
                        print(f"    {k}: {v:.6f}")
                        
                    # 保存最佳
                    val_total = val_losses.get('total', float('inf'))
                    if val_total < self.best_val_loss:
                        self.best_val_loss = val_total
                        self.save_checkpoint('best', val_losses, is_best=True)
                        
                # 定期检查点
                if self.step % self.config.save_every == 0 and self.step > 0:
                    self.save_checkpoint(f'step_{self.step}')
                    
                self.step += 1
                
            # Epoch 结束
            print(f"Epoch {self.epoch} complete. Step: {self.step}/{max_steps}")
            
        # 最终保存
        self.save_checkpoint('final')
        print("Training complete!")
        
        # 最终测试集评估
        if self.test_loader:
            print("\nFinal test evaluation:")
            test_losses = self.evaluate(self.test_loader)
            for k, v in test_losses.items():
                print(f"  {k}: {v:.6f}")
            test_physics = self.evaluate_physics(self.test_loader)
            for k, v in test_physics.items():
                print(f"  {k}: {v:.6f}")
                
        return self.history


def create_trainer_from_config(
    config: TrainingConfig,
    train_loader: DataLoader,
    val_loader: DataLoader,
    test_loader: DataLoader = None,
) -> PhysicsTrainer:
    """从配置创建训练器 (延迟导入模型避免循环)"""
    from ..models.cpt import CausalPhysicsTransformer
    
    model = CausalPhysicsTransformer(
        obs_dim=config.obs_dim,
        action_dim=config.action_dim,
        latent_dim=config.latent_dim,
        hidden_dim=config.hidden_dim,
    )
    
    return PhysicsTrainer(model, config, train_loader, val_loader, test_loader)


# ============================================================================
# 实验运行器
# ============================================================================

class ExperimentRunner:
    """运行多个实验配置，记录结果"""
    
    def __init__(self, base_dir: str = 'experiments'):
        self.base_dir = Path(base_dir)
        self.base_dir.mkdir(parents=True, exist_ok=True)
        self.results = []
        
    def run_experiment(
        self,
        exp_name: str,
        config: TrainingConfig,
        train_loader: DataLoader,
        val_loader: DataLoader,
        test_loader: DataLoader = None,
        overrides: Dict = None,
    ) -> Dict:
        """运行单个实验"""
        # 应用覆盖
        if overrides:
            for k, v in overrides.items():
                setattr(config, k, v)
                
        exp_dir = self.base_dir / exp_name
        exp_dir.mkdir(exist_ok=True)
        config.checkpoint_dir = str(exp_dir / 'checkpoints')
        
        # 保存配置
        with open(exp_dir / 'config.json', 'w') as f:
            json.dump(asdict(config), f, indent=2)
            
        print(f"\n{'='*60}")
        print(f"Experiment: {exp_name}")
        print(f"{'='*60}")
        for k, v in asdict(config).items():
            print(f"  {k}: {v}")
            
        # 创建训练器
        trainer = create_trainer_from_config(config, train_loader, val_loader, test_loader)
        
        # 训练
        start_time = time.time()
        history = trainer.train()
        elapsed = time.time() - start_time
        
        # 收集结果
        result = {
            'exp_name': exp_name,
            'config': asdict(config),
            'history': history,
            'elapsed_time': elapsed,
            'best_val_loss': trainer.best_val_loss,
            'grokking_detected': trainer.grokking.transition_detected if trainer.grokking else False,
            'grokking_step': trainer.grokking.transition_step if trainer.grokking else None,
        }
        
        self.results.append(result)
        
        # 保存结果
        with open(exp_dir / 'result.json', 'w') as f:
            # 转换不可序列化对象
            serializable = self._make_serializable(result)
            json.dump(serializable, f, indent=2)
            
        return result
    
    def _make_serializable(self, obj):
        """递归转换为可 JSON 序列化"""
        if isinstance(obj, dict):
            return {k: self._make_serializable(v) for k, v in obj.items()}
        elif isinstance(obj, list):
            return [self._make_serializable(v) for v in obj]
        elif isinstance(obj, (np.integer, np.floating)):
            return float(obj)
        elif isinstance(obj, np.ndarray):
            return obj.tolist()
        elif isinstance(obj, Path):
            return str(obj)
        elif torch.is_tensor(obj):
            return obj.item() if obj.numel() == 1 else obj.tolist()
        else:
            return obj
    
    def run_grid_search(
        self,
        param_grid: Dict[str, List],
        base_config: TrainingConfig,
        train_loader: DataLoader,
        val_loader: DataLoader,
        test_loader: DataLoader = None,
    ) -> List[Dict]:
        """网格搜索超参数"""
        import itertools
        
        keys = list(param_grid.keys())
        values = list(param_grid.values())
        
        results = []
        for i, combo in enumerate(itertools.product(*values)):
            overrides = dict(zip(keys, combo))
            exp_name = f"grid_{i}_" + "_".join(f"{k}={v}" for k, v in overrides.items())
            
            # 复制配置
            config = TrainingConfig(**asdict(base_config))
            
            result = self.run_experiment(exp_name, config, train_loader, val_loader, test_loader, overrides)
            results.append(result)
            
        return results


# ============================================================================
# 使用示例
# ============================================================================

if __name__ == "__main__":
    # 简单测试
    from ..models.cpt import CausalPhysicsTransformer
    from ..data.physics_datasets import generate_bouncing_ball_data, create_dataloaders
    
    print("Testing trainer...")
    
    # 生成数据
    trajectories = generate_bouncing_ball_data(n_trajectories=100, traj_length=100)
    train_loader, val_loader, test_loader = create_dataloaders(
        trajectories, batch_size=16, window_size=20, predict_steps=10
    )
    
    # 配置
    config = TrainingConfig(
        obs_dim=4,
        latent_dim=16,
        hidden_dim=128,
        batch_size=16,
        learning_rate=1e-3,
        max_steps=1000,
        eval_every=200,
        save_every=500,
        device='cpu',
    )
    
    # 创建模型和训练器
    model = CausalPhysicsTransformer(
        obs_dim=config.obs_dim,
        latent_dim=config.latent_dim,
        hidden_dim=config.hidden_dim,
    )
    
    trainer = PhysicsTrainer(model, config, train_loader, val_loader, test_loader)
    
    # 运行几步测试
    print("Running test steps...")
    for i in range(5):
        batch = next(iter(train_loader))
        losses = trainer.train_step(batch)
        print(f"  Step {i}: total={losses['total']:.4f}")
        
    # 评估
    val_losses = trainer.evaluate(val_loader, max_batches=5)
    print(f"Val losses: {val_losses}")
    
    physics_metrics = trainer.evaluate_physics(val_loader)
    print(f"Physics metrics: {physics_metrics}")
    
    print("Trainer test passed!")