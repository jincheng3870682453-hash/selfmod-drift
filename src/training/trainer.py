"""
Training Infrastructure for CPT

包含:
- 训练循环、验证、检查点
- 学习率调度、梯度裁剪、EMA
- Grokking 监控集成
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from typing import Dict, Optional, List
import numpy as np
import json
import time
from pathlib import Path
from dataclasses import dataclass, asdict
import math

try:
    from torch.amp import GradScaler as _GradScaler, autocast as _autocast
    def _make_scaler(enabled):
        return _GradScaler('cuda', enabled=enabled)
    def _make_autocast(enabled):
        return _autocast('cuda', enabled=enabled)
except Exception:  # older torch
    from torch.cuda.amp import GradScaler as _GradScaler, autocast as _autocast
    def _make_scaler(enabled):
        return _GradScaler(enabled=enabled)
    def _make_autocast(enabled):
        return _autocast(enabled=enabled)


@dataclass
class TrainingConfig:
    """训练配置"""
    # 模型
    obs_dim: int = 4
    action_dim: int = 0
    latent_dim: int = 32
    hidden_dim: int = 256
    encoder_layers: int = 3
    decoder_layers: int = 3
    hamiltonian_layers: int = 3

    # 训练
    batch_size: int = 64
    learning_rate: float = 1e-3
    weight_decay: float = 1e-4
    max_epochs: int = 1000
    max_steps: int = 100000
    grad_clip: float = 1.0

    # 学习率调度
    warmup_steps: int = 500
    min_lr: float = 1e-5

    # 混合精度
    use_amp: bool = False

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

    # 损失权重 (物理一致性正则化强度)
    lambda_recon: float = 1.0
    lambda_dyn: float = 1.0
    lambda_causal: float = 1.0
    lambda_energy: float = 10.0
    lambda_momentum: float = 5.0
    lambda_angular: float = 5.0
    lambda_symplectic: float = 1.0
    lambda_dag: float = 0.1
    lambda_kl: float = 0.0

    # Grokking 监控
    grokking_window: int = 100
    grokking_threshold: float = 2.0

    # 设备
    device: str = 'cuda' if torch.cuda.is_available() else 'cpu'

    # 日志
    log_every: int = 100
    project_name: str = 'physics-discovery'

    # 种子
    seed: int = 42


class EMACallback:
    """Exponential Moving Average of model weights"""

    def __init__(self, model: nn.Module, decay: float = 0.999):
        self.decay = decay
        self.shadow = {}
        self.backup = {}
        for name, param in model.named_parameters():
            if param.requires_grad:
                self.shadow[name] = param.data.clone()

    def update(self, model: nn.Module):
        for name, param in model.named_parameters():
            if param.requires_grad and name in self.shadow:
                self.shadow[name].mul_(self.decay).add_(param.data, alpha=1 - self.decay)

    def apply_shadow(self, model: nn.Module):
        self.backup = {}
        for name, param in model.named_parameters():
            if param.requires_grad and name in self.shadow:
                self.backup[name] = param.data.clone()
                param.data.copy_(self.shadow[name])

    def restore(self, model: nn.Module):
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
        if self.warmup_steps > 0 and self.step_count <= self.warmup_steps:
            lr = self.base_lr * (self.step_count / self.warmup_steps)
        else:
            progress = (self.step_count - self.warmup_steps) / max(1, self.max_steps - self.warmup_steps)
            progress = min(max(progress, 0.0), 1.0)
            lr = self.min_lr + 0.5 * (self.base_lr - self.min_lr) * (1 + math.cos(math.pi * progress))
        for param_group in self.optimizer.param_groups:
            param_group['lr'] = lr
        return lr


class PhysicsTrainer:
    """CPT 训练器"""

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

        self.device = torch.device(config.device)
        self.model.to(self.device)

        # 注入损失权重到模型
        if hasattr(self.model, 'lambdas'):
            for k in list(self.model.lambdas.keys()):
                if hasattr(config, f'lambda_{k}'):
                    self.model.lambdas[k] = getattr(config, f'lambda_{k}')

        self.optimizer = optim.AdamW(
            model.parameters(),
            lr=config.learning_rate,
            weight_decay=config.weight_decay,
            betas=(0.9, 0.95),
        )

        steps_per_epoch = max(1, len(train_loader))
        max_steps = min(config.max_steps, config.max_epochs * steps_per_epoch)
        self.max_steps = max_steps
        self.scheduler = CosineLRScheduler(
            self.optimizer, max_steps, config.warmup_steps, config.min_lr)

        self.use_amp = bool(config.use_amp and self.device.type == 'cuda')
        self.scaler = _make_scaler(self.use_amp)

        self.ema = EMACallback(model, config.ema_decay) if config.use_ema else None
        self.grokking = getattr(model, 'gd', None)

        self.checkpoint_dir = Path(config.checkpoint_dir)
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)

        self.step = 0
        self.epoch = 0
        self.best_val_loss = float('inf')
        self.best_checkpoints: List[Path] = []
        self.history: Dict[str, list] = {
            'train_loss': [], 'val_loss': [], 'lr': [],
            'physics_metrics': [], 'grokking': [],
        }

        self._set_seed(config.seed)

    def _set_seed(self, seed: int):
        torch.manual_seed(seed)
        np.random.seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)

    def train_step(self, batch: Dict) -> Dict[str, float]:
        self.model.train()
        obs = batch['obs'].to(self.device)
        obs_target = batch['obs_target'].to(self.device)
        actions = batch.get('actions')
        if actions is not None:
            actions = actions.to(self.device)

        with _make_autocast(self.use_amp):
            losses = self.model.compute_losses(
                obs=obs, actions=actions, obs_target=obs_target)
            loss = losses['total']

        if self.scaler is not None and self.use_amp:
            self.scaler.scale(loss).backward()
            self.scaler.unscale_(self.optimizer)
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.config.grad_clip)
            self.scaler.step(self.optimizer)
            self.scaler.update()
        else:
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.config.grad_clip)
            self.optimizer.step()

        self.optimizer.zero_grad(set_to_none=True)
        self.scheduler.step()

        if self.ema:
            self.ema.update(self.model)

        return {k: (v.item() if torch.is_tensor(v) else float(v)) for k, v in losses.items()}

    def _forward_losses(self, batch: Dict) -> Dict[str, torch.Tensor]:
        obs = batch['obs'].to(self.device)
        obs_target = batch['obs_target'].to(self.device)
        actions = batch.get('actions')
        if actions is not None:
            actions = actions.to(self.device)
        return self.model.compute_losses(obs=obs, actions=actions, obs_target=obs_target)

    def evaluate(self, loader: DataLoader, max_batches: int = None) -> Dict[str, float]:
        use_ema = self.ema is not None
        if use_ema:
            self.ema.apply_shadow(self.model)
        self.model.eval()

        total = {}
        n = 0
        for i, batch in enumerate(loader):
            with torch.no_grad(), _make_autocast(self.use_amp):
                losses = self._forward_losses(batch)
            bsz = batch['obs'].shape[0]
            for k, v in losses.items():
                total[k] = total.get(k, 0.0) + float(v.item()) * bsz
            n += bsz
            if max_batches and (i + 1) >= max_batches:
                break

        if use_ema:
            self.ema.restore(self.model)
        return {k: v / max(1, n) for k, v in total.items()}

    def evaluate_physics(self, loader: DataLoader) -> Dict[str, float]:
        use_ema = self.ema is not None
        if use_ema:
            self.ema.apply_shadow(self.model)
        try:
            metrics = self.model.evaluate_physics_consistency(loader, self.device)
        finally:
            if use_ema:
                self.ema.restore(self.model)
        return metrics

    def save_checkpoint(self, name: str, metrics: Dict = None, is_best: bool = False):
        ckpt = {
            'step': self.step,
            'epoch': self.epoch,
            'model_state': self.model.state_dict(),
            'optimizer_state': self.optimizer.state_dict(),
            'scheduler_step': self.scheduler.step_count,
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
            if len(self.best_checkpoints) > self.config.keep_best:
                old = self.best_checkpoints.pop(0)
                try:
                    if old.exists() and old != path:
                        old.unlink()
                except OSError:
                    pass
        return path

    def load_checkpoint(self, path: str, load_optimizer: bool = True):
        ckpt = torch.load(path, map_location=self.device, weights_only=False)
        self.model.load_state_dict(ckpt['model_state'])
        if load_optimizer:
            if 'optimizer_state' in ckpt:
                self.optimizer.load_state_dict(ckpt['optimizer_state'])
            self.scheduler.step_count = ckpt.get('scheduler_step', 0)
            self.step = ckpt.get('step', 0)
            self.epoch = ckpt.get('epoch', 0)
            self.best_val_loss = ckpt.get('best_val_loss', float('inf'))
            self.history = ckpt.get('history', self.history)
        if self.ema and 'ema_shadow' in ckpt:
            self.ema.shadow = ckpt['ema_shadow']
        print(f"Loaded checkpoint {path} (step={self.step})")

    def train(self):
        print(f"Training on {self.device} | params="
              f"{sum(p.numel() for p in self.model.parameters()):,} | "
              f"max_steps={self.max_steps}")

        while self.step < self.max_steps:
            for batch in self.train_loader:
                if self.step >= self.max_steps:
                    break

                self.epoch = self.step // max(1, len(self.train_loader))
                train_losses = self.train_step(batch)

                for k, v in train_losses.items():
                    self.history.setdefault(k, []).append(v)
                self.history['lr'].append(self.optimizer.param_groups[0]['lr'])

                if self.step % self.config.log_every == 0:
                    parts = ', '.join(f'{k}={v:.4g}' for k, v in train_losses.items()
                                      if k in ('total', 'recon', 'dyn', 'energy', 'symplectic'))
                    print(f"step {self.step:>6} | {parts} | lr={self.optimizer.param_groups[0]['lr']:.2e}")

                # Grokking 监控 (每 50 步用小验证集探测)
                if self.grokking is not None and self.step % 50 == 0 and self.step > 0:
                    val_losses = self.evaluate(self.val_loader, max_batches=8)
                    self.grokking.update(
                        self.step, train_losses['total'], val_losses.get('total', float('inf')))
                    self.history['grokking'].append(self.grokking.get_metrics())

                if self.step % self.config.eval_every == 0 and self.step > 0:
                    val_losses = self.evaluate(self.val_loader, max_batches=self.config.eval_steps)
                    self.history['val_loss'].append(val_losses.get('total', float('inf')))
                    print(f"  [val @ {self.step}] total={val_losses.get('total', float('nan')):.5f} "
                          f"recon={val_losses.get('recon', float('nan')):.5f} "
                          f"dyn={val_losses.get('dyn', float('nan')):.5f}")

                    phys = self.evaluate_physics(self.val_loader)
                    self.history['physics_metrics'].append(phys)
                    print(f"  [phys @ {self.step}] " +
                          ' '.join(f'{k}={v:.4g}' for k, v in phys.items()))

                    if val_losses.get('total', float('inf')) < self.best_val_loss:
                        self.best_val_loss = val_losses['total']
                        self.save_checkpoint('best', val_losses, is_best=True)

                if self.step % self.config.save_every == 0 and self.step > 0:
                    self.save_checkpoint(f'step_{self.step}')

                self.step += 1

        self.save_checkpoint('final')
        print("Training complete.")

        if self.test_loader:
            print("Final test evaluation:")
            test_losses = self.evaluate(self.test_loader)
            for k, v in test_losses.items():
                print(f"  {k}: {v:.6f}")
            for k, v in self.evaluate_physics(self.test_loader).items():
                print(f"  phys.{k}: {v:.6f}")
            self.history['test_losses'] = test_losses

        return self.history


def create_trainer_from_config(config, train_loader, val_loader, test_loader=None):
    from ..models.cpt import CausalPhysicsTransformer
    model = CausalPhysicsTransformer(
        obs_dim=config.obs_dim,
        action_dim=config.action_dim,
        latent_dim=config.latent_dim,
        hidden_dim=config.hidden_dim,
        encoder_layers=config.encoder_layers,
        decoder_layers=config.decoder_layers,
        hamiltonian_layers=config.hamiltonian_layers,
    )
    return PhysicsTrainer(model, config, train_loader, val_loader, test_loader)
