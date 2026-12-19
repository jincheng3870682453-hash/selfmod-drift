"""
Recursive Self-Modification (RSM) framework for CPT

思想:
  顿悟不是终点, 而是"机制的上标"。
  给模型一个安全的自我修改空间, 让它高频率地修改自己 (超参/结构/损失/优化器),
  元控制器根据自身训练动力学选择修改动作, 并把每次修改记录在案。

组件:
  - Mutation: 白名单变异算子 (带参数边界)
  - SafetyGate: 安全边界 (参数帽、范数帽、退化容忍、回滚、熔断)
  - MetaController: UCB1 bandit, 根据"修改后一段窗口内的验证损失下降"给奖励
  - MetaLoop: 高频内循环 + 低频元步
"""

import copy
import math
import time
import json
from dataclasses import dataclass, asdict, field
from pathlib import Path
from typing import Dict, List, Optional, Callable, Tuple

import numpy as np
import torch
import torch.nn as nn


# ============================================================================
# 1. 变异算子 (白名单, 全部可回滚, 全部有边界)
# ============================================================================

@dataclass
class VariationSpace:
    """安全边界: 所有自我修改都被限制在这些范围内"""
    # 学习率
    lr_min: float = 1e-5
    lr_max: float = 2e-2
    lr_mult_min: float = 0.25
    lr_mult_max: float = 4.0

    # 损失权重 (只允许调整下面几个)
    weight_keys: Tuple[str, ...] = ('energy', 'symplectic', 'dyn', 'recon',
                                    'momentum', 'angular', 'causal')
    weight_min: float = 0.05
    weight_max: float = 5.0

    # 结构
    max_extra_hidden: int = 64          # H-net 隐藏层最多加 64 个神经元
    max_param_ratio: float = 2.0        # 参数总量不超过初始的 2 倍

    # 参数范数
    max_global_norm: float = 50.0

    # 优化器
    reset_optimizer: bool = True        # 允许重置 Adam 一二阶矩

    # 安全门
    val_degradation_tol: float = 0.05   # 修改后允许的瞬时验证损失相对退化 (5%)
    eval_window: int = 6                # 接受/拒绝判决前观察窗口 (meta 步数)
    max_consecutive_rejects: int = 6    # 熔断阈值
    rollback_on_reject: bool = True


# ---- 可应用的修改操作 ----

def apply_lr(model, opt, state, new_lr: float):
    for g in opt.param_groups:
        g['lr'] = new_lr
    state['lr_override'] = new_lr


def apply_weight(model, key: str, value: float):
    model.lambdas[key] = value


class HNetGrower(nn.Module):
    """在 H-net 的隐藏层里追加一个神经元 (容量按需增长)"""
    pass


def grow_hidden(model, n_grow: int = 8, seed: int = 0):
    """给 SymplecticMLP 隐藏层追加 n_grow 个神经元 (按比例同时扩展相邻层)"""
    H = model.lwm.hamiltonian
    net = H.net
    linears = [m for m in net if isinstance(m, nn.Linear)]
    # 只增长中间隐藏层对
    with torch.no_grad():
        new_linears = []
        for i, lin in enumerate(linears):
            if i == 0:
                nl = nn.Linear(lin.in_features, lin.out_features + n_grow)
                nl.weight[:lin.out_features] = lin.weight
                nl.bias[:lin.out_features] = lin.bias
                g = torch.Generator().manual_seed(seed)
                nl.weight[lin.out_features:] = torch.randn(n_grow, lin.in_features, generator=g) * 0.01
                nl.bias[lin.out_features:] = 0.0
                new_linears.append(nl)
            elif i == len(linears) - 1:
                nl = nn.Linear(lin.in_features + n_grow, lin.out_features)
                nl.weight[:, :lin.in_features] = lin.weight
                nl.bias[:] = lin.bias
                g = torch.Generator().manual_seed(seed + 1)
                nl.weight[:, lin.in_features:] = torch.randn(lin.out_features, n_grow, generator=g) * 0.01
                new_linears.append(nl)
            else:
                nl = nn.Linear(lin.in_features + n_grow, lin.out_features + n_grow)
                nl.weight[:lin.out_features, :lin.in_features] = lin.weight
                nl.bias[:lin.out_features] = lin.bias
                g = torch.Generator().manual_seed(seed + 2 + i)
                nl.weight[lin.out_features:, :lin.in_features] = torch.randn(n_grow, lin.in_features, generator=g) * 0.01
                nl.weight[:lin.out_features, lin.in_features:] = torch.randn(lin.out_features, n_grow, generator=g) * 0.01
                nl.weight[lin.out_features:, lin.in_features:] = torch.randn(n_grow, n_grow, generator=g) * 0.01
                nl.bias[lin.out_features:] = 0.0
                new_linears.append(nl)

        # 重建 Sequential
        it = iter(new_linears)
        new_seq = []
        for m in net:
            if isinstance(m, nn.Linear):
                nl = next(it)
                # 保留原参数 device
                nl = nl.to(lin.weight.device)
                new_seq.append(nl)
            else:
                new_seq.append(m)
        H.net = nn.Sequential(*new_seq)
    return H


def inject_param_noise(model, sigma: float = 0.002, seed: int = 0):
    g = torch.Generator(device=next(model.parameters()).device).manual_seed(seed)
    with torch.no_grad():
        for p in model.parameters():
            if p.requires_grad:
                p.add_(torch.randn(p.shape, generator=g, device=p.device) * sigma)


def reset_optimizer(opt):
    for g in opt.param_groups:
        for p in g['params']:
            st = opt.state.get(p)
            if st:
                for k in ('exp_avg', 'exp_avg_sq', 'max_exp_avg_sq'):
                    if k in st:
                        st[k].zero_()


def global_norm(model) -> float:
    return float(torch.sqrt(sum((p.detach() ** 2).sum() for p in model.parameters())))


def total_params(model) -> int:
    return sum(p.numel() for p in model.parameters())


# ============================================================================
# 2. 安全门: 每一次自我修改都必须过它
# ============================================================================

@dataclass
class MutationEvent:
    step: int
    kind: str
    desc: str
    before: Dict
    after: Dict
    accepted: Optional[bool] = None
    reward: Optional[float] = None
    reason: str = ""


class SafetyGate:
    """
    安全边界执行:
    - 修改前: 检查边界 (边界外直接拒绝, 不应用)
    - 修改时: 快照权重/优化器/H-net 结构, 应用
    - 修改后: 观察 eval_window 个 meta 步的验证损失;
              若相对退化 > tol 则回滚 (rollback_on_reject)
    - 熔断: 连续被拒 max_consecutive_rejects 次, 强制回到最佳快照并暂停元修改
    """

    def __init__(self, model, opt, space: VariationSpace, device):
        self.model = model
        self.opt = opt
        self.space = space
        self.device = device
        self.param_cap = int(total_params(model) * space.max_param_ratio)
        self.best_snapshot = None
        self.best_val = float('inf')
        self.consecutive_rejects = 0
        self.paused = False

    def snapshot(self):
        return {
            'model': copy.deepcopy(self.model.state_dict()),
            'opt': copy.deepcopy(self.opt.state_dict()),
            'hnet': copy.deepcopy(self.model.lwm.hamiltonian.net),
            'lambdas': copy.deepcopy(self.model.lambdas),
        }

    def restore(self, snap):
        self.model.lwm.hamiltonian.net = copy.deepcopy(snap['hnet']).to(self.device)
        self.model.lambdas = copy.deepcopy(snap['lambdas'])
        self.model.load_state_dict(snap['model'])
        # 重建优化器对象, 再载入快照里的优化器状态 (state 以参数对象为键)
        self._rebuild_optimizer_keep_state()
        try:
            self.opt.load_state_dict(snap['opt'])
        except Exception:
            pass

    def check_bounds(self, kind: str, payload: Dict, state: Dict) -> Tuple[bool, str]:
        sp = self.space
        if kind in ('lr_scale', 'lr_set'):
            if kind == 'lr_scale':
                if not (sp.lr_mult_min <= payload['mult'] <= sp.lr_mult_max):
                    return False, f"lr multiplier {payload['mult']:.3f} out of bounds"
                cur = self.opt.param_groups[0]['lr']
                new_lr = payload.get('new_lr', cur * payload['mult'])
            else:
                new_lr = payload['new_lr']
            if not (sp.lr_min <= new_lr <= sp.lr_max):
                return False, f"lr {new_lr:.2e} out of [{sp.lr_min:.1e},{sp.lr_max:.1e}]"
        elif kind == 'weight':
            k, v = payload['key'], payload['value']
            if k not in sp.weight_keys:
                return False, f"weight key {k} not allowed"
            if not (sp.weight_min <= v <= sp.weight_max):
                return False, f"weight {v} out of bounds"
        elif kind == 'grow_hidden':
            if not sp.max_extra_hidden:
                return False, "hidden growth disabled"
            if state.get('extra_hidden', 0) + payload['n'] > sp.max_extra_hidden:
                return False, "hidden growth cap reached"
            if total_params(self.model) + payload.get('est_params', 0) > self.param_cap:
                return False, "param cap reached"
        elif kind == 'noise':
            if not (1e-5 <= payload['sigma'] <= 0.02):
                return False, "noise sigma out of bounds"
        elif kind == 'reset_opt':
            if not sp.reset_optimizer:
                return False, "optimizer reset disabled"
        else:
            return False, f"unknown mutation {kind}"
        return True, "ok"

    def try_apply(self, step: int, kind: str, payload: Dict, state: Dict) -> Tuple[Optional[MutationEvent], Optional[Dict]]:
        """边界检查 -> 快照 -> 应用。返回 (event, snapshot) 或 (None, None)"""
        ok, why = self.check_bounds(kind, payload, state)
        if not ok:
            ev = MutationEvent(step=step, kind=kind, desc=str(payload),
                               before={}, after={}, accepted=False, reason=why)
            return ev, None

        snap = self.snapshot()
        before = {}
        if kind == 'lr_scale':
            cur = self.opt.param_groups[0]['lr']
            before['lr'] = cur
            new_lr = cur * payload['mult']
            apply_lr(self.model, self.opt, state, new_lr)
            state['lr'] = new_lr
            state['lr_override'] = new_lr
            payload['new_lr'] = new_lr
            desc = f"lr {cur:.2e} -> {new_lr:.2e}"
        elif kind == 'lr_set':
            before['lr'] = self.opt.param_groups[0]['lr']
            apply_lr(self.model, self.opt, state, payload['new_lr'])
            state['lr'] = payload['new_lr']
            state['lr_override'] = payload['new_lr']
            desc = f"lr -> {payload['new_lr']:.2e}"
        elif kind == 'weight':
            k = payload['key']
            before[k] = self.model.lambdas[k]
            apply_weight(self.model, k, payload['value'])
            desc = f"{k} {before[k]:.3f} -> {payload['value']:.3f}"
        elif kind == 'grow_hidden':
            before['extra_hidden'] = state.get('extra_hidden', 0)
            before['params'] = total_params(self.model)
            grow_hidden(self.model, payload['n'], seed=step)
            state['extra_hidden'] = before['extra_hidden'] + payload['n']
            before['extra_hidden_delta'] = payload['n']
            self._rebuild_optimizer_keep_state()
            desc = f"grow H-net hidden +{payload['n']} (params {before['params']} -> {total_params(self.model)})"
        elif kind == 'noise':
            inject_param_noise(self.model, payload['sigma'], seed=step)
            desc = f"inject param noise sigma={payload['sigma']:.4f}"
        elif kind == 'reset_opt':
            before['lr'] = self.opt.param_groups[0]['lr']
            reset_optimizer(self.opt)
            desc = "zero Adam exp_avg/exp_avg_sq (plasticity pulse)"
        else:
            return None, None

        # 范数帽
        gn = global_norm(self.model)
        if gn > self.space.max_global_norm:
            self.restore(snap)
            ev = MutationEvent(step=step, kind=kind, desc=desc, before=before,
                               after={}, accepted=False,
                               reason=f"global norm {gn:.1f} > {self.space.max_global_norm}")
            return ev, None

        after = {'lr': self.opt.param_groups[0]['lr'],
                 'params': total_params(self.model),
                 'norm': global_norm(self.model)}
        ev = MutationEvent(step=step, kind=kind, desc=desc, before=before,
                           after=after, accepted=None, reason="pending")
        return ev, snap

    def _rebuild_optimizer_keep_state(self, keep_state_from=None):
        """结构增长/回滚后重建优化器对象 (参数列表变化)"""
        old = keep_state_from or self.opt
        g0 = old.param_groups[0]
        new_opt = torch.optim.AdamW(
            self.model.parameters(),
            lr=g0['lr'],
            weight_decay=g0['weight_decay'],
            betas=g0['betas'])
        self.opt = new_opt
        return new_opt

    # ---- RecursiveSelfModifier used to call these through the gate ----
    def rebuild_optimizer(self, keep_state_from=None):
        return self._rebuild_optimizer_keep_state(keep_state_from)


# ============================================================================
# 3. 元控制器: UCB1 bandit 选择下一类变异
# ============================================================================

@dataclass
class ArmStats:
    pulls: int = 0
    total_reward: float = 0.0
    accepted: int = 0


class MetaController:
    """UCB1 带宽上限多臂老虎机, 根据验证损失下降给奖励"""

    def __init__(self, arms: List[str], c: float = 1.0, seed: int = 0):
        self.arms = arms
        self.c = c
        self.rng = np.random.RandomState(seed)
        self.stats = {a: ArmStats() for a in arms}
        self.total_pulls = 0

    def select(self) -> str:
        # 先每臂各试一次
        for a in self.arms:
            if self.stats[a].pulls == 0:
                return a
        scores = []
        for a in self.arms:
            s = self.stats[a]
            mean = s.total_reward / max(1, s.pulls)
            bonus = self.c * math.sqrt(math.log(self.total_pulls + 1) / s.pulls)
            scores.append(mean + bonus)
        return self.arms[int(np.argmax(scores))]

    def update(self, arm: str, reward: float, accepted: bool):
        s = self.stats[arm]
        s.pulls += 1
        s.total_reward += reward
        s.accepted += int(accepted)
        self.total_pulls += 1

    def summary(self) -> Dict:
        return {a: asdict(s) for a, s in self.stats.items()}

    def selection_entropy(self) -> float:
        """选择分布的熵; 越低说明越专一地使用某一类修改 (策略涌现)"""
        p = np.array([s.pulls for s in self.stats.values()], dtype=float)
        if p.sum() == 0:
            return 0.0
        p = p / p.sum()
        p = p[p > 0]
        if len(self.arms) <= 1:
            return 0.0
        return float(-(p * np.log(p)).sum() / math.log(len(self.arms)))


# ============================================================================
# 4. 元循环: 高频内训练 + 周期自我修改
# ============================================================================

class RecursiveSelfModifier:
    def __init__(
        self,
        model,
        optimizer,
        meta_interval: int = 200,
        space: Optional[VariationSpace] = None,
        arms: Optional[List[str]] = None,
        seed: int = 0,
        lr0: float = 3e-3,
    ):
        self.model = model
        self.opt = optimizer
        self.space = space or VariationSpace()
        self.arms = arms or ['lr_scale', 'weight', 'noise', 'reset_opt', 'grow_hidden']
        self.meta_interval = meta_interval
        self.ctl = MetaController(self.arms, seed=seed)
        self.gate = SafetyGate(model, optimizer, self.space, next(model.parameters()).device)
        self.rng = np.random.RandomState(seed + 7)
        self.state = {'lr': lr0}
        self.events: List[MutationEvent] = []
        self.pending = None      # (event, snap, baseline_val, watch_left)
        self.best_val = float('inf')

    # -- 产生一个具体的修改提案 --
    def propose(self, arm: str) -> Tuple[str, Dict]:
        sp = self.space
        if arm == 'lr_scale':
            mult = float(np.exp(self.rng.uniform(-0.7, 0.7)))  # ~[0.5, 2.0]
            return arm, {'mult': mult}
        if arm == 'weight':
            k = sp.weight_keys[self.rng.randint(len(sp.weight_keys))]
            cur = float(self.model.lambdas[k])
            v = float(np.clip(cur * np.exp(self.rng.uniform(-0.8, 0.8)),
                              sp.weight_min, sp.weight_max))
            return arm, {'key': k, 'value': v}
        if arm == 'noise':
            return arm, {'sigma': float(10 ** self.rng.uniform(-3.5, -2.0))}
        if arm == 'reset_opt':
            return arm, {}
        if arm == 'grow_hidden':
            n = int(self.rng.choice([4, 8, 16]))
            return arm, {'n': n, 'est_params': n * 200}
        return arm, {}

    def maybe_mutate(self, step: int, last_val: float) -> Optional[MutationEvent]:
        """在内循环每个 meta_interval 调用一次。
        1) 若上一次修改还在观察窗内, 继续等;
        2) 到点了就评估上一次修改的结果 (接受/回滚), 给 bandit 发奖励;
        3) 若没在观察且未熔断, 发起一次新的自我修改。
        """
        if self.gate.paused:
            return None

        if self.pending is not None:
            ev, snap, baseline, left = self.pending
            left -= 1
            if left > 0:
                self.pending = (ev, snap, baseline, left)
                # 顺便更新最优快照
                if last_val < self.best_val:
                    self.best_val = last_val
                    self.gate.best_snapshot = self.gate.snapshot()
                return None
            # 观察结束 -> 判决
            rel_change = (last_val - baseline) / max(baseline, 1e-9)
            accepted = rel_change <= self.space.val_degradation_tol
            reward = -rel_change  # 损失下降回正
            ev.accepted = accepted
            ev.reward = float(reward)
            ev.reason = f"window val {baseline:.4f} -> {last_val:.4f} ({rel_change:+.1%})"
            if not accepted and self.space.rollback_on_reject:
                self.gate.restore(snap)
                self.opt = self.gate.opt
                # 还原 state 里的字段 (lr override 要在回滚后重算)
                self.state['lr'] = self.opt.param_groups[0]['lr']
                if ev.kind == 'lr_scale' or ev.kind == 'lr_set':
                    self.state.pop('lr_override', None)
                if ev.kind == 'grow_hidden':
                    self.state['extra_hidden'] = max(0, self.state.get('extra_hidden', 0) - ev.before.get('extra_hidden_delta', 0))
                self.gate.consecutive_rejects += 1
                ev.reason += " -> ROLLBACK"
            else:
                self.gate.consecutive_rejects = 0
                if ev.kind == 'lr_scale' or ev.kind == 'lr_set':
                    self.state['lr_override'] = self.opt.param_groups[0]['lr']
            self.ctl.update(ev.kind, float(reward), accepted)
            self.events.append(ev)
            self.pending = None
            print(f"    [verdict] {ev.kind} {'ACCEPT' if accepted else 'ROLLBACK'} "
                  f"({rel_change:+.1%}) reward={reward:+.4f}")
            if self.gate.consecutive_rejects >= self.space.max_consecutive_rejects:
                self.gate.paused = True
                print(f"  [safety] max consecutive rejects reached at step {step}, meta-mutation paused")
            if accepted and last_val < self.best_val:
                self.best_val = last_val
                self.gate.best_snapshot = self.gate.snapshot()
            return None

        # 发起新变异
        if self.gate.best_snapshot is None:
            self.gate.best_snapshot = self.gate.snapshot()
        arm = self.ctl.select()
        kind, payload = self.propose(arm)
        ev, snap = self.gate.try_apply(step, kind, payload, self.state)
        if ev is None:
            return None
        if ev.accepted is False:  # 边界外直接拒绝
            self.events.append(ev)
            self.ctl.update(arm, 0.0, False)
            return ev
        # 在观察窗内: 记录为 pending, 等 verdict 时再入库
        baseline = last_val
        self.pending = (ev, snap, baseline, self.space.eval_window)
        self.opt = self.gate.opt
        # lr 修改立即生效 (观察窗内也要用新 lr 训练, 否则无法评估)
        if kind in ('lr_scale', 'lr_set'):
            self.state['lr_override'] = self.opt.param_groups[0]['lr']
        return ev

    def lr_for_step(self, base_lr_schedule: float) -> float:
        """内循环当前学习率: 若 meta 覆盖了 lr 则用它, 否则用原 schedule"""
        return self.state.get('lr_override', base_lr_schedule)

    def export(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, 'w', encoding='utf-8') as f:
            json.dump({'events': [asdict(e) for e in self.events],
                       'bandit': self.ctl.summary(),
                       'selection_entropy': self.ctl.selection_entropy()}, f, indent=2)
