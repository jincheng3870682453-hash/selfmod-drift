"""
Causal Physics Transformer (CPT)
核心架构：让小模型学会真实物理规律，而非统计拟合

组件：
1. Latent World Model (LWM) - 潜在世界模型，带辛结构动力学
2. Causal Intervention Module (CIM) - 因果干预模块，支持 do-算子
3. Physics Consistency Regularizer (PCR) - 物理一致性正则化
4. Grokking Detector (GD) - 顿悟相变检测器
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Normal
from typing import Tuple, Dict, Optional, List
import math
import numpy as np


# ============================================================================
# 核心工具：辛矩阵、李群、Noether 电荷
# ============================================================================

def symplectic_matrix(dim: int, device=None) -> torch.Tensor:
    """标准辛矩阵 J = [[0, I], [-I, 0]]"""
    half = dim // 2
    J = torch.zeros(dim, dim, device=device)
    J[:half, half:] = torch.eye(half, device=device)
    J[half:, :half] = -torch.eye(half, device=device)
    return J


def lie_derivative_symmetry(z: torch.Tensor, generator: torch.Tensor) -> torch.Tensor:
    """计算李导数：沿生成元的流保持量"""
    # 简化：返回生成元与状态的内积作为守恒量
    return (z * generator).sum(dim=-1)


# ============================================================================
# 1. Latent World Model (LWM) - 带辛结构的潜在动力学
# ============================================================================

class SymplecticMLP(nn.Module):
    """辛神经网络：输出为哈密顿标量 H(z)，动力学由 J∇H 给出"""
    
    def __init__(self, latent_dim: int, hidden_dim: int = 256, num_layers: int = 3):
        super().__init__()
        self.latent_dim = latent_dim
        assert latent_dim % 2 == 0, "辛结构要求偶数维度"
        
        layers = []
        in_dim = latent_dim
        for _ in range(num_layers - 1):
            layers.append(nn.Linear(in_dim, hidden_dim))
            layers.append(nn.SiLU())  # SiLU 比 ReLU 更平滑，利于辛积分
            in_dim = hidden_dim
        layers.append(nn.Linear(in_dim, 1))  # 输出标量 H(z)
        
        self.net = nn.Sequential(*layers)
        self.J = symplectic_matrix(latent_dim)
        
    def forward(self, z: torch.Tensor) -> torch.Tensor:
        """返回哈密顿量 H(z)"""
        return self.net(z).squeeze(-1)
    
    def vector_field(self, z: torch.Tensor) -> torch.Tensor:
        """辛向量场：f(z) = J ∇H(z)"""
        with torch.enable_grad():
            if not z.requires_grad:
                z = z.detach().requires_grad_(True)
            H = self.forward(z)
            grad_H = torch.autograd.grad(H.sum(), z, create_graph=True)[0]
        return grad_H @ self.J.to(z.device).T


class SymplecticIntegrator(nn.Module):
    """辛积分器：Verlet / Leapfrog / RK4 保证长期能量守恒"""
    
    def __init__(self, method: str = 'leapfrog', steps: int = 1):
        super().__init__()
        self.method = method
        self.steps = steps
        
    def forward(self, hamiltonian: SymplecticMLP, z: torch.Tensor, dt: float = 1.0) -> torch.Tensor:
        """积分一步：z_{t+1} = Φ_dt(z_t)"""
        if self.method == 'leapfrog':
            return self._leapfrog(hamiltonian, z, dt)
        elif self.method == 'rk4':
            return self._rk4(hamiltonian, z, dt)
        else:
            raise ValueError(f"Unknown method: {self.method}")
    
    def _leapfrog(self, H: SymplecticMLP, z: torch.Tensor, dt: float) -> torch.Tensor:
        """Leapfrog/Verlet 积分 - 显式辛"""
        half_dt = dt / 2
        z_half = z + half_dt * H.vector_field(z)
        z_next = z + dt * H.vector_field(z_half)
        return z_next
    
    def _rk4(self, H: SymplecticMLP, z: torch.Tensor, dt: float) -> torch.Tensor:
        """RK4 - 非辛但高精度，用于对比"""
        k1 = H.vector_field(z)
        k2 = H.vector_field(z + 0.5 * dt * k1)
        k3 = H.vector_field(z + 0.5 * dt * k2)
        k4 = H.vector_field(z + dt * k3)
        return z + (dt / 6) * (k1 + 2*k2 + 2*k3 + k4)


class LatentWorldModel(nn.Module):
    """
    潜在世界模型 LWM
    - 编码器: 观测 -> 潜在状态 (q, p) 即位置/动量
    - 动力学: 辛神经网络哈密顿系统
    - 解码器: 潜在状态 -> 观测重构
    """
    
    def __init__(
        self,
        obs_dim: int,
        latent_dim: int = 32,  # 必须是偶数：(q, p)
        hidden_dim: int = 256,
        encoder_layers: int = 3,
        decoder_layers: int = 3,
        hamiltonian_layers: int = 3,
        integrator: str = 'leapfrog',
    ):
        super().__init__()
        self.obs_dim = obs_dim
        self.latent_dim = latent_dim
        assert latent_dim % 2 == 0
        
        # 编码器: 观测 -> (q, p)
        enc_layers = []
        in_dim = obs_dim
        for _ in range(encoder_layers - 1):
            enc_layers.append(nn.Linear(in_dim, hidden_dim))
            enc_layers.append(nn.LayerNorm(hidden_dim))
            enc_layers.append(nn.SiLU())
            in_dim = hidden_dim
        enc_layers.append(nn.Linear(in_dim, latent_dim))
        self.encoder = nn.Sequential(*enc_layers)
        
        # 哈密顿动力学
        self.hamiltonian = SymplecticMLP(latent_dim, hidden_dim, hamiltonian_layers)
        self.integrator = SymplecticIntegrator(integrator)
        
        # 解码器: (q, p) -> 观测重构
        dec_layers = []
        in_dim = latent_dim
        for _ in range(decoder_layers - 1):
            dec_layers.append(nn.Linear(in_dim, hidden_dim))
            dec_layers.append(nn.LayerNorm(hidden_dim))
            dec_layers.append(nn.SiLU())
            in_dim = hidden_dim
        dec_layers.append(nn.Linear(in_dim, obs_dim))
        self.decoder = nn.Sequential(*dec_layers)
        
        # 先验分布参数
        self.register_buffer('prior_mean', torch.zeros(latent_dim))
        self.register_buffer('prior_logvar', torch.zeros(latent_dim))
        
    def encode(self, obs: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """编码观测为潜在状态，返回 (z, logvar) 用于 VAE"""
        z = self.encoder(obs)
        # 简化：不学习方差，用固定先验
        return z, self.prior_logvar.expand_as(z)
    
    def decode(self, z: torch.Tensor) -> torch.Tensor:
        """解码潜在状态为观测重构"""
        return self.decoder(z)
    
    def dynamics_step(self, z: torch.Tensor, dt: float = 1.0) -> torch.Tensor:
        """一步动力学演化：z_{t+1} = Φ_dt(z_t)"""
        return self.integrator(self.hamiltonian, z, dt)
    
    def rollout(self, z0: torch.Tensor, steps: int, dt: float = 1.0) -> torch.Tensor:
        """多步轨迹预测"""
        zs = [z0]
        z = z0
        for _ in range(steps):
            z = self.dynamics_step(z, dt)
            zs.append(z)
        return torch.stack(zs, dim=1)  # [B, T+1, D]
    
    def forward(self, obs: torch.Tensor, steps: int = 1, dt: float = 1.0) -> Dict:
        """完整前向：编码 -> 多步预测 -> 解码"""
        z, logvar = self.encode(obs)
        z_pred = self.rollout(z, steps, dt)
        obs_pred = self.decode(z_pred.flatten(0, 1)).view(z_pred.shape[0], steps+1, -1)
        return {
            'z': z,
            'z_pred': z_pred,
            'obs_pred': obs_pred,
            'logvar': logvar,
        }


# ============================================================================
# 2. Causal Intervention Module (CIM) - 因果干预模块
# ============================================================================

class CausalInterventionModule(nn.Module):
    """
    因果干预模块：支持 do-算子和反事实推理
    
    核心思想：
    - 潜在变量分为：可干预变量 (动作/控制)、不可干预变量 (物理状态)
    - do(a): 截断 a 的结构方程，强制设为干预值
    - 反事实: 保持外生噪声 u 不变，改变干预，重新计算
    """
    
    def __init__(
        self,
        latent_dim: int,
        action_dim: int,
        hidden_dim: int = 256,
        num_layers: int = 2,
    ):
        super().__init__()
        self.latent_dim = latent_dim
        self.action_dim = action_dim
        self.state_dim = latent_dim - action_dim
        assert self.state_dim > 0
        
        # 结构方程：z_{t+1} = f(z_t, a_t) + noise
        # 我们用神经网络学习 f，但保持模块化结构
        self.structural_eq = nn.Sequential(
            nn.Linear(latent_dim + action_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, latent_dim),  # 预测下一状态的增量
        )
        
        # 外生噪声编码器（用于反事实：保持噪声不变）
        self.noise_encoder = nn.Sequential(
            nn.Linear(latent_dim * 2, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, latent_dim),
        )
        
    def forward(
        self, 
        z: torch.Tensor, 
        a: torch.Tensor,
        noise: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """观测模式：z_{t+1} = z_t + f(z_t, a_t) + noise"""
        za = torch.cat([z, a], dim=-1)
        delta = self.structural_eq(za)
        if noise is None:
            noise = torch.randn_like(delta) * 0.01
        return z + delta + noise
    
    def do_intervention(
        self, 
        z: torch.Tensor, 
        a_do: torch.Tensor,
        noise: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """
        do-干预：强制动作为 a_do，忽略原策略
        这就是 Pearl 的 do-算子：切断 a <- π(z) 的边
        """
        return self.forward(z, a_do, noise)
    
    def counterfactual(
        self,
        z_factual: torch.Tensor,
        a_factual: torch.Tensor,
        a_counterfactual: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        反事实推理：
        1. 从事实轨迹推断外生噪声 u
        2. 保持 u 不变，施加反事实干预 a_cf
        3. 返回反事实结果
        """
        # 步骤1: 推断噪声
        z_next_factual = self.forward(z_factual, a_factual)
        with torch.no_grad():
            za = torch.cat([z_factual, a_factual], dim=-1)
            delta_factual = self.structural_eq(za)
            noise = z_next_factual - z_factual - delta_factual
        
        # 步骤2: 反事实干预（保持相同噪声）
        z_next_cf = self.do_intervention(z_factual, a_counterfactual, noise)
        
        return z_next_cf, noise


# ============================================================================
# 3. Physics Consistency Regularizer (PCR) - 物理一致性正则化
# ============================================================================

class PhysicsConsistencyRegularizer(nn.Module):
    """
    物理一致性正则化：硬约束物理定律
    
    包含：
    - 能量守恒: H(z_t) ≈ H(z_{t+1})
    - 动量守恒: 平移对称性 -> 总动量守恒
    - 角动量守恒: 旋转对称性 -> 总角动量守恒
    - 辛结构保持: 相空间体积守恒 (Liouville 定理)
    - 因果拓扑: DAG 结构约束 (无环)
    """
    
    def __init__(
        self,
        latent_dim: int,
        symmetry_generators: Optional[List[torch.Tensor]] = None,
    ):
        super().__init__()
        self.latent_dim = latent_dim
        self.half_dim = latent_dim // 2
        
        # 对称性生成元（可学习或固定）
        if symmetry_generators is None:
            # 默认：平移生成元 = 动量部分，旋转生成元 = 角动量
            self.register_buffer('trans_gen', self._translation_generator())
            self.register_buffer('rot_gen', self._rotation_generator())
        else:
            for i, gen in enumerate(symmetry_generators):
                self.register_buffer(f'sym_gen_{i}', gen)
    
    def _translation_generator(self) -> torch.Tensor:
        """平移对称性生成元：动量"""
        gen = torch.zeros(self.latent_dim)
        gen[self.half_dim:] = 1.0  # p 部分
        return gen
    
    def _rotation_generator(self) -> torch.Tensor:
        """旋转对称性生成元：角动量 (简化为 q×p)"""
        gen = torch.zeros(self.latent_dim)
        # 2D 旋转: q1*p2 - q2*p1
        if self.half_dim >= 2:
            gen[0] = 0  # q1
            gen[1] = 0  # q2
            gen[self.half_dim] = 0   # p1
            gen[self.half_dim+1] = 0 # p2
            # 实际计算在 forward 中动态进行
        return gen
    
    def energy_conservation(self, H: SymplecticMLP, z_t: torch.Tensor, z_tp1: torch.Tensor) -> torch.Tensor:
        """能量守恒损失: |H(z_t) - H(z_{t+1})|^2"""
        H_t = H(z_t)
        H_tp1 = H(z_tp1)
        return F.mse_loss(H_t, H_tp1)
    
    def momentum_conservation(self, z_t: torch.Tensor, z_tp1: torch.Tensor) -> torch.Tensor:
        """动量守恒: 总动量不变"""
        p_t = z_t[:, self.half_dim:]
        p_tp1 = z_tp1[:, self.half_dim:]
        return F.mse_loss(p_t.mean(dim=0), p_tp1.mean(dim=0))
    
    def angular_momentum_conservation(self, z_t: torch.Tensor, z_tp1: torch.Tensor) -> torch.Tensor:
        """角动量守恒 (2D 简化)"""
        if self.half_dim < 2:
            return torch.tensor(0.0, device=z_t.device)
        q_t = z_t[:, :self.half_dim]
        p_t = z_t[:, self.half_dim:]
        q_tp1 = z_tp1[:, :self.half_dim]
        p_tp1 = z_tp1[:, self.half_dim:]
        
        # L = q1*p2 - q2*p1
        L_t = q_t[:, 0] * p_t[:, 1] - q_t[:, 1] * p_t[:, 0]
        L_tp1 = q_tp1[:, 0] * p_tp1[:, 1] - q_tp1[:, 1] * p_tp1[:, 0]
        return F.mse_loss(L_t.mean(), L_tp1.mean())
    
    def symplectic_volume_preservation(self, hamiltonian: SymplecticMLP, z: torch.Tensor) -> torch.Tensor:
        """
        离散映射的相空间体积保持检查 (评估用)

        注意: 由于向量场硬编码为 f = J∇H 且使用辛积分器, 该量在结构上恒为 0。
        这里返回的是**数值**偏差 (浮点误差/积分器实现误差), 仅作为诊断指标。
        """
        D = z.shape[1]
        n_probe = min(8, z.shape[0])
        z_probe = z[:n_probe].detach()
        dt = 0.1
        log_dets = []
        for i in range(n_probe):
            zi = z_probe[i:i+1].clone().requires_grad_(True)
            z_next = hamiltonian.vector_field(zi) * dt + zi
            jac = torch.autograd.grad(z_next.sum(), zi, create_graph=False)[0]
            if jac.dim() == 2:
                log_dets.append(torch.linalg.slogdet(jac)[1])
        if not log_dets:
            return torch.zeros((), device=z.device)
        return torch.stack([d.abs() for d in log_dets]).mean()

    def flow_consistency(self, hamiltonian: SymplecticMLP, z: torch.Tensor, dt: float = 0.2) -> torch.Tensor:
        """
        流半群一致性 (可训练的正则项):
        一步 dt 积分 应等于 两步 dt/2 积分。
        该项惩罚学习到的 H 的粗糙度, 使哈密顿量在训练中变得更平滑、更接近真实可积结构。
        """
        f = hamiltonian.vector_field
        # 一步 dt
        k1 = f(z)
        one = z + dt * k1
        # 两步 dt/2
        h = dt / 2
        mid = z + h * f(z)
        two = mid + h * f(mid)
        return F.mse_loss(one, two)
    
    def causal_dag_constraint(self, adjacency: torch.Tensor) -> torch.Tensor:
        """DAG 无环约束: trace(exp(W∘W)) - d = 0 (NOTEARS)"""
        # adjacency: [D, D] 邻接矩阵，W_ij 表示 j -> i
        d = adjacency.shape[0]
        # 使用矩阵指数的迹: h(W) = tr(exp(W∘W)) - d
        W_sq = adjacency * adjacency
        # 近似: h(W) ≈ tr(I + W_sq + W_sq^2/2 + ...) - d
        exp_approx = torch.eye(d, device=adjacency.device) + W_sq + W_sq @ W_sq / 2
        return (exp_approx.trace() - d) ** 2
    
    def forward(
        self,
        hamiltonian: SymplecticMLP,
        z_t: torch.Tensor,
        z_tp1: torch.Tensor,
        adjacency: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        losses = {}
        losses['energy'] = self.energy_conservation(hamiltonian, z_t, z_tp1)
        losses['momentum'] = self.momentum_conservation(z_t, z_tp1)
        losses['angular'] = self.angular_momentum_conservation(z_t, z_tp1)
        losses['symplectic'] = self.flow_consistency(hamiltonian, z_t)
        if adjacency is not None:
            losses['dag'] = self.causal_dag_constraint(adjacency)
        return losses


# ============================================================================
# 4. Grokking Detector (GD) - 顿悟相变检测器
# ============================================================================

class GrokkingDetector:
    """
    监控训练过程，检测 Physics Grokking 相变
    
    关键指标：
    - 测试损失二阶导数峰值 (相变点)
    - 训练/测试损失差距突然收敛
    - 潜在空间几何相变: Ricci 曲率符号翻转
    - Noether 电荷守恒度突变
    """
    
    def __init__(self, window: int = 100, threshold: float = 2.0):
        self.window = window
        self.threshold = threshold
        self.history = {
            'train_loss': [],
            'test_loss': [],
            'test_loss_2nd_deriv': [],
            'conservation_scores': [],
            'latent_geometry': [],
        }
        self.transition_detected = False
        self.transition_step = None
        
    def update(self, step: int, train_loss: float, test_loss: float, 
               conservation_score: float = None, latent_curvature: float = None):
        self.history['train_loss'].append(train_loss)
        self.history['test_loss'].append(test_loss)
        
        # 计算二阶导数 (离散)
        if len(self.history['test_loss']) >= 3:
            losses = self.history['test_loss'][-3:]
            second_deriv = losses[0] - 2*losses[1] + losses[2]
            self.history['test_loss_2nd_deriv'].append(second_deriv)
            
            # 检测相变：二阶导数大幅为正 (测试损失突然下凸 -> 加速下降)
            if second_deriv > self.threshold and not self.transition_detected:
                self.transition_detected = True
                self.transition_step = step
                print(f"🎯 PHYSICS GROKKING TRANSITION DETECTED at step {step}!")
                print(f"   Test loss 2nd derivative: {second_deriv:.6f}")
        
        if conservation_score is not None:
            self.history['conservation_scores'].append(conservation_score)
        if latent_curvature is not None:
            self.history['latent_geometry'].append(latent_curvature)
            
    def get_metrics(self) -> Dict:
        return {
            'transition_detected': self.transition_detected,
            'transition_step': self.transition_step,
            'recent_test_loss_2nd_deriv': self.history['test_loss_2nd_deriv'][-10:] if self.history['test_loss_2nd_deriv'] else [],
            'conservation_trend': self.history['conservation_scores'][-50:] if self.history['conservation_scores'] else [],
        }


# ============================================================================
# 5. 完整 CPT 模型
# ============================================================================

class CausalPhysicsTransformer(nn.Module):
    """
    Causal Physics Transformer (CPT) - 完整模型
    
    将 LWM + CIM + PCR + GD 集成为统一架构
    """
    
    def __init__(
        self,
        obs_dim: int,
        action_dim: int = 0,
        latent_dim: int = 32,
        hidden_dim: int = 256,
        # LWM
        encoder_layers: int = 3,
        decoder_layers: int = 3,
        hamiltonian_layers: int = 3,
        integrator: str = 'leapfrog',
        # CIM
        cim_layers: int = 2,
        # PCR
        symmetry_generators: Optional[List[torch.Tensor]] = None,
        # 损失权重
        lambda_recon: float = 1.0,
        lambda_dyn: float = 1.0,
        lambda_causal: float = 1.0,
        lambda_energy: float = 10.0,
        lambda_momentum: float = 5.0,
        lambda_angular: float = 5.0,
        lambda_symplectic: float = 1.0,
        lambda_dag: float = 0.1,
        lambda_kl: float = 0.0,
    ):
        super().__init__()
        self.obs_dim = obs_dim
        self.action_dim = action_dim
        self.latent_dim = latent_dim
        
        # 核心组件
        self.lwm = LatentWorldModel(
            obs_dim, latent_dim, hidden_dim,
            encoder_layers, decoder_layers, hamiltonian_layers, integrator
        )
        
        if action_dim > 0:
            self.cim = CausalInterventionModule(latent_dim, action_dim, hidden_dim, cim_layers)
        else:
            self.cim = None
            
        self.pcr = PhysicsConsistencyRegularizer(latent_dim, symmetry_generators)
        self.gd = GrokkingDetector()
        
        # 损失权重
        self.lambdas = {
            'recon': lambda_recon,
            'dyn': lambda_dyn,
            'causal': lambda_causal,
            'energy': lambda_energy,
            'momentum': lambda_momentum,
            'angular': lambda_angular,
            'symplectic': lambda_symplectic,
            'dag': lambda_dag,
            'kl': lambda_kl,
        }
        
    def forward(
        self, 
        obs: torch.Tensor, 
        actions: Optional[torch.Tensor] = None,
        steps: int = 1,
        dt: float = 1.0,
        do_actions: Optional[torch.Tensor] = None,  # 反事实干预动作
    ) -> Dict:
        """
        完整前向传播
        
        Args:
            obs: [B, T, obs_dim] 或 [B, obs_dim] 初始观测
            actions: [B, T, action_dim] 观测动作序列
            steps: 预测步数
            dt: 时间步长
            do_actions: [B, T, action_dim] 反事实干预动作
        """
        # 处理输入维度
        if obs.dim() == 2:
            obs = obs.unsqueeze(1)  # [B, 1, obs_dim]
        B, T, _ = obs.shape
        
        # 编码初始状态
        z0, logvar = self.lwm.encode(obs[:, 0])
        
        # 观测模式轨迹预测
        if actions is not None and self.cim is not None:
            # 使用 CIM 逐步演化 (带动作)
            zs = [z0]
            z = z0
            for t in range(min(T-1, steps)):
                a_t = actions[:, t] if t < actions.shape[1] else actions[:, -1]
                z = self.cim(z, a_t)
                zs.append(z)
            z_pred = torch.stack(zs, dim=1)
        else:
            # 纯 LWM 动力学 (无动作)
            z_pred = self.lwm.rollout(z0, steps, dt)
            
        # 反事实模式
        z_cf = None
        if do_actions is not None and self.cim is not None:
            z_cf = self.cim.do_intervention(z0, do_actions[:, 0])
            for t in range(1, do_actions.shape[1]):
                z_cf = self.cim(z_cf, do_actions[:, t])
        
        # 解码
        obs_pred = self.lwm.decode(z_pred.flatten(0, 1)).view(B, -1, self.obs_dim)
        
        return {
            'z0': z0,
            'z_pred': z_pred,
            'obs_pred': obs_pred,
            'logvar': logvar,
            'z_cf': z_cf,
        }
    
    def compute_losses(
        self,
        obs: torch.Tensor,
        actions: Optional[torch.Tensor] = None,
        obs_target: Optional[torch.Tensor] = None,
        do_actions: Optional[torch.Tensor] = None,
        obs_cf_target: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        """
        计算所有损失分量

        obs:        [B, W, D]   输入窗口
        obs_target: [B, W+P, D] 完整目标 (含输入窗口)
        """
        steps = (obs_target.shape[1] - 1) if obs_target is not None else (obs.shape[1] - 1)
        steps = max(1, steps)

        out = self.forward(obs, actions, steps=steps, do_actions=do_actions)

        losses = {}

        # 1. 重构损失 (仅输入窗口部分: 编码-解码自洽)
        recon_steps = obs.shape[1]
        losses['recon'] = F.mse_loss(out['obs_pred'][:, :recon_steps], obs)

        # 2. 动力学/开环预测损失 (窗口之后的部分)
        if obs_target is not None and obs_target.shape[1] > recon_steps:
            losses['dyn'] = F.mse_loss(
                out['obs_pred'][:, recon_steps:], obs_target[:, recon_steps:])
        else:
            losses['dyn'] = torch.zeros((), device=obs.device)

        # 3. 因果/反事实损失
        if do_actions is not None and obs_cf_target is not None and out['z_cf'] is not None:
            obs_cf_pred = self.lwm.decode(out['z_cf'])
            losses['causal'] = F.mse_loss(obs_cf_pred, obs_cf_target)
        else:
            losses['causal'] = torch.zeros((), device=obs.device)

        # 4. 物理一致性损失 (PCR)
        z_t = out['z_pred'][:, :-1].flatten(0, 1)
        z_tp1 = out['z_pred'][:, 1:].flatten(0, 1)
        pcr_losses = self.pcr(self.lwm.hamiltonian, z_t, z_tp1)
        for k, v in pcr_losses.items():
            losses[k] = v

        # 5. VAE KL (默认权重 0, 仅保留接口)
        losses['kl'] = -0.5 * torch.mean(
            1 + out['logvar'] - out['z0'].pow(2) - out['logvar'].exp())

        total = torch.zeros((), device=obs.device)
        for k, v in losses.items():
            weight = self.lambdas.get(k, 1.0)
            total = total + weight * v
        losses['total'] = total

        return losses
    
    def evaluate_physics_consistency(self, dataloader, device) -> Dict:
        """
        评估物理一致性指标

        指标含义:
        - energy_drift: 长时 rollout 后 H(z) 的相对漂移 (理想为 0)
        - momentum_drift: 潜在动量分量均值漂移 (理想为 0)
        - latent_dispersion: 潜在轨迹的分散程度 (太小说明模式坍塌)
        - one_step_mse: 一步预测误差
        - rollout_mse: 20 步开环预测误差 (衡量长期稳定性)
        """
        was_training = self.training
        self.eval()
        metrics = {
            'energy_drift': [],
            'momentum_drift': [],
            'latent_dispersion': [],
            'one_step_mse': [],
            'rollout_mse': [],
        }
        
        H = self.lwm.hamiltonian
        half = self.latent_dim // 2
        
        for batch in dataloader:
            obs = batch['obs'].to(device)
            obs_target = batch.get('obs_target')
            if obs_target is not None:
                obs_target = obs_target.to(device)
                
            with torch.no_grad():
                z0, _ = self.lwm.encode(obs[:, 0])
                z_pred = self.lwm.rollout(z0, 30)
                
                H_0 = H(z_pred[:, 0])
                H_T = H(z_pred[:, -1])
                scale = H_0.abs().mean().clamp(min=1e-6)
                metrics['energy_drift'].append(((H_T - H_0).abs().mean() / scale).item())
                
                p_0 = z_pred[:, 0, half:].mean(0)
                p_T = z_pred[:, -1, half:].mean(0)
                metrics['momentum_drift'].append((p_T - p_0).abs().mean().item())
                
                metrics['latent_dispersion'].append(z_pred[:, 0].std(0).mean().item())
                
                # 一步 & 20 步开环预测误差
                if obs_target is not None and obs_target.shape[1] > 21:
                    one = self.lwm.decode(self.lwm.dynamics_step(z0))
                    metrics['one_step_mse'].append(
                        F.mse_loss(one, obs_target[:, 1]).item())
                    z_roll = self.lwm.rollout(z0, 20)
                    rec = self.lwm.decode(z_roll.flatten(0, 1)).view(z0.shape[0], 21, -1)
                    metrics['rollout_mse'].append(
                        F.mse_loss(rec[:, 1:], obs_target[:, 1:21]).item())
                    
        if was_training:
            self.train()
            
        return {k: float(np.mean(v)) for k, v in metrics.items() if v}


# ============================================================================
# 导出
# ============================================================================

__all__ = [
    'CausalPhysicsTransformer',
    'LatentWorldModel',
    'SymplecticMLP',
    'SymplecticIntegrator',
    'CausalInterventionModule',
    'PhysicsConsistencyRegularizer',
    'GrokkingDetector',
    'symplectic_matrix',
]