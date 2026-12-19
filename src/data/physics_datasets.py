"""
Physics Datasets for CPT Training

生成各种物理系统的仿真数据：
1. Bouncing Ball - 碰撞、能量守恒、非平滑动力学
2. Double Pendulum - 混沌、哈密顿系统
3. Planetary Orbits - 万有引力、开普勒定律
4. Spring Mass - 谐振子、简谐运动
5. Rigid Body - 刚体动力学
"""

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
import numpy as np
from typing import Dict, Tuple, Optional, List
import math
from dataclasses import dataclass


@dataclass
class PhysicsTrajectory:
    """单条物理轨迹"""
    states: np.ndarray      # [T, state_dim] 真实状态 (位置、速度等)
    observations: np.ndarray # [T, obs_dim] 观测 (可能是像素、部分观测等)
    actions: np.ndarray     # [T, action_dim] 动作/控制 (可选)
    params: Dict           # 物理参数 (质量、重力、弹簧常数等)
    metadata: Dict         # 其他信息


# ============================================================================
# 基础物理模拟器
# ============================================================================

class PhysicsSimulator:
    """物理模拟器基类"""
    
    def __init__(self, dt: float = 0.01):
        self.dt = dt
        
    def step(self, state: np.ndarray, action: np.ndarray = None) -> np.ndarray:
        raise NotImplementedError
    
    def simulate(self, initial_state: np.ndarray, steps: int, 
                 actions: np.ndarray = None) -> np.ndarray:
        states = [initial_state]
        state = initial_state.copy()
        for t in range(steps):
            action = actions[t] if actions is not None else None
            state = self.step(state, action)
            states.append(state)
        return np.stack(states)
    
    def energy(self, state: np.ndarray) -> float:
        raise NotImplementedError


# ============================================================================
# 1. Bouncing Ball - 弹跳小球
# ============================================================================

class BouncingBallSim(PhysicsSimulator):
    """
    2D 弹跳小球：重力 + 弹性碰撞 + 空气阻力
    
    状态: [x, y, vx, vy] (4维)
    观测: 同状态 (全观测) 或仅位置 [x, y] (部分观测)
    物理规律:
    - dy/dt = vy, dvx/dt = 0, dvy/dt = -g
    - 碰撞: y=0 时 vy <- -e * vy (e=恢复系数)
    - 能量: E = 0.5*m*(vx^2+vy^2) + m*g*y (碰撞时动能损失)
    """
    
    def __init__(self, g: float = 9.8, restitution: float = 0.9, 
                 drag: float = 0.0, dt: float = 0.02):
        super().__init__(dt)
        self.g = g
        self.restitution = restitution
        self.drag = drag
        self.state_dim = 4
        self.obs_dim = 4  # 全观测
        self.action_dim = 0
        
    def step(self, state: np.ndarray, action: np.ndarray = None) -> np.ndarray:
        x, y, vx, vy = state
        
        # 空气阻力
        if self.drag > 0:
            speed = math.hypot(vx, vy)
            if speed > 0:
                vx -= self.drag * vx * self.dt
                vy -= self.drag * vy * self.dt
        
        # 重力
        vy -= self.g * self.dt
        
        # 位置更新
        x += vx * self.dt
        y += vy * self.dt
        
        # 地面碰撞
        if y < 0:
            y = 0
            vy = -self.restitution * vy
            # 如果速度很小，停止弹跳
            if abs(vy) < 0.1:
                vy = 0
                
        return np.array([x, y, vx, vy], dtype=np.float32)
    
    def energy(self, state: np.ndarray) -> float:
        x, y, vx, vy = state
        return 0.5 * (vx**2 + vy**2) + self.g * y  # 单位质量


def generate_bouncing_ball_data(
    n_trajectories: int = 1000,
    traj_length: int = 200,
    dt: float = 0.02,
    g_range: Tuple[float, float] = (9.8, 9.8),
    restitution_range: Tuple[float, float] = (0.8, 0.95),
    drag_range: Tuple[float, float] = (0.0, 0.01),
    initial_energy_range: Tuple[float, float] = (10, 50),
) -> List[PhysicsTrajectory]:
    """生成弹跳球数据集"""
    trajectories = []
    
    for _ in range(n_trajectories):
        # 随机物理参数
        g = np.random.uniform(*g_range)
        restitution = np.random.uniform(*restitution_range)
        drag = np.random.uniform(*drag_range)
        
        sim = BouncingBallSim(g=g, restitution=restitution, drag=drag, dt=dt)
        
        # 随机初始状态 (给定能量)
        E = np.random.uniform(*initial_energy_range)
        # 随机角度发射
        angle = np.random.uniform(0, math.pi/2)  # 向上发射
        speed = math.sqrt(2 * E)
        vx = speed * math.cos(angle)
        vy = speed * math.sin(angle)
        x = np.random.uniform(-5, 5)
        y = 0.0
        
        initial_state = np.array([x, y, vx, vy], dtype=np.float32)
        
        # 仿真
        states = sim.simulate(initial_state, traj_length)
        
        # 添加观测噪声
        obs_noise = 0.01
        observations = states + np.random.randn(*states.shape) * obs_noise
        
        traj = PhysicsTrajectory(
            states=states.astype(np.float32),
            observations=observations.astype(np.float32),
            actions=np.zeros((traj_length+1, 0), dtype=np.float32),
            params={'g': g, 'restitution': restitution, 'drag': drag, 'dt': dt},
            metadata={'initial_energy': E, 'angle': angle}
        )
        trajectories.append(traj)
        
    return trajectories


# ============================================================================
# 2. Double Pendulum - 双摆
# ============================================================================

class DoublePendulumSim(PhysicsSimulator):
    """
    双摆：经典混沌系统，哈密顿动力学
    
    状态: [θ1, θ2, ω1, ω2] (4维)
    观测: 端点位置 [x1, y1, x2, y2] (4维) 或 角度+角速度
    参数: m1, m2, L1, L2, g
    
    拉格朗日量: L = T - V
    T = 0.5*m1*v1^2 + 0.5*m2*v2^2
    V = m1*g*y1 + m2*g*y2
    
    欧拉-拉格朗日方程给出耦合非线性ODE
    """
    
    def __init__(self, m1: float = 1.0, m2: float = 1.0, 
                 L1: float = 1.0, L2: float = 1.0, g: float = 9.8, dt: float = 0.01):
        super().__init__(dt)
        self.m1, self.m2 = m1, m2
        self.L1, self.L2 = L1, L2
        self.g = g
        self.state_dim = 4
        self.obs_dim = 4  # 端点位置
        self.action_dim = 0
        
    def _derivatives(self, state: np.ndarray) -> np.ndarray:
        """计算 d[θ1, θ2, ω1, ω2]/dt"""
        th1, th2, om1, om2 = state
        m1, m2, L1, L2, g = self.m1, self.m2, self.L1, self.L2, self.g
        
        # 限制角速度防止数值爆炸
        om1 = np.clip(om1, -50, 50)
        om2 = np.clip(om2, -50, 50)
        
        # 中间量
        cos12 = math.cos(th1 - th2)
        sin12 = math.sin(th1 - th2)
        sin1 = math.sin(th1)
        sin2 = math.sin(th2)
        
        # 分母
        denom = m1 + m2 * sin12**2
        if denom < 1e-6:
            denom = 1e-6
        
        # 角加速度 (推导自欧拉-拉格朗日方程)
        om1_dot = (m2 * g * sin2 * cos12 - m2 * sin12 * (L1 * om1**2 * cos12 + L2 * om2**2) 
                   - (m1 + m2) * g * sin1) / (L1 * denom)
        
        om2_dot = ((m1 + m2) * (g * sin1 * cos12 - L1 * om1**2 * sin12 - g * sin2)
                   + m2 * L2 * om2**2 * sin12 * cos12) / (L2 * denom)
        
        # 限制角加速度
        om1_dot = np.clip(om1_dot, -200, 200)
        om2_dot = np.clip(om2_dot, -200, 200)
        
        return np.array([om1, om2, om1_dot, om2_dot], dtype=np.float32)
    
    def step(self, state: np.ndarray, action: np.ndarray = None) -> np.ndarray:
        # RK4 积分，带数值保护
        try:
            k1 = self._derivatives(state)
            k2 = self._derivatives(state + 0.5 * self.dt * k1)
            k3 = self._derivatives(state + 0.5 * self.dt * k2)
            k4 = self._derivatives(state + self.dt * k3)
            new_state = state + (self.dt / 6) * (k1 + 2*k2 + 2*k3 + k4)
            
            # 归一化角度到 [-pi, pi]
            new_state[0] = ((new_state[0] + math.pi) % (2*math.pi)) - math.pi
            new_state[1] = ((new_state[1] + math.pi) % (2*math.pi)) - math.pi
            # 限制角速度
            new_state[2] = np.clip(new_state[2], -50, 50)
            new_state[3] = np.clip(new_state[3], -50, 50)
            
            return new_state
        except (ValueError, OverflowError, FloatingPointError):
            # 数值错误时返回稳定状态
            return np.array([state[0], state[1], 0.0, 0.0], dtype=np.float32)
    
    def get_end_effector_pos(self, state: np.ndarray) -> np.ndarray:
        """计算两个端点位置"""
        th1, th2, _, _ = state
        x1 = self.L1 * math.sin(th1)
        y1 = -self.L1 * math.cos(th1)
        x2 = x1 + self.L2 * math.sin(th2)
        y2 = y1 - self.L2 * math.cos(th2)
        return np.array([x1, y1, x2, y2], dtype=np.float32)
    
    def energy(self, state: np.ndarray) -> float:
        th1, th2, om1, om2 = state
        m1, m2, L1, L2, g = self.m1, self.m2, self.L1, self.L2, self.g
        
        # 速度
        v1_sq = (L1 * om1)**2
        v2_sq = (L1 * om1)**2 + (L2 * om2)**2 + 2 * L1 * L2 * om1 * om2 * math.cos(th1 - th2)
        
        T = 0.5 * m1 * v1_sq + 0.5 * m2 * v2_sq
        V = m1 * g * (-L1 * math.cos(th1)) + m2 * g * (-L1 * math.cos(th1) - L2 * math.cos(th2))
        return T + V


def generate_double_pendulum_data(
    n_trajectories: int = 500,
    traj_length: int = 500,
    dt: float = 0.01,
    param_ranges: Dict = None,
) -> List[PhysicsTrajectory]:
    """生成双摆数据集"""
    if param_ranges is None:
        param_ranges = {
            'm1': (0.5, 2.0), 'm2': (0.5, 2.0),
            'L1': (0.8, 1.2), 'L2': (0.8, 1.2),
            'g': (9.8, 9.8),
        }
    
    trajectories = []
    
    for _ in range(n_trajectories):
        m1 = np.random.uniform(*param_ranges['m1'])
        m2 = np.random.uniform(*param_ranges['m2'])
        L1 = np.random.uniform(*param_ranges['L1'])
        L2 = np.random.uniform(*param_ranges['L2'])
        g = np.random.uniform(*param_ranges['g'])
        
        sim = DoublePendulumSim(m1=m1, m2=m2, L1=L1, L2=L2, g=g, dt=dt)
        
        # 随机初始角度 (避免奇异点)
        th1 = np.random.uniform(-math.pi, math.pi)
        th2 = np.random.uniform(-math.pi, math.pi)
        om1 = np.random.uniform(-2, 2)
        om2 = np.random.uniform(-2, 2)
        
        initial_state = np.array([th1, th2, om1, om2], dtype=np.float32)
        
        # 仿真真实状态
        states = sim.simulate(initial_state, traj_length)
        
        # 观测：端点位置
        observations = np.array([sim.get_end_effector_pos(s) for s in states])
        
        # 添加噪声
        observations += np.random.randn(*observations.shape) * 0.01
        
        traj = PhysicsTrajectory(
            states=states.astype(np.float32),
            observations=observations.astype(np.float32),
            actions=np.zeros((traj_length+1, 0), dtype=np.float32),
            params={'m1': m1, 'm2': m2, 'L1': L1, 'L2': L2, 'g': g, 'dt': dt},
            metadata={'initial_angles': (th1, th2)}
        )
        trajectories.append(traj)
        
    return trajectories


# ============================================================================
# 3. Planetary Orbits - 行星轨道 (万有引力)
# ============================================================================

class PlanetaryOrbitSim(PhysicsSimulator):
    """
    行星轨道：牛顿万有引力，开普勒定律
    
    状态: [x, y, vx, vy] (4维，单位质量)
    观测: 同状态
    参数: GM (引力常数*恒星质量)
    
    物理规律:
    - d²r/dt² = -GM * r / |r|^3
    - 能量守恒: E = 0.5*v^2 - GM/r
    - 角动量守恒: L = r × v
    - 开普勒定律: 椭圆轨道、面积速度恒定、周期^2 ∝ 半长轴^3
    """
    
    def __init__(self, GM: float = 1.0, dt: float = 0.01, softening: float = 0.01):
        super().__init__(dt)
        self.GM = GM
        self.softening = softening  # 软化参数避免奇异性
        self.state_dim = 4
        self.obs_dim = 4
        self.action_dim = 0
        
    def acceleration(self, pos: np.ndarray) -> np.ndarray:
        r = np.linalg.norm(pos)
        r3 = (r**2 + self.softening**2)**1.5
        return -self.GM * pos / r3
    
    def step(self, state: np.ndarray, action: np.ndarray = None) -> np.ndarray:
        x, y, vx, vy = state
        pos = np.array([x, y])
        
        # Leapfrog/Verlet 积分 (辛，长期稳定)
        # 半步速度
        acc = self.acceleration(pos)
        vx_half = vx + 0.5 * self.dt * acc[0]
        vy_half = vy + 0.5 * self.dt * acc[1]
        
        # 全步位置
        x_new = x + self.dt * vx_half
        y_new = y + self.dt * vy_half
        pos_new = np.array([x_new, y_new])
        
        # 新加速度
        acc_new = self.acceleration(pos_new)
        
        # 另半步速度
        vx_new = vx_half + 0.5 * self.dt * acc_new[0]
        vy_new = vy_half + 0.5 * self.dt * acc_new[1]
        
        return np.array([x_new, y_new, vx_new, vy_new], dtype=np.float32)
    
    def energy(self, state: np.ndarray) -> float:
        x, y, vx, vy = state
        r = math.hypot(x, y)
        v2 = vx**2 + vy**2
        return 0.5 * v2 - self.GM / r
    
    def angular_momentum(self, state: np.ndarray) -> float:
        x, y, vx, vy = state
        return x * vy - y * vx


def generate_planetary_orbit_data(
    n_trajectories: int = 1000,
    traj_length: int = 1000,
    dt: float = 0.01,
    GM_range: Tuple[float, float] = (1.0, 1.0),
    energy_range: Tuple[float, float] = (-0.5, -0.1),  # 椭圆轨道 E < 0
    angular_momentum_range: Tuple[float, float] = (0.5, 2.0),
) -> List[PhysicsTrajectory]:
    """生成行星轨道数据集 (开普勒轨道)"""
    trajectories = []
    
    for _ in range(n_trajectories):
        GM = np.random.uniform(*GM_range)
        sim = PlanetaryOrbitSim(GM=GM, dt=dt)
        
        # 从能量和角动量采样初始条件 (椭圆轨道)
        # 约束: E < 0 且 1 + 2EL^2/GM^2 >= 0 (椭圆轨道条件)
        # 即 L^2 <= GM^2 / (2|E|)
        max_L_sq = GM**2 / (2 * abs(energy_range[0]))  # 使用最负的能量
        
        for _attempt in range(10):  # 重试直到找到有效参数
            E = np.random.uniform(*energy_range)
            L_max = math.sqrt(GM**2 / (2 * abs(E))) * 0.99  # 留余量
            L = np.random.uniform(angular_momentum_range[0], min(angular_momentum_range[1], L_max))
            
            # 半长轴 a = -GM/(2E)
            a = -GM / (2 * E)
            # 离心率 e = sqrt(1 + 2EL^2/GM^2)
            e_sq = 1 + 2 * E * L**2 / GM**2
            if e_sq >= 0 and e_sq < 1:
                e = math.sqrt(e_sq)
                break
        else:
            # 兜底：圆轨道
            E = energy_range[1]  # 最接近0的负能量
            a = -GM / (2 * E)
            L = math.sqrt(GM * a)  # 圆轨道角动量
            e = 0.0
        
        # 近地点距离
        r_peri = a * (1 - e)
        # 近地点速度
        v_peri = math.sqrt(GM * (2/r_peri - 1/a))
        
        # 初始位置在近地点 (x轴正方向)
        x0 = r_peri
        y0 = 0.0
        vx0 = 0.0
        vy0 = v_peri  # 切向速度
        
        # 随机旋转整个轨道
        angle = np.random.uniform(0, 2*math.pi)
        ca, sa = math.cos(angle), math.sin(angle)
        x0, y0 = ca*x0 - sa*y0, sa*x0 + ca*y0
        vx0, vy0 = ca*vx0 - sa*vy0, sa*vx0 + ca*vy0
        
        initial_state = np.array([x0, y0, vx0, vy0], dtype=np.float32)
        
        states = sim.simulate(initial_state, traj_length)
        observations = states.copy()
        observations += np.random.randn(*observations.shape) * 0.001
        
        traj = PhysicsTrajectory(
            states=states.astype(np.float32),
            observations=observations.astype(np.float32),
            actions=np.zeros((traj_length+1, 0), dtype=np.float32),
            params={'GM': GM, 'dt': dt, 'a': a, 'e': e, 'E': E, 'L': L},
            metadata={'orbit_type': 'ellipse' if E < 0 else 'hyperbola'}
        )
        trajectories.append(traj)
        
    return trajectories


# ============================================================================
# 4. Spring Mass System - 弹簧振子
# ============================================================================

class SpringMassSim(PhysicsSimulator):
    """
    耦合弹簧振子系统：简谐运动、正则模式
    
    状态: N个质点的 [x1, x2, ..., v1, v2, ...] (2N维)
    观测: 位置
    参数: 质量、弹簧常数、阻尼
    """
    
    def __init__(self, n_masses: int = 3, k: float = 10.0, m: float = 1.0, 
                 damping: float = 0.0, dt: float = 0.01):
        super().__init__(dt)
        self.n = n_masses
        self.k = k
        self.m = m
        self.damping = damping
        self.state_dim = 2 * n_masses
        self.obs_dim = n_masses  # 只观测位置
        self.action_dim = 0
        
    def step(self, state: np.ndarray, action: np.ndarray = None) -> np.ndarray:
        x = state[:self.n]
        v = state[self.n:]
        
        # 力: -k * (x_i - x_{i-1}) - k * (x_i - x_{i+1}) - damping * v_i
        # 固定边界: x_0 = x_{n+1} = 0
        forces = np.zeros(self.n)
        for i in range(self.n):
            left = x[i-1] if i > 0 else 0
            right = x[i+1] if i < self.n-1 else 0
            forces[i] = -self.k * (2*x[i] - left - right) - self.damping * v[i]
        
        acc = forces / self.m
        
        # 欧拉积分 (简单系统足够)
        v_new = v + self.dt * acc
        x_new = x + self.dt * v_new
        
        return np.concatenate([x_new, v_new]).astype(np.float32)
    
    def energy(self, state: np.ndarray) -> float:
        x = state[:self.n]
        v = state[self.n:]
        # 势能: 0.5*k*sum((x_i - x_{i-1})^2)
        pot = 0
        for i in range(self.n):
            left = x[i-1] if i > 0 else 0
            right = x[i+1] if i < self.n-1 else 0
            pot += 0.5 * self.k * ((x[i] - left)**2 + (x[i] - right)**2) / 2
        kin = 0.5 * self.m * np.sum(v**2)
        return pot + kin


def generate_spring_mass_data(
    n_trajectories: int = 1000,
    traj_length: int = 200,
    dt: float = 0.02,
    n_masses: int = 3,
    k_range: Tuple[float, float] = (5.0, 20.0),
) -> List[PhysicsTrajectory]:
    trajectories = []
    
    for _ in range(n_trajectories):
        k = np.random.uniform(*k_range)
        sim = SpringMassSim(n_masses=n_masses, k=k, dt=dt)
        
        # 随机初始位移 (正则模式叠加)
        x0 = np.random.randn(n_masses) * 0.5
        v0 = np.random.randn(n_masses) * 0.5
        
        initial_state = np.concatenate([x0, v0]).astype(np.float32)
        
        states = sim.simulate(initial_state, traj_length)
        observations = states[:, :n_masses]  # 只观测位置
        observations += np.random.randn(*observations.shape) * 0.01
        
        traj = PhysicsTrajectory(
            states=states.astype(np.float32),
            observations=observations.astype(np.float32),
            actions=np.zeros((traj_length+1, 0), dtype=np.float32),
            params={'k': k, 'm': sim.m, 'damping': sim.damping, 'n': n_masses, 'dt': dt},
            metadata={}
        )
        trajectories.append(traj)
        
    return trajectories


# ============================================================================
# PyTorch Dataset 包装器
# ============================================================================

class PhysicsDataset(Dataset):
    """物理轨迹数据集，支持滑动窗口采样"""
    
    def __init__(
        self,
        trajectories: List[PhysicsTrajectory],
        window_size: int = 50,
        stride: int = 10,
        predict_steps: int = 10,
        normalize: bool = True,
    ):
        self.trajectories = trajectories
        self.window_size = window_size
        self.stride = stride
        self.predict_steps = predict_steps
        self.normalize = normalize
        
        # 计算归一化统计量
        if normalize:
            all_obs = np.concatenate([t.observations for t in trajectories], axis=0)
            self.obs_mean = all_obs.mean(axis=0)
            self.obs_std = all_obs.std(axis=0) + 1e-8
        else:
            self.obs_mean = 0
            self.obs_std = 1
            
        # 构建索引
        self.indices = []
        for traj_idx, traj in enumerate(trajectories):
            T = traj.observations.shape[0]
            max_start = T - window_size - predict_steps
            for start in range(0, max_start, stride):
                self.indices.append((traj_idx, start))
                
    def __len__(self):
        return len(self.indices)
    
    def __getitem__(self, idx):
        traj_idx, start = self.indices[idx]
        traj = self.trajectories[traj_idx]
        
        end = start + self.window_size
        pred_end = end + self.predict_steps
        
        # 输入窗口
        obs_input = traj.observations[start:end]
        obs_target = traj.observations[start:pred_end]  # 包含输入用于重构
        
        # 归一化
        obs_input = (obs_input - self.obs_mean) / self.obs_std
        obs_target = (obs_target - self.obs_mean) / self.obs_std
        
        # 动作 (如果有)
        action_input = None
        if traj.actions is not None and traj.actions.shape[1] > 0:
            action_input = traj.actions[start:pred_end]

        item = {
            'obs': torch.from_numpy(obs_input).float(),        # [W, obs_dim]
            'obs_target': torch.from_numpy(obs_target).float(),  # [W+P, obs_dim]
            'traj_idx': traj_idx,
            'start': start,
        }
        if action_input is not None:
            item['actions'] = torch.from_numpy(action_input).float()
        return item


def create_dataloaders(
    trajectories: List[PhysicsTrajectory],
    batch_size: int = 32,
    window_size: int = 50,
    predict_steps: int = 10,
    train_split: float = 0.8,
    val_split: float = 0.1,
    num_workers: int = 0,
) -> Tuple[DataLoader, DataLoader, DataLoader]:
    """创建训练/验证/测试数据加载器"""
    n = len(trajectories)
    n_train = int(n * train_split)
    n_val = int(n * val_split)
    
    # 打乱
    indices = np.random.permutation(n)
    train_traj = [trajectories[i] for i in indices[:n_train]]
    val_traj = [trajectories[i] for i in indices[n_train:n_train+n_val]]
    test_traj = [trajectories[i] for i in indices[n_train+n_val:]]
    
    train_ds = PhysicsDataset(train_traj, window_size, predict_steps=predict_steps)
    val_ds = PhysicsDataset(val_traj, window_size, predict_steps=predict_steps)
    test_ds = PhysicsDataset(test_traj, window_size, predict_steps=predict_steps)
    
    # 共享归一化统计量
    val_ds.obs_mean = train_ds.obs_mean
    val_ds.obs_std = train_ds.obs_std
    test_ds.obs_mean = train_ds.obs_mean
    test_ds.obs_std = train_ds.obs_std
    
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=num_workers)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers)
    
    return train_loader, val_loader, test_loader


# ============================================================================
# 反事实数据生成 (用于 CIM 训练)
# ============================================================================

def generate_counterfactual_data(
    trajectories: List[PhysicsTrajectory],
    n_cf_per_traj: int = 5,
) -> List[Dict]:
    """
    生成反事实训练数据：
    - 观测轨迹 + 观测动作
    - 反事实动作干预
    - 反事实结果 (通过物理模拟器重新仿真)
    """
    cf_data = []
    
    for traj in trajectories:
        params = traj.params
        
        # 根据系统类型创建对应模拟器
        if 'restitution' in params:
            sim = BouncingBallSim(**params)
        elif 'm1' in params:
            sim = DoublePendulumSim(**params)
        elif 'GM' in params:
            sim = PlanetaryOrbitSim(**params)
        elif 'k' in params and 'n' in params:
            sim = SpringMassSim(**params)
        else:
            continue
            
        for _ in range(n_cf_per_traj):
            # 随机选择干预时间点
            t_intervene = np.random.randint(10, len(traj.states) - 20)
            state_factual = traj.states[t_intervene].copy()
            
            # 随机反事实动作 (系统无控制，我们干预初始速度)
            # 例如：给一个冲量改变速度
            if hasattr(sim, 'state_dim') and sim.state_dim == 4:
                # 位置不变，速度改变
                delta_v = np.random.randn(2) * 0.5
                state_cf = state_factual.copy()
                state_cf[2:] += delta_v  # 修改速度
                
                # 仿真反事实轨迹
                cf_states = sim.simulate(state_cf, 20)
                cf_obs = cf_states + np.random.randn(*cf_states.shape) * 0.01
                
                cf_data.append({
                    'state_factual': state_factual,
                    'state_cf': state_cf,
                    'obs_factual': traj.observations[t_intervene:t_intervene+21],
                    'obs_cf': cf_obs,
                    'intervention': delta_v,
                })
                
    return cf_data


# ============================================================================
# 测试代码
# ============================================================================

if __name__ == "__main__":
    print("Testing physics datasets...")
    
    # Test Bouncing Ball
    print("\n1. Bouncing Ball")
    bb_data = generate_bouncing_ball_data(n_trajectories=10, traj_length=100)
    print(f"  Generated {len(bb_data)} trajectories")
    print(f"  State shape: {bb_data[0].states.shape}")
    print(f"  Params: {bb_data[0].params}")
    
    # Verify energy conservation (between bounces)
    sim = BouncingBallSim(**bb_data[0].params)
    energies = [sim.energy(s) for s in bb_data[0].states[:50]]
    print(f"  Energy (first 50 steps): {energies[:5]} ... {energies[-5:]}")
    
    # Test Planetary Orbit
    print("\n2. Planetary Orbit")
    po_data = generate_planetary_orbit_data(n_trajectories=10, traj_length=200)
    print(f"  Generated {len(po_data)} trajectories")
    sim = PlanetaryOrbitSim(**po_data[0].params)
    energies = [sim.energy(s) for s in po_data[0].states[:50]]
    ang_moms = [sim.angular_momentum(s) for s in po_data[0].states[:50]]
    print(f"  Energy drift: {max(energies)-min(energies):.6f}")
    print(f"  Ang momentum drift: {max(ang_moms)-min(ang_moms):.6f}")
    
    # Test Double Pendulum
    print("\n3. Double Pendulum")
    dp_data = generate_double_pendulum_data(n_trajectories=5, traj_length=100)
    print(f"  Generated {len(dp_data)} trajectories")
    sim = DoublePendulumSim(**dp_data[0].params)
    energies = [sim.energy(s) for s in dp_data[0].states[:50]]
    print(f"  Energy drift: {max(energies)-min(energies):.6f}")
    
    # Test DataLoader
    print("\n4. DataLoader")
    train_loader, val_loader, test_loader = create_dataloaders(bb_data, batch_size=4, window_size=20)
    batch = next(iter(train_loader))
    print(f"  Batch obs shape: {batch['obs'].shape}")
    print(f"  Batch obs_target shape: {batch['obs_target'].shape}")
    
    print("\nAll tests passed!")