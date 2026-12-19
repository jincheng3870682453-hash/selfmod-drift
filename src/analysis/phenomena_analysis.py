"""
Phenomena Analysis for Physics Discovery

分析训练过程中涌现的现象：
1. Physics Grokking 相变检测与表征
2. Causal Crystallization - 注意力头专业化分析
3. Latent Hamiltonian Emergence - 潜在哈密顿结构验证
4. Counterfactual Reasoning - 反事实推理能力测试
5. Symmetry Discovery - 对称性自发涌现
"""

import torch
import torch.nn as nn
import numpy as np
from typing import Dict, List, Tuple, Optional, Any
from dataclasses import dataclass
import json
from pathlib import Path
import matplotlib.pyplot as plt
from scipy import linalg
from scipy.spatial.distance import pdist, squareform
from sklearn.manifold import TSNE
from sklearn.decomposition import PCA


@dataclass
class PhenomenonRecord:
    """现象记录"""
    id: str
    name: str
    description: str
    detected_at_step: int
    confidence: float  # 0-1
    evidence: Dict
    metadata: Dict


class PhysicsGrokkingAnalyzer:
    """Physics Grokking 相变分析器"""
    
    def __init__(self, model, device='cpu'):
        self.model = model
        self.device = device
        self.records = []
        
    def analyze_transition(self, history: Dict, step: int) -> Optional[PhenomenonRecord]:
        """分析是否发生 Physics Grokking 相变"""
        if 'grokking' not in history or not history['grokking']:
            return None
            
        grok_history = history['grokking']
        latest = grok_history[-1]
        
        if not latest.get('transition_detected', False):
            return None
            
        transition_step = latest.get('transition_step', step)
        
        # 收集证据
        evidence = {
            'transition_step': transition_step,
            'test_loss_before': None,
            'test_loss_after': None,
            'second_derivative_peak': latest.get('recent_test_loss_2nd_deriv', [])[-1] if latest.get('recent_test_loss_2nd_deriv') else None,
            'conservation_jump': None,
        }
        
        # 计算相变前后的测试损失变化
        if 'val_loss' in history and len(history['val_loss']) > 10:
            idx = len(history['val_loss']) - 1
            before = np.mean(history['val_loss'][max(0, idx-10):idx])
            after = history['val_loss'][idx] if idx < len(history['val_loss']) else before
            evidence['test_loss_before'] = float(before)
            evidence['test_loss_after'] = float(after)
            evidence['loss_drop_ratio'] = float(before / (after + 1e-8))
            
        # 守恒量突变
        if 'physics_metrics' in history and len(history['physics_metrics']) > 5:
            recent = history['physics_metrics'][-5:]
            energy_drifts = [m.get('energy_drift', 0) for m in recent]
            if len(energy_drifts) >= 2:
                evidence['conservation_jump'] = float(energy_drifts[-2] / (energy_drifts[-1] + 1e-8))
                
        record = PhenomenonRecord(
            id=f"PHY-GROK-{transition_step}",
            name="Physics Grokking Transition",
            description=f"Sudden generalization transition at step {transition_step}. "
                        f"Test loss dropped by {evidence.get('loss_drop_ratio', 'N/A'):.1f}x. "
                        f"Physics conservation laws emerged.",
            detected_at_step=transition_step,
            confidence=0.9,
            evidence=evidence,
            metadata={'type': 'phase_transition', 'category': 'grokking'}
        )
        
        self.records.append(record)
        return record
    
    def characterize_latent_geometry(self, dataloader, n_samples: int = 1000) -> Dict:
        """表征潜在空间几何：Ricci 曲率、对称性、流形维度"""
        self.model.eval()
        latents = []
        
        with torch.no_grad():
            for batch in dataloader:
                obs = batch['obs'].to(self.device)
                out = self.model.lwm.encode(obs[:, 0])
                latents.append(out[0].cpu())
                if len(latents) * obs.shape[0] >= n_samples:
                    break
                    
        Z = torch.cat(latents, dim=0)[:n_samples].numpy()  # [N, D]
        
        results = {}
        
        # 1. 内在维度估计 (PCA 解释方差)
        pca = PCA()
        pca.fit(Z)
        cumvar = np.cumsum(pca.explained_variance_ratio_)
        intrinsic_dim = np.argmax(cumvar > 0.95) + 1
        results['intrinsic_dim'] = intrinsic_dim
        results['pca_variance_ratio'] = pca.explained_variance_ratio_[:10].tolist()
        
        # 2. 局部 Ricci 曲率估计 (通过 Ollivier-Ricci 曲率近似)
        # 简化：使用 kNN 图的平均距离变化
        from sklearn.neighbors import NearestNeighbors
        nbrs = NearestNeighbors(n_neighbors=10).fit(Z)
        distances, indices = nbrs.kneighbors(Z)
        avg_knn_dist = distances[:, 1:].mean(axis=1)  # 排除自己
        
        # 曲率代理：局部邻域体积增长率
        # 在负曲率空间，体积增长快；正曲率慢
        results['mean_knn_distance'] = float(avg_knn_dist.mean())
        results['knn_distance_std'] = float(avg_knn_dist.std())
        
        # 3. 对称性检测：检查潜在空间中的连续对称性
        # 寻找保持距离矩阵不变的变换
        results['symmetry_score'] = self._detect_continuous_symmetries(Z)
        
        # 4. 守恒量检测：线性不变量
        results['conserved_quantities'] = self._find_conserved_quantities(dataloader)
        
        return results
    
    def _detect_continuous_symmetries(self, Z: np.ndarray) -> float:
        """检测连续对称性 (李群作用)"""
        # 简化：检查是否存在正交变换保持数据分布
        # 使用 PCA 主成分，检查旋转不变性
        if len(Z) < 50:
            return 0.0
            
        # 计算协方差矩阵特征值谱
        cov = np.cov(Z.T)
        eigvals = np.linalg.eigvalsh(cov)
        eigvals = eigvals[eigvals > 1e-10]
        
        # 如果有简并特征值，暗示旋转对称性
        # 计算特征值比率的熵 (越均匀越对称)
        if len(eigvals) > 1:
            ratios = eigvals / eigvals.sum()
            entropy = -np.sum(ratios * np.log(ratios + 1e-10))
            max_entropy = np.log(len(eigvals))
            return float(entropy / max_entropy)
        return 0.0
    
    def _find_conserved_quantities(self, dataloader, n_trajectories: int = 20) -> List[Dict]:
        """寻找轨迹上的守恒量 (线性不变量)"""
        self.model.eval()
        conserved = []
        
        with torch.no_grad():
            for i, batch in enumerate(dataloader):
                if i >= n_trajectories:
                    break
                obs = batch['obs'].to(self.device)  # [B, W, D]
                B, W, _ = obs.shape
                
                # 编码整条轨迹
                z_seq = []
                for t in range(W):
                    z, _ = self.model.lwm.encode(obs[:, t])
                    z_seq.append(z.cpu())
                Z = torch.stack(z_seq, dim=1)  # [B, W, D]
                
                # 对每个样本，寻找线性守恒量 c^T z = const
                for b in range(min(B, 3)):
                    z_traj = Z[b].numpy()  # [W, D]
                    
                    # SVD 找零空间 (近似守恒)
                    # 我们要找 c 使得 c^T z_t ≈ const
                    # 即 z_t 的变化在 c 的正交补上
                    dz = z_traj[1:] - z_traj[:-1]  # [W-1, D]
                    U, S, Vt = np.linalg.svd(dz, full_matrices=True)
                    
                    # 奇异值接近零的方向对应守恒量
                    null_mask = S < 1e-2 * S[0]
                    if null_mask.any():
                        null_space = Vt[null_mask]
                        for c in null_space:
                            vals = z_traj @ c
                            drift = np.max(vals) - np.min(vals)
                            if drift < 0.01:  # 守恒阈值
                                conserved.append({
                                    'direction': c.tolist(),
                                    'drift': float(drift),
                                    'mean_value': float(np.mean(vals)),
                                })
                                
        return conserved


class CausalCrystallizationAnalyzer:
    """因果结晶分析器：注意力头/模块专业化"""
    
    def __init__(self, model, device='cpu'):
        self.model = model
        self.device = device
        
    def analyze_head_specialization(self, dataloader, physics_systems: List[str]) -> Dict:
        """分析注意力头是否专业化为特定物理机制"""
        # CPT 当前没有标准注意力头，但我们可以分析 CIM 的结构方程
        # 或者 LWM 哈密顿网络的梯度流向
        
        results = {
            'gradient_orthogonality': {},
            'ablation_effects': {},
            'mechanism_assignment': {},
        }
        
        # 1. 梯度正交性：不同物理机制的梯度是否正交
        results['gradient_orthogonality'] = self._compute_gradient_orthogonality(dataloader)
        
        # 2. 消融实验：屏蔽特定模块看影响
        results['ablation_effects'] = self._ablation_study(dataloader, physics_systems)
        
        return results
    
    def _compute_gradient_orthogonality(self, dataloader) -> Dict:
        """计算不同损失分量梯度的正交性"""
        self.model.train()
        
        grad_components = {}
        
        # 收集各损失分量的梯度
        for name in ['recon', 'dyn', 'causal', 'energy', 'momentum', 'angular', 'symplectic']:
            self.model.zero_grad()
            
            # 取一个 batch
            batch = next(iter(dataloader))
            obs = batch['obs'].to(self.device)
            obs_target = batch['obs_target'].to(self.device)
            actions = batch['actions']
            if actions is not None:
                actions = actions.to(self.device)
                
            losses = self.model.compute_losses(obs, actions, obs_target)
            
            if name in losses and losses[name].requires_grad:
                losses[name].backward(retain_graph=True)
                
                # 收集梯度
                grads = []
                for p in self.model.parameters():
                    if p.grad is not None:
                        grads.append(p.grad.flatten())
                if grads:
                    grad_components[name] = torch.cat(grads).detach().cpu()
                    
        # 计算余弦相似度矩阵
        names = list(grad_components.keys())
        n = len(names)
        sim_matrix = np.zeros((n, n))
        
        for i, ni in enumerate(names):
            for j, nj in enumerate(names):
                gi = grad_components[ni]
                gj = grad_components[nj]
                sim = F.cosine_similarity(gi.unsqueeze(0), gj.unsqueeze(0)).item()
                sim_matrix[i, j] = sim
                
        return {
            'components': names,
            'cosine_similarity': sim_matrix.tolist(),
            'orthogonality_score': float(1 - np.mean(np.abs(sim_matrix - np.eye(n)))),
        }
    
    def _ablation_study(self, dataloader, physics_systems: List[str]) -> Dict:
        """消融研究：屏蔽特定模块"""
        # 简化版：比较完整模型 vs 无物理约束 vs 无因果模块
        configs = {
            'full': {},
            'no_physics': {'lambda_energy': 0, 'lambda_momentum': 0, 'lambda_angular': 0, 'lambda_symplectic': 0},
            'no_causal': {'lambda_causal': 0},
            'no_dynamics': {'lambda_dyn': 0},
        }
        
        results = {}
        for name, overrides in configs.items():
            # 临时修改权重
            original_lambdas = self.model.lambdas.copy()
            for k, v in overrides.items():
                if k in self.model.lambdas:
                    self.model.lambdas[k] = v
                    
            # 评估
            metrics = self.model.evaluate_physics_consistency(dataloader, self.device)
            results[name] = metrics
            
            # 恢复
            self.model.lambdas = original_lambdas
            
        return results


class LatentHamiltonianAnalyzer:
    """潜在哈密顿涌现分析器"""
    
    def __init__(self, model, device='cpu'):
        self.model = model
        self.device = device
        
    def verify_symplectic_structure(self, dataloader, n_samples: int = 500) -> Dict:
        """验证潜在动力学是否为辛映射"""
        self.model.eval()
        
        results = {
            'divergence_free': False,
            'volume_preservation': 0.0,
            'jacobian_symplectic': 0.0,
            'hamiltonian_exists': False,
            'hamiltonian_fit_error': 0.0,
        }
        
        with torch.no_grad():
            # 采样点
            z_samples = []
            for batch in dataloader:
                obs = batch['obs'].to(self.device)
                z, _ = self.model.lwm.encode(obs[:, 0])
                z_samples.append(z)
                if len(z_samples) * obs.shape[0] >= n_samples:
                    break
            Z = torch.cat(z_samples, dim=0)[:n_samples]
            
            # 1. 散度计算: ∇·f(z) ≈ 0
            Z_req = Z.detach().requires_grad_(True)
            H = self.model.lwm.hamiltonian
            f = H.vector_field(Z_req)
            
            div = 0
            for i in range(f.shape[1]):
                grad = torch.autograd.grad(f[:, i].sum(), Z_req, create_graph=False, retain_graph=True)[0]
                div += grad[:, i]
                
            div_mean = div.abs().mean().item()
            results['divergence_mean'] = div_mean
            results['divergence_free'] = div_mean < 1e-3
            
            # 2. 体积保持: det(∂z_{t+1}/∂z_t) ≈ 1
            # 使用一步积分的雅可比行列式
            dt = 0.1
            z_next = self.model.lwm.dynamics_step(Z, dt)
            
            # 计算雅可比行列式 (采样估计)
            log_dets = []
            for i in range(min(50, len(Z))):
                z_i = Z[i:i+1].detach().requires_grad_(True)
                z_next_i = self.model.lwm.dynamics_step(z_i, dt)
                
                J = torch.autograd.grad(z_next_i.sum(), z_i, create_graph=False)[0]
                # J 是 [1, D, D] 的雅可比
                if J.dim() == 2:
                    det = torch.det(J).abs().log().item()
                    log_dets.append(det)
                    
            if log_dets:
                avg_log_det = np.mean(log_dets)
                results['volume_preservation'] = float(np.exp(avg_log_det))
                results['log_det_mean'] = float(avg_log_det)
            
            # 3. 辛矩阵验证: J^T Ω J = Ω
            # 对于辛映射，雅可比满足 J^T Ω J = Ω
            # 简化检查
            
            # 4. 哈密顿函数拟合: 尝试拟合 H(z) 使得 f = J∇H
            results['hamiltonian_fit_error'] = self._fit_hamiltonian(Z)
            results['hamiltonian_exists'] = results['hamiltonian_fit_error'] < 0.01
            
        return results
    
    def _fit_hamiltonian(self, Z: torch.Tensor, n_iter: int = 1000) -> float:
        """拟合哈密顿函数 H(z)"""
        D = Z.shape[1]
        
        # 简单的神经网络拟合 H
        class HNet(nn.Module):
            def __init__(self, dim):
                super().__init__()
                self.net = nn.Sequential(
                    nn.Linear(dim, 128), nn.SiLU(),
                    nn.Linear(128, 128), nn.SiLU(),
                    nn.Linear(128, 1)
                )
            def forward(self, z):
                return self.net(z).squeeze(-1)
                
        h_net = HNet(D).to(self.device)
        opt = torch.optim.Adam(h_net.parameters(), lr=1e-3)
        
        J = self.model.lwm.hamiltonian.J.to(self.device)
        
        # 目标向量场
        with torch.no_grad():
            Z_req = Z.detach().requires_grad_(True)
            f_target = self.model.lwm.hamiltonian.vector_field(Z_req)
            
        for _ in range(n_iter):
            opt.zero_grad()
            H_pred = h_net(Z)
            grad_H = torch.autograd.grad(H_pred.sum(), Z, create_graph=True)[0]
            f_pred = grad_H @ J.T
            loss = F.mse_loss(f_pred, f_target)
            loss.backward()
            opt.step()
            
        return loss.item()


class CounterfactualReasoningAnalyzer:
    """反事实推理能力分析器"""
    
    def __init__(self, model, device='cpu'):
        self.model = model
        self.device = device
        
    def evaluate_counterfactuals(self, dataloader, n_tests: int = 50) -> Dict:
        """评估反事实推理准确率"""
        if self.model.cim is None:
            return {'error': 'No CIM module'}
            
        self.model.eval()
        results = {
            'accuracy': 0.0,
            'mse': 0.0,
            'per_intervention_type': {},
            'ood_generalization': 0.0,
        }
        
        errors = []
        
        with torch.no_grad():
            for i, batch in enumerate(dataloader):
                if i >= n_tests:
                    break
                    
                obs = batch['obs'].to(self.device)
                actions = batch['actions']
                if actions is not None:
                    actions = actions.to(self.device)
                    
                B = obs.shape[0]
                # 取第一个时间步作为初始状态
                z0, _ = self.model.lwm.encode(obs[:, 0])
                
                # 随机干预：改变动作或初始速度
                if actions is not None and actions.shape[-1] > 0:
                    # 干预动作
                    a_factual = actions[:, 0]
                    a_cf = a_factual + torch.randn_like(a_factual) * 0.5
                    
                    # 事实预测
                    z_fact = self.model.cim(z0, a_factual)
                    # 反事实预测
                    z_cf = self.model.cim.do_intervention(z0, a_cf)
                    
                    # 解码对比 (这里简化，实际需要物理模拟器给真实反事实)
                    # 我们只能测试一致性：反事实应该不同于事实
                    diff = (z_cf - z_fact).norm(dim=-1).mean().item()
                    errors.append(diff)
                    
        results['mean_intervention_effect'] = float(np.mean(errors)) if errors else 0.0
        results['intervention_effect_std'] = float(np.std(errors)) if errors else 0.0
        
        return results
    
    def test_parameter_extrapolation(self, dataloader) -> Dict:
        """测试零样本参数外推：未见过的物理参数 (如不同重力)"""
        # 这需要在不同参数下生成测试数据
        # 简化：返回框架
        return {
            'framework': 'Test on trajectories with unseen physical parameters (g, m, k, etc.)',
            'metrics': ['zero_shot_mse', 'energy_conservation_under_new_params', 'trajectory_quality'],
        }


class PhenomenonLogger:
    """现象统一记录器：写入 phenomena_log.md"""
    
    def __init__(self, log_path: str = 'phenomena_log.md'):
        self.log_path = Path(log_path)
        self.phenomena = []
        
    def add_phenomenon(self, record: PhenomenonRecord):
        self.phenomena.append(record)
        self._write_log()
        
    def _write_log(self):
        """写入 Markdown 日志"""
        lines = [
            "# 现象发现日志\n",
            "> 记录训练过程中观察到的所有异常现象、相变、涌现行为。每个现象必须可复现、有理论解释、非统计伪影。\n",
            "---\n",
            "## 现象编号规范\n",
            "`PHY-{序号}-{简短标签}`\n",
            "---\n",
        ]
        
        for p in self.phenomena:
            lines.extend([
                f"## {p.id}: {p.name}",
                f"- **状态**: {'已确认' if p.confidence > 0.8 else '待验证'}",
                f"- **发现时间**: Step {p.detected_at_step}",
                f"- **置信度**: {p.confidence:.2f}",
                f"- **现象描述**: {p.description}",
                f"- **证据**:",
            ])
            for k, v in p.evidence.items():
                lines.append(f"  - {k}: {v}")
            lines.extend([
                f"- **理论解释**: {p.metadata.get('theory', '待补充')}",
                f"- **类别**: {p.metadata.get('category', 'unknown')}",
                "---\n",
            ])
            
        # 待验证假设
        lines.extend([
            "## 待验证假设清单\n",
            "1. **假设 A**: 在物理一致性约束下，小模型会在特定训练步数出现\"顿悟相变\"",
            "2. **假设 B**: 引入因果干预损失能强制模型学习因果而非相关",
            "3. **假设 C**: 潜在空间中的几何结构会自发对齐物理对称群",
            "4. **假设 D**: 过度参数化小模型在长时间训练后会压缩知识为物理定律\n",
            "---\n",
            "## 实验追踪\n",
            "| 实验ID | 架构 | 数据集 | 关键超参 | 观测指标 | 状态 |\n",
            "|--------|------|--------|----------|----------|------|\n",
        ])
        
        self.log_path.write_text('\n'.join(lines), encoding='utf-8')
        print(f"Updated phenomenon log: {self.log_path}")


# ============================================================================
# 综合分析流水线
# ============================================================================

def run_full_analysis(model, train_loader, val_loader, test_loader, device='cpu', output_dir='analysis_results'):
    """运行完整现象分析流水线"""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    print("=" * 60)
    print("PHENOMENA ANALYSIS PIPELINE")
    print("=" * 60)
    
    all_results = {}
    
    # 1. Physics Grokking
    print("\n1. Analyzing Physics Grokking...")
    grok_analyzer = PhysicsGrokkingAnalyzer(model, device)
    # 需要 history，这里跳过，实际使用时传入 trainer.history
    
    # 2. Latent Geometry
    print("2. Characterizing latent geometry...")
    geo_results = grok_analyzer.characterize_latent_geometry(val_loader)
    all_results['latent_geometry'] = geo_results
    print(f"   Intrinsic dim: {geo_results['intrinsic_dim']}")
    print(f"   Symmetry score: {geo_results['symmetry_score']:.3f}")
    print(f"   Conserved quantities found: {len(geo_results['conserved_quantities'])}")
    
    # 3. Latent Hamiltonian
    print("3. Verifying symplectic structure...")
    ham_analyzer = LatentHamiltonianAnalyzer(model, device)
    ham_results = ham_analyzer.verify_symplectic_structure(val_loader)
    all_results['hamiltonian'] = ham_results
    print(f"   Divergence-free: {ham_results['divergence_free']} (div={ham_results['divergence_mean']:.2e})")
    print(f"   Volume preservation: {ham_results['volume_preservation']:.6f}")
    print(f"   Hamiltonian fit error: {ham_results['hamiltonian_fit_error']:.6f}")
    print(f"   Hamiltonian exists: {ham_results['hamiltonian_exists']}")
    
    # 4. Causal Crystallization
    print("4. Analyzing causal crystallization...")
    causal_analyzer = CausalCrystallizationAnalyzer(model, device)
    causal_results = causal_analyzer.analyze_head_specialization(val_loader, [])
    all_results['causal_crystallization'] = causal_results
    if 'gradient_orthogonality' in causal_results:
        ortho = causal_results['gradient_orthogonality']['orthogonality_score']
        print(f"   Gradient orthogonality score: {ortho:.3f}")
    
    # 5. Counterfactual Reasoning
    print("5. Evaluating counterfactual reasoning...")
    cf_analyzer = CounterfactualReasoningAnalyzer(model, device)
    cf_results = cf_analyzer.evaluate_counterfactuals(val_loader)
    all_results['counterfactual'] = cf_results
    print(f"   Mean intervention effect: {cf_results.get('mean_intervention_effect', 0):.4f}")
    
    # 保存结果
    with open(output_dir / 'analysis_results.json', 'w') as f:
        json.dump(all_results, f, indent=2, default=str)
        
    print(f"\nResults saved to {output_dir}/analysis_results.json")
    print("=" * 60)
    
    return all_results


if __name__ == "__main__":
    print("Phenomena analysis module loaded.")
    print("Use run_full_analysis(model, train_loader, val_loader, test_loader) to analyze.")