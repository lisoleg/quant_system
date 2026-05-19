"""
共识场理论模块 (Consensus Field Theory)
基于"一现象，三视界"复合体理学诠释法
价格 = 共识场的标量投影
"""

import numpy as np
from typing import Dict, List, Tuple, Optional, Callable
from dataclasses import dataclass
import math


@dataclass
class MarketMicroState:
    """微视界状态 - 底层订单流随机涨落"""
    order_flow: np.ndarray      # 订单流序列
    jitter: float             # 时间抖动 (Jitter)
    noise_level: float       # 噪声水平
    quantum_fluctuation: float  # 量子涨落


@dataclass 
class MarketMesoState:
    """中视界状态 - 表观线性因果、可观测过程"""
    lob_depth: Dict[float, float]  # 限价簿深度 {价格: 数量}
    bid_price: float            # 买一价
    ask_price: float            # 卖一价
    spread: float              # 买卖价差
    kline_data: np.ndarray    # K线数据
    volume: float              # 成交量


@dataclass
class MarketMacroState:
    """宏视界状态 - 全域拓扑守恒、Ftel目的约束"""
    consensus_field: np.ndarray  # 共识场分布
    ftel_constraint: float      # Ftel算子目的约束
    policy_signal: float       # 政策信号强度
    market_intent: str         # 市场意图 ("bullish", "bearish", "neutral")


class ConsensusField:
    """
    共识场模型 - 价格作为共识场的标量投影
    
    理论核心:
    - 共识场 Φ(x,t) 是市场全体参与者共识的分布场
    - 价格 P 是共识场的标量投影: P = ∫ Φ(x,t) · w(x) dx
    - Jitter Δt 导致价格偏离: ΔP = ∇Φ · v_jitter · Δt
    - 滑点 S = |P_expected - P_actual|
    """
    
    def __init__(self, field_resolution: int = 100):
        """
        Args:
            field_resolution: 共识场空间分辨率
        """
        self.field_resolution = field_resolution
        self.consensus_field = np.zeros(field_resolution, dtype=np.float64)
        self.field_gradient = np.zeros(field_resolution, dtype=np.float64)
        self.field_curvature = np.zeros(field_resolution, dtype=np.float64)
        self.history = []  # 历史共识场记录
        
    def update_field(self, meso_state: MarketMesoState) -> np.ndarray:
        """
        基于中视界LOB数据更新共识场
        
        理论: LOB是共识场的拓扑切片
        共识场更新规则: Φ_new = Φ_old + α·∇²Φ + β·(Bid-Ask梯度) + η(t)
        """
        # 基于LOB深度计算共识场分布
        prices = np.array(list(meso_state.lob_depth.keys()))
        volumes = np.array(list(meso_state.lob_depth.values()))
        
        if len(prices) == 0:
            return self.consensus_field
            
        # 归一化价格到场空间
        price_min, price_max = prices.min(), prices.max()
        if price_max == price_min:
            normalized_prices = np.ones_like(prices) * (self.field_resolution // 2)
        else:
            normalized_prices = ((prices - price_min) / (price_max - price_min) * 
                                   (self.field_resolution - 1)).astype(int)
        
        # 更新共识场 (Bid侧为正, Ask侧为负)
        new_field = np.zeros(self.field_resolution)
        for i, vol in enumerate(volumes):
            idx = normalized_prices[i]
            if idx < len(new_field):
                # Bid侧增加正共识, Ask侧增加负共识
                if prices[i] <= meso_state.bid_price:
                    new_field[idx] += vol
                else:
                    new_field[idx] -= vol
        
        # 共识场演化 (包含扩散项)
        laplacian = np.zeros_like(new_field)
        laplacian[1:-1] = new_field[:-2] - 2*new_field[1:-1] + new_field[2:]
        self.consensus_field = new_field + 0.1 * laplacian
        
        # 计算梯度和曲率
        self.field_gradient = np.gradient(self.consensus_field)
        self.field_curvature = np.gradient(self.field_gradient)
        
        self.history.append(self.consensus_field.copy())
        return self.consensus_field
    
    def compute_price_projection(self, macro_state: Optional[MarketMacroState] = None) -> float:
        """
        计算价格 = 共识场的标量投影
        
        理论: P = ∫ Φ(x,t) · w(x) dx
        w(x) 是权重函数, 代表不同价位对最终价格的贡献
        """
        if len(self.consensus_field) == 0:
            return 0.0
        
        # 简单投影: 加权平均价格
        weights = np.exp(-np.abs(np.arange(len(self.consensus_field)) - 
                          len(self.consensus_field)//2) ** 2 / 100)
        weighted_field = self.consensus_field * weights
        
        if weights.sum() == 0:
            return 0.0
        
        price_projection = weighted_field.sum() / weights.sum()
        return float(price_projection)
    
    def compute_slippage(self, expected_price: float, actual_price: float, 
                         jitter: float, noise: float) -> float:
        """
        计算滑点 - 共识场梯度与Jitter耦合产物
        
        理论: S = |∇Φ|·v_jitter·Δt + η(t)
        S: 滑点
        ∇Φ: 共识场梯度
        v_jitter: Jitter速度
        η(t): 噪声项
        """
        # 获取当前位置的共识场梯度
        gradient_magnitude = np.abs(self.field_gradient).mean()
        
        # Jitter导致的滑点
        jitter_slippage = gradient_magnitude * jitter * 0.01  # 时间误差转化为价格误差
        
        # 噪声项
        noise_slippage = noise * np.random.randn()
        
        # 总滑点
        total_slippage = np.abs(actual_price - expected_price)
        
        return float(total_slippage)
    
    def detect_singularity(self, threshold: float = 3.0) -> Tuple[bool, float]:
        """
        检测LOB深度奇点 - 蛹化前兆
        
        理论: 当LOB深度熵骤降, 能量集中于极窄区间时
        系统处于亚稳态, 即将发生拓扑相变
        
        Returns:
            (is_singularity, entropy_value)
        """
        if len(self.consensus_field) == 0:
            return False, 0.0
        
        # 计算共识场熵 (信息熵)
        field_norm = self.consensus_field + 1e-10  # 避免log(0)
        prob_dist = np.abs(field_norm) / (np.abs(field_norm).sum() + 1e-10)
        entropy = -np.sum(prob_dist * np.log(prob_dist + 1e-10))
        
        # 检测奇点: 熵值骤降 + 梯度极大
        gradient_peak = np.abs(self.field_gradient).max()
        
        is_singularity = (entropy < threshold) or (gradient_peak > threshold * 10)
        
        return bool(is_singularity), float(entropy)
    
    def compute_action_quantity(self, path: np.ndarray) -> float:
        """
        计算全域作用量 - 刘原理
        
        理论: 系统沿最小作用量路径演化
        S = ∫ L dt = ∫ (T - V + Ftel) dt
        T: 市场动能 (成交量)
        V: 市场势能 (价差)
        Ftel: 目的约束项
        """
        if len(path) < 2:
            return 0.0
        
        # 动能 T = 0.5 * volume^2
        T = 0.5 * np.diff(path) ** 2
        
        # 势能 V = 0.5 * k * (price - equilibrium)^2
        equilibrium = np.mean(path)
        V = 0.5 * 1.0 * (path[:-1] - equilibrium) ** 2
        
        # Ftel目的约束项
        ftel_term = 0.1 * np.sin(path[:-1] * 0.1)  # 简化的Ftel项
        
        # 拉格朗日量
        L = T - V + ftel_term
        
        # 作用量 (积分)
        S = np.sum(L)
        
        return float(S)
    
    def predict_phase_transition(self, window: int = 20) -> Dict:
        """
        预测拓扑相变 - 全息蛹化预警
        
        理论: 在相变点附近, 恢复时间发散, 敏感度发散
        τ_recovery → ∞, χ_susceptibility → ∞
        """
        if len(self.history) < window:
            return {"phase_transition_imminent": False, "confidence": 0.0}
        
        recent_fields = np.array(self.history[-window:])
        
        # 计算恢复时间 (自相关衰减)
        if len(recent_fields) >= 2:
            autocorr = np.corrcoef(recent_fields[-1], recent_fields[-2])[0, 1]
            recovery_time = -1 / np.log(abs(autocorr) + 1e-10)
        else:
            recovery_time = 1.0
        
        # 计算磁化率 (susceptibility)
        field_variance = np.var(recent_fields)
        susceptibility = field_variance * recovery_time
        
        # 相变预警: 恢复时间发散 或 磁化率发散
        phase_transition_imminent = (recovery_time > 10.0) or (susceptibility > 100.0)
        confidence = min(1.0, susceptibility / 100.0)
        
        return {
            "phase_transition_imminent": bool(phase_transition_imminent),
            "confidence": float(confidence),
            "recovery_time": float(recovery_time),
            "susceptibility": float(susceptibility)
        }
