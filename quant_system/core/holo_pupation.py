"""
全息蛹化模型 (Holographic Pupation Model)
基于"一现象，三视界"复合体理学诠释法

理论核心:
- 市场微观结构作为全息蛹化 (Holo-Pupation) 过程
- LOB深度奇点 = 共识应力达到临界值
- 蛹化不可逆性定理: 系统从当前共识状态跃迁至新状态的过程是不可逆的
- 伴随作用量 S 的极值跃迁

定理1(蛹化不可逆性): 当LOB出现深度奇点时, 市场从当前共识状态 σ_old
跃迁至新状态 σ_new 的过程是不可逆的, 且伴随作用量 S 的极值跃迁
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Optional, Callable
from dataclasses import dataclass
from enum import Enum


class MarketState(Enum):
    """市场状态枚举"""
    NORMAL = "normal"           # 正常态: LOB深度分布均匀, 熵高
    WARNING = "warning"         # 预警态: LOB深度熵骤降
    CRISIS = "crisis"         # 危机态: 深度奇点形成
    PUPATING = "pupating"     # 蛹化中: 相变进行


@dataclass
class PupationConfig:
    """蛹化模型配置"""
    entropy_threshold: float = 3.0    # 深度熵阈值
    gradient_threshold: float = 3.0  # 梯度阈值  
    curvature_threshold: float = 5.0 # 曲率阈值
    recovery_time_threshold: float = 10.0  # 恢复时间阈值
    singularity_window: int = 20   # 奇点检测窗口


class HoloPupationModel:
    """
    全息蛹化模型 - LOB深度奇点与相变预警
    
    理论核心:
    - LOB不是简单的买卖队列, 而是共识场的拓扑切片
    - 正常态: LOB深度分布均匀, 熵高, 共识稳定
    - 蛹化前兆(奇点): LOB深度熵骤降, 能量集中于极窄区间
    - 当 ∂S/∂t → ∞ 时, 系统处于亚稳态, 即将发生拓扑相变
    """
    
    def __init__(self, config: Optional[PupationConfig] = None):
        self.config = config or PupationConfig()
        self.lob_history = []       # LOB历史
        self.entropy_history = []  # 深度熵历史
        self.pupation_events = []  # 蛹化事件记录
        self.current_state = MarketState.NORMAL
        
    def compute_lob_depth_entropy(self, 
                                  lob: Dict[float, float]) -> float:
        """
        计算LOB深度熵 - 共识应力指标
        
        公式: S_lob = -Σ p_i · log(p_i)
        p_i = volume_i / total_volume
        
        理论:
        - 正常: S_lob 较高, 分布均匀
        - 预警: S_lob 骤降, 能量集中于极窄区间
        - 奇点: S_lob → 0, 系统处于亚稳态
        
        Args:
            lob: 限价簿 {价格: 数量}
            
        Returns:
            深度熵值
        """
        if not lob or len(lob) == 0:
            return 0.0
            
        volumes = np.array(list(lob.values()))
        total_volume = np.sum(volumes)
        
        if total_volume == 0:
            return 0.0
            
        # 概率分布
        prob_dist = volumes / total_volume
        
        # 计算熵 (避免log(0))
        entropy = -np.sum(prob_dist * np.log(prob_dist + 1e-10))
        
        self.entropy_history.append(float(entropy))
        return float(entropy)
    
    def detect_singularity(self, 
                          lob: Dict[float, float],
                          window: Optional[int] = None) -> Dict:
        """
        检测LOB深度奇点 - 蛹化前兆
        
        理论: 当LOB深度熵骤降, 能量集中于极窄区间时
        系统处于亚稳态, 任何微小的Ftel目的注入都会引发蛹化
        
        Args:
            lob: 限价簿
            window: 检测窗口 (默认使用配置值)
            
        Returns:
            奇点检测结果
        """
        window = window or self.config.singularity_window
        
        # 计算当前熵
        current_entropy = self.compute_lob_depth_entropy(lob)
        
        # 检测奇点: 熵值骤降 + 能量集中
        is_singularity = current_entropy < self.config.entropy_threshold
        
        # 计算能量集中度 (前20%价位的成交量占比)
        if lob and len(lob) > 0:
            volumes = np.array(list(lob.values()))
            prices = np.array(list(lob.keys()))
            
            # 按价格排序
            sort_idx = np.argsort(prices)
            sorted_volumes = volumes[sort_idx]
            
            # 前20%的成交量占比
            top_20_pct_idx = int(len(sorted_volumes) * 0.2)
            if top_20_pct_idx == 0:
                top_20_pct_idx = 1
            energy_concentration = np.sum(sorted_volumes[-top_20_pct_idx:]) / (np.sum(sorted_volumes) + 1e-10)
        else:
            energy_concentration = 0.0
            
        # 更新市场状态
        if is_singularity or energy_concentration > 0.8:
            self.current_state = MarketState.CRISIS
        elif current_entropy < self.config.entropy_threshold * 1.5:
            self.current_state = MarketState.WARNING
        else:
            self.current_state = MarketState.NORMAL
            
        result = {
            "is_singularity": bool(is_singularity),
            "entropy": float(current_entropy),
            "energy_concentration": float(energy_concentration),
            "state": self.current_state.value,
            "threshold": self.config.entropy_threshold
        }
        
        if is_singularity:
            self.pupation_events.append({
                "type": "singularity",
                "entropy": current_entropy,
                "concentration": energy_concentration
            })
            
        return result
    
    def predict_pupation(self, 
                         lob_history: List[Dict[float, float]],
                         window: Optional[int] = None) -> Dict:
        """
        预测蛹化 - 全息蛹化预警机制
        
        理论:
        - 推论1: 预警先于暴动
        - LOB深度奇点的出现时间 t_sing 显著早于价格剧烈波动时间 t_vol
        - 恢复时间 τ_recovery → ∞ 时, 系统处于临界态
        
        Args:
            lob_history: LOB历史序列
            window: 分析窗口
            
        Returns:
            蛹化预测结果
        """
        window = window or self.config.singularity_window
        
        if len(lob_history) < window:
            return {"pupation_iminent": False, "confidence": 0.0}
            
        # 计算历史熵序列
        entropy_series = []
        for lob in lob_history[-window:]:
            e = self.compute_lob_depth_entropy(lob)
            entropy_series.append(e)
            
        entropy_array = np.array(entropy_series)
        
        # 计算恢复时间 (自相关衰减)
        if len(entropy_array) >= 10:
            autocorr = np.corrcoef(entropy_array[1:], entropy_array[:-1])[0, 1]
            if abs(autocorr) < 1.0:
                recovery_time = -1.0 / np.log(abs(autocorr) + 1e-10)
            else:
                recovery_time = 100.0  # 无穷大 (临界态)
        else:
            recovery_time = 1.0
            
        # 计算敏感度 (磁化率)
        susceptibility = np.var(entropy_array) * recovery_time
        
        # 蛹化预警判定
        pupation_iminent = (
            recovery_time > self.config.recovery_time_threshold or 
            susceptibility > 100.0 or
            entropy_array[-1] < self.config.entropy_threshold
        )
        
        confidence = min(1.0, (recovery_time / self.config.recovery_time_threshold) * 0.5)
        confidence += min(0.5, susceptibility / 200.0)
        
        return {
            "pupation_iminent": bool(pupation_iminent),
            "confidence": float(confidence),
            "recovery_time": float(recovery_time),
            "susceptibility": float(susceptibility),
            "current_entropy": float(entropy_array[-1]) if len(entropy_array) > 0 else 0.0
        }
    
    def verify_irreversibility(self,
                              state_before: Dict,
                              state_after: Dict,
                              action_quantity: float) -> Dict:
        """
        验证蛹化不可逆性定理
        
        定理1 (蛹化不可逆性):
        当LOB出现深度奇点时, 市场从当前共识状态 σ_old 跃迁至新状态 σ_new 
        的过程是不可逆的, 且伴随作用量 S 的极值跃迁
        
        证明思路:
        由刘原理, 系统沿最小作用量路径演化
        奇点意味着原有路径的 ∂S/∂t 发散, 维持原路径的作用量无穷大
        系统必须跃迁至新的低作用量路径 (新共识)
        此过程消耗能量 (滑点/亏损), 故不可逆
        
        Args:
            state_before: 蛹化前状态 {"price": ..., "entropy": ...}
            state_after: 蛹化后状态 {"price": ..., "entropy": ...}
            action_quantity: 作用量变化 ΔS
            
        Returns:
            验证结果
        """
        # 计算价格变化
        price_change = abs(state_after.get("price", 0) - state_before.get("price", 0))
        
        # 计算熵变化
        entropy_change = state_after.get("entropy", 0) - state_before.get("entropy", 0)
        
        # 不可逆性判定:
        # 1. 作用量显著变化 (|ΔS| > threshold)
        # 2. 熵显著降低 (信息损失)
        # 3. 价格显著变化 (共识重构)
        is_irreversible = (
            abs(action_quantity) > 0.1 and
            entropy_change < -0.5 and
            price_change > 0.01
        )
        
        return {
            "is_irreversible": bool(is_irreversible),
            "price_change": float(price_change),
            "entropy_change": float(entropy_change),
            "action_quantity_change": float(action_quantity),
            "theorem_verified": bool(is_irreversible)
        }
    
    def compute_holographic_projection(self,
                                      consensus_field: np.ndarray,
                                      lob: Dict[float, float]) -> Dict:
        """
        计算全息投影 - LOB作为共识场的拓扑切片
        
        理论: LOB是共识场 Φ 的拓扑切片
        价格 P 是共识场的标量投影: P = ∫ Φ(x,t) · w(x) dx
        
        Args:
            consensus_field: 共识场分布
            lob: 限价簿
            
        Returns:
            全息投影结果
        """
        if len(consensus_field) == 0 or not lob:
            return {"projection_error": 0.0}
            
        # LOB实际价格
        lob_prices = np.array(list(lob.keys()))
        lob_volumes = np.array(list(lob.values()))
        
        # 共识场投影价格
        weights = np.exp(-np.abs(np.arange(len(consensus_field)) - 
                          len(consensus_field)//2) ** 2 / 100)
        projected_price = np.sum(consensus_field * weights) / (np.sum(weights) + 1e-10)
        
        # 投影误差 (全息畸变)
        actual_price = np.sum(lob_prices * lob_volumes) / (np.sum(lob_volumes) + 1e-10)
        projection_error = abs(projected_price - actual_price) / (actual_price + 1e-10)
        
        return {
            "projected_price": float(projected_price),
            "actual_price": float(actual_price),
            "projection_error": float(projection_error),
            "holographic_fidelity": float(1.0 / (1.0 + projection_error))
        }
