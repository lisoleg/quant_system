"""
Ftel算子模块 (Ftel Operator - Purpose Constraint)
基于"一现象，三视界"复合体理学诠释法

Ftel算子定义: 
- Ftel: 目的约束算子 (Purpose Constraint Operator)
- 引入交易者/市场参与者的"目的"作为系统演化的约束条件
- 强目的注入 → 扭曲共识场 → Jitter方差激增 → 不可预测的滑点

理论核心 (来自文1、文2):
- 当交易者处于"强Ftel目的注入"(如极度恐慌或贪婪)时
- 其认知事件网络通过订单流传导至LOB
- 导致 Jitter 方差 σ²_jitter 激增
- 进而引发不可预测的滑点 S
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Optional, Callable
from dataclasses import dataclass
from enum import Enum
import math


class PurposeType(Enum):
    """目的类型"""
    PROFIT = "profit"           # 盈利目的
    RISK_AVERSION = "risk_aversion"  # 风险厌恶
    FEAR = "fear"               # 恐慌 (极度Ftel注入)
    GREED = "greed"             # 贪婪 (极度Ftel注入)
    REBALANCE = "rebalance"     # 再平衡
    HEDGE = "hedge"               # 对冲
    SPECULATE = "speculate"     # 投机


@dataclass
class PurposeConstraint:
    """目的约束"""
    purpose_type: PurposeType
    strength: float           # 目的强度 0~10 (10=极强目的注入)
    direction: int           # 方向: 1=做多目的, -1=做空目的, 0=中性
    time_horizon: float     # 时间跨度 (天)
    flexibility: float = 0.5   # 约束可变性 0=刚性约束, 1=柔性约束


@dataclass
class MarketParticipant:
    """市场参与者"""
    participant_id: str
    ftel_constraints: List[PurposeConstraint]
    capital: float
    risk_tolerance: float = 0.5  # 风险容忍度
    cognitive_load: float = 0.0  # 认知负荷 (影响Ftel注入强度)
    
    def compute_ftel_strength(self) -> float:
        """
        计算总Ftel强度
        
        公式: F_total = Σ_i (p_i · s_i · d_i)
        p_i: 目的类型权重
        s_i: 目的强度
        d_i: 方向
        """
        if not self.ftel_constraints:
            return 0.0
            
        total = 0.0
        weights = {
            PurposeType.PROFIT: 1.0,
            PurposeType.RISK_AVERSION: 0.8,
            PurposeType.FEAR: 2.0,      # 恐慌权重加倍
            PurposeType.GREED: 1.8,     # 贪婪权重
            PurposeType.REBALANCE: 0.5,
            PurposeType.HEDGE: 0.6,
            PurposeType.SPECULATE: 1.2,
        }
        
        for c in self.ftel_constraints:
            w = weights.get(c.purpose_type, 1.0)
            total += w * c.strength * (c.direction + 1) / 2.0  # 归一化方向
            
        # 认知负荷增强Ftel (理论: 高认知负荷 → Ftel过载)
        enhancement = 1.0 + self.cognitive_load * 0.5
        
        return total * enhancement
    
    def inject_ftel(self, 
                      market_state: Dict,
                      lob: Dict[float, float]) -> Dict:
        """
        注入Ftel目的 - 扭曲共识场
        
        理论:
        - 强Ftel目的注入 → 共识场 ∇Φ 扭曲
        - 订单流异常 → LOB深度畸变
        - Jitter方差激增
        
        Args:
            market_state: 市场状态
            lob: 限价簿
            
        Returns:
            注入结果 {"field_distortion": ..., "jitter_increase": ...}
        """
        ftel_strength = self.compute_ftel_strength()
        
        # Ftel强度阈值 (超过此值时显著扭曲市场)
        threshold = 5.0
        
        if ftel_strength < threshold:
            return {
                "ftel_injected": False,
                "field_distortion": 0.0,
                "jitter_increase": 0.0
            }
            
        # 计算共识场扭曲度
        # 扭曲 ∝ Ftel强度 × 认知负荷
        field_distortion = ftel_strength * (1.0 + self.cognitive_load) * 0.01
        
        # Jitter方差增加
        # 理论: 强Ftel → Jitter方差激增
        base_jitter_var = 0.0001
        jitter_increase = base_jitter_var * (ftel_strength ** 2) / 10.0
        
        # 滑点增加
        slippage_increase = field_distortion * jitter_increase * 10000.0
        
        return {
            "ftel_injected": True,
            "ftel_strength": float(ftel_strength),
            "field_distortion": float(field_distortion),
            "jitter_increase": float(jitter_increase),
            "slippage_increase": float(slippage_increase),
            "is_extreme": ftel_strength > 8.0  # 极端Ftel注入
        }
    

class FtelOperator:
    """
    Ftel算子 - 目的约束算子
    
    核心功能:
    1. 注入目的约束到市场演化方程
    2. 计算Ftel对共识场的影响
    3. 预测极端Ftel注入导致的市场相变
    4. 设计"Ftel熔断机制"防止市场崩溃
    
    理论公式:
    - 全域作用量: S = ∫ (T - V + Ftel) dt
    - Ftel项: F = Σ_i ω_i · p_i · s_i
    """
    
    def __init__(self, 
                 enable_ftel_injection: bool = True,
                 ftel_threshold: float = 5.0,
                熔断_enabled: bool = True):
        """
        Args:
            enable_ftel_injection: 是否启用Ftel注入
            ftel_threshold: Ftel强度阈值
            enable_circuit_breaker: 是否启用Ftel熔断
        """
        self.enable_ftel_injection = enable_ftel_injection
        self.ftel_threshold = ftel_threshold
        self.circuit_breaker_enabled = 熔断_enabled
        
        self.participants: List[MarketParticipant] = []
        self.ftel_history = []   # Ftel历史记录
        self.circuit_breaker_active = False
        
    def add_participant(self, p: MarketParticipant):
        """添加市场参与者"""
        self.participants.append(p)
        
    def compute_total_ftel_field(self, 
                                market_state: Dict) -> Dict:
        """
        计算总Ftel场 - 所有参与者目的的综合
        
        公式: F_total(t) = Σ_i F_i(t) · exp(-t/τ_i)
        衰减项: 目的会随时间衰减 (除非持续注入)
        """
        if not self.participants:
            return {"total_ftel": 0.0, "ftel_field": []}
            
        total_ftel = 0.0
        ftel_details = []
        
        for p in self.participants:
            ftel_strength = p.compute_ftel_strength()
            total_ftel += ftel_strength
            
            if ftel_strength > 0:
                ftel_details.append({
                    "participant_id": p.participant_id,
                    "ftel_strength": ftel_strength,
                    "cognitive_load": p.cognitive_load
                })
                
        # 排序 (最强Ftel在前)
        ftel_details.sort(key=lambda x: x["ftel_strength"], reverse=True)
        
        return {
            "total_ftel": float(total_ftel),
            "ftel_field": ftel_details,
            "n_active": len(ftel_details),
            "is_extreme": total_ftel > self.ftel_threshold * len(self.participants)
        }
    
    def apply_ftel_to_consensus_field(self,
                                          consensus_field: np.ndarray,
                                          ftel_field: Dict) -> np.ndarray:
        """
        将Ftel场应用到共识场
        
        公式: Φ_new(x) = Φ_old(x) + α · F_total · W(x)
        W(x): Ftel权重函数 (通常用高斯核)
        """
        if not ftel_field.get("ftel_field"):
            return consensus_field
            
        total_ftel = ftel_field["total_ftel"]
        
        # 生成Ftel权重函数 (高斯核)
        n = len(consensus_field)
        x = np.arange(n)
        center = n // 2
        sigma = n / 10.0  # Ftel作用范围
        
        W = np.exp(-0.5 * ((x - center) / sigma) ** 2)
        
        # 应用Ftel扭曲
        alpha = 0.01  # Ftel耦合强度
        new_field = consensus_field + alpha * total_ftel * W
        
        return new_field
    
    def predict_extreme_ftel_event(self,
                                        market_state: Dict,
                                        lookback: int = 20) -> Dict:
        """
        预测极端Ftel事件 - Ftel熔断预警
        
        理论:
        - 当 |F_total| → ∞ 时, 系统处于亚稳态
        - 极端Ftel注入 → LOB深度奇点 → 相变
        """
        if len(self.ftel_history) < lookback:
            return {"extreme_event_imminent": False, "current_ftel": 0.0, 
                    "ftel_gradient": 0.0, "recommend_circuit_breaker": False}
            
        recent = self.ftel_history[-lookback:]
        
        # 计算Ftel趋势
        ftel_values = [r.get("total_ftel", 0) for r in recent]
        
        # 检测Ftel发散 (→ ∞)
        if len(ftel_values) >= 2:
            ftel_gradient = np.polyfit(range(len(ftel_values)), ftel_values, 1)[0]
        else:
            ftel_gradient = 0.0
            
        # 极端事件预警条件
        current_ftel = ftel_values[-1] if ftel_values else 0.0
        extreme_imminent = (
            current_ftel > self.ftel_threshold * 3 or
            ftel_gradient > self.ftel_threshold * 0.1
        )
        
        return {
            "extreme_event_imminent": bool(extreme_imminent),
            "current_ftel": float(current_ftel),
            "ftel_gradient": float(ftel_gradient),
            "recommend_circuit_breaker": bool(current_ftel > self.ftel_threshold * 2)
        }
    
    def activate_circuit_breaker(self, 
                                  reason: str = "extreme_ftel") -> Dict:
        """
        激活Ftel熔断 - 阻止极端目的注入
        
        操作:
        1. 暂停所有新订单
        2. 只允许撤单
        3. 持续N分钟
        4. 恢复后限制单账户最大Ftel强度
        """
        if not self.circuit_breaker_enabled:
            return {"activated": False, "reason": "disabled"}
            
        self.circuit_breaker_active = True
        
        # 降低所有参与者的Ftel强度
        for p in self.participants:
            for c in p.ftel_constraints:
                c.strength = min(c.strength, self.ftel_threshold)
                
        return {
            "activated": True,
            "reason": reason,
            "duration_minutes": 5,
            "n_participants_affected": len(self.participants)
        }
    
    def compute_ftel_action_contribution(self,
                                             action_quantity: float,
                                             ftel_field: Dict) -> float:
        """
        计算Ftel对作用量的贡献
        
        公式: S = ∫ (T - V + Ftel) dt
        Ftel项贡献: S_ftel = ∫ F_total(t) dt
        """
        if not ftel_field.get("ftel_field"):
            return 0.0
            
        total_ftel = ftel_field["total_ftel"]
        
        # Ftel贡献 ∝ 总Ftel强度 × 时间
        # 简化: 假设单位时间
        s_ftel = total_ftel * 1.0
        
        return float(s_ftel)
    
    def analyze_cognitive_load_impact(self,
                                            participant_id: str,
                                            new_cognitive_load: float) -> Dict:
        """
        分析认知负荷对Ftel的影响
        
        理论 (推论1 from 文2):
        当交易者处于"强Ftel目的注入"(如极度恐慌或贪婪)时,
        其认知事件网络会通过订单流传导至LOB,
        导致Jitter方差激增
        """
        # 找到参与者
        participant = None
        for p in self.participants:
            if p.participant_id == participant_id:
                participant = p
                break
                
        if not participant:
            return {"error": "participant_not_found"}
            
        # 旧Ftel强度
        old_ftel = participant.compute_ftel_strength()
        
        # 更新认知负荷
        participant.cognitive_load = new_cognitive_load
        
        # 新Ftel强度
        new_ftel = participant.compute_ftel_strength()
        
        # Jitter方差预测
        # σ²_jitter_new = σ²_jitter_old · (1 + ΔFtel)
        delta_ftel = new_ftel - old_ftel
        jitter_variance_increase = max(0, delta_ftel * 0.01)
        
        # 滑点预测
        slippage_increase = jitter_variance_increase * participant.capital * 0.0001
        
        return {
            "participant_id": participant_id,
            "old_ftel": float(old_ftel),
            "new_ftel": float(new_ftel),
            "delta_ftel": float(delta_ftel),
            "predicted_jitter_increase": float(jitter_variance_increase),
            "predicted_slippage_increase": float(slippage_increase),
            "recommendation": "reduce_position" if new_ftel > 7.0 else "hold"
        }
    
    def simulate_ftel_injection(self,
                                     n_participants: int = 100,
                                     scenario: str = "panic") -> Dict:
        """
        模拟Ftel注入场景
        
        Scenarios:
        - "panic": 恐慌性抛售 (所有参与者 FEAR)
        - "greed": 贪婪性追涨 (所有参与者 GREED)
        - "rebalance": 有序再平衡
        - "war": 混合极端场景
        """
        self.participants = []  # 清空
        
        if scenario == "panic":
            purpose = PurposeType.FEAR
            strength = 8.0
            cognitive_load = 0.9
        elif scenario == "greed":
            purpose = PurposeType.GREED
            strength = 7.0
            cognitive_load = 0.7
        elif scenario == "rebalance":
            purpose = PurposeType.REBALANCE
            strength = 3.0
            cognitive_load = 0.3
        else:  # war - 混合
            purpose = PurposeType.FEAR
            strength = 9.0
            cognitive_load = 1.0
            
        # 创建参与者
        for i in range(n_participants):
            p = MarketParticipant(
                participant_id=f"p_{i}",
                ftel_constraints=[
                    PurposeConstraint(
                        purpose_type=purpose,
                        strength=strength * (0.8 + 0.4 * np.random.rand()),
                        direction=-1 if scenario == "panic" else 1,
                        time_horizon=1.0,
                        flexibility=0.1  # 刚性约束
                    )
                ],
                capital=100000.0,
                cognitive_load=cognitive_load * (0.8 + 0.4 * np.random.rand())
            )
            self.participants.append(p)
            
        # 计算总Ftel场
        ftel_field = self.compute_total_ftel_field({})
        
        # 预测极端事件
        extreme_pred = self.predict_extreme_ftel_event({})
        
        # 如果需要熔断
        if extreme_pred["recommend_circuit_breaker"]:
            circuit_result = self.activate_circuit_breaker(scenario)
        else:
            circuit_result = {"activated": False}
            
        return {
            "scenario": scenario,
            "n_participants": n_participants,
            "ftel_field": ftel_field,
            "extreme_prediction": extreme_pred,
            "circuit_breaker": circuit_result,
            "market_impact": {
                "predicted_price_shock": float(ftel_field["total_ftel"] * 10.0),
                "predicted_slippage_increase": float(ftel_field["total_ftel"] * 0.5)
            }
        }
