"""
主交易系统集成 (Main Trading System Integration)
集成所有核心模块, 基于复合体理学与TAI范式

系统架构:
1. 共识场理论层 (Consensus Field Layer)
2. Jitter时间抖动处理层 (Jitter Processing Layer)  
3. 139/369相变检测层 (Phase Transition Layer)
4. 全息蛹化预警层 (Holopupation Layer)
5. TAI交易即发行层 (TAI Transaction Layer)
6. 全息免疫防御层 (HIDS Defense Layer)
7. 数字孪生意图预测层 (Digital Twin Layer)
8. Ftel算子目的约束层 (Ftel Operator Layer)
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Optional, Any
from dataclasses import dataclass, field
from enum import Enum
import warnings
warnings.filterwarnings('ignore')

# 导入核心模块
from .core import (
    ConsensusField,
    JitterModel, 
    PhaseTransitionDetector,
    HoloPupationModel,
    TAIMechanism,
    HIDS_Defense,
    DigitalTwin,
    FtelOperator
)
from .core.consensus_field import MarketMesoState, MarketMacroState
from .core.jitter_model import JitterConfig
from .core.phase_transition import PhaseTransitionConfig
from .core.immune_defense import TransactionRequest, RiskLevel


class SystemMode(Enum):
    """系统运行模式"""
    BACKTEST = "backtest"   # 回测模式
    PAPER = "paper"       # 模拟交易模式  
    LIVE = "live"         # 实盘交易模式 (需额外风控)


@dataclass
class TradingSignal:
    """交易信号"""
    action: str             # "buy", "sell", "hold", "close"
    confidence: float      # 置信度 0~1
    reason: str           # 信号原因
    recommended_size: float # 建议仓位大小
    stop_loss: float      # 止损价
    take_profit: float   # 止盈价


@dataclass 
class MarketSnapshot:
    """市场快照 - 三视界整合"""
    timestamp: float
    price: float
    volume: float
    bid: float
    ask: float
    lob: Dict[float, float]  # 限价簿
    order_flow: np.ndarray   # 订单流
    volatility: float      # 波动率
    vix: float = 0.0        # 波动率指数 (可选)


class CompositePhysicsTradingSystem:
    """
    复合体理学量化交易系统 - 主系统集成
    
    核心理论集成:
    ✅ 共识场理论: 价格 = ∫ Φ(x,t) · w(x) dx
    ✅ Jitter模型: S = |∇Φ|·v_jitter·Δt + η(t)
    ✅ 139/369相变检测: 相位预判
    ✅ 全息蛹化: LOB深度奇点预警  
    ✅ TAI机制: ΔM(t) = α·T(t)·ξ(t)
    ✅ 全息免疫: 五层防御体系
    ✅ 数字孪生: 意图预测与校准
    ✅ Ftel算子: 目的约束注入
    
    交易哲学:
    "交易即存在, 价格即真理"
    "一切皆交易" - 宇宙底层交易逻辑
    """
    
    def __init__(self,
                 mode: SystemMode = SystemMode.BACKTEST,
                 enable_all_modules: bool = True):
        """
        初始化交易系统
        
        Args:
            mode: 运行模式
            enable_all_modules: 是否启用所有核心模块
        """
        self.mode = mode
        self.enable_all = enable_all_modules
        
        self.system_info = {
            "name": "Composite Physics Trading System",
            "version": "1.0.0",
            "theory_base": "复合体理学 (Complexology) - 一现象三视界框架",
            "author": "章锋 (WeChat: lisoleg)",
            "modules_enabled": []
        }
        
        # === 初始化八大核心模块 ===
        
        # 1. 共识场理论
        self.consensus_field = ConsensusField(field_resolution=200)
        self.system_info["modules_enabled"].append("ConsensusField")
        
        # 2. Jitter模型
        self.jitter_model = JitterModel(JitterConfig())
        self.system_info["modules_enabled"].append("JitterModel")
        
        # 3. 139/369相变检测
        self.phase_detector = PhaseTransitionDetector(PhaseTransitionConfig())
        self.system_info["modules_enabled"].append("PhaseTransitionDetector")
        
        # 4. 全息蛹化模型
        self.pupation_model = HoloPupationModel()
        self.system_info["modules_enabled"].append("HoloPupationModel")
        
        # 5. TAI机制
        self.tai_mechanism = TAIMechanism()
        self.system_info["modules_enabled"].append("TAIMechanism")
        
        # 6. 全息免疫防御
        self.hids_defense = HIDS_Defense()
        self.system_info["modules_enabled"].append("HIDS_Defense")
        
        # 7. 数字孪生
        self.digital_twin = DigitalTwin(user_id="trader_001")
        self.system_info["modules_enabled"].append("DigitalTwin")
        
        # 8. Ftel算子
        self.ftel_operator = FtelOperator()
        self.system_info["modules_enabled"].append("FtelOperator")
        
        # === 系统状态 ===
        self.price_history = []
        self.volume_history = []
        self.signal_history = []
        self.position = "flat"  # "long", "short", "flat"
        self.position_size = 0.0
        self.entry_price = 0.0
        
        # === 性能统计 ===
        self.stats = {
            "n_trades": 0,
            "n_wins": 0,
            "n_losses": 0,
            "total_pnl": 0.0,
            "max_drawdown": 0.0,
            "sharpe_ratio": 0.0
        }
        
        print(f"✅ {self.system_info['name']} v{self.system_info['version']} 初始化完成")
        print(f"   理论基座: {self.system_info['theory_base']}")
        print(f"   已启用模块: {len(self.system_info['modules_enabled'])}/8")
        
    def process_market_update(self, snapshot: MarketSnapshot) -> Dict:
        """
        处理市场更新 - 主流程 (三视界整合)
        
        流程:
        1. 微视界: 更新Jitter、量子涨落
        2. 中视界: 更新共识场、LOB深度
        3. 宏视界: Ftel目的约束、相变预警
        4. 生成交易信号
        5. 免疫防御验证
        6. (可选) TAI发行
        
        Args:
            snapshot: 市场快照
            
        Returns:
            处理结果字典
        """
        results = {"timestamp": snapshot.timestamp}
        
        # === 微视界 (Micro) ===
        # Jitter更新
        micro_state = {
            "order_flow": snapshot.order_flow,
            "jitter": self.jitter_model.generate_jitter(1)[0],
            "noise_level": np.std(snapshot.order_flow + 1e-10),
            "quantum_fluctuation": np.random.randn() * 0.001
        }
        results["micro"] = micro_state
        
        # === 中视界 (Meso) ===
        # 更新共识场
        meso_state = MarketMesoState(
            lob_depth=snapshot.lob,
            bid_price=snapshot.bid,
            ask_price=snapshot.ask,
            spread=snapshot.ask - snapshot.bid,
            kline_data=np.array([snapshot.price]),
            volume=snapshot.volume
        )
        self.consensus_field.update_field(meso_state)
        price_projection = self.consensus_field.compute_price_projection()
        results["meso"] = {
            "price_projection": price_projection,
            "actual_price": snapshot.price,
            "field_entropy": self.consensus_field.detect_singularity()[1]
        }
        
        # === 宏视界 (Macro) ===
        # Ftel目的约束
        macro_state = MarketMacroState(
            consensus_field=self.consensus_field.consensus_field,
            ftel_constraint=5.0,  # 默认中等约束
            policy_signal=0.0,
            market_intent="neutral"
        )
        
        # 139/369相变检测
        if len(self.price_history) > 50:
            phase_result = self.phase_detector.predict_phase_transition(
                np.array(self.price_history)
            )
            results["macro"] = {
                "phase_transition_imminent": phase_result["phase_transition_imminent"],
                "confidence": phase_result["confidence"]
            }
            
        # 全息蛹化预警
        singularity_result = self.pupation_model.detect_singularity(snapshot.lob)
        results["holopupation"] = singularity_result
        
        # === 生成交易信号 ===
        signal = self._generate_trading_signal(snapshot)
        results["signal"] = {
            "action": signal.action,
            "confidence": signal.confidence,
            "reason": signal.reason
        }
        
        # === 免疫防御验证 ===
        if self.mode != SystemMode.BACKTEST:
            tx_request = TransactionRequest(
                tx_id=f"tx_{len(self.signal_history)}",
                user_id="trader_001",
                tx_type=signal.action,
                amount=signal.recommended_size,
                recipient="market",
                timestamp=snapshot.timestamp,
                channel="online"
            )
            defense_result = self.hids_defense.process_transaction(tx_request)
            results["defense"] = defense_result
            
            if not defense_result["accepted"]:
                signal.action = "hold"  # 防御系统拒绝 → 持仓不变
                results["signal"]["action"] = "hold"
                results["signal"]["defense_override"] = True
                
        # === TAI发行 (可选) ===
        if signal.action in ["buy", "sell"] and self.mode == SystemMode.LIVE:
            # 在实盘模式下, 每笔交易触发新代币发行
            # (简化模拟)
            tai_result = {
                "tai_triggered": True,
                "new_tokens_issued": 1
            }
            results["tai"] = tai_result
            
        # 记录
        self.price_history.append(snapshot.price)
        self.volume_history.append(snapshot.volume)
        self.signal_history.append(signal)
        
        return results
    
    def _generate_trading_signal(self, snapshot: MarketSnapshot) -> TradingSignal:
        """
        生成交易信号 - 综合八模块输出
        
        信号生成逻辑:
        1. 139/369相变检测 → 基础信号
        2. 全息蛹化预警 → 风险控制
        3. Jitter估计 → 滑点成本
        4. 共识场投影 → 价格目标
        5. Ftel约束 → 仓位调整
        """
        # 从相变检测获取基础信号
        if len(self.price_history) >= 20:
            phase_result = self.phase_detector.generate_trading_signal(
                np.array(self.price_history),
                self.position
            )
            base_action = phase_result["signal"]
            base_confidence = phase_result["confidence"]
            reason_parts = [phase_result["reason"]]
        else:
            base_action = "hold"
            base_confidence = 0.3
            reason_parts = [" insufficient_data"]
            
        # 全息蛹化预警 (风险调整)
        singularity_result_sig = self.pupation_model.detect_singularity(snapshot.lob)
        singularity = singularity_result_sig.get("is_singularity", False)
        entropy = singularity_result_sig.get("entropy", 0.0)
        if singularity:
            if base_action == "buy":
                base_action = "hold"  # 奇点 → 谨慎
            reason_parts.append("singularity_detected")
            base_confidence *= 0.5
            
        # Jitter滑点成本 (成本调整)
        jitter = self.jitter_model.generate_jitter(1)[0]
        slippage = abs(jitter) * snapshot.price * 0.0001
        reason_parts.append(f"slippage_est:{slippage:.4f}")
        
        # 共识场投影 (价格目标)
        price_proj = self.consensus_field.compute_price_projection()
        price_diff_pct = (price_proj - snapshot.price) / (snapshot.price + 1e-10)
        
        if price_diff_pct > 0.01 and self.position == "flat":
            base_action = "buy"
            reason_parts.append("price_below_projection")
        elif price_diff_pct < -0.01 and self.position == "long":
            base_action = "sell"
            reason_parts.append("price_above_projection")
            
        # Ftel目的约束 (最终调整)
        ftel_strength = 5.0  # 默认
        if ftel_strength > 8.0:
            reason_parts.append("strong_ftel_injection")
            
        # 建议仓位
        if base_action == "buy":
            recommended_size = 10000.0 * base_confidence
            stop_loss = snapshot.price * 0.98
            take_profit = snapshot.price * 1.04
        elif base_action == "sell":
            recommended_size = 10000.0 * base_confidence
            stop_loss = snapshot.price * 1.02
            take_profit = snapshot.price * 0.96
        else:
            recommended_size = 0.0
            stop_loss = 0.0
            take_profit = 0.0
            
        return TradingSignal(
            action=base_action,
            confidence=base_confidence,
            reason="; ".join(reason_parts),
            recommended_size=recommended_size,
            stop_loss=stop_loss,
            take_profit=take_profit
        )
    
    def execute_trade(self, signal: TradingSignal, current_price: float) -> Dict:
        """
        执行交易
        
        三视界执行框架:
        - 微视界: Jitter管理、滑点控制
        - 中视界: 订单类型选择 (Market/Limit/IOC)
        - 宏视界: Ftel目的约束、全域作用量风控
        """
        if signal.action == "hold":
            return {"executed": False, "reason": "hold_signal"}
            
        # === 微视界: Jitter感知订单类型选择 ===
        jitter = self.jitter_model.generate_jitter(1)[0]
        consensus_gradient = np.gradient(self.consensus_field.consensus_field)
        gradient_mag = np.abs(consensus_gradient).mean() if len(consensus_gradient) > 0 else 0.0
        
        # 基于共识场梯度选择订单类型 (来自文2定理2)
        if gradient_mag < 1.0:
            order_type = "Market"  # 平稳态 → 追求速度
        elif gradient_mag < 3.0:
            order_type = "Limit"  # 紧张态 → 限制价格
        else:
            order_type = "IOC"  # 危机态 → 不计较价格残留
        
        # === 中视界: 执行 ===
        executed_price = current_price
        slippage = abs(jitter) * current_price * 0.0001
        
        if signal.action == "buy":
            executed_price = current_price + slippage  # 买盘滑点向上
            self.position = "long"
            self.position_size = signal.recommended_size
            self.entry_price = executed_price
        elif signal.action == "sell" and self.position == "long":
            executed_price = current_price - slippage  # 卖盘滑点向下
            pnl = (executed_price - self.entry_price) * self.position_size / (self.entry_price + 1e-10)
            self.stats["total_pnl"] += pnl
            self.stats["n_trades"] += 1
            if pnl > 0:
                self.stats["n_wins"] += 1
            else:
                self.stats["n_losses"] += 1
            self.position = "flat"
            self.position_size = 0.0
            
        # === 宏视界: 全域作用量风控 (刘原理) ===
        if len(self.price_history) >= 2:
            path = np.array(self.price_history[-10:])  # 最近10个价格
            action_quantity = self.consensus_field.compute_action_quantity(path)
            # 如果作用量过大 (风险过高), 强制平仓
            if action_quantity > 1000.0 and self.position == "long":
                executed_price = current_price - slippage
                pnl = (executed_price - self.entry_price) * self.position_size / (self.entry_price + 1e-10)
                self.stats["total_pnl"] += pnl
                self.position = "flat"
                return {
                    "executed": True,
                    "action": "forced_close",
                    "reason": "excessive_action_quantity",
                    "price": executed_price,
                    "pnl": pnl
                }
                
        return {
            "executed": True,
            "action": signal.action,
            "order_type": order_type,
            "price": executed_price,
            "slippage": slippage,
            "confidence": signal.confidence
        }
    
    def get_system_status(self) -> Dict:
        """获取系统状态摘要"""
        return {
            "system_info": self.system_info,
            "position": self.position,
            "position_size": self.position_size,
            "entry_price": self.entry_price,
            "n_prices": len(self.price_history),
            "stats": self.stats,
            "consensus_field_entropy": (
                self.consensus_field.detect_singularity()[1] 
                if len(self.consensus_field.history) > 0 else 0.0
            )
        }
    
    def reset(self):
        """重置系统状态"""
        self.price_history = []
        self.volume_history = []
        self.signal_history = []
        self.position = "flat"
        self.position_size = 0.0
        self.entry_price = 0.0
        self.stats = {
            "n_trades": 0,
            "n_wins": 0,
            "n_losses": 0,
            "total_pnl": 0.0,
            "max_drawdown": 0.0,
            "sharpe_ratio": 0.0
        }
        print("✅ 系统状态已重置")
