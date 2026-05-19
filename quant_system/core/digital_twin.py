"""
数字孪生模块 (Digital Twin - Intent Prediction)
基于计算免疫学的意图预测与行为校准

理论核心 (来自文5):
- 数字孪生: 在虚拟空间构建与物理用户实时映射的模型
- 不仅包含静态属性 (资产、职业), 更包含动态的行为序列
- 用于预测"意图"而非仅仅验证"身份"
- 意图校准: 当检测意图矛盾时主动引导用户确认

应用 (五层免疫防线第3、4层):
- 适应性免疫层: 数字孪生行为校验 → 检测"非我"行为
- 胸腺训练层: 意图预测与校准 → 预防认知错误
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Optional, Callable, Any
from dataclasses import dataclass, field
from enum import Enum
import math


class BehaviorMetric(Enum):
    """行为指标"""
    TYPING_RHYTHM = "typing_rhtyhm"     # 按键节奏
    MOUSE_TRAJECTORY = "mouse_trajectory"  # 鼠标轨迹
    TRANSACTION_INTERVAL = "tx_interval"    # 交易间隔
    LOCATION = "location"             # 地理位置
    DEVICE = "device"                 # 设备指纹
    AMOUNT_PATTERN = "amount_pattern"     # 金额模式


@dataclass
class BehaviorSnapshot:
    """行为快照"""
    user_id: str
    timestamp: float
    typing_rhtyhm: float = 0.0        # 按键节奏 (ms/key)
    mouse_trajectory_hash: str = ""  # 鼠标轨迹哈希
    location: str = ""                # 地理位置
    device_fingerprint: str = ""     # 设备指纹
    recent_tx_amounts: List[float] = field(default_factory=list)
    session_duration: float = 0.0      # 会话时长


@dataclass
class IntentPrediction:
    """意图预测结果"""
    predicted_intent: str             # 预测意图: "saving", "trading", "transfer", "invest"
    confidence: float                # 置信度 0~1
    contradiction_detected: bool = False  # 是否检测到意图矛盾
    calibration_needed: bool = False  # 是否需要校准
    calibration_message: str = ""     # 校准提示信息


class DigitalTwin:
    """
    数字孪生体 - 行为镜像与意图预测
    
    理论:
    - 系统为每个高净值用户维护一个实时更新的Digital Twin
    - 通过GNN (图神经网络) 学习用户的长期习惯和短期意图
    - 不仅判断"是不是你", 更预测"你想做什么"
    
    功能:
    1. 行为基线学习 - 建立用户正常行为模式
    2. 实时行为比对 - 检测异常
    3. 意图预测 - 预测用户意图
    4. 意图校准 - 引导认知纠错
    """
    
    def __init__(self, user_id: str, enable_deep_learning: bool = False):
        """
        Args:
            user_id: 用户ID
            enable_deep_learning: 是否启用深度学习模型 (GNN)
        """
        self.user_id = user_id
        self.enable_deep_learning = enable_deep_learning
        
        # 行为基线 (长期习惯)
        self.baseline = {
            "avg_tx_amount": 100.0,
            "std_tx_amount": 50.0,
            "avg_tx_interval": 7.0,      # 天
            "common_recipients": [],
            "common_locations": [],
            "typing_rhtyhm_range": (80.0, 120.0),  # ms/key
            "typical_session_duration": 300.0,  # 秒
        }
        
        # 短期意图 (近期行为暗示)
        self.short_term_intent = {
            "recent_searches": [],     # 近期搜索
            "recent_page_views": [],  # 近期页面浏览
            "stated_goal": "saving",   # 声明目标
        }
        
        # 行为历史 (用于训练)
        self.behavior_history: List[BehaviorSnapshot] = []
        
        # 意图预测模型 (简化版 - 在生产环境中使用GNN)
        self.intent_classifier = self._init_intent_classifier()
        
        # 孪生相似度阈值
        self.similarity_threshold = 0.7
        
    def update_baseline(self, snapshot: BehaviorSnapshot, learning_rate: float = 0.1):
        """
        更新行为基线 - 增量学习
        
        公式: baseline_new = (1-α) · baseline_old + α · current
        α: 学习率, 控制新旧信息的权重
        """
        # 更新金额基线
        if snapshot.recent_tx_amounts:
            new_avg = np.mean(snapshot.recent_tx_amounts)
            self.baseline["avg_tx_amount"] = (
                (1 - learning_rate) * self.baseline["avg_tx_amount"] + 
                learning_rate * new_avg
            )
            
            new_std = np.std(snapshot.recent_tx_amounts)
            self.baseline["std_tx_amount"] = (
                (1 - learning_rate) * self.baseline["std_tx_amount"] + 
                learning_rate * new_std
            )
            
        # 更新按键节奏基线
        if snapshot.typing_rhtyhm > 0:
            rhythm_range = self.baseline["typing_rhtyhm_range"]
            new_min = min(rhythm_range[0], snapshot.typing_rhtyhm)
            new_max = max(rhythm_range[1], snapshot.typing_rhtyhm)
            self.baseline["typing_rhtyhm_range"] = (new_min, new_max)
            
        # 记录历史
        self.behavior_history.append(snapshot)
        if len(self.behavior_history) > 1000:  # 保留最近1000条
            self.behavior_history = self.behavior_history[-1000:]
            
        return {"success": True, "baseline_updated": True}
    
    def compute_similarity(self, current_snapshot: BehaviorSnapshot) -> Dict:
        """
        计算孪生相似度 - 实时行为比对
        
        对每个行为指标计算相似度, 然后加权平均
        
        Returns:
            {"overall_similarity": float, "metric_similarities": Dict, ...}
        """
        similarities = {}
        
        # 1. 金额模式相似度
        if current_snapshot.recent_tx_amounts:
            current_avg = np.mean(current_snapshot.recent_tx_amounts)
            baseline_avg = self.baseline["avg_tx_amount"]
            baseline_std = self.baseline["std_tx_amount"] + 1e-10
            
            # 使用高斯核计算相似度
            amount_sim = math.exp(-0.5 * ((current_avg - baseline_avg) / baseline_std) ** 2)
            similarities["amount_pattern"] = float(amount_sim)
            
        # 2. 按键节奏相似度
        current_rhythm = current_snapshot.typing_rhtyhm
        if current_rhythm > 0:
            rhythm_min, rhythm_max = self.baseline["typing_rhtyhm_range"]
            rhythm_mid = (rhythm_min + rhythm_max) / 2.0
            rhythm_range = max(rhythm_max - rhythm_min, 1.0)
            
            rhythm_sim = max(0.0, 1.0 - abs(current_rhythm - rhythm_mid) / rhythm_range)
            similarities["typing_rhtyhm"] = float(rhythm_sim)
            
        # 3. 地理位置相似度
        if current_snapshot.location:
            similarity["location"] = (
                1.0 if current_snapshot.location in self.baseline["common_locations"]
                else 0.3  # 新位置给部分相似度
            )
            
        # 4. 设备指纹相似度
        if current_snapshot.device_fingerprint:
            similarity["device"] = (
                1.0 if current_snapshot.device_fingerprint == "known_device"
                else 0.2
            )
            
        # 加权平均相似度
        weights = {
            "amount_pattern": 0.4,
            "typing_rhtyhm": 0.3,
            "location": 0.2,
            "device": 0.1
        }
        
        weighted_sum = 0.0
        weight_sum = 0.0
        
        for metric, sim in similarities.items():
            w = weights.get(metric, 0.1)
            weighted_sum += w * sim
            weight_sum += w
            
        overall_similarity = weighted_sum / max(weight_sum, 1e-10)
        
        return {
            "overall_similarity": float(overall_similarity),
            "metric_similarities": similarities,
            "threshold": self.similarity_threshold,
            "is_match": overall_similarity >= self.similarity_threshold
        }
    
    def predict_intent(self, 
                        current_snapshot: BehaviorSnapshot,
                        proposed_transaction: Dict) -> IntentPrediction:
        """
        预测意图 - 系统不仅判断"是不是你", 更预测"你想做什么"
        
        基于:
        1. 短期意图 (recent_searches, recent_page_views)
        2. 声明目标 (stated_goal)
        3. 交易特征 (amount, type, recipient)
        
        Args:
            current_snapshot: 当前行为快照
            proposed_transaction: 拟议交易 {amount, type, recipient, ...}
            
        Returns:
            IntentPrediction 对象
        """
        # 简化版的意图分类器
        # 在生产环境中, 这里应该使用训练好的GNN模型
        
        tx_amount = float(proposed_transaction.get("amount", 0))
        tx_type = str(proposed_transaction.get("type", "transfer"))
        
        # 基于规则预测意图
        if tx_type == "transfer" and tx_amount > 10000:
            predicted_intent = "large_transfer"
        elif tx_type == "invest":
            predicted_intent = "investment"
        elif tx_type == "trade":
            predicted_intent = "trading"
        else:
            predicted_intent = "routine_transfer"
            
        # 检查意图矛盾
        contradiction = self._detect_intent_contradiction(
            predicted_intent, proposed_transaction
        )
        
        # 计算置信度
        # 置信度 = 孪生相似度 * 意图一致性系数
        similarity_result = self.compute_similarity(current_snapshot)
        intent_consistency = 1.0 if not contradiction else 0.3
        
        confidence = similarity_result["overall_similarity"] * intent_consistency
        
        # 是否需要校准
        calibration_needed = contradiction or confidence < 0.5
        calibration_message = ""
        
        if calibration_needed:
            if contradiction:
                calibration_message = (
                    f"检测到此操作与您近期的理财规划不符, "
                    f"是否确认继续执行？我们将为您启动额外的安全保护。"
                )
            else:
                calibration_message = "此操作风险较高, 需要您额外确认。"
                
        return IntentPrediction(
            predicted_intent=predicted_intent,
            confidence=float(confidence),
            contradiction_detected=contradiction,
            calibration_needed=calibration_needed,
            calibration_message=calibration_message
        )
    
    def _detect_intent_contradiction(self, 
                                       predicted_intent: str,
                                       proposed_tx: Dict) -> bool:
        """
        检测意图矛盾
        
        例子:
        - 孪生预测用户当前意图为"储蓄"
        - 但交易为"虚拟币投资"
        → 意图矛盾, 触发校准
        """
        stated_goal = self.short_term_intent.get("stated_goal", "saving")
        
        # 规则: 声明目标为保守, 但交易为高风险的视为矛盾
        if stated_goal in ["saving", "conservative"]:
            if predicted_intent in ["investment", "large_transfer"]:
                return True
                
        # 规则: 金额严重偏离基线视为矛盾
        tx_amount = float(proposed_tx.get("amount", 0))
        baseline_avg = self.baseline["avg_tx_amount"]
        baseline_std = self.baseline["std_tx_amount"] + 1e-10
        
        if tx_amount > baseline_avg + 3 * baseline_std:  # 3-sigma异常
            return True
            
        return False
    
    def generate_calibration_response(self, 
                                            prediction: IntentPrediction,
                                            transaction: Dict) -> Dict:
        """
        生成校准响应 - 孙子兵法·虚实篇策略
        
        系统不立即拒绝, 而是:
        1. 示弱诱敌 - 显示友好的确认界面
        2. 引导澄清 - 提供选项让用户明确意图
        3. 额外保护 - 自动启用额外验证
        
        返回:
            {"action": str, "ui_elements": Dict, ...}
        """
        if not prediction.calibration_needed:
            return {"action": "proceed", "message": ""}
            
        # 生成校准UI元素
        ui_elements = {
            "title": "操作确认",
            "message": prediction.calibration_message,
            "options": [
                {"label": "确认执行", "value": "confirm", "style": "primary"},
                {"label": "取消", "value": "cancel", "style": "default"},
                {"label": "联系客服", "value": "contact_support", "style": "link"}
            ],
            "additional_verification": {
                "enabled": prediction.confidence < 0.3,
                "methods": ["sms_code", "hardware_token"]
            }
        }
        
        return {
            "action": "show_calibration_ui",
            "ui_elements": ui_elements,
            "auto_enable_additional_security": prediction.confidence < 0.3
        }
    
    def _init_intent_classifier(self):
        """初始化意图分类器 (简化版)"""
        # 在生产环境中, 这里应该加载预训练的GNN模型
        # 这里返回一个简单的规则分类器
        return {
            "model_type": "rule_based",
            "version": "1.0",
            "last_trained": "2026-05-10"
        }
        
    def compute_twin_fidelity(self) -> float:
        """
        计算孪生保真度
        
        保真度 = 1 - (误判次数 / 总判断次数)
        衡量数字孪生预测的准确性
        """
        if len(self.behavior_history) < 10:
            return 1.0
            
        # 简化: 基于行为历史的一致性
        # 真实场景中应该通过与用户反馈比对来计算
        recent_similarities = []
        for snapshot in self.behavior_history[-100:]:
            sim_result = self.compute_similarity(snapshot)
            recent_similarities.append(sim_result["overall_similarity"])
            
        fidelity = np.mean(recent_similarities) if recent_similarities else 1.0
        return float(fidelity)
    
    def export_twin_state(self) -> Dict:
        """导出孪生状态 (用于调试和审计)"""
        return {
            "user_id": self.user_id,
            "baseline": self.baseline,
            "short_term_intent": self.short_term_intent,
            "twin_fidelity": self.compute_twin_fidelity(),
            "n_behavior_records": len(self.behavior_history),
            "similarity_threshold": self.similarity_threshold
        }
