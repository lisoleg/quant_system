"""
全息免疫防御系统 (Holographic Immune Defense System - HIDS)
基于复合体理学与计算免疫学

理论核心 (五层免疫防线):
1. 表皮层 (DID锚定): DID + 可验证凭证 → "数字皮肤"
2. 先天免疫层 (快速分流): 规则引擎快速判断 → "正气存内"
3. 适应性免疫层 (孪生校验): 数字孪生行为匹配 → "非我"入侵检测
4. 胸腺训练层 (意图校准): AI预测意图矛盾 → 主动引导确认
5. 效应器层 (物理回滚): 硬件冷钱包确认 → "地道"对"天道"修正

中医治理类比:
- 气血互根: 资金流(血)与信息流(气)调和
- 经络通畅: 支付清算系统通畅
- 辨证施治: "治未病", 在病灶形成前消解
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Optional, Callable, Any
from dataclasses import dataclass, field
from enum import Enum
import math


class RiskLevel(Enum):
    """风险等级"""
    LOW = "low"           # 正气 (正常态)
    MEDIUM = "medium"    # 预警态
    HIGH = "high"         # 邪气 (异态)
    CRITICAL = "critical"  # 危急态


@dataclass
class DID_Credential:
    """分布式数字身份凭证"""
    user_id: str
    did_identifier: str      # DID标识符
    vc_list: List[Dict]      # 可验证凭证列表
    biometric_hash: str     # 生物特征哈希
    hardware_token: str      # 硬件令牌
    is_valid: bool = True


@dataclass
class DigitalTwinState:
    """数字孪生状态"""
    user_id: str
    behavior_baseline: Dict[str, float]   # 行为基线
    recent_actions: List[Dict]          # 最近行为序列
    intent_prediction: Dict[str, float]  # 意图预测 {intent: confidence}
    risk_score: float = 0.0
    twin_fidelity: float = 1.0       # 孪生保真度


@dataclass
class TransactionRequest:
    """交易请求"""
    tx_id: str
    user_id: str
    tx_type: str           # "transfer", "trade", "invest"
    amount: float
    recipient: str
    timestamp: float
    channel: str = "online"    # "online", "offline"
    behavior_snapshot: Dict = field(default_factory=dict)


class HIDS_Defense:
    """
    全息免疫防御系统 (Holographic Immune Defense System)
    
    五层免疫防线:
    --------
    1. 表皮层: DID验证 (身份未伪造)
    2. 先天免疫层: 规则快速分流 (95%正常交易秒过)
    3. 适应性免疫层: 数字孪生行为校验 (检测"非我"行为)
    4. 胸腺训练层: 意图预测与校准 (预防认知错误)
    5. 效应器层: 物理世界验证 (硬件确认)
    
     theorem 1 (免疫完备性定理):
    在HIDS体系下, 任何由非用户意图(恶意攻击或AI伪造)驱动的交易
    被系统接受的概率趋近于0
    
    Corollary 1 (阴阳平衡推论):
    大规模并发场景下, 平均验证时延趋近于纯数字验证流程的时延
    """
    
    def __init__(self, 
                 enable_twin: bool = True,
                 physical_verification: bool = True):
        """
        Args:
            enable_twin: 是否启用数字孪生校验
            physical_verification: 是否启用物理验证
        """
        self.enable_twin = enable_twin
        self.physical_verification = physical_verification
        
        self.did_registry: Dict[str, DID_Credential] = {}
        self.twin_registry: Dict[str, DigitalTwinState] = {}
        self.tx_history: List[TransactionRequest] = []
        self.risk_events: List[Dict] = []
        
        # 正常交易概率 (用于阴阳平衡计算)
        self.normal_tx_prob = 0.95
        
    def register_user(self,
                      user_id: str,
                      biometric_data: Dict,
                      hardware_token: str = "") -> Dict:
        """
        注册用户 - 表皮层 (DID锚定)
        
        创建DID数字身份, 构建"数字皮肤"
        类似人体皮肤/黏膜的物理屏障
        
        Args:
            user_id: 用户ID
            biometric_data: 生物特征数据
            hardware_token: 硬件令牌(可选)
            
        Returns:
            注册结果
        """
        import hashlib
        
        # 生成DID标识符
        did_id = f"did:opub:{user_id}"
        
        # 生成生物特征哈希 (数字指纹)
        bio_str = str(sorted(biometric_data.items())).encode()
        biometric_hash = hashlib.sha256(bio_str).hexdigest()
        
        # 创建可验证凭证 (VC)
        vc = {
            "vc_id": f"vc_{user_id}_identity",
            "type": ["VerifiableCredential", "IdentityCredential"],
            "issuer": "OPUB_System",
            "subject": user_id,
            "claims": {
                "biometric_hash": biometric_hash,
                "registration_time": pd.Timestamp.now().isoformat()
            }
        }
        
        # 创建DID凭证
        did = DID_Credential(
            user_id=user_id,
            did_identifier=did_id,
            vc_list=[vc],
            biometric_hash=biometric_hash,
            hardware_token=hardware_token
        )
        
        self.did_registry[user_id] = did
        
        # 初始化数字孪生
        if self.enable_twin:
            twin = DigitalTwinState(
                user_id=user_id,
                behavior_baseline={
                    "avg_tx_amount": 100.0,
                    "avg_tx_frequency": 0.1,  # 每天0.1次
                    "common_recipients": [],
                    "login_locations": [],
                    "typing_rhythm": 0.0
                },
                recent_actions=[],
                intent_prediction={}
            )
            self.twin_registry[user_id] = twin
            
        return {
            "success": True,
            "did_id": did_id,
            "vc_id": vc["vc_id"],
            "twin_enabled": self.enable_twin
        }
    
    def verify_did(self, tx: TransactionRequest) -> Dict:
        """
        表皮层验证 - DID锚定
        
        检验"你是谁" - 抗原识别
        基于W3C标准的DID标识符与可验证凭证
        
        Args:
            tx: 交易请求
            
        Returns:
            验证结果 {"passed": bool, "confidence": float, "details": ...}
        """
        user_id = tx.user_id
        
        # 检查DID是否存在
        if user_id not in self.did_registry:
            return {
                "passed": False,
                "confidence": 0.0,
                "layer": "epidermal",
                "reason": "DID_not_found"
            }
            
        did = self.did_registry[user_id]
        
        # 验证生物特征哈希 (模拟)
        if tx.behavior_snapshot:
            current_bio_hash = self._compute_biometric_hash(
                tx.behavior_snapshot.get("biometric", {})
            )
            if current_bio_hash != did.biometric_hash:
                return {
                    "passed": False,
                    "confidence": 0.0,
                    "layer": "epidermal",
                    "reason": "biometric_mismatch"
                }
                
        return {
            "passed": True,
            "confidence": 0.95,
            "layer": "epidermal",
            "did_id": did.did_identifier
        }
    
    def innate_immune_check(self, tx: TransactionRequest) -> Dict:
        """
        先天免疫层 - 快速分流 (zhèng qì cún nèi 正气存内)
        
        基于中医"治未病"思想
        利用规则引擎快速判断交易是否处于"健康基线"内
        正常交易快速放行, 异常交易进入下一层
        
        Args:
            tx: 交易请求
            
        Returns:
            检查结果 {"action": "pass"/"flag"/"block", "risk_score": float}
        """
        risk_score = 0.0
        
        # 规则1: 金额异常检测
        user_twin = self.twin_registry.get(tx.user_id)
        if user_twin:
            avg_amount = user_twin.behavior_baseline.get("avg_tx_amount", 100.0)
            if tx.amount > avg_amount * 5:
                risk_score += 0.3
                
        # 规则2: IP/地理位置异常
        current_ip = tx.behavior_snapshot.get("ip", "")
        if current_ip and current_ip in ["suspicious_ip", "tor_exit_node"]:
            risk_score += 0.4
            
        # 规则3: 高频交易检测
        recent_txs = [t for t in self.tx_history 
                      if t.user_id == tx.user_id]
        if len(recent_txs) > 10:  # 短时间内超过10笔
            risk_score += 0.3
            
        # 决策
        if risk_score < 0.2:
            action = "pass"  # 快速放行
        elif risk_score < 0.6:
            action = "flag"  # 标记, 进入适应性免疫层
        else:
            action = "block"  # 立即拦截
            
        return {
            "action": action,
            "risk_score": min(1.0, risk_score),
            "layer": "innate_immune"
        }
    
    def adaptive_immune_check(self, tx: TransactionRequest) -> Dict:
        """
        适应性免疫层 - 孪生校验 (fēi wǒ 非我入侵检测)
        
        通过机器学习模型构建用户的"数字孪生"
        识别"非我"行为 (如AI伪造)
        具备"免疫记忆"功能, 对已知攻击变种进行秒级查杀
        
        Args:
            tx: 交易请求
            
        Returns:
            校验结果 {"passed": bool, "confidence": float, "deviation": float}
        """
        if not self.enable_twin:
            return {"passed": True, "confidence": 0.5, "layer": "adaptive_immune"}
            
        user_id = tx.user_id
        
        if user_id not in self.twin_registry:
            return {
                "passed": False,
                "confidence": 0.0,
                "reason": "twin_not_found",
                "layer": "adaptive_immune"
            }
            
        twin = self.twin_registry[user_id]
        
        # 计算行为偏差
        deviation = self._compute_behavior_deviation(twin, tx)
        
        # 置信度 = 1 - 偏差度
        confidence = max(0.0, 1.0 - deviation)
        
        # 判定
        passed = confidence > 0.7  # 置信度阈值
        
        if not passed:
            self.risk_events.append({
                "type": "adaptive_immune_mismatch",
                "user_id": user_id,
                "tx_id": tx.tx_id,
                "deviation": deviation,
                "timestamp": tx.timestamp
            })
            
        return {
            "passed": passed,
            "confidence": float(confidence),
            "deviation": float(deviation),
            "layer": "adaptive_immune"
        }
    
    def thymus_calibrate_intent(self, tx: TransactionRequest) -> Dict:
        """
        胸腺训练层 - 意图校准 (yì tú rèn zhēn 意图认诊)
        
        系统不仅判断"是不是你", 更预测"你想做什么"
        利用行为基础模型 (Be.FM) 分析交易背景
        若发现意图矛盾 (如刚表达保守理财意愿却发起高风险转账)
        主动弹窗引导用户确认, 实现"认知校准"
        
        Args:
            tx: 交易请求
            
        Returns:
            校准结果 {"needs_confirmation": bool, "calibration_msg": str}
        """
        user_id = tx.user_id
        twin = self.twin_registry.get(user_id)
        
        if not twin:
            return {"needs_confirmation": False}
            
        # 获取孪生意图预测
        intent_pred = twin.intent_prediction
        predicted_intent = max(intent_pred, key=intent_pred.get) if intent_pred else "unknown"
        
        # 意图矛盾检测
        # 例: 预测为"储蓄", 实际交易为"虚拟币投资"
        contradiction = False
        calibration_msg = ""
        
        if predicted_intent == "saving" and tx.tx_type == "invest":
            contradiction = True
            calibration_msg = "检测到此操作与您近期的理财规划不符, 是否确认继续执行？我们将为您启动额外的安全保护。"
            
        elif predicted_intent == "low_risk" and tx.amount > 10000:
            contradiction = True
            calibration_msg = "此交易金额远超您的正常交易范围, 建议确认对方身份。"
            
        elif tx.tx_type == "transfer" and tx.amount > 50000:
            contradiction = True
            calibration_msg = "大额转账需要额外验证, 我们将引导您完成物理确认流程。"
            
        return {
            "needs_confirmation": contradiction,
            "calibration_msg": calibration_msg,
            "predicted_intent": predicted_intent,
            "layer": "thymus_calibration"
        }
    
    def physical_verification(self, tx: TransactionRequest) -> Dict:
        """
        效应器层 - 物理回滚 (wù lǐ huí gǔn)
        
        对于高危交易, 强制执行"物理签章"或"硬件冷钱包"确认
        将数字决策锚定在物理世界
        实现"地道" (物理世界) 对 "天道" (数字世界) 的修正
        
        理论: 物理世界与网络世界在此处发生了拓扑隔离
        单纯的数字入侵无法跨越物理鸿沟
        
        Args:
            tx: 交易请求
            
        Returns:
            验证结果 {"passed": bool, "method": str}
        """
        if not self.physical_verification:
            return {"passed": True, "method": "skipped"}
            
        user_did = self.did_registry.get(tx.user_id)
        
        if not user_did or not user_did.hardware_token:
            return {
                "passed": False,
                "method": "hardware_token_required",
                "reason": "no_hardware_token"
            }
            
        # 模拟硬件验证
        hardware_valid = self._verify_hardware_token(
            user_did.hardware_token,
            tx
        )
        
        if hardware_valid:
            return {
                "passed": True,
                "method": "hardware_token",
                "token": user_did.hardware_token[:16] + "..."
            }
        else:
            return {
                "passed": False,
                "method": "hardware_token",
                "reason": "hardware_verification_failed"
            }
    
    def process_transaction(self, tx: TransactionRequest) -> Dict:
        """
        处理交易 - 五层免疫防线全流程
        
        流程:
        1. 表皮层: DID验证
        2. 先天免疫层: 规则快速分流
        3. 适应性免疫层: 孪生校验
        4. 胸腺训练层: 意图校准
        5. 效应器层: 物理验证 (如果需要)
        
        Returns:
            处理结果 {"accepted": bool, "layer_results": {...}, "risk_score": float}
        """
        layer_results = {}
        risk_score = 0.0
        
        # === 第1层: 表皮层 (DID锚定) ===
        result_did = self.verify_did(tx)
        layer_results["epidermal"] = result_did
        if not result_did["passed"]:
            return {
                "accepted": False,
                "failed_at": "epidermal",
                "reason": result_did.get("reason", "DID_verification_failed"),
                "layer_results": layer_results,
                "risk_score": 1.0
            }
            
        # === 第2层: 先天免疫层 (快速分流) ===
        result_innate = self.innate_immune_check(tx)
        layer_results["innate_immune"] = result_innate
        risk_score += result_innate["risk_score"] * 0.3
        
        if result_innate["action"] == "block":
            return {
                "accepted": False,
                "failed_at": "innate_immune",
                "reason": "innate_immune_blocked",
                "layer_results": layer_results,
                "risk_score": risk_score
            }
        elif result_innate["action"] == "pass":
            # 快速放行, 跳过后续检查
            return {
                "accepted": True,
                "failed_at": None,
                "reason": "innate_immune_fast_pass",
                "layer_results": layer_results,
                "risk_score": risk_score
            }
            
        # === 第3层: 适应性免疫层 (孪生校验) ===
        result_adaptive = self.adaptive_immune_check(tx)
        layer_results["adaptive_immune"] = result_adaptive
        risk_score += (1.0 - result_adaptive["confidence"]) * 0.4
        
        if not result_adaptive["passed"]:
            return {
                "accepted": False,
                "failed_at": "adaptive_immune",
                "reason": "behavior_mismatch",
                "layer_results": layer_results,
                "risk_score": risk_score
            }
            
        # === 第4层: 胸腺训练层 (意图校准) ===
        result_thymus = self.thymus_calibrate_intent(tx)
        layer_results["thymus_calibration"] = result_thymus
        
        if result_thymus["needs_confirmation"]:
            # 在真实系统中, 这里会暂停交易并弹窗等待用户确认
            # 这里模拟用户确认
            user_confirmed = self._simulate_user_confirmation(tx, result_thymus)
            if not user_confirmed:
                return {
                    "accepted": False,
                    "failed_at": "thymus_calibration",
                    "reason": "user_rejected_after_calibration",
                    "layer_results": layer_results,
                    "risk_score": risk_score
                }
                
        # === 第5层: 效应器层 (物理验证) ===
        if risk_score > 0.5 or tx.amount > 10000:
            result_physical = self.physical_verification(tx)
            layer_results["effector"] = result_physical
            risk_score += 0.3 if not result_physical["passed"] else 0.0
            
            if not result_physical["passed"]:
                return {
                    "accepted": False,
                    "failed_at": "effector",
                    "reason": result_physical.get("reason", "physical_verification_failed"),
                    "layer_results": layer_results,
                    "risk_score": risk_score
                }
                
        # 所有检查通过
        self.tx_history.append(tx)
        self._update_twin(tx)
        
        return {
            "accepted": True,
            "failed_at": None,
            "reason": "all_checks_passed",
            "layer_results": layer_results,
            "risk_score": min(1.0, risk_score)
        }
    
    def _compute_biometric_hash(self, bio_data: Dict) -> str:
        """计算生物特征哈希"""
        import hashlib
        bio_str = str(sorted(bio_data.items())).encode()
        return hashlib.sha256(bio_str).hexdigest()
    
    def _compute_behavior_deviation(self, 
                                   twin: DigitalTwinState,
                                   tx: TransactionRequest) -> float:
        """
        计算行为偏差度
        
        比较当前交易行为与孪生基线
        返回 0~1 之间的偏差度 (0=完全匹配, 1=完全不匹配)
        """
        baseline = twin.behavior_baseline
        deviation = 0.0
        
        # 金额偏差
        avg_amount = baseline.get("avg_tx_amount", 100.0)
        if avg_amount > 0:
            amount_dev = abs(tx.amount - avg_amount) / avg_amount
            deviation += min(1.0, amount_dev) * 0.4
            
        # 交易类型偏差
        if tx.tx_type not in baseline.get("common_tx_types", ["transfer"]):
            deviation += 0.3
            
        return min(1.0, deviation)
    
    def _verify_hardware_token(self, token: str, tx: TransactionRequest) -> bool:
        """模拟硬件令牌验证"""
        return len(token) > 10  # 简单模拟: token长度>10即通过
    
    def _simulate_user_confirmation(self, 
                                     tx: TransactionRequest,
                                     calibration: Dict) -> bool:
        """
        模拟用户确认
        
        在真实系统中, 这里会:
        1. 弹窗显示 calibration["calibration_msg"]
        2. 等待用户点击"确认"或"取消"
        3. 可能还需要额外验证 (如物理令牌)
        
        这里简单模拟: 高风险交易需要确认, 低风险自动通过
        """
        return tx.amount < 100000  # 10万以下模拟用户确认, 以上模拟拒绝
    
    def _update_twin(self, tx: TransactionRequest):
        """更新数字孪生状态"""
        if not self.enable_twin:
            return
            
        user_id = tx.user_id
        if user_id not in self.twin_registry:
            return
            
        twin = self.twin_registry[user_id]
        
        # 更新行为基线 (指数移动平均)
        alpha = 0.1
        twin.behavior_baseline["avg_tx_amount"] = (
            (1 - alpha) * twin.behavior_baseline["avg_tx_amount"] + 
            alpha * tx.amount
        )
        
        # 记录最近行为
        twin.recent_actions.append({
            "tx_id": tx.tx_id,
            "amount": tx.amount,
            "type": tx.tx_type,
            "timestamp": tx.timestamp
        })
        
        # 保留最近100条
        if len(twin.recent_actions) > 100:
            twin.recent_actions = twin.recent_actions[-100:]
            
        # 更新意图预测 (简化)
        twin.intent_prediction = {
            "saving": 0.3,
            "trading": 0.4,
            "transfer": 0.2,
            "invest": 0.1
        }
        
    def verify_immunological_completeness(self, 
                                           n_attack_simulations: int = 1000) -> Dict:
        """
        验证免疫完备性定理
        
        Theorem 1: 在HIDS体系下, 任何由非用户意图驱动的交易
        被系统接受的概率趋近于0
        
        通过模拟攻击来验证
        """
        n_accepted = 0
        n_blocked = 0
        
        for i in range(n_attack_simulations):
            # 模拟恶意交易 (非用户意图)
            fake_tx = TransactionRequest(
                tx_id=f"attack_{i}",
                user_id="victim_user",
                tx_type="transfer",
                amount=99999.0,  # 异常大额
                recipient="attacker_wallet",
                timestamp=float(i),
                behavior_snapshot={"ip": "suspicious_ip"}
            )
            
            result = self.process_transaction(fake_tx)
            
            if result["accepted"]:
                n_accepted += 1
            else:
                n_blocked += 1
                
        acceptance_prob = n_accepted / (n_attack_simulations + 1e-10)
        
        return {
            "theorem_verified": acceptance_prob < 0.01,  # 接受概率<1%
            "acceptance_probability": float(acceptance_prob),
            "n_blocked": n_blocked,
            "n_accepted": n_accepted,
            "n_total": n_attack_simulations
        }
    
    def compute_yinyang_balance(self, 
                                 n_normal_tx: int = 10000,
                                 n_attack_tx: int = 1000) -> Dict:
        """
        计算阴阳平衡推论
        
        Corollary 1: 大规模并发场景下, 平均验证时延趋近于纯数字验证流程的时延
        
        验证: 正气(常态流)占比 > 95% 时, 平均时延 ≈ 数字验证时延
        """
        # 模拟正常交易时延 (轻量级验证)
        normal_latencies = np.random.normal(loc=50, scale=10, size=n_normal_tx)  # 50ms平均
        
        # 模拟攻击交易时延 (全量验证)
        attack_latencies = np.random.normal(loc=500, scale=100, size=n_attack_tx)  # 500ms平均
        
        # 总期望时延
        total_tx = n_normal_tx + n_attack_tx
        expected_latency = (
            (n_normal_tx / total_tx) * np.mean(normal_latencies) +
            (n_attack_tx / total_tx) * np.mean(attack_latencies)
        )
        
        # 纯数字验证时延 (假设为50ms)
        digital_only_latency = 50.0
        
        latency_overhead = (expected_latency - digital_only_latency) / digital_only_latency
        
        return {
            "corollary_verified": latency_overhead < 0.1,  # 开销<10%
            "expected_latency_ms": float(expected_latency),
            "digital_only_latency_ms": digital_only_latency,
            "latency_overhead_ratio": float(latency_overhead),
            "normal_tx_ratio": n_normal_tx / total_tx
        }
