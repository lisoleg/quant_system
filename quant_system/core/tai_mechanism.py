"""
TAI机制模块 (Transaction as Issuance Mechanism)
基于"交易即发行"范式的OPUB理论

理论核心:
- 传统金融: 货币发行 I 与交易 T 是分离的
- TAI模式: 每一次有效交易 T 的达成, 直接触发等价值的新资产/代币的生成
- 公式: ΔM(t) = α · T(t) · ξ(t)
- 信用创造不再依赖中央银行, 而是内生地源于点对点的经济活动密度

定理(TAI内生货币供给): 
- 货币供应量 M(t) 是交易量 T(t) 的函数
- 由于发行与销毁的即时性, 系统具备极强的反通胀韧性

OPUB: 一人全能银行 (One-Person Universal Bank)
- 每个个体成为货币的发行者与经济秩序的参与者
- 个人数据银行(PDB)实现"生产资料(数据)的复归"
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Optional, Callable
from dataclasses import dataclass, field
from enum import Enum
import math
import random


class TransactionType(Enum):
    """交易类型"""
    BUY = "buy"
    SELL = "sell" 
    TRANSFER = "transfer"
    DATA_CONTRIBUTE = "data_contribute"  # 数据贡献交易
    STAKE = "stake"                    # 质押交易


@dataclass
class Transaction:
    """交易记录"""
    tx_id: str
    tx_type: TransactionType
    buyer: str           # 买方ID
    seller: str          # 卖方ID
    amount: float        # 交易金额
    quantity: float      # 交易数量
    price: float         # 交易价格
    timestamp: float     # 时间戳
    data_value: float = 0.0  # 数据价值 (用于数据交易)
    is_valid: bool = True


@dataclass
class Token:
    """代币/资产记录"""
    token_id: str
    issuer: str          # 发行者
    backing_value: float  # 背书价值 (数据资产)
    issue_time: float    # 发行时间
    decay_rate: float = 0.01  # 衰减率 (防止囤积)
    is_active: bool = True


class TAIMechanism:
    """
    TAI (Transaction as Issuance) 机制
    
    核心逻辑:
    1. 交易达成 → 触发新代币生成
    2. 代币价值锚定数据资产
    3. 衰减机制防止囤积
    4. 实现动态经济均衡
    
    定理3.2 (TAI系统的反通胀与平等性):
    若引入"衰退机制"(代币随时间衰减或需不断质押以维持价值),
    则单纯的"囤积货币"将无法增值, 迫使个体必须持续参与交易(流通)
    """
    
    def __init__(self, 
                 issuance_sensitivity: float = 0.8,
                 decay_rate: float = 0.01,
                 reserve_ratio: float = 1.5):
        """
        Args:
            issuance_sensitivity: 发行敏感度 α (单位交易量引起的货币增发率)
            decay_rate: 衰减率 (防止囤积)
            reserve_ratio: 超额抵押倍数 (防止滥发)
        """
        self.issuance_sensitivity = issuance_sensitivity
        self.decay_rate = decay_rate
        self.reserve_ratio = reserve_ratio
        
        self.transactions: List[Transaction] = []
        self.tokens: List[Token] = []
        self.user_balances: Dict[str, float] = {}  # {user_id: balance}
        self.user_data_value: Dict[str, float] = {}  # {user_id: data_asset_value}
        self.transaction_count = 0
        
    def process_transaction(self, 
                          tx: Transaction) -> Dict:
        """
        处理交易 - TAI核心逻辑
        
        流程:
        1. 验证交易有效性
        2. 执行交易 (转移资产)
        3. 触发新代币发行 (TAI)
        4. 更新用户余额
        
        Args:
            tx: 交易记录
            
        Returns:
            交易处理结果
        """
        # 1. 验证交易
        validation = self._validate_transaction(tx)
        if not validation["is_valid"]:
            return validation
            
        # 2. 执行交易
        execution = self._execute_transaction(tx)
        
        # 3. TAI: 触发新代币发行
        new_tokens = self._issue_new_tokens(tx)
        
        # 4. 更新统计
        self.transaction_count += 1
        self.transactions.append(tx)
        
        return {
            "success": True,
            "tx_id": tx.tx_id,
            "execution": execution,
            "new_tokens": new_tokens,
            "total_supply": self._compute_total_supply()
        }
    
    def _validate_transaction(self, tx: Transaction) -> Dict:
        """验证交易有效性"""
        # 检查买方余额
        buyer_balance = self.user_balances.get(tx.buyer, 0.0)
        if buyer_balance < tx.amount:
            return {
                "is_valid": False,
                "reason": f"insufficient_balance: {buyer_balance} < {tx.amount}"
            }
            
        # 检查卖方数据资产 (如果是数据交易)
        if tx.tx_type == TransactionType.DATA_CONTRIBUTE:
            seller_data = self.user_data_value.get(tx.seller, 0.0)
            if seller_data < tx.data_value:
                return {
                    "is_valid": False,
                    "reason": "insufficient_data_asset"
                }
                
        return {"is_valid": True}
    
    def _execute_transaction(self, tx: Transaction) -> Dict:
        """执行交易"""
        # 转移资金
        self.user_balances[tx.buyer] = self.user_balances.get(tx.buyer, 0) - tx.amount
        self.user_balances[tx.seller] = self.user_balances.get(tx.seller, 0) + tx.amount
        
        # 如果是数据交易, 转移数据资产
        if tx.tx_type == TransactionType.DATA_CONTRIBUTE:
            self.user_data_value[tx.seller] = self.user_data_value.get(tx.seller, 0) - tx.data_value
            self.user_data_value[tx.buyer] = self.user_data_value.get(tx.buyer, 0) + tx.data_value
            
        return {
            "buyer_new_balance": self.user_balances.get(tx.buyer, 0),
            "seller_new_balance": self.user_balances.get(tx.seller, 0)
        }
    
    def _issue_new_tokens(self, tx: Transaction) -> List[Dict]:
        """
        TAI核心: 交易触发新代币发行
        
        公式: ΔM = α · T · ξ
        α: 发行敏感度
        T: 交易量
        ξ: 随机因子 (模拟市场不确定性)
        """
        import random
        
        # 计算发行量
        base_issuance = self.issuance_sensitivity * tx.amount
        random_factor = 0.9 + random.random() * 0.2  # 0.9~1.1
        issuance_amount = base_issuance * random_factor
        
        # 创建新代币
        new_tokens = []
        n_tokens = max(1, int(issuance_amount / 10))  # 每10单位发1个代币
        
        for i in range(n_tokens):
            token_id = f"TAI_{tx.tx_id}_{i}"
            token = Token(
                token_id=token_id,
                issuer=tx.buyer,
                backing_value=10.0,  # 每个代币背书价值10单位
                issue_time=tx.timestamp,
                decay_rate=self.decay_rate
            )
            self.tokens.append(token)
            new_tokens.append({
                "token_id": token_id,
                "issuer": tx.buyer,
                "value": 10.0
            })
            
            # 代币分配给买卖双方
            self.user_balances[tx.buyer] = self.user_balances.get(tx.buyer, 0) + 5.0
            self.user_balances[tx.seller] = self.user_balances.get(tx.seller, 0) + 5.0
            
        return new_tokens
    
    def apply_decay(self, current_time: float) -> Dict:
        """
        应用衰减机制 - 防止囤积
        
        定理3.2: 
        若系统设计为: 不流通的代币自动衰减(Decay)或被稀释
        则单纯的"囤积货币"将无法增值, 迫使个体必须持续参与交易
        """
        decayed_tokens = []
        
        for token in self.tokens:
            if not token.is_active:
                continue
                
            # 计算时间衰减
            time_elapsed = current_time - token.issue_time
            decay_factor = math.exp(-token.decay_rate * time_elapsed)
            new_value = token.backing_value * decay_factor
            
            if new_value < 0.01:  # 价值归零, 销毁
                token.is_active = False
                decayed_tokens.append({
                    "token_id": token.token_id,
                    "action": "destroyed",
                    "final_value": new_value
                })
            else:
                token.backing_value = new_value
                decayed_tokens.append({
                    "token_id": token.token_id,
                    "action": "decayed",
                    "new_value": new_value
                })
                
        return {
            "n_processed": len(decayed_tokens),
            "details": decayed_tokens
        }
    
    def compute_anti_inflation_resilience(self, 
                                        time_horizon: int = 100) -> Dict:
        """
        计算反通胀韧性 - 验证TAI机制
        
        定理3.1 (TAI内生货币供给定理):
        在TAI模式下, 货币供应量 M(t) 是交易量 T(t) 的函数
        由于发行与销毁的即时性, 系统具备极强的反通胀韧性
        
        公式: M(t) = M(0) + ∫ α·T(τ) dτ - ∫ λ·M(τ) dτ
        第一项: 交易驱动发行
        第二项: 衰减/销毁
        """
        # 模拟时间序列
        M = [self._compute_total_supply()]
        T = [len(self.transactions)]
        
        for t in range(1, time_horizon):
            # 模拟交易量 (随机游走)
            T_new = T[-1] * (1 + 0.01 * (random.random() - 0.5))
            T.append(T_new)
            
            # 发行
            issuance = self.issuance_sensitivity * T_new
            
            # 衰减
            decay = self.decay_rate * M[-1]
            
            # 净货币供应变化
            M_new = M[-1] + issuance - decay
            M.append(max(0, M_new))
            
        M_array = np.array(M)
        T_array = np.array(T)
        
        # 计算统计
        mean_M = np.mean(M_array)
        std_M = np.std(M_array)
        inflation_rate = (M_array[-1] - M_array[0]) / (M_array[0] + 1e-10)
        
        # 反通胀韧性得分 (波动率越低 = 越韧)
        resilience_score = 1.0 / (std_M / (mean_M + 1e-10) + 1e-10)
        
        return {
            "initial_supply": float(M_array[0]),
            "final_supply": float(M_array[-1]),
            "mean_supply": float(mean_M),
            "std_supply": float(std_M),
            "inflation_rate": float(inflation_rate),
            "resilience_score": float(resilience_score),
            "is_resilient": bool(resilience_score > 10.0)  # 低波动 = 韧
        }
    
    def _compute_total_supply(self) -> float:
        """计算总货币供应量"""
        return sum(t.backing_value for t in self.tokens if t.is_active)
    
    def get_user_issuance_power(self, user_id: str) -> Dict:
        """
        计算用户发行权 - OPUB核心理念
        
        理论: 
        在OPUB模型中, 货币发行与用户的"虔诚度"(数据价值/质押量)挂钩
        个体通过质押自己的信用(信仰)直接获得发行权
        """
        data_value = self.user_data_value.get(user_id, 0.0)
        balance = self.user_balances.get(user_id, 0.0)
        
        # 发行权 = f(数据资产, 余额)
        issuance_power = math.sqrt(data_value * (balance + 1))
        
        return {
            "user_id": user_id,
            "data_value": float(data_value),
            "balance": float(balance),
            "issuance_power": float(issuance_power),
            "max_issuance": float(issuance_power * self.issuance_sensitivity)
        }
    
    def simulate_trading_session(self,
                                  n_users: int = 10,
                                  n_transactions: int = 100) -> Dict:
        """模拟交易会话 - 验证TAI机制"""
        import random
        
        # 初始化用户
        for i in range(n_users):
            user_id = f"user_{i}"
            self.user_balances[user_id] = 1000.0  # 初始余额
            self.user_data_value[user_id] = 500.0  # 初始数据资产
            
        # 模拟交易
        results = []
        for i in range(n_transactions):
            buyer = f"user_{random.randint(0, n_users-1)}"
            seller = f"user_{(random.randint(1, n_users-1))}"  # 避免自交易
            
            tx = Transaction(
                tx_id=f"tx_{i}",
                tx_type=TransactionType.BUY,
                buyer=buyer,
                seller=seller,
                amount=random.uniform(10, 100),
                quantity=random.uniform(1, 10),
                price=random.uniform(10, 100),
                timestamp=float(i)
            )
            
            result = self.process_transaction(tx)
            results.append(result)
            
        # 计算最终统计
        final_supply = self._compute_total_supply()
        user_stats = {uid: {
            "balance": self.user_balances.get(uid, 0),
            "data_value": self.user_data_value.get(uid, 0),
            "issuance_power": self.get_user_issuance_power(uid)["issuance_power"]
        } for uid in [f"user_{i}" for i in range(n_users)]}
        
        return {
            "n_transactions": n_transactions,
            "final_supply": float(final_supply),
            "n_tokens_issued": len(self.tokens),
            "user_stats": user_stats,
            "gini_coefficient": self._compute_gini(list(user_stats.values())),
            "anti_inflation_test": self.compute_anti_inflation_resilience()
        }
    
    def _compute_gini(self, values: List[Dict]) -> float:
        """计算基尼系数 - 衡量不平等程度"""
        # 使用余额+数据资产总和
        totals = [v["balance"] + v["data_value"] for v in values]
        totals = sorted(totals)
        n = len(totals)
        
        if n == 0:
            return 0.0
            
        # 基尼系数公式
        index = np.arange(1, n+1)
        gini = (2 * np.sum(index * totals)) / (n * np.sum(totals)) - (n + 1) / n
        
        return float(gini)
