"""
Jitter模型模块 (Jitter Model)
基于"一现象，三视界"复合体理学诠释法

Jitter定义: 数字信号每一次"跳变"(0→1 或 1→0)都应该在某个"理想时刻"发生
但现实里会早一点或晚一点, 这个到点不准的时间误差就叫Jitter

物理学视角: 量子涨落、光速延迟、时钟漂移
金融学视角: 订单未能在理想时刻成交, 导致滑点
"""

import numpy as np
from typing import Dict, List, Tuple, Optional, Callable
from dataclasses import dataclass
import scipy.stats as stats
from .consensus_field import ConsensusField, MarketMesoState


@dataclass
class JitterConfig:
    """Jitter配置参数"""
    mean_jitter: float = 0.001      # 平均Jitter (秒)
    jitter_variance: float = 0.0001  # Jitter方差
    distribution: str = "normal"     # 分布类型: "normal", "laplace", "cauchy"(重尾)
    correlation_time: float = 0.1   # 相关性时间
    noise_intensity: float = 0.01   # 噪声强度η


class JitterModel:
    """
    Jitter模型 - 时间抖动与共识场耦合
    
    理论核心:
    - 物理学: Jitter是时间晶体的非理想振荡、真空涨落对时钟同步的干扰
    - 金融学: Jitter对应"共识凝聚的延迟"
    - 滑点 S = ∇Φ · v_jitter · Δt + η(t)
    
    分布特性:
    - 正常市场: 高斯分布 (轻尾)
    - 危机市场: 拉普拉斯分布/柯西分布 (重尾, 黑天鹅)
    """
    
    def __init__(self, config: Optional[JitterConfig] = None):
        self.config = config or JitterConfig()
        self.jitter_history = []   # Jitter历史记录
        self.slippage_history = []  # 滑点历史记录
        self.market_state = "normal"  # 市场状态: "normal", "crisis"
        
    def generate_jitter(self, n_samples: int = 1) -> np.ndarray:
        """
        生成Jitter样本
        
        根据市场状态选择不同分布:
        - 正常: 高斯分布 (N(μ, σ²))
        - 危机: 拉普拉斯分布/柯西分布 (重尾)
        """
        dist = self.config.distribution
        mu = self.config.mean_jitter
        sigma = np.sqrt(self.config.jitter_variance)
        
        if self.market_state == "crisis":
            # 危机时使用拉普拉斯分布 (重尾)
            samples = np.random.laplace(loc=mu, scale=sigma/np.sqrt(2), size=n_samples)
        elif dist == "cauchy":
            # 柯西分布 (极端重尾, 模拟闪崩)
            samples = stats.cauchy.rvs(loc=mu, scale=sigma, size=n_samples)
        else:
            # 默认高斯分布
            samples = np.random.normal(loc=mu, scale=sigma, size=n_samples)
            
        self.jitter_history.extend(samples.tolist())
        return samples if n_samples > 1 else np.array([samples[0]])
    
    def compute_slippage(self, 
                        consensus_gradient: np.ndarray,
                        expected_price: float,
                        actual_price: float,
                        noise: float = None) -> Dict:
        """
        计算滑点 - 共识场梯度与Jitter的耦合产物
        
        理论公式:
        S = |∇Φ · v_jitter · Δt| + η(t)
        
        Args:
            consensus_gradient: 共识场梯度 ∇Φ
            expected_price: 预期成交价
            actual_price: 实际成交价
            noise: 噪声项 η(t)
            
        Returns:
            包含滑点详情的字典
        """
        # 生成Jitter
        jitter = self.generate_jitter(1)[0]
        
        # 噪声项
        if noise is None:
            noise = self.config.noise_intensity * np.random.randn()
            
        # 共识场梯度幅度
        gradient_mag = np.abs(consensus_gradient).mean() if len(consensus_gradient) > 0 else 0.0
        
        # Jitter导致的滑点分量
        jitter_slippage = gradient_mag * abs(jitter) * 0.01  # 时间误差转价格误差
        
        # 实际滑点
        actual_slippage = abs(actual_price - expected_price)
        
        # 总滑点 (理论值)
        theoretical_slippage = jitter_slippage + noise
        
        result = {
            "expected_price": float(expected_price),
            "actual_price": float(actual_price),
            "actual_slippage": float(actual_slippage),
            "jitter": float(jitter),
            "jitter_slippage": float(jitter_slippage),
            "noise": float(noise),
            "theoretical_slippage": float(theoretical_slippage),
            "gradient_magnitude": float(gradient_mag)
        }
        
        self.slippage_history.append(result)
        return result
    
    def detect_market_regime(self, consensus_field: ConsensusField) -> str:
        """
        检测市场状态 - 用于切换Jitter分布
        
        理论: 
        - 正常态: LOB深度熵高, 分布均匀 → 高斯Jitter
        - 危机态: LOB深度熵骤降, 奇点形成 → 重尾Jitter
        """
        is_singularity, entropy = consensus_field.detect_singularity()
        
        if is_singularity or entropy < 2.0:
            self.market_state = "crisis"
            self.config.distribution = "laplace"  # 切换到重尾分布
        else:
            self.market_state = "normal"
            self.config.distribution = "normal"
            
        return self.market_state
    
    def estimate_slippage_distribution(self, 
                                    lob_data: MarketMesoState,
                                    n_simulations: int = 10000) -> Dict:
        """
        预估滑点分布 - 用于FPGA前置滤波
        
        理论: 基于历史高频数据, 建立 ⟨S⟩ 关于 ∇Φ 和 Jitter方差 的概率分布
        
        Args:
            lob_data: LOB数据
            n_simulations: 模拟次数
            
        Returns:
            滑点分布统计特征
        """
        # 计算共识场梯度
        gradient = np.gradient(lob_data.lob_depth.values()) if lob_data.lob_depth else np.array([0])
        gradient_mag = np.abs(gradient).mean()
        
        # 模拟Jitter
        jitters = self.generate_jitter(n_simulations)
        
        # 模拟滑点分布
        slippages = gradient_mag * np.abs(jitters) * 0.01 + self.config.noise_intensity * np.random.randn(n_simulations)
        
        result = {
            "mean_slippage": float(np.mean(slippages)),
            "std_slippage": float(np.std(slippages)),
            "max_slippage": float(np.max(slippages)),
            "VaR_95": float(np.percentile(slippages, 95)),  # 风险价值
            "CVaR_95": float(np.mean(slippages[slippages >= np.percentile(slippages, 95)])),  # 条件风险价值
            "gradient_magnitude": float(gradient_mag),
            "market_state": self.market_state
        }
        
        return result
    
    def compute_energy_dissipation(self, 
                                 hft_slippage: np.ndarray,
                                 retail_loss: np.ndarray) -> Dict:
        """
        计算能耗守恒 - 高频交易隐性损失
        
        定理1: 在封闭市场系统中, 高频交易产生的滑点总能耗 
        E_total = ∫ S dt 与散户的隐性损失成正比
        
        理论: HFT获利 = 对手盘滑点损失
        """
        # HFT滑点能耗
        hft_energy = np.sum(np.abs(hft_slippage))
        
        # 散户隐性损失
        retail_energy = np.sum(np.abs(retail_loss))
        
        # 比例验证
        ratio = hft_energy / (retail_energy + 1e-10)
        
        result = {
            "hft_energy_dissipation": float(hft_energy),
            "retail_hidden_loss": float(retail_energy),
            "energy_ratio": float(ratio),
            "theorem_verified": bool(abs(ratio - 1.0) < 0.2)  # 定理验证
        }
        
        return result
    
    def fit_heavy_tailed_distribution(self, 
                                   jitter_data: Optional[np.ndarray] = None) -> Dict:
        """
        拟合重尾分布 - 验证Jitter的普适性
        
        预言1: 在HFT与量子电路中, Jitter引起的误差分布
        服从相同的重尾分布 (Heavy-tailed)
        """
        if jitter_data is None:
            jitter_data = np.array(self.jitter_history[-1000:])  # 使用最近1000个样本
            
        if len(jitter_data) < 10:
            return {"error": "insufficient_data"}
            
        # 拟合多种分布, 选择最佳拟合
        distributions = {
            "normal": lambda x: stats.norm.pdf(x, loc=np.mean(x), scale=np.std(x)),
            "laplace": lambda x: stats.laplace.pdf(x, loc=np.mean(x), scale=stats.iqr(x)/1.349),
            "cauchy": lambda x: stats.cauchy.pdf(x, loc=np.median(x), scale=stats.iqr(x)/2)
        }
        
        best_fit = None
        best_aic = np.inf
        
        results = {}
        for name, _ in distributions.items():
            try:
                if name == "normal":
                    params = stats.norm.fit(jitter_data)
                    log_lik = np.sum(stats.norm.logpdf(jitter_data, *params))
                    k = 2  # 参数个数
                elif name == "laplace":
                    params = stats.laplace.fit(jitter_data)
                    log_lik = np.sum(stats.laplace.logpdf(jitter_data, *params))
                    k = 2
                else:  # cauchy
                    params = stats.cauchy.fit(jitter_data)
                    log_lik = np.sum(stats.cauchy.logpdf(jitter_data, *params))
                    k = 2
                    
                aic = 2 * k - 2 * log_lik
                results[name] = {"AIC": aic, "params": params}
                
                if aic < best_aic:
                    best_aic = aic
                    best_fit = name
            except Exception as e:
                results[name] = {"error": str(e)}
                
        results["best_fit"] = best_fit
        results["is_heavy_tailed"] = best_fit in ["laplace", "cauchy"]
        
        return results
