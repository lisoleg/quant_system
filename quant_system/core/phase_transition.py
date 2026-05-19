"""
相变检测模块 (Phase Transition Detection)
基于139天命矩阵与特斯拉369振动模态理论

理论核心:
- 139: 相变常数, 秩序(137)-混沌(139)的临界边界
- 369: 振动模态, 触发(3)-共振(6)-归整(9)的能量组织逻辑
- 数字根模9不变性: dr(n) = 1 + ((n-1) mod 9)
- 139天命矩阵: 历史自相似性, 139天/1399天周期聚类
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Optional, Callable
from dataclasses import dataclass
import math


@dataclass
class PhaseTransitionConfig:
    """相变检测配置"""
    window_139: int = 139              # 139天窗口
    window_1399: int = 1399            # 1399天窗口 (~3.8年)
    vibration_modalities: List[int] = None  # 369模态
    digital_root_filter: bool = True     # 数字根过滤
    fibonacci_clustering: bool = True   # 斐波那契聚类
    
    def __post_init__(self):
        if self.vibration_modalities is None:
            self.vibration_modalities = [3, 6, 9]


class PhaseTransitionDetector:
    """
    139/369相变检测与预警系统
    
    理论公式:
    - 139阈值: |∇Φ| → ∞ 或 χ → ∞ (磁化率发散)
    - 369模态: 3(触发) → 6(共振) → 9(归整)
    - 数字根: dr(n) = n mod 9 (当n mod 9 = 0时取9)
    - Landau自由能: F(φ) = aφ² + bφ⁴ + cφ⁶
    """
    
    def __init__(self, config: Optional[PhaseTransitionConfig] = None):
        self.config = config or PhaseTransitionConfig()
        self.price_history = []
        self.volume_history = []
        self.volatility_history = []
        self.phase_history = []  # 相变历史记录
        
    def compute_digital_root(self, n: int) -> int:
        """
        计算数字根 (Digital Root)
        
        定理(数字根9不变性): 
        dr(n) = 1 + ((n-1) mod 9)
        当 n mod 9 = 0 时, dr(n) = 9
        """
        if n == 0:
            return 0
        return 1 + (n - 1) % 9
    
    def digital_root_filter(self, data: np.ndarray) -> np.ndarray:
        """
        数字根过滤 - 369模态筛选
        
        应用: 
        - 价格数字根 = 3/6/9 时标记关注
        - K线数字根 = 3/6/9 时标记变盘
        """
        if not self.config.digital_root_filter:
            return np.ones_like(data, dtype=bool)
            
        mask = np.zeros(len(data), dtype=bool)
        for i, val in enumerate(data):
            dr = self.compute_digital_root(int(abs(val) * 100))  # 放大100倍取整
            if dr in self.config.vibration_modalities:
                mask[i] = True
                
        return mask
    
    def detect_139_window(self, 
                          price_data: np.ndarray,
                          timestamp_data: Optional[np.ndarray] = None) -> Dict:
        """
        139窗口检测 - 相变阈值操作化定义
        
        定义(139敏感窗口): 对参考拐点 t0, 若区间 [t0, t0+139] 内:
        - 价格转折次数、波动率峰值、事件密度显著高于随机窗口
        - 判定为139相变窗口
        
        Args:
            price_data: 价格序列
            timestamp_data: 时间戳序列(可选)
            
        Returns:
            139窗口检测结果
        """
        if len(price_data) < self.config.window_139:
            return {"is_139_window": False, "confidence": 0.0}
            
        results = []
        n = len(price_data)
        
        for i in range(n - self.config.window_139):
            window = price_data[i:i + self.config.window_139]
            
            # 计算波动率峰值
            returns = np.diff(window) / (window[:-1] + 1e-10)
            volatility = np.std(returns)
            
            # 计算价格转折次数
            trends = np.sign(np.diff(window))
            turning_points = np.sum(np.abs(np.diff(trends)) > 0)
            
            # 数字根过滤
            if self.config.digital_root_filter:
                dr_mask = self.digital_root_filter(window)
                event_density = dr_mask.sum() / len(window)
            else:
                event_density = turning_points / (len(window) + 1)
                
            results.append({
                "start_idx": i,
                "volatility": float(volatility),
                "turning_points": int(turning_points),
                "event_density": float(event_density)
            })
            
        # 识别显著窗口 (波动率/事件密度 > 均值 + 1.39*标准差)
        vol_array = np.array([r["volatility"] for r in results])
        density_array = np.array([r["event_density"] for r in results])
        
        vol_threshold = np.mean(vol_array) + 1.39 * np.std(vol_array)
        density_threshold = np.mean(density_array) + 1.39 * np.std(density_array)
        
        significant_windows = []
        for r in results:
            if r["volatility"] > vol_threshold or r["event_density"] > density_threshold:
                significant_windows.append(r)
                
        is_139_window = len(significant_windows) > 0
        confidence = min(1.0, len(significant_windows) / max(1, len(results)) * 10)
        
        return {
            "is_139_window": bool(is_139_window),
            "confidence": float(confidence),
            "n_significant_windows": len(significant_windows),
            "vol_threshold": float(vol_threshold),
            "density_threshold": float(density_threshold)
        }
    
    def analyze_369_modality(self, 
                           price_data: np.ndarray,
                           window: int = 20) -> Dict:
        """
        369振动模态分析
        
        模态定义:
        - 3(触发): 启动回路, 迭代初态
        - 6(共振): 谐波叠加与平衡放大
        - 9(归整): 模9不变性, 周期闭合与显化边界
        
        Args:
            price_data: 价格序列
            window: 分析窗口
            
        Returns:
            369模态分析结果
        """
        if len(price_data) < window:
            return {"modality": None, "confidence": 0.0}
            
        recent = price_data[-window:]
        
        # 计算数字根序列
        digital_roots = [self.compute_digital_root(int(abs(p) * 100)) for p in recent]
        
        # 检测3节点 (触发)
        trigger_3 = digital_roots[-1] == 3 or digital_roots[-1] == 6 or digital_roots[-1] == 9
        
        # 检测6节点 (共振放大)
        resonance_6 = False
        if len(digital_roots) >= 2:
            # 检查是否出现连续相同或谐波关系
            diffs = np.diff(digital_roots)
            resonance_6 = np.sum(np.abs(diffs) == 3) >= 2  # 3的倍数关系
            
        # 检测9节点 (饱和转折)
        saturation_9 = digital_roots[-1] == 9
        
        # 模态判定
        if saturation_9:
            modality = "saturation"  # 9节点
            confidence = 0.9
        elif resonance_6:
            modality = "resonance"   # 6节点
            confidence = 0.7
        elif trigger_3:
            modality = "trigger"      # 3节点
            confidence = 0.5
        else:
            modality = "normal"
            confidence = 0.3
            
        return {
            "modality": modality,
            "confidence": float(confidence),
            "digital_roots": digital_roots,
            "trigger_3": bool(trigger_3),
            "resonance_6": bool(resonance_6),
            "saturation_9": bool(saturation_9)
        }
    
    def compute_1399Self_similarity(self, 
                                 price_data: np.ndarray,
                                 window1: int = 139,
                                 window2: int = 1399) -> Dict:
        """
        139/1399自相似性检测
        
        理论: 139结构在多尺度上自相似
        - 139天周期 (~半年)
        - 1399天周期 (~3.8年)
        - 与斐波那契144天、89天形成"时间集群"
        
        Args:
            price_data: 价格序列
            window1: 短周期 (139天)
            window2: 长周期 (1399天)
            
        Returns:
            自相似性检测结果
        """
        if len(price_data) < window2:
            return {"self_similarity_score": 0.0, "is_similar": False}
            
        # 提取两个窗口的数据
        short_window = price_data[-window1:]
        long_window = price_data[-window2:]
        
        # 计算统计特征
        short_stats = {
            "mean": np.mean(short_window),
            "std": np.std(short_window),
            "skew": self._compute_skewness(short_window),
            "kurtosis": self._compute_kurtosis(short_window)
        }
        
        # 长周期内的139天子段分析
        n_subwindows = len(long_window) // window1
        subwindow_stats = []
        for i in range(n_subwindows):
            sub = long_window[i*window1:(i+1)*window1]
            subwindow_stats.append({
                "mean": np.mean(sub),
                "std": np.std(sub),
                "skew": self._compute_skewness(sub),
                "kurtosis": self._compute_kurtosis(sub)
            })
            
        # 计算自相似分数 (特征相似度)
        if len(subwindow_stats) > 0:
            similarities = []
            for stat in subwindow_stats:
                sim = 0.0
                for key in ["mean", "std", "skew", "kurtosis"]:
                    v1 = short_stats[key]
                    v2 = stat[key]
                    # 归一化相似度
                    denom = max(abs(v1), abs(v2), 1e-10)
                    sim += 1.0 - min(1.0, abs(v1 - v2) / denom)
                similarities.append(sim / 4.0)
                
            self_similarity_score = np.mean(similarities)
        else:
            self_similarity_score = 0.0
            
        is_similar = self_similarity_score > 0.7
        
        return {
            "self_similarity_score": float(self_similarity_score),
            "is_similar": bool(is_similar),
            "short_window_stats": short_stats,
            "n_subwindows": n_subwindows
        }
    
    def _compute_skewness(self, data: np.ndarray) -> float:
        """计算偏度"""
        if len(data) < 3:
            return 0.0
        m3 = np.mean((data - np.mean(data)) ** 3)
        m2 = np.mean((data - np.mean(data)) ** 2)
        return m3 / (m2 ** 1.5 + 1e-10)
    
    def _compute_kurtosis(self, data: np.ndarray) -> float:
        """计算峰度"""
        if len(data) < 4:
            return 0.0
        m4 = np.mean((data - np.mean(data)) ** 4)
        m2 = np.mean((data - np.mean(data)) ** 2)
        return m4 / (m2 ** 2 + 1e-10) - 3.0  # excess kurtosis
    
    def predict_phase_transition(self, 
                                price_data: np.ndarray,
                                volume_data: Optional[np.ndarray] = None) -> Dict:
        """
        预测拓扑相变 - 综合139/369分析
        
        理论: 在相变点附近, 恢复时间 τ → ∞, 敏感度 χ → ∞
        
        Returns:
            相变预测结果
        """
        if len(price_data) < 50:
            return {"phase_transition_imminent": False, "confidence": 0.0}
            
        # 139窗口检测
        result_139 = self.detect_139_window(price_data)
        
        # 369模态分析
        result_369 = self.analyze_369_modality(price_data)
        
        # 自相似性检测
        result_self_sim = self.compute_1399Self_similarity(price_data)
        
        # 计算波动率凝聚 (volatility clustering)
        returns = np.diff(price_data) / (price_data[:-1] + 1e-10)
        volatility = pd.Series(returns).rolling(window=20).std().fillna(0).values
        volatility_cluster = np.mean(volatility[-20:] / (np.mean(volatility) + 1e-10))
        
        # 综合判断
        phase_transition_score = 0.0
        if result_139["is_139_window"]:
            phase_transition_score += 0.4
        if result_369["modality"] in ["resonance", "saturation"]:
            phase_transition_score += 0.3
        if result_self_sim["is_similar"]:
            phase_transition_score += 0.2
        if volatility_cluster > 1.39:
            phase_transition_score += 0.1
            
        phase_transition_imminent = phase_transition_score > 0.5
        confidence = phase_transition_score
        
        return {
            "phase_transition_imminent": bool(phase_transition_imminent),
            "confidence": float(confidence),
            "139_analysis": result_139,
            "369_analysis": result_369,
            "self_similarity": result_self_sim,
            "volatility_cluster": float(volatility_cluster)
        }
    
    def generate_trading_signal(self, 
                                price_data: np.ndarray,
                                position: str = "flat") -> Dict:
        """
        生成交易信号 - 基于139/369框架
        
        信号规则:
        - 3节点: 触发条件, 标记新周期启动 → 考虑建仓
        - 6节点: 共振放大, 风险/机会加速 → 持有/加仓
        - 9节点: 饱和转折, 对应BL_c显化边界 → 考虑平仓
        
        Args:
            price_data: 价格序列
            position: 当前仓位 ("long", "short", "flat")
            
        Returns:
            交易信号
        """
        result_369 = self.analyze_369_modality(price_data)
        phase_pred = self.predict_phase_transition(price_data)
        
        signal = "hold"
        reason = ""
        
        if result_369["modality"] == "trigger" and position == "flat":
            signal = "buy"
            reason = "3节点触发: 新周期启动信号"
        elif result_369["modality"] == "resonance" and position == "long":
            signal = "hold"
            reason = "6节点共振: 趋势延续, 持有"
        elif result_369["modality"] == "saturation":
            signal = "sell"
            reason = "9节点归整: 周期闭合, 转折信号"
        elif phase_pred["phase_transition_imminent"]:
            signal = "close"
            reason = f"139相变预警 (置信度: {phase_pred['confidence']:.2f})"
            
        return {
            "signal": signal,
            "reason": reason,
            "confidence": result_369["confidence"],
            "modality": result_369["modality"],
            "phase_transition_imminent": phase_pred["phase_transition_imminent"]
        }
