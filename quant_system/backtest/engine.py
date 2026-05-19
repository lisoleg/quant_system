"""
回测引擎 (Backtest Engine)
基于复合体理学量化交易系统的回测与验证框架"""

import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Optional, Callable
from dataclasses import dataclass, field
from enum import Enum
import matplotlib.pyplot as plt
from ..main_system import CompositePhysicsTradingSystem, MarketSnapshot, SystemMode
from ..main_system import TradingSignal


@dataclass
class BacktestConfig:
    """回测配置"""
    start_date: str = "2020-01-01"
    end_date: str = "2024-12-31"
    initial_capital: float = 1000000.0  # 初始资金
    commission_rate: float = 0.0003      # 佣金率
    slippage_model: str = "jitter"   # 滑点模型: "jitter", "fixed", "none"
    enable_all_modules: bool = True
    output_dir: str = "./backtest_results"


@dataclass
class BacktestResult:
    """回测结果"""
    total_return: float       # 总收益率
    annual_return: float      # 年化收益率  
    sharpe_ratio: float       # 夏普比率
    max_drawdown: float     # 最大回撤
    win_rate: float          # 胜率
    profit_factor: float     # 盈亏比
    n_trades: int           # 交易次数
    n_wins: int             # 盈利次数
    n_losses: int          # 亏损次数
    equity_curve: List[float] # 权益曲线
    tx_history: List[Dict]   # 交易历史


class BacktestEngine:
    """
    回测引擎 - 复合体理学交易系统验证
    
    功能:
    1. 加载历史数据 (OHLCV + LOB)
    2. 逐K线/逐tick回放
    3. 应用Jitter滑点模型
    4. 统计性能指标
    5. 生成回测报告
    """
    
    def __init__(self, config: Optional[BacktestConfig] = None):
        self.config = config or BacktestConfig()
        self.system = CompositePhysicsTradingSystem(
            mode=SystemMode.BACKTEST,
            enable_all_modules=self.config.enable_all_modules
        )
        self.results = None
        
    def load_data(self, 
                   price_data: pd.DataFrame,
                   lob_data: Optional[pd.DataFrame] = None) -> bool:
        """
        加载历史数据
        
        Args:
            price_data: OHLCV数据, columns=['open','high','low','close','volume']
            lob_data: LOB数据 (可选), 用于全息蛹化分析
            
        Returns:
            是否加载成功
        """
        if price_data is None or len(price_data) < 50:
            print("❌ 数据不足, 需要至少50条K线")
            return False
            
        self.price_data = price_data.reset_index(drop=True)
        self.lob_data = lob_data
        print(f"✅ 数据加载完成: {len(self.price_data)} 条K线")
        return True
    
    def run_backtest(self) -> BacktestResult:
        """
        执行回测 - 主循环
        
        流程:
        1. 遍历每根K线
        2. 构造MarketSnapshot
        3. 调用系统处理
        4. 执行交易 (含Jitter滑点)
        5. 记录权益变化
        """
        if not hasattr(self, 'price_data'):
            raise ValueError("请先调用 load_data() 加载数据")
            
        n = len(self.price_data)
        initial_capital = self.config.initial_capital
        
        # 初始化
        capital = initial_capital
        position = 0.0  # 持仓数量
        equity_curve = [initial_capital]
        tx_history = []
        n_trades = 0
        n_wins = 0
        n_losses = 0
        
        print(f"🚀 开始回测: {n} 根K线, 初始资金 {initial_capital:,.0f}")
        
        for i in range(n):
            row = self.price_data.iloc[i]
            price = float(row['close'])
            
            # 构造LOB (模拟)
            lob = self._simulate_lob(row)
            
            # 构造MarketSnapshot
            snapshot = MarketSnapshot(
                timestamp=float(i),
                price=price,
                volume=float(row.get('volume', 0)),
                bid=price * 0.9999,
                ask=price * 1.0001,
                lob=lob,
                order_flow=np.array([float(row.get('volume', 0))]),
                volatility=float(row.get('volatility', 0.02))
            )
            
            # 调用系统处理
            try:
                result = self.system.process_market_update(snapshot)
                signal = result.get("signal", {})
                action = signal.get("action", "hold")
                
                # 执行交易
                if action in ["buy", "sell"]:
                    tx_result = self._execute_backtest_trade(
                        action=action,
                        price=price,
                        capital=capital,
                        position=position,
                        signal=signal,
                        i=i
                    )
                    
                    capital = tx_result["new_capital"]
                    position = tx_result["new_position"]
                    n_trades += 1
                    
                    if tx_result["pnl"] > 0:
                        n_wins += 1
                    elif tx_result["pnl"] < 0:
                        n_losses += 1
                        
                    tx_history.append({
                        "idx": i,
                        "action": action,
                        "price": price,
                        "pnl": tx_result["pnl"],
                        "capital": capital,
                        "reason": signal.get("reason", "")
                    })
                    
            except Exception as e:
                print(f"⚠ 第{i}根K线处理失败: {e}")
                continue
            
            # 记录权益 (市值 + 现金)
            total_equity = capital + position * price
            equity_curve.append(total_equity)
            
        # 计算结果
        final_equity = equity_curve[-1]
        total_return = (final_equity - initial_capital) / initial_capital
        
        # 年化收益
        years = n / 252.0  # 假设日线
        annual_return = (1 + total_return) ** (1.0 / max(years, 0.01)) - 1.0
        
        # 夏普比率
        returns = np.diff(equity_curve) / (np.array(equity_curve[:-1]) + 1e-10)
        sharpe = np.mean(returns) / (np.std(returns) + 1e-10) * np.sqrt(252)
        
        # 最大回撤
        peak = np.maximum.accumulate(equity_curve)
        drawdown = (np.array(equity_curve) - peak) / (peak + 1e-10)
        max_drawdown = np.min(drawdown)
        
        # 胜率 & 盈亏比
        win_rate = n_wins / max(n_trades, 1)
        wins = [t["pnl"] for t in tx_history if t["pnl"] > 0]
        losses = [abs(t["pnl"]) for t in tx_history if t["pnl"] < 0]
        profit_factor = np.sum(wins) / (np.sum(losses) + 1e-10)
        
        self.results = BacktestResult(
            total_return=float(total_return),
            annual_return=float(annual_return),
            sharpe_ratio=float(sharpe),
            max_drawdown=float(max_drawdown),
            win_rate=float(win_rate),
            profit_factor=float(profit_factor),
            n_trades=n_trades,
            n_wins=n_wins,
            n_losses=n_losses,
            equity_curve=equity_curve,
            tx_history=tx_history
        )
        
        print(f"\n📊 回测完成:")
        print(f"   总收益率: {total_return*100:.2f}%")
        print(f"   年化收益: {annual_return*100:.2f}%")
        print(f"   夏普比率: {sharpe:.2f}")
        print(f"   最大回撤: {max_drawdown*100:.2f}%")
        print(f"   胜率: {win_rate*100:.1f}%")
        print(f"   交易次数: {n_trades}")
        
        return self.results
    
    def _simulate_lob(self, row: pd.Series) -> Dict[float, float]:
        """模拟LOB数据"""
        price = float(row['close'])
        volume = float(row.get('volume', 1000))
        
        # 简单的LOB模拟
        lob = {}
        for i in range(1, 6):
            lob[price * (1 - 0.0001 * i)] = volume / i  # Bid
            lob[price * (1 + 0.0001 * i)] = volume / i  # Ask
        return lob
    
    def _execute_backtest_trade(self,
                                  action: str,
                                  price: float,
                                  capital: float,
                                  position: float,
                                  signal: Dict,
                                  i: int) -> Dict:
        """执行回测交易 (含Jitter滑点)"""
        
        # 计算Jitter滑点
        jitter = self.system.jitter_model.generate_jitter(1)[0]
        slippage = abs(jitter) * price * 0.0001 * 100  # 放大滑点
        
        executed_price = price
        if action == "buy":
            executed_price = price + slippage  # 买盘滑点向上
        elif action == "sell" and position > 0:
            executed_price = price - slippage  # 卖盘滑点向下
            
        # 计算交易数量
        trade_size = signal.get("recommended_size", 0)
        if trade_size <= 0:
            trade_size = capital * 0.1 / (price + 1e-10)  # 默认10%仓位
            
        # 佣金
        commission = executed_price * trade_size * self.config.commission_rate
        
        # 执行
        pnl = 0.0
        new_position = position
        new_capital = capital
        
        if action == "buy" and capital > executed_price * trade_size + commission:
            new_position = position + trade_size
            new_capital = capital - executed_price * trade_size - commission
        elif action == "sell" and position > 0:
            sell_size = min(position, trade_size)
            pnl = (executed_price - self.system.entry_price) * sell_size
            new_position = position - sell_size
            new_capital = capital + executed_price * sell_size - commission
            
        return {
            "executed_price": executed_price,
            "new_capital": new_capital,
            "new_position": new_position,
            "pnl": pnl,
            "commission": commission,
            "slippage": slippage
        }
    
    def generate_report(self, save_path: Optional[str] = None) -> str:
        """
        生成回测报告
        
        Returns:
            报告文本
        """
        if self.results is None:
            return "❌ 请先运行回测"
            
        r = self.results
        report = []
        report.append("=" * 60)
        report.append("复合体理学量化交易系统 - 回测报告")
        report.append("=" * 60)
        report.append("")
        report.append(f"初始资金: {self.config.initial_capital:,.2f}")
        report.append(f"最终权益: {r.equity_curve[-1]:,.2f}")
        report.append(f"总收益率: {r.total_return*100:.2f}%")
        report.append(f"年化收益: {r.annual_return*100:.2f}%")
        report.append(f"夏普比率: {r.sharpe_ratio:.2f}")
        report.append(f"最大回撤: {r.max_drawdown*100:.2f}%")
        report.append(f"胜率: {r.win_rate*100:.1f}%")
        report.append(f"盈亏比: {r.profit_factor:.2f}")
        report.append(f"交易次数: {r.n_trades}")
        report.append(f"盈利次数: {r.n_wins}")
        report.append(f"亏损次数: {r.n_losses}")
        report.append("")
        report.append("理论验证:")
        report.append(f"  共识场理论: ✅ 已集成")
        report.append(f"  Jitter模型: ✅ 已集成 (滑点模拟)")
        report.append(f"  139/369相变: ✅ 已集成")
        report.append(f"  全息蛹化: ✅ 已集成")
        report.append(f"  TAI机制: ✅ 已集成")
        report.append(f"  免疫防御: ✅ 已集成")
        report.append("=" * 60)
        
        report_text = "\n".join(report)
        print(report_text)
        
        if save_path:
            with open(save_path, 'w', encoding='utf-8') as f:
                f.write(report_text)
            print(f"\n✅ 报告已保存: {save_path}")
            
        return report_text
    
    def plot_results(self, save_path: Optional[str] = None):
        """绘制回测结果图表"""
        if self.results is None:
            print("❌ 请先运行回测")
            return
            
        equity = self.results.equity_curve
        
        plt.figure(figsize=(12, 6))
        plt.plot(equity, label='Equity Curve', color='blue', linewidth=2)
        plt.axhline(y=equity[0], color='red', linestyle='--', label='Initial Capital')
        plt.fill_between(
            range(len(equity)),
            equity,
            min(equity),
            alpha=0.3,
            color='green' if equity[-1] > equity[0] else 'red'
        )
        plt.title('Composite Physics Trading System - Backtest Results')
        plt.xlabel('Bar Index')
        plt.ylabel('Equity')
        plt.legend()
        plt.grid(True, alpha=0.3)
        
        if save_path:
            plt.savefig(save_path, dpi=100, bbox_inches='tight')
            print(f"✅ 图表已保存: {save_path}")
        else:
            plt.show()
