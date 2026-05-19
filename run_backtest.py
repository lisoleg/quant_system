#!/usr/bin/env python3
import sys
sys.path.insert(0, 'D:/Apps/Python')
sys.path.insert(0, 'C:/Users/1/WorkBuddy/2026-05-10-task-9')
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')

# 生成500根K线数据
dates = pd.date_range('2020-01-01', periods=500, freq='D')
np.random.seed(42)
returns = np.random.normal(0.0005, 0.02, 500)
prices = 100.0 * np.cumprod(1 + returns)
for i in range(500):
    if i % 139 == 0:
        returns[i] += 0.03
prices = 100.0 * np.cumprod(1 + returns)
data = pd.DataFrame({
    'open': prices * (1 + np.random.uniform(-0.005, 0.005, 500)),
    'high': prices * (1 + np.abs(np.random.normal(0, 0.005, 500))),
    'low': prices * (1 - np.abs(np.random.normal(0, 0.005, 500))),
    'close': prices,
    'volume': np.random.randint(1000000, 5000000, 500).astype(float)
}, index=dates)

print("Data loaded")

from quant_system.backtest.engine import BacktestEngine, BacktestConfig

print("Engine imported")

import time; t = time.time()
config = BacktestConfig(initial_capital=1000000.0, commission_rate=0.0003, slippage_model='jitter', enable_all_modules=True)
engine = BacktestEngine(config)
engine.load_data(data)

print("Starting backtest...")
result = engine.run_backtest()

elapsed = time.time()-t
print(f"\nBacktest complete! Time: {elapsed:.2f}s, Trades: {result.n_trades}")
print(f"Total Return: {result.total_return*100:.2f}%, Annualized: {result.annualized_return*100:.2f}%")
print(f"Sharpe: {result.sharpe_ratio:.4f}, Max Drawdown: {result.max_drawdown*100:.2f}%")
print(f"Win Rate: {result.win_rate*100:.1f}%, Profit Factor: {result.profit_factor:.2f}")

# Generate report
engine.generate_report("C:/Users/1/WorkBuddy/2026-05-10-task-9/backtest_report.txt")
print("Report saved!")
