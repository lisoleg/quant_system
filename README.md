# 复合体理学量化交易系统 (quant_system)

基于**复合体理学**（Composite Physics）理论框架的量化交易回测引擎，集成8大核心理论模块。

## 理论模块

| 模块 | 名称 | 核心功能 |
|------|------|----------|
| `ConsensusField` | 共识场 | 市场微观结构建模，LOB深度场演化 |
| `JitterModel` | Jitter模型 | 订单执行抖动感知，最优滑点估算 |
| `PhaseTransitionDetector` | 相变检测器 | 市场状态临界点识别，级联崩盘预警 |
| `HoloPupationModel` | 蛹化模型 | 拓扑奇点检测，智能仓位调节 |
| `TAIMechanism` | TAI机制 | 信任积分发行/燃烧，基尼系数验证 |
| `HIDS_Defense` | HIDS防御 | 异常交易行为检测，对手盘建模 |
| `DigitalTwin` | 数字孪生 | 市场镜像回放，策略压力测试 |
| `FtelOperator` | Ftel算子 | 极端事件预测，熔断建议 |

## 快速开始

### 环境依赖

```bash
# Python >= 3.10
# 依赖路径: D:/Apps/Python (numpy 2.2.6 + pandas 2.3.3)
```

### 运行回测

```bash
python run_backtest.py
```

### 生成完整报告

```bash
python generate_report.py
```

输出:
- `composite_trading_report.html` - HTML回测报告
- `backtest_chart.png` - 回测三联图

## 回测结果（500根日K线）

| 指标 | 数值 |
|------|------|
| 总收益率 | +17.59% |
| 年化收益 | +8.51% |
| 夏普比率 | 0.7779 |
| 最大回撤 | -10.24% |
| 交易次数 | 12 |
| 最终权益 | ¥1,175,852 |

## 项目结构

```
quant_system/
├── core/                      # 8大理论模块
│   ├── consensus_field.py
│   ├── jitter_model.py
│   ├── phase_transition.py
│   ├── holo_pupation.py
│   ├── tai_mechanism.py
│   ├── immune_defense.py
│   ├── digital_twin.py
│   └── ftel_operator.py
├── backtest/
│   └── engine.py              # 回测引擎
├── main_system.py             # 主系统
├── demo_trading_system.py     # 演示脚本
├── run_backtest.py            # 快速回测
└── generate_report.py          # 报告生成
```

## 核心参数

- **初始资金**: ¥1,000,000
- **手续费率**: 0.03%
- **滑点模型**: Jitter感知
- **K线周期**: 日线
- **数据量**: 500根

## License

MIT
