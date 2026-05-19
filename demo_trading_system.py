#!/usr/bin/env python3
"""
复合体理学量化交易系统 - 演示脚本
集成8大核心理论, 运行完整回测并输出结果
"""

import sys, os
# 确保兼容的 numpy/pandas 版本被优先加载
sys.path.insert(0, 'D:/Apps/Python')
_script_dir = os.path.dirname(os.path.abspath(__file__)) if '__file__' in dir() else os.getcwd()
sys.path.insert(0, _script_dir)

import numpy as np
import pandas as pd
from datetime import datetime, timedelta
import matplotlib
matplotlib.use('Agg')  # 无GUI后端

print("=" * 70)
print("复合体理学量化交易系统 - 演示脚本")
print("理论基座: 一现象三视界复合体理学诠释法")
print("=" * 70)

# 导入核心模块
print("\n📦 导入核心模块...")
try:
    from quant_system.core import (
        ConsensusField, JitterModel, PhaseTransitionDetector,
        HoloPupationModel, TAIMechanism, HIDS_Defense,
        DigitalTwin, FtelOperator
    )
    from quant_system.core.consensus_field import MarketMesoState, MarketMacroState, MarketMicroState
    from quant_system.core.jitter_model import JitterConfig
    from quant_system.core.phase_transition import PhaseTransitionConfig
    from quant_system.core.immune_defense import TransactionRequest, RiskLevel
    from quant_system.core.digital_twin import BehaviorSnapshot, BehaviorMetric, IntentPrediction
    print("  ✅ 核心模块导入成功 (8/8)")
except Exception as e:
    print(f"  ❌ 导入失败: {e}")
    sys.exit(1)

# 导入主系统集成
print("\n📦 导入主系统集成...")
try:
    from quant_system.main_system import (
        CompositePhysicsTradingSystem, 
        MarketSnapshot, TradingSignal, SystemMode
    )
    print("  ✅ 主系统集成导入成功")
except Exception as e:
    print(f"  ❌ 导入失败: {e}")
    sys.exit(1)

# 导入回测引擎
print("\n📦 导入回测引擎...")
try:
    from quant_system.backtest.engine import BacktestEngine, BacktestConfig
    print("  ✅ 回测引擎导入成功")
except Exception as e:
    print(f"  ❌ 导入失败: {e}")
    sys.exit(1)


def generate_sample_data(n_days: int = 500) -> pd.DataFrame:
    """
    生成模拟OHLCV数据 - 包含139/369周期特征
    
    特性:
    - 包含139天周期 (相变窗口)
    - 包含369数字根过滤信号
    - 包含波动率聚类 (如文档1、2、6理论)
    """
    print(f"\n📈 生成模拟数据: {n_days} 根K线...")
    
    dates = pd.date_range('2020-01-01', periods=n_days, freq='D')
    
    # 基础价格随机游走
    np.random.seed(42)  # 可重复
    returns = np.random.normal(0.0005, 0.02, n_days)
    
    # 注入139天周期信号 (文档6理论)
    for i in range(n_days):
        if i % 139 == 0:
            returns[i] += 0.03  # 139窗口效应
            
    # 注入369数字根信号
    prices = 100.0 * np.cumprod(1 + returns)
    for i in range(n_days):
        price_int = int(prices[i] * 100)  # 放大100倍
        digital_root = 1 + (price_int - 1) % 9 if price_int > 0 else 0
        if digital_root in [3, 6, 9]:
            returns[i] += 0.01  # 369模态效应
            
    prices = 100.0 * np.cumprod(1 + returns)
    
    # 构造OHLC
    data = pd.DataFrame({
        'open': prices * (1 + np.random.uniform(-0.005, 0.005, n_days)),
        'high': prices * (1 + np.abs(np.random.normal(0, 0.005, n_days))),
        'low': prices * (1 - np.abs(np.random.normal(0, 0.005, n_days))),
        'close': prices,
        'volume': np.random.randint(1000000, 5000000, n_days).astype(float)
    }, index=dates)
    
    print(f"  ✅ 数据生成完成: {n_days} 条, 价格范围 {prices.min():.2f}~{prices.max():.2f}")
    return data


def demo_consensus_field():
    """演示1: 共识场理论 (文档1)"""
    print("\n" + "=" * 70)
    print("演示1: 共识场理论 (Consensus Field Theory)")
    print("=" * 70)
    
    cf = ConsensusField(field_resolution=100)
    
    # 模拟LOB
    lob = {100.0: 5000, 99.9: 3000, 100.1: 4000, 99.8: 2000, 100.2: 1000}
    meso = MarketMesoState(
        lob_depth=lob,
        bid_price=99.9,
        ask_price=100.1,
        spread=0.2,
        kline_data=np.array([100.0]),
        volume=15000.0
    )
    
    # 更新共识场
    field = cf.update_field(meso)
    print(f"  共识场更新: shape={field.shape}, norm={np.linalg.norm(field):.4f}")
    
    # 计算价格投影
    price_proj = cf.compute_price_projection()
    print(f"  价格投影: {price_proj:.4f} (实际价格~100.0)")
    
    # 检测奇点
    is_sing, entropy = cf.detect_singularity()
    print(f"  奇点检测: is_singularity={is_sing}, entropy={entropy:.4f}")
    
    # 计算全域作用量
    test_path = np.array([99.5, 100.0, 100.5, 100.0, 99.8])
    S = cf.compute_action_quantity(test_path)
    print(f"  全域作用量 S = {S:.4f}")
    
    # 预测相变
    pred = cf.predict_phase_transition()
    print(f"  相变预测: imminent={pred['phase_transition_imminent']}, confidence={pred['confidence']:.4f}")
    
    return {"status": "✅ 演示1完成"}


def demo_jitter_model():
    """演示2: Jitter模型 (文档1、2)"""
    print("\n" + "=" * 70)
    print("演示2: Jitter模型 (Jitter Model)")
    print("=" * 70)
    
    from quant_system.core.jitter_model import JitterConfig
    jm = JitterModel(JitterConfig(mean_jitter=0.001, distribution="normal"))
    
    # 生成Jitter
    jitters = jm.generate_jitter(1000)
    print(f"  Jitter生成: mean={np.mean(jitters):.6f}, std={np.std(jitters):.6f}")
    
    # 市场状态切换 - 创建一个临时的共识场
    temp_cf = ConsensusField(field_resolution=50)
    temp_cf.consensus_field = np.random.randn(50)
    regime = jm.detect_market_regime(temp_cf)
    print(f"  市场状态检测: {regime}")
    
    # 切换至危机态 (重尾分布)
    jm.market_state = "crisis"
    jm.config.distribution = "laplace"
    crisis_jitters = jm.generate_jitter(1000)
    print(f"  危机态Jitter: mean={np.mean(crisis_jitters):.6f}, std={np.std(crisis_jitters):.6f}")
    
    # 拟合重尾分布
    fit_result = jm.fit_heavy_tailed_distribution()
    print(f"  分布拟合: best_fit={fit_result.get('best_fit')}, is_heavy_tailed={fit_result.get('is_heavy_tailed')}")
    
    # 滑点预估
    slippage_stats = jm.estimate_slippage_distribution(
        MarketMesoState(lob_depth={100:5000}, bid_price=99.9, ask_price=100.1, spread=0.2, kline_data=np.array([100]), volume=15000),
        n_simulations=10000
    )
    print(f"  滑点预估: mean={slippage_stats['mean_slippage']:.6f}, VaR_95={slippage_stats['VaR_95']:.6f}")
    
    return {"status": "✅ 演示2完成"}


def demo_phase_transition():
    """演示3: 139/369相变检测 (文档6)"""
    print("\n" + "=" * 70)
    print("演示3: 139/369相变检测 (Phase Transition Detection)")
    print("=" * 70)
    
    from quant_system.core.phase_transition import PhaseTransitionConfig
    pd_detector = PhaseTransitionDetector(PhaseTransitionConfig())
    
    # 生成包含139周期的价格序列
    n = 500
    np.random.seed(42)
    prices = 100.0 * np.cumprod(1 + np.random.normal(0.0005, 0.02, n))
    
    # 注入139天周期信号
    for i in range(n):
        if i % 139 == 0:
            prices[i] *= 1.03
            
    print(f"  价格序列: len={n}, range=[{prices.min():.2f}, {prices.max():.2f}]")
    
    # 139窗口检测
    result_139 = pd_detector.detect_139_window(prices)
    print(f"  139窗口检测: is_139_window={result_139['is_139_window']}, confidence={result_139['confidence']:.4f}")
    
    # 369模态分析
    result_369 = pd_detector.analyze_369_modality(prices)
    print(f"  369模态分析: modality={result_369['modality']}, confidence={result_369['confidence']:.4f}")
    
    # 自相似性检测
    result_self = pd_detector.compute_1399Self_similarity(prices)
    print(f"  139/1399自相似: score={result_self['self_similarity_score']:.4f}, is_similar={result_self['is_similar']}")
    
    # 相变预测
    pred = pd_detector.predict_phase_transition(prices)
    print(f"  相变预测: imminent={pred['phase_transition_imminent']}, confidence={pred['confidence']:.4f}")
    
    # 生成交易信号
    signal = pd_detector.generate_trading_signal(prices, position="flat")
    print(f"  交易信号: signal={signal['signal']}, reason={signal['reason']}")
    
    return {"status": "✅ 演示3完成"}


def demo_holo_pupation():
    """演示4: 全息蛹化模型 (文档1、2)"""
    print("\n" + "=" * 70)
    print("演示4: 全息蛹化模型 (Holographic Pupation)")
    print("=" * 70)
    
    from quant_system.core.holo_pupation import PupationConfig, MarketState
    hp = HoloPupationModel(PupationConfig())
    
    # 正常态LOB
    lob_normal = {100.0: 5000, 99.9: 4000, 99.8: 3000, 100.1: 3500, 100.2: 2000}
    result_normal = hp.detect_singularity(lob_normal)
    print(f"  正常态LOB: entropy={result_normal['entropy']:.4f}, state={result_normal['state']}")
    
    # 奇点态LOB (深度熵骤降)
    lob_crisis = {100.0: 15000}  # 能量集中于极窄区间
    result_crisis = hp.detect_singularity(lob_crisis)
    print(f"  奇点态LOB: entropy={result_crisis['entropy']:.4f}, state={result_crisis['state']}")
    
    # 蛹化预测
    lob_history = [lob_normal] * 19 + [lob_crisis]
    pupa_pred = hp.predict_pupation(lob_history)
    print(f"  蛹化预测: imminent={pupa_pred['pupation_iminent']}, confidence={pupa_pred['confidence']:.4f}")
    
    # 验证不可逆性定理
    state_before = {"price": 100.0, "entropy": 3.5}
    state_after = {"price": 95.0, "entropy": 1.2}
    irreversibility = hp.verify_irreversibility(state_before, state_after, action_quantity=-50.0)
    print(f"  不可逆性验证: is_irreversible={irreversibility['is_irreversible']}, theorem_verified={irreversibility['theorem_verified']}")
    
    return {"status": "✅ 演示4完成"}


def demo_tai_mechanism():
    """演示5: TAI交易即发行机制 (文档3、4)"""
    print("\n" + "=" * 70)
    print("演示5: TAI交易即发行机制 (TAI Mechanism)")
    print("=" * 70)
    
    tai = TAIMechanism(issuance_sensitivity=0.8, decay_rate=0.01)
    
    # 模拟交易会话
    result = tai.simulate_trading_session(n_users=10, n_transactions=100)
    print(f"  TAI模拟: n_transactions={result['n_transactions']}, final_supply={result['final_supply']:.2f}")
    print(f"  TAI统计: n_tokens={result['n_tokens_issued']}, Gini={result['gini_coefficient']:.4f}")
    
    # 反通胀韧性测试
    resilience = tai.compute_anti_inflation_resilience(time_horizon=100)
    print(f"  反通胀韧性: resilience_score={resilience['resilience_score']:.4f}, is_resilient={resilience['is_resilient']}")
    
    # 用户发行权
    issuance_power = tai.get_user_issuance_power("user_0")
    print(f"  用户发行权: power={issuance_power['issuance_power']:.4f}, max_issuance={issuance_power['max_issuance']:.4f}")
    
    return {"status": "✅ 演示5完成"}


def demo_immune_defense():
    """演示6: 全息免疫防御系统 (文档5)"""
    print("\n" + "=" * 70)
    print("演示6: 全息免疫防御系统 (HIDS)")
    print("=" * 70)
    
    hids = HIDS_Defense(enable_twin=True, physical_verification=True)
    
    # 注册用户
    reg_result = hids.register_user(
        user_id="victim_001",
        biometric_data={"face": "face_hash_abc", "fingerprint": "fp_hash_xyz"},
        hardware_token="HW_TOKEN_1234567890"
    )
    print(f"  用户注册: success={reg_result['success']}, did_id={reg_result['did_id']}")
    
    # 正常交易 (应快速放行)
    normal_tx = TransactionRequest(
        tx_id="tx_normal",
        user_id="victim_001",
        tx_type="transfer",
        amount=500.0,
        recipient="merchant_001",
        timestamp=1000.0,
        behavior_snapshot={"ip": "192.168.1.1", "biometric": {"face": "face_hash_abc"}}
    )
    result_normal = hids.process_transaction(normal_tx)
    print(f"  正常交易: accepted={result_normal['accepted']}, reason={result_normal['reason']}")
    
    # 恶意交易 (应被拦截)
    attack_tx = TransactionRequest(
        tx_id="tx_attack",
        user_id="victim_001",
        tx_type="transfer",
        amount=99999.0,  # 异常大额
        recipient="attacker_wallet",
        timestamp=1001.0,
        behavior_snapshot={"ip": "suspicious_ip", "biometric": {"face": "fake_face"}}
    )
    result_attack = hids.process_transaction(attack_tx)
    print(f"  恶意交易: accepted={result_attack['accepted']}, failed_at={result_attack.get('failed_at')}")
    
    # 免疫完备性验证
    imm_comp = hids.verify_immunological_completeness(n_attack_simulations=100)
    print(f"  完备性验证: theorem_verified={imm_comp['theorem_verified']}, acceptance_prob={imm_comp['acceptance_probability']:.6f}")
    
    # 阴阳平衡推论
    yinyang = hids.compute_yinyang_balance(n_normal_tx=1000, n_attack_tx=100)
    print(f"  阴阳平衡: corollary_verified={yinyang['corollary_verified']}, latency_overhead={yinyang['latency_overhead_ratio']:.4f}")
    
    return {"status": "✅ 演示6完成"}


def demo_digital_twin():
    """演示7: 数字孪生意图预测 (文档5)"""
    print("\n" + "=" * 70)
    print("演示7: 数字孪生意图预测 (Digital Twin)")
    print("=" * 70)
    
    dt = DigitalTwin(user_id="user_001", enable_deep_learning=False)
    
    # 更新基线
    snapshot1 = BehaviorSnapshot(
        user_id="user_001",
        timestamp=1000.0,
        typing_rhtyhm=105.0,
        recent_tx_amounts=[100.0, 200.0, 150.0]
    )
    dt.update_baseline(snapshot1)
    print(f"  基线更新: avg_tx_amount={dt.baseline['avg_tx_amount']:.2f}")
    
    # 计算相似度
    snapshot2 = BehaviorSnapshot(
        user_id="user_001",
        timestamp=1001.0,
        typing_rhtyhm=108.0,
        recent_tx_amounts=[120.0, 180.0]
    )
    similarity = dt.compute_similarity(snapshot2)
    print(f"  孪生相似度: overall={similarity['overall_similarity']:.4f}, is_match={similarity['is_match']}")
    
    # 意图预测
    proposed_tx = {"amount": 150.0, "type": "transfer"}
    prediction = dt.predict_intent(snapshot2, proposed_tx)
    print(f"  意图预测: intent={prediction.predicted_intent}, confidence={prediction.confidence:.4f}")
    print(f"  意图矛盾: contradiction={prediction.contradiction_detected}, needs_calibration={prediction.calibration_needed}")
    
    # 校准响应
    calibration = dt.generate_calibration_response(prediction, proposed_tx)
    print(f"  意图校准: action={calibration.get('action', 'proceed')}, message='{calibration.get('message', '')[:20]}'")
    
    # 导出孪生状态
    twin_state = dt.export_twin_state()
    print(f"  孪生状态导出: fidelity={twin_state['twin_fidelity']:.4f}")
    
    return {"status": "✅ 演示7完成"}


def demo_ftel_operator():
    """演示8: Ftel算子目的约束 (文档1、2)"""
    print("\n" + "=" * 70)
    print("演示8: Ftel算子目的约束 (Ftel Operator)")
    print("=" * 70)
    
    from quant_system.core.ftel_operator import MarketParticipant, PurposeConstraint, PurposeType
    fo = FtelOperator(enable_ftel_injection=True, ftel_threshold=5.0)
    
    # 添加参与者 (正常)
    p_normal = MarketParticipant(
        participant_id="p_normal",
        ftel_constraints=[PurposeConstraint(purpose_type=PurposeType.PROFIT, strength=3.0, direction=1, time_horizon=30.0)],
        capital=100000.0,
    )
    fo.add_participant(p_normal)
    
    # 添加参与者 (恐慌 - 强Ftel注入)
    p_fear = MarketParticipant(
        participant_id="p_fear",
        ftel_constraints=[PurposeConstraint(purpose_type=PurposeType.FEAR, strength=9.0, direction=-1, time_horizon=1.0)],
        capital=50000.0,
    )
    fo.add_participant(p_fear)
    
    # 计算总Ftel场
    ftel_field = fo.compute_total_ftel_field({})
    print(f"  Ftel场计算: total_ftel={ftel_field['total_ftel']:.4f}, is_extreme={ftel_field['is_extreme']}")
    
    # 预测极端事件
    extreme_pred = fo.predict_extreme_ftel_event({})
    print(f"  极端事件预测: imminent={extreme_pred.get('extreme_event_imminent', False)}, recommend_cb={extreme_pred.get('recommend_circuit_breaker', False)}")
    
    # 模拟熔断激活
    if extreme_pred.get('recommend_circuit_breaker', False):
        circuit = fo.activate_circuit_breaker("extreme_ftel")
        print(f"  Ftel熔断: activated={circuit['activated']}, n_affected={circuit['n_participants_affected']}")
        
    # 分析认知负荷影响
    cog_analysis = fo.analyze_cognitive_load_impact("p_fear", new_cognitive_load=1.0)
    print(f"  认知负荷: old_ftel={cog_analysis['old_ftel']:.4f}, new_ftel={cog_analysis['new_ftel']:.4f}")
    
    # 模拟恐慌场景
    panic_sim = fo.simulate_ftel_injection(n_participants=50, scenario="panic")
    total_ftel = panic_sim.get('ftel_field', {}).get('total_ftel', 0.0)
    print(f"  恐慌模拟: scenario={panic_sim['scenario']}, total_ftel={total_ftel:.4f}, market_impact={panic_sim.get('market_impact', {}).get('predicted_price_shock', 0.0):.4f}")
    
    return {"status": "✅ 演示8完成"}


def run_full_backtest():
    """运行完整回测"""
    print("\n" + "=" * 70)
    print("运行完整回测...")
    print("=" * 70)
    
    # 生成数据
    data = generate_sample_data(n_days=500)
    
    # 创建回测引擎
    config = BacktestConfig(
        initial_capital=1000000.0,
        commission_rate=0.0003,
        slippage_model="jitter",
        enable_all_modules=True
    )
    engine = BacktestEngine(config)
    
    # 加载数据
    engine.load_data(data)
    
    # 运行回测
    result = engine.run_backtest()
    
    # 生成报告
    report = engine.generate_report()
    
    # 绘制图表
    chart_path = "C:/Users/1/WorkBuddy/2026-05-10-task-9/quant_system/backtest/equity_curve.png"
    engine.plot_results(save_path=chart_path)
    
    print(f"\n📊 回测结果摘要:")
    print(f"   总收益率: {result.total_return*100:.2f}%")
    print(f"   年化收益: {result.annual_return*100:.2f}%")
    print(f"   夏普比率: {result.sharpe_ratio:.2f}")
    print(f"   最大回撤: {result.max_drawdown*100:.2f}%")
    print(f"   胜率: {result.win_rate*100:.1f}%")
    print(f"   交易次数: {result.n_trades}")
    
    return {"result": result, "chart_path": chart_path}


def main():
    """主函数"""
    print("\n🚀 开始演示复合体理学量化交易系统...")
    
    results = {}
    
    # 依次运行8个核心模块演示
    results["consensus_field"] = demo_consensus_field()
    results["jitter_model"] = demo_jitter_model()
    results["phase_transition"] = demo_phase_transition()
    results["holo_pupation"] = demo_holo_pupation()
    results["tai_mechanism"] = demo_tai_mechanism()
    results["immune_defense"] = demo_immune_defense()
    results["digital_twin"] = demo_digital_twin()
    results["ftel_operator"] = demo_ftel_operator()
    
    # 运行完整回测
    backtest_result = run_full_backtest()
    results["backtest"] = {"status": "✅ 回测完成"}
    
    # 输出总结
    print("\n" + "=" * 70)
    print("📋 演示总结")
    print("=" * 70)
    for name, res in results.items():
        print(f"  {name}: {res['status']}")
    
    print("\n✅ 复合体理学量化交易系统演示完成!")
    print("=" * 70)
    
    return results


if __name__ == "__main__":
    main()
