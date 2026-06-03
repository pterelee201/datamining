"""
演示脚本 - 快速展示系统功能
"""

import os
import sys
import numpy as np
import pandas as pd
import torch
import logging
from datetime import datetime, timedelta

# 添加项目根目录和src路径
project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(project_root, 'src'))

from data_loader import StockDataLoader
from models import LSTMModel, StockPricePredictor
from risk_assessment import RiskAssessment, MarketStabilityAnalysis
from visualization import StockVisualization, RiskVisualization

# 配置日志
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def demo_data_loading():
    """演示：数据加载与预处理"""
    print("\n" + "="*60)
    print("演示 1: 数据加载与预处理")
    print("="*60)
    
    # 加载单个股票数据
    ticker = 'AAPL'
    loader = StockDataLoader(ticker, start_date='2023-01-01', end_date='2024-12-31')
    
    # 下载数据
    print(f"\n📥 正在下载 {ticker} 数据...")
    data = loader.download_data()
    print(f"✅ 成功下载 {len(data)} 条记录")
    print(f"\n数据样本:")
    print(data.head())
    
    # 预处理
    print(f"\n🔧 开始预处理...")
    processed = loader.preprocess()
    print(f"✅ 预处理完成")
    print(f"\n特征列: {list(processed.columns)}")
    print(f"\n处理后数据样本:")
    print(processed[['Close', 'SMA_5', 'SMA_20', 'RSI', 'MACD']].head())
    
    return loader, processed


def demo_risk_assessment(processed):
    """演示：风险评估"""
    print("\n" + "="*60)
    print("演示 2: 金融风险评估")
    print("="*60)
    
    # 计算收益率
    returns = processed['Close'].pct_change().dropna()
    
    # 风险指标
    print("\n📊 计算风险指标...")
    risk_assessor = RiskAssessment(returns)
    metrics = risk_assessor.get_comprehensive_risk_metrics()
    
    print("\n🎯 关键风险指标:")
    print(f"  • 波动率: {metrics['volatility']:.4f}")
    print(f"  • 年化波动率: {metrics['annualized_volatility']:.4f}")
    print(f"  • 夏普比率: {metrics['sharpe_ratio']:.4f}")
    print(f"  • 最大回撤: {metrics['max_drawdown']:.4f}")
    print(f"  • VaR(95%): {metrics['var_95']:.4f}")
    print(f"  • CVaR(95%): {metrics['cvar_95']:.4f}")
    
    # 市场稳定性
    print("\n📈 市场稳定性分析...")
    stability = MarketStabilityAnalysis(processed['Close'])
    stability_score = stability.get_stability_score()
    print(f"  • 市场稳定性得分: {stability_score:.2f}/100")
    
    # 压力测试
    print("\n⚠️  压力测试结果:")
    stress_scenarios = {
        '下跌-10%': -0.10,
        '上涨+10%': 0.10,
        '下跌-20%': -0.20,
    }
    stress_results = stability.market_stress_test(stress_scenarios)
    for scenario, result in stress_results.items():
        print(f"  • {scenario}: 价格={result['stressed_price']:.2f}, 返回={result['stressed_return']:.2%}")
    
    return metrics


def demo_model_training():
    """演示：模型训练"""
    print("\n" + "="*60)
    print("演示 3: 深度学习模型训练")
    print("="*60)
    
    # 设备检测
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"\n🖥️  使用设备: {device}")
    
    # 加载数据
    print(f"\n📥 加载训练数据...")
    loader = StockDataLoader('AAPL', start_date='2022-01-01', end_date='2024-12-31')
    data = loader.download_data()
    processed = loader.preprocess()
    normalized = loader.normalize_data(processed)
    
    # 创建序列
    print(f"🔄 创建序列数据...")
    close_prices = normalized[['Close']].values
    X, y = loader.create_sequences(close_prices, seq_length=60)
    
    # 划分数据
    train_size = int(len(X) * 0.7)
    val_size = int(len(X) * 0.15)
    
    X_train = X[:train_size]
    y_train = y[:train_size]
    X_val = X[train_size:train_size + val_size]
    y_val = y[train_size:train_size + val_size]
    X_test = X[train_size + val_size:]
    y_test = y[train_size + val_size:]
    
    print(f"✅ 数据划分完成")
    print(f"  • 训练集: {X_train.shape}")
    print(f"  • 验证集: {X_val.shape}")
    print(f"  • 测试集: {X_test.shape}")
    
    # 创建并训练模型
    print(f"\n🤖 创建LSTM模型...")
    model = LSTMModel(input_size=X_train.shape[2], hidden_size=64, num_layers=2)
    predictor = StockPricePredictor(model, device=device, learning_rate=0.001)
    
    print(f"📚 开始训练 (3个epoch作为演示)...")
    predictor.fit(X_train, y_train, X_val, y_val, 
                 epochs=3, batch_size=32, patience=5)
    
    # 评估
    print(f"\n📊 模型评估...")
    metrics = predictor.evaluate(X_test, y_test)
    
    print(f"\n✅ 训练完成!")
    print(f"  • MAE: {metrics['mae']:.6f}")
    print(f"  • RMSE: {metrics['rmse']:.6f}")
    print(f"  • R²: {metrics['r2']:.6f}")
    
    return predictor, X_test, y_test


def demo_visualization():
    """演示：可视化"""
    print("\n" + "="*60)
    print("演示 4: 可视化分析")
    print("="*60)
    
    # 加载数据
    print(f"\n📥 加载数据...")
    loader = StockDataLoader('AAPL', start_date='2023-06-01', end_date='2024-12-31')
    data = loader.download_data()
    processed = loader.preprocess()
    
    # 初始化可视化工具
    viz = StockVisualization()
    risk_viz = RiskVisualization()
    
    # 创建输出目录
    output_dir = '/home/peterlee201/data-mining3/results'
    os.makedirs(output_dir, exist_ok=True)
    
    print(f"\n📊 生成可视化图表...")
    
    # 1. 股票价格
    print("  • 生成价格趋势图...")
    fig1 = viz.plot_stock_price(processed, 'AAPL', figsize=(14, 6))
    fig1.savefig(f'{output_dir}/demo_price_trend.png', dpi=150, bbox_inches='tight')
    
    # 2. 技术指标
    print("  • 生成技术指标图...")
    fig2 = viz.plot_technical_indicators(processed, 'AAPL', figsize=(14, 8))
    fig2.savefig(f'{output_dir}/demo_technical_indicators.png', dpi=150, bbox_inches='tight')
    
    # 3. 收益率分布
    print("  • 生成收益率分布图...")
    returns = processed['Close'].pct_change().dropna()
    fig3 = viz.plot_returns_distribution(returns, 'AAPL', figsize=(12, 5))
    fig3.savefig(f'{output_dir}/demo_returns_distribution.png', dpi=150, bbox_inches='tight')
    
    # 4. 回撤图
    print("  • 生成回撤图...")
    close_price = processed['Close']
    if isinstance(close_price, pd.DataFrame):
        close_price = close_price.iloc[:, 0]
    fig4 = risk_viz.plot_drawdown(close_price, figsize=(12, 5))
    fig4.savefig(f'{output_dir}/demo_drawdown.png', dpi=150, bbox_inches='tight')
    
    # 5. 蒙特卡洛模拟
    print("  • 生成蒙特卡洛模拟...")
    stability = MarketStabilityAnalysis(close_price)
    simulations = stability.monte_carlo_simulation(n_simulations=500, n_days=20)
    fig5 = risk_viz.plot_monte_carlo(simulations, close_price.iloc[-1], figsize=(12, 6))
    fig5.savefig(f'{output_dir}/demo_monte_carlo.png', dpi=150, bbox_inches='tight')
    
    print(f"\n✅ 图表已保存到 {output_dir}")
    print(f"  • demo_price_trend.png")
    print(f"  • demo_technical_indicators.png")
    print(f"  • demo_returns_distribution.png")
    print(f"  • demo_drawdown.png")
    print(f"  • demo_monte_carlo.png")


def main():
    """主演示函数"""
    print("\n")
    print("╔" + "="*58 + "╗")
    print("║" + " "*10 + "股票预测与风险评估系统 - 演示" + " "*14 + "║")
    print("╚" + "="*58 + "╝")
    
    try:
        # 1. 数据加载演示
        loader, processed = demo_data_loading()
        
        # 2. 风险评估演示
        metrics = demo_risk_assessment(processed)
        
        # 3. 模型训练演示（可选，取决于时间）
        try:
            print("\n" + "="*60)
            print("演示 3: 模型训练 (简化版)")
            print("="*60)
            print("\n⏭️  跳过完整训练以节省时间")
            print("💡 提示: 运行 'python scripts/main.py' 进行完整训练")
        except Exception as e:
            logger.error(f"模型训练演示失败: {e}")
        
        # 4. 可视化演示
        demo_visualization()
        
        print("\n" + "="*60)
        print("✨ 演示完成！")
        print("="*60)
        
        print("\n📚 下一步:")
        print("  1. 查看生成的图表: results/ 目录")
        print("  2. 运行完整管道: python scripts/main.py")
        print("  3. 查看完整报告: REPORT.md")
        print("  4. 查看项目说明: README.md")
        
    except Exception as e:
        logger.error(f"演示过程中出错: {e}", exc_info=True)


if __name__ == '__main__':
    main()
