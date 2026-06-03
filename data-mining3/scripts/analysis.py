"""
分析脚本 - 深度分析股票数据
"""

import os
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime, timedelta

# 添加项目根目录和src路径
project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(project_root, 'src'))

from data_loader import MultiStockDataLoader
from risk_assessment import RiskAssessment, MarketStabilityAnalysis, PortfolioRiskAnalysis
from visualization import RiskVisualization

# 中文字体设置
plt.rcParams['font.sans-serif'] = ['SimHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False


def analyze_single_stock(ticker):
    """单个股票深度分析"""
    print(f"\n{'='*60}")
    print(f"单个股票分析: {ticker}")
    print(f"{'='*60}")
    
    from data_loader import StockDataLoader
    from visualization import StockVisualization
    
    # 加载数据
    loader = StockDataLoader(ticker, start_date='2023-01-01')
    data = loader.download_data()
    processed = loader.preprocess()
    
    # 计算基本统计
    print(f"\n基本统计信息:")
    print(f"  数据时间跨度: {data.index[0].date()} 至 {data.index[-1].date()}")
    print(f"  数据点数: {len(data)}")
    print(f"  最高价: ${processed['Close'].max():.2f}")
    print(f"  最低价: ${processed['Close'].min():.2f}")
    print(f"  当前价: ${processed['Close'].iloc[-1]:.2f}")
    
    # 收益率分析
    returns = processed['Close'].pct_change().dropna()
    print(f"\n收益率分析:")
    print(f"  平均日收益率: {returns.mean():.4f} ({returns.mean()*100:.2f}%)")
    print(f"  收益率标准差: {returns.std():.4f}")
    print(f"  年化收益率: {returns.mean()*252:.4f} ({returns.mean()*252*100:.2f}%)")
    print(f"  年化波动率: {returns.std()*np.sqrt(252):.4f} ({returns.std()*np.sqrt(252)*100:.2f}%)")
    print(f"  最大单日收益: {returns.max():.4f} ({returns.max()*100:.2f}%)")
    print(f"  最小单日收益: {returns.min():.4f} ({returns.min()*100:.2f}%)")
    print(f"  正收益日占比: {(returns > 0).sum() / len(returns) * 100:.2f}%")
    
    # 风险指标
    risk_assessor = RiskAssessment(returns)
    risk_metrics = risk_assessor.get_comprehensive_risk_metrics()
    
    print(f"\n风险指标:")
    print(f"  夏普比率: {risk_metrics['sharpe_ratio']:.4f}")
    print(f"  索提诺比率: {risk_metrics['sortino_ratio']:.4f}")
    print(f"  最大回撤: {risk_metrics['max_drawdown']:.4f} ({risk_metrics['max_drawdown']*100:.2f}%)")
    print(f"  卡玛比率: {risk_metrics['calmar_ratio']:.4f}")
    print(f"  VaR(95%): {risk_metrics['var_95']:.4f} ({risk_metrics['var_95']*100:.2f}%)")
    print(f"  CVaR(95%): {risk_metrics['cvar_95']:.4f} ({risk_metrics['cvar_95']*100:.2f}%)")
    print(f"  偏度: {risk_metrics['skewness']:.4f}")
    print(f"  峰度: {risk_metrics['kurtosis']:.4f}")
    
    # 市场稳定性
    stability = MarketStabilityAnalysis(processed['Close'])
    print(f"\n市场稳定性分析:")
    print(f"  稳定性得分: {stability.get_stability_score():.2f}/100")
    
    # 自相关分析
    acf_result = stability.autocorrelation_analysis(max_lag=10)
    print(f"  显著滞后数: {len(acf_result['significant_lags'])}")
    
    return processed, risk_metrics


def compare_multiple_stocks(tickers):
    """比较多个股票"""
    print(f"\n{'='*60}")
    print(f"多股票对比分析")
    print(f"{'='*60}")
    
    from data_loader import StockDataLoader
    
    comparison_data = {}
    
    for ticker in tickers:
        try:
            loader = StockDataLoader(ticker, start_date='2023-01-01')
            data = loader.download_data()
            processed = loader.preprocess()
            
            returns = processed['Close'].pct_change().dropna()
            risk_assessor = RiskAssessment(returns)
            metrics = risk_assessor.get_comprehensive_risk_metrics()
            
            comparison_data[ticker] = {
                'ann_return': returns.mean() * 252,
                'ann_volatility': returns.std() * np.sqrt(252),
                'sharpe_ratio': metrics['sharpe_ratio'],
                'max_drawdown': metrics['max_drawdown'],
                'current_price': processed['Close'].iloc[-1]
            }
        except Exception as e:
            print(f"  ⚠️  获取 {ticker} 数据失败: {e}")
    
    # 创建对比表
    print(f"\n多股票对比:")
    comparison_df = pd.DataFrame(comparison_data).T
    print(comparison_df.to_string())
    
    # 寻找最优股票
    print(f"\n最优股票:")
    print(f"  最高年化收益: {comparison_df['ann_return'].idxmax()} ({comparison_df['ann_return'].max()*100:.2f}%)")
    print(f"  最低波动率: {comparison_df['ann_volatility'].idxmin()} ({comparison_df['ann_volatility'].min()*100:.2f}%)")
    print(f"  最高夏普比率: {comparison_df['sharpe_ratio'].idxmax()} ({comparison_df['sharpe_ratio'].max():.4f})")
    print(f"  最小回撤: {comparison_df['max_drawdown'].idxmax()} ({comparison_df['max_drawdown'].max()*100:.2f}%)")
    
    return comparison_data


def portfolio_analysis(tickers):
    """投资组合分析"""
    print(f"\n{'='*60}")
    print(f"投资组合分析")
    print(f"{'='*60}")
    
    from data_loader import StockDataLoader
    
    # 下载所有股票数据
    all_returns = {}
    for ticker in tickers:
        try:
            loader = StockDataLoader(ticker, start_date='2023-01-01')
            data = loader.download_data()
            returns = data['Close'].pct_change().dropna()
            all_returns[ticker] = returns
        except Exception as e:
            print(f"  ⚠️  获取 {ticker} 数据失败: {e}")
    
    returns_df = pd.DataFrame(all_returns)
    
    # 相关性矩阵
    print(f"\n相关性矩阵:")
    corr_matrix = returns_df.corr()
    print(corr_matrix.to_string())
    
    # 等权重投资组合
    print(f"\n等权重投资组合分析:")
    weights = np.array([1/len(returns_df.columns)] * len(returns_df.columns))
    portfolio = PortfolioRiskAnalysis(returns_df, weights)
    
    print(f"  投资组合年化收益: {portfolio.portfolio_return():.4f} ({portfolio.portfolio_return()*100:.2f}%)")
    print(f"  投资组合年化波动率: {portfolio.portfolio_volatility():.4f} ({portfolio.portfolio_volatility()*100:.2f}%)")
    print(f"  投资组合夏普比率: {portfolio.portfolio_sharpe_ratio():.4f}")
    print(f"  投资组合VaR(95%): {portfolio.value_at_risk(0.95):.4f}")
    
    # 有效前沿
    print(f"\n计算有效前沿 (5000个投资组合)...")
    results = portfolio.efficient_frontier(n_portfolios=5000)
    
    # 可视化
    risk_viz = RiskVisualization()
    fig = risk_viz.plot_efficient_frontier(results)
    
    output_dir = '/home/peterlee201/data-mining3/results'
    os.makedirs(output_dir, exist_ok=True)
    fig.savefig(f'{output_dir}/efficient_frontier.png', dpi=300, bbox_inches='tight')
    print(f"有效前沿图表已保存")
    
    return returns_df, corr_matrix


def main():
    """主分析函数"""
    print("\n")
    print("╔" + "="*58 + "╗")
    print("║" + " "*15 + "深度分析脚本" + " "*29 + "║")
    print("╚" + "="*58 + "╝")
    
    # 选择分析的股票
    tickers = ['AAPL', 'MSFT', 'GOOGL', 'AMZN']
    
    try:
        # 1. 单个股票深度分析
        print("\n" + " 分析模式 1: 单个股票")
        analyze_single_stock('AAPL')
        
        # 2. 多股票对比
        print("\n" + " 分析模式 2: 多股票对比")
        compare_multiple_stocks(tickers)
        
        # 3. 投资组合分析
        print("\n" + " 分析模式 3: 投资组合分析")
        portfolio_analysis(['AAPL', 'MSFT', 'GOOGL'])
        
        print("\n" + "="*60)
        print(" 分析完成！")
        print("="*60)
        print("\n 输出文件已保存到 results/ 目录")
        
    except Exception as e:
        print(f"\n 分析过程中出错: {e}")
        import traceback
        traceback.print_exc()


if __name__ == '__main__':
    main()
