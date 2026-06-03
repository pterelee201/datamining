"""
数据可视化模块
"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from matplotlib.gridspec import GridSpec
from datetime import datetime
import logging

logger = logging.getLogger(__name__)

plt.rcParams['font.sans-serif'] = [
        'Noto Sans CJK SC',
        'WenQuanYi Micro Hei',
        'WenQuanYi Zen Hei',
        'DejaVu Sans',
        'Arial Unicode MS'
    ]
plt.rcParams['axes.unicode_minus'] = False


class StockVisualization:
    """股票数据可视化"""

    def __init__(self, style: str = 'seaborn-v0_8-darkgrid'):
        """初始化可视化"""
        plt.style.use(style)
        sns.set_palette("husl")

    def plot_stock_price(self, df, ticker):
        """绘制股票价格趋势图"""
        fig, ax = plt.subplots(figsize=(12, 6))

        high = df['High'].squeeze()
        low = df['Low'].squeeze()
        close = df['Close'].squeeze()

        ax.fill_between(df.index, high, low, alpha=0.2, color='#1f77b4')
        ax.plot(df.index, close, color='#ff7f0e', linewidth=1.5, label='Close Price')

        ax.set_title(f'{ticker} Stock Price Trend', fontsize=14)
        ax.set_xlabel('Date')
        ax.set_ylabel('Price')
        ax.legend()
        ax.grid(True, alpha=0.3)
        plt.tight_layout()
        return fig

    def plot_technical_indicators(self, df: pd.DataFrame, ticker: str, figsize: tuple = (16, 10)):
        """绘制技术指标"""
        fig = plt.figure(figsize=figsize)
        gs = GridSpec(4, 2, figure=fig, hspace=0.3, wspace=0.3)

        # 收盘价与移动平均线
        ax1 = fig.add_subplot(gs[0, :])
        ax1.plot(df.index, df['Close'], label='Close Price', linewidth=2)
        ax1.plot(df.index, df['SMA_5'], label='SMA 5', alpha=0.7)
        ax1.plot(df.index, df['SMA_20'], label='SMA 20', alpha=0.7)
        ax1.set_title(f'{ticker} - Moving Averages', fontweight='bold')
        ax1.legend()
        ax1.grid(True, alpha=0.3)

        # MACD
        ax2 = fig.add_subplot(gs[1, :])
        ax2.plot(df.index, df['MACD'], label='MACD', linewidth=1.5)
        ax2.plot(df.index, df['Signal_Line'], label='Signal Line', linewidth=1.5)
        ax2.bar(df.index, df['MACD_Histogram'], label='MACD Histogram', alpha=0.3)
        ax2.set_title(f'{ticker} - MACD Indicator', fontweight='bold')
        ax2.legend()
        ax2.grid(True, alpha=0.3)

        # RSI
        ax3 = fig.add_subplot(gs[2, 0])
        ax3.plot(df.index, df['RSI'], label='RSI', color='orange', linewidth=1.5)
        ax3.axhline(y=70, color='r', linestyle='--', alpha=0.5, label='Overbought (70)')
        ax3.axhline(y=30, color='g', linestyle='--', alpha=0.5, label='Oversold (30)')
        ax3.set_title(f'{ticker} - RSI Indicator', fontweight='bold')
        ax3.legend()
        ax3.grid(True, alpha=0.3)
        ax3.set_ylim([0, 100])

        # 布林带
        ax4 = fig.add_subplot(gs[2, 1])
        ax4.plot(df.index, df['Close'], label='Close Price', linewidth=2)
        ax4.plot(df.index, df['BB_Upper'], label='Upper Band', linewidth=1, linestyle='--')
        ax4.plot(df.index, df['BB_Middle'], label='Middle Band', linewidth=1)
        ax4.plot(df.index, df['BB_Lower'], label='Lower Band', linewidth=1, linestyle='--')
        ax4.fill_between(df.index, df['BB_Upper'], df['BB_Lower'], alpha=0.1)
        ax4.set_title(f'{ticker} - Bollinger Bands', fontweight='bold')
        ax4.legend()
        ax4.grid(True, alpha=0.3)

        # 交易量
        ax5 = fig.add_subplot(gs[3, 0])
        colors = ['g' if df['Close'].iloc[i] >= df['Close'].iloc[i-1] else 'r'
                  for i in range(1, len(df))]
        ax5.bar(df.index[1:], df['Volume'].iloc[1:], color=colors, alpha=0.6)
        ax5.set_title(f'{ticker} - Volume', fontweight='bold')
        ax5.grid(True, alpha=0.3)

        # 波动率
        ax6 = fig.add_subplot(gs[3, 1])
        ax6.plot(df.index, df['Volatility'], label='Volatility', color='purple', linewidth=1.5)
        ax6.set_title(f'{ticker} - 20-Day Volatility', fontweight='bold')
        ax6.legend()
        ax6.grid(True, alpha=0.3)

        plt.tight_layout()
        return fig

    def plot_returns_distribution(self, returns: pd.Series, ticker: str, figsize: tuple = (14, 6)):
        """绘制收益率分布"""
        fig, axes = plt.subplots(1, 2, figsize=figsize)

        # 直方图
        axes[0].hist(returns, bins=50, alpha=0.7, color='steelblue', edgecolor='black')
        axes[0].axvline(returns.mean(), color='r', linestyle='--', linewidth=2,
                       label=f'Mean: {returns.mean():.4f}')
        axes[0].set_title(f'{ticker} - Returns Distribution', fontweight='bold')
        axes[0].set_xlabel('Returns')
        axes[0].set_ylabel('Frequency')
        axes[0].legend()
        axes[0].grid(True, alpha=0.3)

        # Q-Q图
        from scipy import stats as sp_stats
        sp_stats.probplot(returns, dist="norm", plot=axes[1])
        axes[1].set_title(f'{ticker} - Q-Q Plot', fontweight='bold')
        axes[1].grid(True, alpha=0.3)

        plt.tight_layout()
        return fig

    def plot_predictions_vs_actual(self, actual: np.ndarray, predicted: np.ndarray,
                                   dates: pd.DatetimeIndex = None, figsize: tuple = (14, 6)):
        """绘制预测值与实际值对比"""
        fig, ax = plt.subplots(figsize=figsize)

        if dates is None:
            x = np.arange(len(actual))
            ax.plot(x, actual, label='Actual', linewidth=2, marker='o', markersize=3)
            ax.plot(x, predicted, label='Predicted', linewidth=2, marker='s', markersize=3)
        else:
            ax.plot(dates, actual, label='Actual', linewidth=2, marker='o', markersize=3)
            ax.plot(dates, predicted, label='Predicted', linewidth=2, marker='s', markersize=3)

        ax.set_title('Stock Price: Predicted vs Actual', fontweight='bold', fontsize=14)
        ax.set_xlabel('Date', fontsize=12)
        ax.set_ylabel('Price ($)', fontsize=12)
        ax.legend(fontsize=10)
        ax.grid(True, alpha=0.3)

        plt.tight_layout()
        return fig

    def plot_residuals(self, actual: np.ndarray, predicted: np.ndarray, figsize: tuple = (14, 6)):
        """绘制残差图"""
        residuals = actual.flatten() - predicted.flatten()

        fig, axes = plt.subplots(1, 2, figsize=figsize)

        # 残差时间序列
        axes[0].plot(residuals, marker='o', markersize=3, linewidth=1)
        axes[0].axhline(y=0, color='r', linestyle='--', linewidth=2)
        axes[0].set_title('Residual Time Series', fontweight='bold')
        axes[0].set_xlabel('Time')
        axes[0].set_ylabel('Residual')
        axes[0].grid(True, alpha=0.3)

        # 残差分布
        axes[1].hist(residuals, bins=50, alpha=0.7, color='steelblue', edgecolor='black')
        axes[1].axvline(residuals.mean(), color='r', linestyle='--', linewidth=2)
        axes[1].set_title('Residual Distribution', fontweight='bold')
        axes[1].set_xlabel('Residual')
        axes[1].set_ylabel('Frequency')
        axes[1].grid(True, alpha=0.3)

        plt.tight_layout()
        return fig

    def plot_model_performance(self, metrics: dict, figsize: tuple = (10, 6)):
        """绘制模型性能指标"""
        fig, ax = plt.subplots(figsize=figsize)

        metric_names = list(metrics.keys())
        metric_values = list(metrics.values())

        colors = plt.cm.Set3(np.linspace(0, 1, len(metric_names)))
        bars = ax.barh(metric_names, metric_values, color=colors)

        for i, bar in enumerate(bars):
            width = bar.get_width()
            ax.text(width, bar.get_y() + bar.get_height()/2,
                   f'{metric_values[i]:.4f}',
                   ha='left', va='center', fontsize=10)

        ax.set_title('Model Performance Metrics', fontweight='bold', fontsize=14)
        ax.set_xlabel('Metric Value', fontsize=12)

        plt.tight_layout()
        return fig


class RiskVisualization:
    """风险评估可视化"""

    def plot_risk_metrics(self, risk_metrics: dict, figsize: tuple = (14, 8)):
        """绘制风险指标"""
        fig = plt.figure(figsize=figsize)
        gs = GridSpec(2, 2, figure=fig, hspace=0.3, wspace=0.3)

        # 关键指标
        ax1 = fig.add_subplot(gs[0, 0])
        key_metrics = {
            'Volatility': risk_metrics['volatility'],
            'Annualized Volatility': risk_metrics['annualized_volatility'],
            'Sharpe Ratio': risk_metrics['sharpe_ratio'],
            'Sortino Ratio': risk_metrics['sortino_ratio']
        }
        ax1.barh(list(key_metrics.keys()), list(key_metrics.values()), color='steelblue')
        ax1.set_title('Key Risk Metrics', fontweight='bold')
        ax1.grid(True, alpha=0.3, axis='x')

        # 回撤指标
        ax2 = fig.add_subplot(gs[0, 1])
        drawdown_metrics = {
            'Max Drawdown': abs(risk_metrics['max_drawdown']),
            'Calmar Ratio': risk_metrics['calmar_ratio']
        }
        ax2.barh(list(drawdown_metrics.keys()), list(drawdown_metrics.values()), color='coral')
        ax2.set_title('Drawdown Metrics', fontweight='bold')
        ax2.grid(True, alpha=0.3, axis='x')

        # VaR指标
        ax3 = fig.add_subplot(gs[1, 0])
        var_metrics = {
            'VaR 95%': abs(risk_metrics['var_95']),
            'VaR 99%': abs(risk_metrics['var_99']),
            'CVaR 95%': abs(risk_metrics['cvar_95']),
            'CVaR 99%': abs(risk_metrics['cvar_99'])
        }
        ax3.barh(list(var_metrics.keys()), list(var_metrics.values()), color='lightcoral')
        ax3.set_title('Value at Risk Metrics', fontweight='bold')
        ax3.grid(True, alpha=0.3, axis='x')

        # 分布特性
        ax4 = fig.add_subplot(gs[1, 1])
        distribution_metrics = {
            'Skewness': risk_metrics['skewness'],
            'Kurtosis': risk_metrics['kurtosis']
        }
        colors_dist = ['green' if v > 0 else 'red' for v in distribution_metrics.values()]
        ax4.barh(list(distribution_metrics.keys()), list(distribution_metrics.values()), color=colors_dist)
        ax4.set_title('Distribution Characteristics', fontweight='bold')
        ax4.grid(True, alpha=0.3, axis='x')
        ax4.axvline(x=0, color='black', linewidth=0.8)

        plt.tight_layout()
        return fig

    def plot_drawdown(self, prices: pd.Series, figsize: tuple = (14, 6)):
        """绘制回撤图"""
        cumulative_returns = (1 + prices.pct_change()).cumprod()
        running_max = cumulative_returns.expanding().max()
        drawdown = (cumulative_returns - running_max) / running_max

        fig, ax = plt.subplots(figsize=figsize)

        ax.fill_between(drawdown.index, drawdown, 0, alpha=0.3, color='red', label='Drawdown')
        ax.plot(drawdown.index, drawdown, color='darkred', linewidth=1.5)

        ax.set_title('Cumulative Drawdown', fontweight='bold', fontsize=14)
        ax.set_xlabel('Date', fontsize=12)
        ax.set_ylabel('Drawdown Rate', fontsize=12)
        ax.legend(fontsize=10)
        ax.grid(True, alpha=0.3)

        plt.tight_layout()
        return fig

    def plot_monte_carlo(self, simulations: np.ndarray, current_price: float, figsize: tuple = (12, 6)):
        """绘制蒙特卡洛模拟结果"""
        fig, ax = plt.subplots(figsize=figsize)

        for i in range(min(100, simulations.shape[0])):
            ax.plot(simulations[i, :], alpha=0.1, color='blue')

        mean_path = simulations.mean(axis=0)
        percentile_5 = np.percentile(simulations, 5, axis=0)
        percentile_95 = np.percentile(simulations, 95, axis=0)

        ax.plot(mean_path, color='red', linewidth=2, label='Mean Path')
        ax.plot(percentile_5, color='orange', linewidth=2, linestyle='--', label='5th Percentile')
        ax.plot(percentile_95, color='orange', linewidth=2, linestyle='--', label='95th Percentile')
        ax.fill_between(range(len(mean_path)), percentile_5, percentile_95, alpha=0.2, color='orange')

        ax.axhline(y=current_price, color='green', linestyle='--', linewidth=2, label='Current Price')

        ax.set_title('Monte Carlo Simulation - Stock Price Forecast', fontweight='bold', fontsize=14)
        ax.set_xlabel('Trading Days', fontsize=12)
        ax.set_ylabel('Price ($)', fontsize=12)
        ax.legend(fontsize=10)
        ax.grid(True, alpha=0.3)

        plt.tight_layout()
        return fig

    def plot_correlation_matrix(self, returns_df: pd.DataFrame, figsize: tuple = (10, 8)):
        """绘制相关性矩阵"""
        fig, ax = plt.subplots(figsize=figsize)

        corr_matrix = returns_df.corr()

        sns.heatmap(corr_matrix, annot=True, fmt='.2f', cmap='coolwarm',
                   center=0, square=True, linewidths=1, cbar_kws={"shrink": 0.8},
                   ax=ax, vmin=-1, vmax=1)

        ax.set_title('Asset Returns Correlation Matrix', fontweight='bold', fontsize=14)

        plt.tight_layout()
        return fig

    def plot_efficient_frontier(self, results: np.ndarray, figsize: tuple = (12, 8)):
        """绘制有效前沿"""
        fig, ax = plt.subplots(figsize=figsize)

        scatter = ax.scatter(results[0, :], results[1, :], c=results[2, :],
                           cmap='viridis', alpha=0.5, s=50)

        max_sharpe_idx = np.argmax(results[2, :])
        ax.scatter(results[0, max_sharpe_idx], results[1, max_sharpe_idx],
                  color='red', s=500, marker='*', edgecolors='black', linewidth=2,
                  label='Optimal Portfolio', zorder=5)

        ax.set_title('Efficient Frontier - Risk vs Return', fontweight='bold', fontsize=14)
        ax.set_xlabel('Risk (Annualized Volatility)', fontsize=12)
        ax.set_ylabel('Return (Annualized Return)', fontsize=12)

        cbar = plt.colorbar(scatter, ax=ax)
        cbar.set_label('Sharpe Ratio', fontsize=10)

        ax.legend(fontsize=10)
        ax.grid(True, alpha=0.3)

        plt.tight_layout()
        return fig