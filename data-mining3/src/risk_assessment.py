"""
金融风险评估模块
"""

import numpy as np
import pandas as pd
from scipy import stats
import logging

logger = logging.getLogger(__name__)


class RiskAssessment:
    """风险评估类"""
    
    def __init__(self, returns: pd.Series, risk_free_rate: float = 0.02):
        """
        初始化风险评估
        
        Args:
            returns: 收益率时间序列
            risk_free_rate: 无风险利率
        """
        # 强制确保 returns 是标量 Series，不是 DataFrame（核心修复）
        if isinstance(returns, pd.DataFrame):
            returns = returns.iloc[:, 0]

        self.returns = returns
        self.risk_free_rate = risk_free_rate

    def volatility(self) -> float:
        """计算波动率（标准差）"""
        return float(self.returns.std())

    def annualized_volatility(self) -> float:
        """计算年化波动率"""
        return float(self.returns.std() * np.sqrt(252))  # 252个交易日

    def sharpe_ratio(self) -> float:
        """计算夏普比率"""
        excess_return = self.returns.mean() - self.risk_free_rate / 252
        return float((excess_return / self.returns.std()) * np.sqrt(252))

    def sortino_ratio(self) -> float:
        """计算索提诺比率（只考虑下行风险）"""
        excess_return = self.returns.mean() - self.risk_free_rate / 252
        downside_returns = self.returns[self.returns < 0]
        downside_std = downside_returns.std()

        # 提取标量值
        try:
            downside_std_val = float(downside_std)
        except (ValueError, TypeError):
            downside_std_val = 0

        if np.isnan(downside_std_val) or downside_std_val == 0:
            return 0.0

        return float((excess_return / downside_std_val) * np.sqrt(252))

    def max_drawdown(self) -> float:
        """计算最大回撤"""
        cumulative_returns = (1 + self.returns).cumprod()
        running_max = cumulative_returns.expanding().max()
        drawdown = (cumulative_returns - running_max) / running_max
        return float(drawdown.min())

    def calmar_ratio(self) -> float:
        """计算卡玛比率"""
        annual_return = self.returns.mean() * 252
        max_dd = abs(self.max_drawdown())

        if max_dd == 0:
            return 0.0

        return float(annual_return / max_dd)

    def var(self, confidence: float = 0.95) -> float:
        """
        计算风险价值(VaR)

        Args:
            confidence: 置信水平
        """
        return float(np.percentile(self.returns, (1 - confidence) * 100))

    def cvar(self, confidence: float = 0.95) -> float:
        """
        计算条件风险价值(CVaR/Expected Shortfall)

        Args:
            confidence: 置信水平
        """
        var = self.var(confidence)
        return float(self.returns[self.returns <= var].mean())

    def skewness(self) -> float:
        """计算偏度"""
        return float(stats.skew(self.returns))

    def kurtosis(self) -> float:
        """计算峰度"""
        return float(stats.kurtosis(self.returns))

    def get_comprehensive_risk_metrics(self) -> dict:
        """获取综合风险指标"""
        metrics = {
            'volatility': self.volatility(),
            'annualized_volatility': self.annualized_volatility(),
            'sharpe_ratio': self.sharpe_ratio(),
            'sortino_ratio': self.sortino_ratio(),
            'max_drawdown': self.max_drawdown(),
            'calmar_ratio': self.calmar_ratio(),
            'var_95': self.var(0.95),
            'var_99': self.var(0.99),
            'cvar_95': self.cvar(0.95),
            'cvar_99': self.cvar(0.99),
            'skewness': self.skewness(),
            'kurtosis': self.kurtosis()
        }

        logger.info("风险指标计算完成:")
        for key, value in metrics.items():
            logger.info(f"  {key}: {value:.6f}")

        return metrics


class MarketStabilityAnalysis:
    """市场稳定性分析"""

    def __init__(self, prices: pd.Series):
        """
        初始化市场稳定性分析

        Args:
            prices: 价格时间序列
        """
        # 强制确保是 Series
        if isinstance(prices, pd.DataFrame):
            prices = prices.iloc[:, 0]

        self.prices = prices
        self.returns = prices.pct_change().dropna()

    def calculate_hurst_exponent(self, lags: np.ndarray = None) -> float:
        """
        计算赫斯特指数（衡量时间序列的自相似性）

        Args:
            lags: 延迟数组
        """
        if lags is None:
            lags = np.arange(10, 200)

        taus = []
        for lag in lags:
            # 计算粗粒化后的价格序列
            tau = np.sqrt(np.mean(np.diff(self.prices[::lag]) ** 2))
            taus.append(tau)

        # 计算赫斯特指数
        poly = np.polyfit(np.log(lags), np.log(taus), 1)
        hurst = poly[0] * 2

        return float(hurst)

    def calculate_entropy(self) -> float:
        """计算信息熵（衡量市场无序程度）"""
        # 将收益率离散化
        bins = np.linspace(self.returns.min(), self.returns.max(), 50)
        counts, _ = np.histogram(self.returns, bins)

        # 计算概率
        probabilities = counts / len(self.returns)
        probabilities = probabilities[probabilities > 0]

        # 计算熵
        entropy = -np.sum(probabilities * np.log2(probabilities))
        return float(entropy)

    def autocorrelation_analysis(self, max_lag: int = 20) -> dict:
        """
        自相关分析

        Args:
            max_lag: 最大延迟
        """
        from statsmodels.graphics.tsaplots import acf

        acf_values = acf(self.returns, nlags=max_lag)

        return {
            'acf': acf_values,
            'significant_lags': np.where(np.abs(acf_values) > 1.96/np.sqrt(len(self.returns)))[0]
        }

    def get_stability_score(self) -> float:
        """
        获取市场稳定性得分 (0-100)
        较低的波动率和较高的自相关性表示更稳定的市场
        """
        volatility = self.returns.std()
        hurst = self.calculate_hurst_exponent()
        entropy = self.calculate_entropy()

        # 归一化
        norm_volatility = 100 * np.exp(-volatility * 10)  # 波动率越低，得分越高
        norm_hurst = 50 * (1 + hurst)  # 赫斯特指数接近0.5表示随机游走（不稳定）
        norm_entropy = 100 - (entropy / np.log2(50) * 100)  # 熵越低，得分越高

        # 综合得分
        score = (norm_volatility + norm_hurst + norm_entropy) / 3

        return float(np.clip(score, 0, 100))

    def market_stress_test(self, scenarios: dict) -> dict:
        """
        市场压力测试

        Args:
            scenarios: 场景字典 {'scenario_name': shock_percentage}
        """
        results = {}
        current_price = self.prices.iloc[-1]

        for scenario_name, shock in scenarios.items():
            stressed_price = current_price * (1 + shock)
            stressed_return = (stressed_price - current_price) / current_price

            results[scenario_name] = {
                'stressed_price': float(stressed_price),
                'stressed_return': float(stressed_return),
                'percentile_rank': float(stats.percentileofscore(self.returns, stressed_return))
            }

        return results

    def monte_carlo_simulation(self, n_simulations: int = 1000,
                              n_days: int = 20) -> np.ndarray:
        """
        蒙特卡洛模拟

        Args:
            n_simulations: 模拟次数
            n_days: 预测天数
        """
        mean_return = self.returns.mean()
        std_return = self.returns.std()

        simulations = np.zeros((n_simulations, n_days))
        current_price = self.prices.iloc[-1]

        for i in range(n_simulations):
            price = current_price
            for j in range(n_days):
                daily_return = np.random.normal(mean_return, std_return)
                price = price * (1 + daily_return)
                simulations[i, j] = price

        return simulations

    def calculate_correlation_stability(self, window: int = 60) -> float:
        """
        计算相关性稳定性（通过滚动窗口自相关）
        """
        rolling_autocorr = []
        for i in range(len(self.returns) - window):
            window_data = self.returns.iloc[i:i+window]
            autocorr = window_data.autocorr(lag=1)
            rolling_autocorr.append(autocorr)

        # 相关性稳定性：各个窗口自相关的标准差越小，稳定性越高
        stability = 1 / (1 + np.std(rolling_autocorr))

        return float(np.clip(stability, 0, 1))


class PortfolioRiskAnalysis:
    """投资组合风险分析"""

    def __init__(self, returns_df: pd.DataFrame, weights: np.ndarray = None):
        """
        初始化投资组合分析

        Args:
            returns_df: 收益率DataFrame（每列为一个资产）
            weights: 权重数组
        """
        self.returns_df = returns_df
        self.n_assets = len(returns_df.columns)

        if weights is None:
            self.weights = np.array([1/self.n_assets] * self.n_assets)
        else:
            self.weights = weights / np.sum(weights)

    def portfolio_return(self) -> float:
        """计算投资组合收益"""
        return float(np.sum(self.returns_df.mean() * self.weights) * 252)

    def portfolio_volatility(self) -> float:
        """计算投资组合波动率"""
        cov_matrix = self.returns_df.cov() * 252
        portfolio_var = np.dot(self.weights, np.dot(cov_matrix, self.weights))
        return float(np.sqrt(portfolio_var))

    def portfolio_sharpe_ratio(self, risk_free_rate: float = 0.02) -> float:
        """计算投资组合夏普比率"""
        return float((self.portfolio_return() - risk_free_rate) / self.portfolio_volatility())

    def value_at_risk(self, confidence: float = 0.95) -> float:
        """计算投资组合VaR"""
        portfolio_returns = self.returns_df @ self.weights
        return float(np.percentile(portfolio_returns, (1 - confidence) * 100))

    def efficient_frontier(self, n_portfolios: int = 5000) -> tuple:
        """
        生成有效前沿

        Args:
            n_portfolios: 要生成的投资组合数
        """
        results = np.zeros((3, n_portfolios))

        for i in range(n_portfolios):
            weights = np.random.random(self.n_assets)
            weights /= np.sum(weights)

            # 计算收益和风险
            portfolio_return = np.sum(self.returns_df.mean() * weights) * 252
            cov_matrix = self.returns_df.cov() * 252
            portfolio_std = np.sqrt(np.dot(weights, np.dot(cov_matrix, weights)))

            results[0, i] = float(portfolio_std)
            results[1, i] = float(portfolio_return)
            results[2, i] = float((portfolio_return - 0.02) / portfolio_std)  # Sharpe ratio

        return results