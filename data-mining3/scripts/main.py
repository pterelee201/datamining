"""
股票市场预测与金融风险评估 - 主程序
"""

import os
import numpy as np
import pandas as pd
import torch
import logging
from datetime import datetime
import sys

# 添加项目根目录和src路径
project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(project_root, 'src'))

from data_loader import StockDataLoader, MultiStockDataLoader
from models import LSTMModel, BiLSTMModel, GRUModel, StockPricePredictor
from risk_assessment import RiskAssessment, MarketStabilityAnalysis, PortfolioRiskAnalysis
from visualization import StockVisualization, RiskVisualization

# 配置日志
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('/home/peterlee201/data-mining3/logs/main.log'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)


class StockPredictionPipeline:
    """股票预测管道"""
    
    def __init__(self, ticker: str, start_date: str = None, end_date: str = None):
        """初始化管道"""
        self.ticker = ticker
        self.start_date = start_date
        self.end_date = end_date
        
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        logger.info(f"使用设备: {self.device}")
        
        self.data_loader = StockDataLoader(ticker, start_date, end_date)
        self.viz = StockVisualization()
        self.risk_viz = RiskVisualization()
        
        self.raw_data = None
        self.processed_data = None
        self.normalized_data = None
        self.models = {}
    
    def load_and_preprocess_data(self):
        """加载并预处理数据"""
        logger.info(f"开始加载和预处理 {self.ticker} 的数据...")
        
        # 下载数据
        self.raw_data = self.data_loader.download_data()
        
        # 预处理
        self.processed_data = self.data_loader.preprocess()
        
        # 归一化
        self.normalized_data = self.data_loader.normalize_data(self.processed_data)
        
        logger.info(f"数据加载完成: {self.raw_data.shape[0]} 行数据")
        
        return self.processed_data
    
    def create_sequences(self, seq_length: int = 60):
        """创建序列数据"""
        logger.info(f"创建长度为 {seq_length} 的序列...")
        
        close_prices = self.normalized_data[['Close']].values
        X, y = self.data_loader.create_sequences(close_prices, seq_length)
        
        # 划分训练、验证、测试集
        train_size = int(len(X) * 0.7)
        val_size = int(len(X) * 0.15)
        
        X_train = X[:train_size]
        y_train = y[:train_size]
        
        X_val = X[train_size:train_size + val_size]
        y_val = y[train_size:train_size + val_size]
        
        X_test = X[train_size + val_size:]
        y_test = y[train_size + val_size:]
        
        logger.info(f"训练集: {X_train.shape}, 验证集: {X_val.shape}, 测试集: {X_test.shape}")
        
        return (X_train, y_train), (X_val, y_val), (X_test, y_test)
    
    def train_models(self, train_data, val_data, epochs: int = 50, batch_size: int = 32):
        """训练多个模型"""
        X_train, y_train = train_data
        X_val, y_val = val_data
        
        input_size = X_train.shape[2]
        
        model_configs = {
            'LSTM': LSTMModel(input_size=input_size, hidden_size=64, num_layers=2),
            'BiLSTM': BiLSTMModel(input_size=input_size, hidden_size=64, num_layers=2),
            'GRU': GRUModel(input_size=input_size, hidden_size=64, num_layers=2)
        }
        
        for model_name, model in model_configs.items():
            logger.info(f"\n开始训练 {model_name} 模型...")
            
            predictor = StockPricePredictor(model, device=self.device, learning_rate=0.001)
            predictor.fit(X_train, y_train, X_val, y_val, 
                         epochs=epochs, batch_size=batch_size, patience=10)
            
            self.models[model_name] = predictor
            
            # 保存模型
            model_path = f'/home/peterlee201/data-mining3/models/{self.ticker}_{model_name}.pt'
            predictor.save_model(model_path)
    
    def evaluate_models(self, test_data):
        """评估所有模型"""
        X_test, y_test = test_data
        
        results = {}
        for model_name, predictor in self.models.items():
            logger.info(f"\n评估 {model_name} 模型...")
            metrics = predictor.evaluate(X_test, y_test)
            results[model_name] = metrics
        
        return results
    
    def generate_predictions(self, test_data, scaler):
        """生成预测"""
        X_test, y_test = test_data
        
        predictions = {}
        for model_name, predictor in self.models.items():
            logger.info(f"生成 {model_name} 预测...")
            pred = predictor.predict(X_test)
            
            # 反归一化 - 需要匹配scaler的列数（7列）
            # scaler被拟合在: ['Close', 'Volume', 'SMA_5', 'SMA_20', 'RSI', 'MACD', 'ATR']
            pred_padded = np.column_stack([pred, np.zeros((len(pred), 6))])
            y_test_padded = np.column_stack([y_test.reshape(-1, 1), np.zeros((len(y_test), 6))])
            
            pred_rescaled = scaler.inverse_transform(pred_padded)[:, 0]
            y_test_rescaled = scaler.inverse_transform(y_test_padded)[:, 0]
            
            predictions[model_name] = {
                'actual': y_test_rescaled,
                'predicted': pred_rescaled
            }
        
        return predictions
    
    def risk_assessment(self):
        """进行风险评估"""
        logger.info("\n开始风险评估...")
        
        returns = self.raw_data['Close'].pct_change().dropna()
        
        # 风险指标
        risk_assessor = RiskAssessment(returns)
        risk_metrics = risk_assessor.get_comprehensive_risk_metrics()
        
        # 市场稳定性
        stability_analyzer = MarketStabilityAnalysis(self.raw_data['Close'])
        stability_score = stability_analyzer.get_stability_score()
        
        logger.info(f"市场稳定性得分: {stability_score:.2f}/100")
        
        # 蒙特卡洛模拟
        logger.info("执行蒙特卡洛模拟...")
        simulations = stability_analyzer.monte_carlo_simulation(n_simulations=1000, n_days=20)
        
        # 压力测试
        stress_scenarios = {
            '小幅下跌(-5%)': -0.05,
            '中幅下跌(-10%)': -0.10,
            '大幅下跌(-20%)': -0.20,
            '小幅上涨(+5%)': 0.05,
            '中幅上涨(+10%)': 0.10,
            '大幅上涨(+20%)': 0.20
        }
        stress_results = stability_analyzer.market_stress_test(stress_scenarios)
        
        return {
            'risk_metrics': risk_metrics,
            'stability_score': stability_score,
            'simulations': simulations,
            'stress_results': stress_results
        }
    
    def visualize_results(self, predictions: dict, risk_data: dict):
        """可视化结果"""
        logger.info("\n生成可视化图表...")
        
        output_dir = '/home/peterlee201/data-mining3/results'
        os.makedirs(output_dir, exist_ok=True)
        
        # 1. 股票价格与技术指标
        fig1 = self.viz.plot_stock_price(self.raw_data, self.ticker)
        fig1.savefig(f'{output_dir}/{self.ticker}_price_trend.png', dpi=300, bbox_inches='tight')
        
        fig2 = self.viz.plot_technical_indicators(self.processed_data, self.ticker)
        fig2.savefig(f'{output_dir}/{self.ticker}_technical_indicators.png', dpi=300, bbox_inches='tight')
        
        # 2. 收益率分布
        returns = self.raw_data['Close'].pct_change().dropna()
        fig3 = self.viz.plot_returns_distribution(returns, self.ticker)
        fig3.savefig(f'{output_dir}/{self.ticker}_returns_distribution.png', dpi=300, bbox_inches='tight')
        
        # 3. 预测结果
        for model_name, pred_data in predictions.items():
            fig = self.viz.plot_predictions_vs_actual(
                pred_data['actual'], 
                pred_data['predicted']
            )
            fig.savefig(f'{output_dir}/{self.ticker}_{model_name}_predictions.png', dpi=300, bbox_inches='tight')
            
            # 残差图
            fig_residual = self.viz.plot_residuals(pred_data['actual'], pred_data['predicted'])
            fig_residual.savefig(f'{output_dir}/{self.ticker}_{model_name}_residuals.png', dpi=300, bbox_inches='tight')
        
        # 4. 风险评估
        fig_risk = self.risk_viz.plot_risk_metrics(risk_data['risk_metrics'])
        fig_risk.savefig(f'{output_dir}/{self.ticker}_risk_metrics.png', dpi=300, bbox_inches='tight')
        
        fig_drawdown = self.risk_viz.plot_drawdown(self.raw_data['Close'])
        fig_drawdown.savefig(f'{output_dir}/{self.ticker}_drawdown.png', dpi=300, bbox_inches='tight')
        
        # 5. 蒙特卡洛
        fig_mc = self.risk_viz.plot_monte_carlo(
            risk_data['simulations'],
            self.raw_data['Close'].iloc[-1]
        )
        fig_mc.savefig(f'{output_dir}/{self.ticker}_monte_carlo.png', dpi=300, bbox_inches='tight')
        
        logger.info(f"所有图表已保存到 {output_dir}")
    
    def run_full_pipeline(self, epochs: int = 50, batch_size: int = 32, seq_length: int = 60):
        """运行完整管道"""
        logger.info(f"\n{'='*60}")
        logger.info(f"股票预测管道: {self.ticker}")
        logger.info(f"{'='*60}")
        
        # 1. 数据加载与预处理
        self.load_and_preprocess_data()
        
        # 2. 创建序列
        train_data, val_data, test_data = self.create_sequences(seq_length)
        
        # 3. 训练模型
        self.train_models(train_data, val_data, epochs, batch_size)
        
        # 4. 评估模型
        eval_results = self.evaluate_models(test_data)
        
        # 5. 生成预测
        predictions = self.generate_predictions(test_data, self.data_loader.scaler)
        
        # 6. 风险评估
        risk_data = self.risk_assessment()
        
        # 7. 可视化
        self.visualize_results(predictions, risk_data)
        
        logger.info(f"\n{'='*60}")
        logger.info("管道执行完成！")
        logger.info(f"{'='*60}")
        
        return {
            'predictions': predictions,
            'risk_metrics': risk_data
        }


def main():
    """主函数"""
    
    # 选择股票代码
    tickers = ['AAPL', 'MSFT', 'GOOGL']
    
    for ticker in tickers:
        try:
            logger.info(f"\n\n{'#'*60}")
            logger.info(f"处理股票: {ticker}")
            logger.info(f"{'#'*60}")
            
            pipeline = StockPredictionPipeline(
                ticker=ticker,
                start_date='2020-01-01',
                end_date=None
            )
            
            results = pipeline.run_full_pipeline(
                epochs=50,
                batch_size=32,
                seq_length=60
            )
            
        except Exception as e:
            logger.error(f"处理 {ticker} 时出错: {e}", exc_info=True)


if __name__ == '__main__':
    main()
