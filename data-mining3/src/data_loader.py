"""
股票数据加载与预处理模块
"""

import numpy as np
import pandas as pd
import yfinance as yf
from sklearn.preprocessing import MinMaxScaler, StandardScaler
from datetime import datetime, timedelta
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class StockDataLoader:
    """股票数据加载与预处理类"""
    
    def __init__(self, ticker: str, start_date: str = None, end_date: str = None):
        """
        初始化数据加载器
        
        Args:
            ticker: 股票代码（如 'AAPL', 'MSFT'）
            start_date: 开始日期 (YYYY-MM-DD)
            end_date: 结束日期 (YYYY-MM-DD)
        """
        self.ticker = ticker
        self.end_date = end_date or datetime.now().strftime('%Y-%m-%d')
        self.start_date = start_date or (datetime.now() - timedelta(days=3650)).strftime('%Y-%m-%d')
        
        self.raw_data = None
        self.processed_data = None
        self.scaler = MinMaxScaler(feature_range=(0, 1))
        self.scaler_open_high_low = StandardScaler()

    def download_data(self) -> pd.DataFrame:
        """下载股票数据"""

        logger.info(
            f"正在下载 {self.ticker} 从 {self.start_date} 到 {self.end_date} 的数据..."
        )

        try:

            self.raw_data = yf.download(
                self.ticker,
                start=self.start_date,
                end=self.end_date,
                progress=False,
                auto_adjust=True
            )

            # ===== 扁平化 MultiIndex =====
            if isinstance(self.raw_data.columns, pd.MultiIndex):
                logger.info(
                    f"发现 MultiIndex: {self.raw_data.columns.names}"
                )

                self.raw_data.columns = (
                    self.raw_data.columns.get_level_values(0)
                )

                logger.info(
                    f"扁平化后列名: {self.raw_data.columns.tolist()}"
                )

            logger.info(
                f"Close类型: {type(self.raw_data['Close'])}"
            )

            logger.info(
                f"成功下载 {len(self.raw_data)} 条记录"
            )

            return self.raw_data

        except Exception as e:
            logger.error(f"下载数据失败: {e}")
            raise
    
    def add_technical_indicators(self, df: pd.DataFrame) -> pd.DataFrame:
        """添加技术指标"""
        # SMA（简单移动平均）
        df['SMA_5'] = df['Close'].rolling(window=5).mean()
        df['SMA_10'] = df['Close'].rolling(window=10).mean()
        df['SMA_20'] = df['Close'].rolling(window=20).mean()
        
        # EMA（指数移动平均）
        df['EMA_12'] = df['Close'].ewm(span=12, adjust=False).mean()
        df['EMA_26'] = df['Close'].ewm(span=26, adjust=False).mean()
        
        # MACD
        df['MACD'] = df['EMA_12'] - df['EMA_26']
        df['Signal_Line'] = df['MACD'].ewm(span=9, adjust=False).mean()
        df['MACD_Histogram'] = df['MACD'] - df['Signal_Line']
        
        # RSI（相对强弱指数）
        df['RSI'] = self._calculate_rsi(df['Close'])
        
        # 布林带
        df['BB_Middle'] = df['Close'].rolling(window=20).mean()
        bb_std = df['Close'].rolling(window=20).std()
        df['BB_Upper'] = df['BB_Middle'] + (bb_std * 2)
        df['BB_Lower'] = df['BB_Middle'] - (bb_std * 2)
        
        # ATR（真实范围平均）
        df['ATR'] = self._calculate_atr(df)
        
        # 日收益率
        df['Daily_Return'] = df['Close'].pct_change()
        
        # 价格波动率（标准差）
        df['Volatility'] = df['Daily_Return'].rolling(window=20).std()
        
        return df
    
    @staticmethod
    def _calculate_rsi(prices, period=14):
        """计算RSI指标"""
        delta = prices.diff()
        gain = (delta.where(delta > 0, 0)).rolling(window=period).mean()
        loss = (-delta.where(delta < 0, 0)).rolling(window=period).mean()
        rs = gain / loss
        rsi = 100 - (100 / (1 + rs))
        return rsi
    
    @staticmethod
    def _calculate_atr(df, period=14):
        """计算ATR指标"""
        df_copy = df.copy()
        df_copy['TR'] = np.maximum(
            df_copy['High'] - df_copy['Low'],
            np.maximum(
                abs(df_copy['High'] - df_copy['Close'].shift()),
                abs(df_copy['Low'] - df_copy['Close'].shift())
            )
        )
        atr = df_copy['TR'].rolling(window=period).mean()
        return atr
    
    def preprocess(self) -> pd.DataFrame:
        """数据预处理"""
        if self.raw_data is None:
            self.download_data()
        
        df = self.raw_data.copy()
        
        # 移除无关列
        df = df[['Open', 'High', 'Low', 'Close', 'Volume']]
        
        # 处理缺失值
        df = df.dropna()
        
        # 添加技术指标
        df = self.add_technical_indicators(df)
        
        # 移除含有NaN的行
        df = df.dropna()
        
        self.processed_data = df
        logger.info(f"数据预处理完成，最终数据集大小: {df.shape}")
        
        return df
    
    def normalize_data(self, df: pd.DataFrame, columns: list = None):
        """数据归一化"""
        if columns is None:
            columns = ['Close', 'Volume', 'SMA_5', 'SMA_20', 'RSI', 'MACD', 'ATR']
        
        df_normalized = df.copy()
        
        # 只对数值列进行归一化
        numeric_cols = df[columns].select_dtypes(include=[np.number]).columns
        
        scaled_data = self.scaler.fit_transform(df[numeric_cols])
        df_normalized[numeric_cols] = scaled_data
        
        return df_normalized
    
    def create_sequences(self, data: np.ndarray, seq_length: int = 60):
        """创建序列数据用于LSTM"""
        X, y = [], []
        
        for i in range(len(data) - seq_length):
            X.append(data[i:i + seq_length])
            y.append(data[i + seq_length, 0])  # 假设关闭价格在第一列
        
        return np.array(X), np.array(y)
    
    def get_data(self, preprocess: bool = True, normalize: bool = True):
        """获取处理后的数据"""
        if preprocess:
            df = self.preprocess()
        else:
            df = self.raw_data
        
        if normalize:
            df = self.normalize_data(df)
        
        return df


class MultiStockDataLoader:
    """多只股票数据加载器"""
    
    def __init__(self, tickers: list, start_date: str = None, end_date: str = None):
        """初始化多股票加载器"""
        self.tickers = tickers
        self.start_date = start_date or (datetime.now() - timedelta(days=3650)).strftime('%Y-%m-%d')
        self.end_date = end_date or datetime.now().strftime('%Y-%m-%d')
        self.data = {}
    
    def download_all(self):
        """下载所有股票数据"""
        for ticker in self.tickers:
            loader = StockDataLoader(ticker, self.start_date, self.end_date)
            self.data[ticker] = loader.download_data()
        
        return self.data
    
    def get_correlation_matrix(self):
        """获取股票间的相关性矩阵"""
        close_prices = pd.DataFrame({
            ticker: data['Close'] for ticker, data in self.data.items()
        })
        
        return close_prices.corr()
