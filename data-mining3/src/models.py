"""
PyTorch 时间序列预测模型
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
import numpy as np
import pandas as pd
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import logging
from tqdm import tqdm

logger = logging.getLogger(__name__)


class LSTMModel(nn.Module):
    """LSTM模型用于时间序列预测"""
    
    def __init__(self, input_size: int, hidden_size: int = 64, 
                 num_layers: int = 2, output_size: int = 1, dropout: float = 0.2):
        """
        初始化LSTM模型
        
        Args:
            input_size: 输入特征数
            hidden_size: LSTM隐层大小
            num_layers: LSTM层数
            output_size: 输出大小
            dropout: Dropout比例
        """
        super(LSTMModel, self).__init__()
        
        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0
        )
        
        self.fc = nn.Sequential(
            nn.Linear(hidden_size, hidden_size // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_size // 2, output_size)
        )
    
    def forward(self, x):
        """前向传播"""
        lstm_out, _ = self.lstm(x)
        # 取最后一个时间步的输出
        last_output = lstm_out[:, -1, :]
        output = self.fc(last_output)
        return output


class BiLSTMModel(nn.Module):
    """双向LSTM模型"""
    
    def __init__(self, input_size: int, hidden_size: int = 64,
                 num_layers: int = 2, output_size: int = 1, dropout: float = 0.2):
        """初始化双向LSTM模型"""
        super(BiLSTMModel, self).__init__()
        
        self.bilstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout if num_layers > 1 else 0
        )
        
        self.fc = nn.Sequential(
            nn.Linear(hidden_size * 2, hidden_size),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_size, output_size)
        )
    
    def forward(self, x):
        """前向传播"""
        lstm_out, _ = self.bilstm(x)
        last_output = lstm_out[:, -1, :]
        output = self.fc(last_output)
        return output


class GRUModel(nn.Module):
    """GRU模型"""
    
    def __init__(self, input_size: int, hidden_size: int = 64,
                 num_layers: int = 2, output_size: int = 1, dropout: float = 0.2):
        """初始化GRU模型"""
        super(GRUModel, self).__init__()
        
        self.gru = nn.GRU(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0
        )
        
        self.fc = nn.Sequential(
            nn.Linear(hidden_size, hidden_size // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_size // 2, output_size)
        )
    
    def forward(self, x):
        """前向传播"""
        gru_out, _ = self.gru(x)
        last_output = gru_out[:, -1, :]
        output = self.fc(last_output)
        return output


class StockPricePredictor:
    """股票价格预测器"""
    
    def __init__(self, model: nn.Module, device: torch.device = None, 
                 learning_rate: float = 0.001):
        """
        初始化预测器
        
        Args:
            model: PyTorch模型
            device: 计算设备
            learning_rate: 学习率
        """
        self.device = device or torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.model = model.to(self.device)
        self.optimizer = optim.Adam(self.model.parameters(), lr=learning_rate)
        self.criterion = nn.MSELoss()
        self.train_losses = []
        self.val_losses = []
        
        logger.info(f"使用设备: {self.device}")
        logger.info(f"模型参数数量: {self._count_parameters()}")
    
    def _count_parameters(self):
        """计算模型参数数量"""
        return sum(p.numel() for p in self.model.parameters() if p.requires_grad)
    
    def train_epoch(self, train_loader: DataLoader):
        """训练一个epoch"""
        self.model.train()
        total_loss = 0
        
        for X_batch, y_batch in tqdm(train_loader, desc="训练中"):
            X_batch = X_batch.to(self.device).float()
            y_batch = y_batch.to(self.device).float().unsqueeze(1)
            
            # 前向传播
            predictions = self.model(X_batch)
            loss = self.criterion(predictions, y_batch)
            
            # 反向传播
            self.optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
            self.optimizer.step()
            
            total_loss += loss.item()
        
        avg_loss = total_loss / len(train_loader)
        self.train_losses.append(avg_loss)
        return avg_loss
    
    def validate(self, val_loader: DataLoader):
        """验证模型"""
        self.model.eval()
        total_loss = 0
        
        with torch.no_grad():
            for X_batch, y_batch in val_loader:
                X_batch = X_batch.to(self.device).float()
                y_batch = y_batch.to(self.device).float().unsqueeze(1)
                
                predictions = self.model(X_batch)
                loss = self.criterion(predictions, y_batch)
                total_loss += loss.item()
        
        avg_loss = total_loss / len(val_loader)
        self.val_losses.append(avg_loss)
        return avg_loss
    
    def fit(self, X_train: np.ndarray, y_train: np.ndarray,
            X_val: np.ndarray = None, y_val: np.ndarray = None,
            epochs: int = 100, batch_size: int = 32, patience: int = 10):
        """
        训练模型
        
        Args:
            X_train: 训练数据
            y_train: 训练标签
            X_val: 验证数据
            y_val: 验证标签
            epochs: 训练轮数
            batch_size: 批处理大小
            patience: 早停耐心值
        """
        # 创建数据加载器
        train_dataset = TensorDataset(torch.FloatTensor(X_train), torch.FloatTensor(y_train))
        train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
        
        best_val_loss = float('inf')
        patience_counter = 0
        
        for epoch in range(epochs):
            train_loss = self.train_epoch(train_loader)
            
            if X_val is not None and y_val is not None:
                val_dataset = TensorDataset(torch.FloatTensor(X_val), torch.FloatTensor(y_val))
                val_loader = DataLoader(val_dataset, batch_size=batch_size)
                val_loss = self.validate(val_loader)
                
                logger.info(f"Epoch {epoch+1}/{epochs} - Train Loss: {train_loss:.6f}, Val Loss: {val_loss:.6f}")
                
                # 早停
                if val_loss < best_val_loss:
                    best_val_loss = val_loss
                    patience_counter = 0
                else:
                    patience_counter += 1
                    if patience_counter >= patience:
                        logger.info(f"早停: 在epoch {epoch+1}停止训练")
                        break
            else:
                logger.info(f"Epoch {epoch+1}/{epochs} - Train Loss: {train_loss:.6f}")
    
    def predict(self, X: np.ndarray) -> np.ndarray:
        """预测"""
        self.model.eval()
        
        X_tensor = torch.FloatTensor(X).to(self.device)
        
        with torch.no_grad():
            predictions = self.model(X_tensor)
        
        return predictions.cpu().numpy()
    
    def evaluate(self, X_test: np.ndarray, y_test: np.ndarray) -> dict:
        """评估模型"""
        y_pred = self.predict(X_test)
        
        metrics = {
            'mse': mean_squared_error(y_test, y_pred),
            'rmse': np.sqrt(mean_squared_error(y_test, y_pred)),
            'mae': mean_absolute_error(y_test, y_pred),
            'r2': r2_score(y_test, y_pred)
        }
        
        logger.info(f"模型评估结果:")
        for key, value in metrics.items():
            logger.info(f"  {key.upper()}: {value:.6f}")
        
        return metrics
    
    def save_model(self, filepath: str):
        """保存模型"""
        torch.save(self.model.state_dict(), filepath)
        logger.info(f"模型已保存到: {filepath}")
    
    def load_model(self, filepath: str):
        """加载模型"""
        self.model.load_state_dict(torch.load(filepath, map_location=self.device))
        logger.info(f"模型已从以下位置加载: {filepath}")


class EnsemblePredictor:
    """集成预测器（多模型集成）"""
    
    def __init__(self, models: dict, device: torch.device = None):
        """
        初始化集成预测器
        
        Args:
            models: 模型字典 {'model_name': model_instance}
            device: 计算设备
        """
        self.device = device or torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.models = {name: model.to(self.device) for name, model in models.items()}
    
    def predict(self, X: np.ndarray, weights: dict = None) -> np.ndarray:
        """
        集成预测
        
        Args:
            X: 输入数据
            weights: 模型权重字典
        """
        predictions = {}
        X_tensor = torch.FloatTensor(X).to(self.device)
        
        for name, model in self.models.items():
            model.eval()
            with torch.no_grad():
                pred = model(X_tensor).cpu().numpy()
            predictions[name] = pred
        
        if weights is None:
            weights = {name: 1/len(self.models) for name in self.models}
        
        ensemble_pred = np.zeros_like(predictions[list(predictions.keys())[0]])
        for name, weight in weights.items():
            ensemble_pred += predictions[name] * weight
        
        return ensemble_pred
