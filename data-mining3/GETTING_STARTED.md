# 快速开始指南

## 🎯 5分钟快速体验

### 第一步：安装依赖 (2分钟)

```bash
cd /home/peterlee201/data-mining3

# 使用自动安装脚本
bash install.sh

# 或手动安装
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

### 第二步：运行演示 (2分钟)

```bash
# 激活虚拟环境
source venv/bin/activate

# 运行演示脚本
python scripts/demo.py
```

### 第三步：查看结果 (1分钟)

```bash
# 查看生成的图表
ls results/

# 打开任意PNG文件查看
```

---

## 📚 详细教程

### 1️⃣ 单个股票分析

```python
import sys
sys.path.insert(0, 'src')

from data_loader import StockDataLoader
from risk_assessment import RiskAssessment

# 加载数据
loader = StockDataLoader('AAPL', start_date='2023-01-01')
data = loader.download_data()
processed = loader.preprocess()

# 计算风险指标
returns = processed['Close'].pct_change().dropna()
risk = RiskAssessment(returns)
metrics = risk.get_comprehensive_risk_metrics()

print(f"夏普比率: {metrics['sharpe_ratio']:.4f}")
print(f"最大回撤: {metrics['max_drawdown']:.2%}")
```

### 2️⃣ 模型训练与预测

```python
import torch
import numpy as np
from models import LSTMModel, StockPricePredictor

# 准备数据
X_train, y_train = ...  # 序列数据
X_test, y_test = ...

# 创建模型
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
model = LSTMModel(input_size=5, hidden_size=64, num_layers=2)
predictor = StockPricePredictor(model, device=device)

# 训练
predictor.fit(X_train, y_train, epochs=50, batch_size=32)

# 预测
predictions = predictor.predict(X_test)

# 评估
metrics = predictor.evaluate(X_test, y_test)
print(f"R² = {metrics['r2']:.4f}")
```

### 3️⃣ 风险评估与压力测试

```python
from risk_assessment import MarketStabilityAnalysis

# 市场稳定性
stability = MarketStabilityAnalysis(data['Close'])
score = stability.get_stability_score()

# 压力测试
stress_scenarios = {
    '下跌-10%': -0.10,
    '下跌-20%': -0.20,
    '上涨+10%': 0.10
}
results = stability.market_stress_test(stress_scenarios)

# 蒙特卡洛模拟
simulations = stability.monte_carlo_simulation(n_simulations=1000)
```

### 4️⃣ 投资组合优化

```python
from risk_assessment import PortfolioRiskAnalysis
import pandas as pd

# 多只股票收益率
returns_df = pd.DataFrame({
    'AAPL': aapl_returns,
    'MSFT': msft_returns,
    'GOOGL': googl_returns
})

# 投资组合分析
portfolio = PortfolioRiskAnalysis(returns_df)

# 有效前沿
results = portfolio.efficient_frontier(n_portfolios=5000)
```

### 5️⃣ 可视化

```python
from visualization import StockVisualization, RiskVisualization

viz = StockVisualization()
risk_viz = RiskVisualization()

# 技术指标
fig = viz.plot_technical_indicators(processed, 'AAPL')
fig.savefig('technical.png')

# 风险指标
fig = risk_viz.plot_risk_metrics(risk_metrics)
fig.savefig('risk.png')

# 蒙特卡洛
fig = risk_viz.plot_monte_carlo(simulations, current_price)
fig.savefig('monte_carlo.png')
```

---

## 🔧 完整脚本运行

### 运行完整分析管道

```bash
# 训练模型并生成所有分析 (需要5-10分钟)
python scripts/main.py

# 输出文件位置:
# - 模型: models/
# - 图表: results/
# - 日志: logs/main.log
```

### 深度分析

```bash
# 单个股票、多股票对比、投资组合分析
python scripts/analysis.py
```

---

## 📊 生成的输出

### 图表示例

| 图表 | 说明 |
|------|------|
| price_trend.png | 股票价格趋势 |
| technical_indicators.png | 技术指标面板 |
| returns_distribution.png | 收益率分布 |
| predictions.png | 预测vs实际 |
| residuals.png | 残差诊断 |
| risk_metrics.png | 风险指标仪表 |
| drawdown.png | 回撤图 |
| monte_carlo.png | 蒙特卡洛模拟 |
| efficient_frontier.png | 有效前沿 |

### 模型输出

```
models/
├── AAPL_LSTM.pt        (LSTM模型)
├── AAPL_BiLSTM.pt      (双向LSTM模型)
├── AAPL_GRU.pt         (GRU模型)
└── ...
```

### 日志和数据

```
logs/main.log           (完整运行日志)
data/raw/               (下载的原始数据)
```

---

## ⚡ 性能优化建议

### 使用GPU加速

```bash
# 检查GPU是否可用
python -c "import torch; print(torch.cuda.is_available())"

# 使用GPU (自动检测)
python scripts/main.py  # 自动使用GPU如果可用
```

### 快速模式 (演示)

```python
# 使用更少的数据
loader = StockDataLoader('AAPL', start_date='2024-01-01')

# 使用更小的模型
model = LSTMModel(input_size=3, hidden_size=32, num_layers=1)

# 更少的训练轮次
predictor.fit(X_train, y_train, epochs=10)
```

### 批处理模式

```python
# 处理多只股票
from data_loader import MultiStockDataLoader

loader = MultiStockDataLoader(
    ['AAPL', 'MSFT', 'GOOGL', 'AMZN'],
    start_date='2023-01-01'
)
all_data = loader.download_all()
```

---

## 🐛 常见问题

### Q: 没有数据下载下来？
**A**: 检查网络连接和yfinance是否正常工作
```bash
python -c "import yfinance; data = yfinance.download('AAPL', start='2024-01-01')"
```

### Q: GPU没有被使用？
**A**: 检查CUDA支持
```bash
python -c "import torch; print('CUDA Available:', torch.cuda.is_available())"
```

### Q: 内存不足？
**A**: 减小batch_size或序列长度
```python
predictor.fit(X_train, y_train, batch_size=16)  # 从32改为16
```

### Q: 训练太慢？
**A**: 使用更少的epoch或更小的模型
```python
predictor.fit(X_train, y_train, epochs=20)  # 从50改为20
```

---

## 📖 更多信息

- **完整说明**: 查看 `README.md`
- **设计报告**: 查看 `REPORT.md`
- **项目总结**: 查看 `PROJECT_SUMMARY.md`
- **完成清单**: 查看 `CHECKLIST.md`

---

## 🎯 建议的学习路线

1. **第一天**: 运行演示脚本 (`scripts/demo.py`)
2. **第二天**: 阅读代码文档，理解模块设计
3. **第三天**: 尝试修改参数，训练自己的模型
4. **第四天**: 添加新的股票或技术指标
5. **第五天**: 实现自己的想法

---

## 💡 进阶用法

### 自定义股票列表

```python
# 修改 scripts/main.py 中的
tickers = ['AAPL', 'MSFT', 'GOOGL']  # 改为你想要的股票
```

### 自定义时间范围

```python
loader = StockDataLoader(
    'AAPL',
    start_date='2022-01-01',  # 开始日期
    end_date='2024-12-31'     # 结束日期
)
```

### 自定义模型参数

```python
model = LSTMModel(
    input_size=10,      # 增加输入特征
    hidden_size=128,    # 增加隐层大小
    num_layers=3,       # 增加层数
    dropout=0.3         # 调整Dropout
)
```

---

## 🚀 最后的话

祝你使用愉快！如有任何问题，欢迎查看代码注释或运行演示脚本。

**记住**: 机器学习是一个迭代过程，不要害怕尝试和修改！ 🎉

