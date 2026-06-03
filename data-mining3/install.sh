#!/bin/bash

# 安装脚本 - 一键配置项目环境

echo "╔══════════════════════════════════════════════════════════╗"
echo "║      股票预测与风险评估系统 - 环境配置脚本            ║"
echo "╚══════════════════════════════════════════════════════════╝"
echo ""

# 检查Python版本
echo "检查Python版本..."
python_version=$(python3 --version 2>&1 | grep -oP '\d+\.\d+')
echo "Python版本: $python_version"

if (( $(echo "$python_version < 3.9" | bc -l) )); then
    echo "❌ 错误: 需要Python 3.9或更高版本"
    exit 1
fi

echo "✅ Python版本检查通过"
echo ""

# 检查或创建虚拟环境
if [ ! -d "venv" ]; then
    echo "创建虚拟环境..."
    python3 -m venv venv
    echo "✅ 虚拟环境创建成功"
else
    echo "✅ 虚拟环境已存在"
fi

echo ""

# 激活虚拟环境
echo "激活虚拟环境..."
source venv/bin/activate

echo "✅ 虚拟环境已激活"
echo ""

# 升级pip
echo "升级pip..."
pip install --upgrade pip setuptools wheel -q

# 安装依赖
echo "安装项目依赖..."
pip install -r requirements.txt -q

echo "✅ 依赖安装完成"
echo ""

# 检查GPU支持
echo "检查GPU支持..."
python3 -c "import torch; print(f'PyTorch版本: {torch.__version__}'); print(f'CUDA可用: {torch.cuda.is_available()}'); print(f'GPU设备: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else \"N/A\"}')" 2>/dev/null

echo ""

# 创建必要目录
echo "创建必要的目录..."
mkdir -p data/raw models results logs

echo "✅ 目录创建完成"
echo ""

# 显示完成信息
echo "╔══════════════════════════════════════════════════════════╗"
echo "║               环境配置完成！                            ║"
echo "╚══════════════════════════════════════════════════════════╝"
echo ""

echo "📚 下一步操作:"
echo "  1. 查看项目说明: cat README.md"
echo "  2. 运行演示脚本: python scripts/demo.py"
echo "  3. 运行完整分析: python scripts/analysis.py"
echo "  4. 运行主程序:   python scripts/main.py"
echo ""

echo "💡 其他命令:"
echo "  • 查看项目报告:   cat REPORT.md"
echo "  • 启动Jupyter:    jupyter notebook"
echo "  • 查看GPU状态:    nvidia-smi"
echo ""
