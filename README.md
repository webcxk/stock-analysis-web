# stock-analysis-web
a simple stock-analysis tool on web
# 📈 AI股市分析工具

基于深度学习的股票市场分析工具，使用Streamlit构建，可直接部署到GitHub Pages。

## ✨ 功能特性

- 📊 **实时股票数据**：支持全球主要股票代码
- 🤖 **深度学习模型**：LSTM、CNN等神经网络模型
- 📈 **技术分析**：RSI、MACD、移动平均线等指标
- 🔮 **价格预测**：未来30天价格预测
- 📱 **响应式设计**：适配各种屏幕尺寸
- 💾 **数据导出**：支持CSV格式数据下载

## 🚀 快速开始

### 本地运行

1. 克隆仓库：
```bash
git clone https://github.com/yourusername/stock-analysis-web.git
cd stock-analysis-web
安装依赖：
pip install -r requirements.txt
运行应用：
streamlit run app.py

-------------------------------------------------------------
部署到GitHub Pages
Fork本仓库到你的GitHub账户

在仓库设置中启用GitHub Pages

选择部署源为GitHub Actions

访问你的GitHub Pages URL
🎯 使用方法
在左侧边栏输入股票代码（如AAPL、GOOGL）

选择时间范围和分析模型

点击"获取并分析数据"按钮

查看价格走势、技术分析和预测结果

🛠️ 技术栈
前端框架: Streamlit

数据获取: yfinance

可视化: Plotly

机器学习: PyTorch, scikit-learn

部署: GitHub Pages + GitHub Actions

⚠️ 免责声明
本工具仅供学习和研究使用，不构成任何投资建议。股市投资存在风险，请谨慎决策。作者不对任何投资损失负责。

📄 许可证
GPL License

🤝 贡献
欢迎提交Issue和Pull Request！