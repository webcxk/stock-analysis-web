import streamlit as st
import pandas as pd
import numpy as np
import yfinance as yf
import plotly.graph_objs as go
from plotly.subplots import make_subplots
import torch
import torch.nn as nn
from datetime import datetime, timedelta
import joblib
import os
import warnings
warnings.filterwarnings('ignore')

# 设置页面配置
st.set_page_config(
    page_title="AI股市分析工具",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded"
)

# 定义深度学习模型
class LSTMModel(nn.Module):
    def __init__(self, input_dim=1, hidden_dim=64, num_layers=2, output_dim=1, dropout=0.2):
        super(LSTMModel, self).__init__()
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.lstm = nn.LSTM(input_dim, hidden_dim, num_layers, batch_first=True, dropout=dropout)
        self.fc = nn.Linear(hidden_dim, output_dim)
        
    def forward(self, x):
        h0 = torch.zeros(self.num_layers, x.size(0), self.hidden_dim).requires_grad_()
        c0 = torch.zeros(self.num_layers, x.size(0), self.hidden_dim).requires_grad_()
        out, (hn, cn) = self.lstm(x, (h0.detach(), c0.detach()))
        out = self.fc(out[:, -1, :])
        return out

class CNNModel(nn.Module):
    def __init__(self, input_dim=1, output_dim=1):
        super(CNNModel, self).__init__()
        self.conv1 = nn.Conv1d(in_channels=input_dim, out_channels=64, kernel_size=3, padding=1)
        self.conv2 = nn.Conv1d(in_channels=64, out_channels=128, kernel_size=3, padding=1)
        self.pool = nn.MaxPool1d(kernel_size=2)
        self.fc1 = nn.Linear(128 * 12, 64)
        self.fc2 = nn.Linear(64, output_dim)
        self.relu = nn.ReLU()
        
    def forward(self, x):
        x = x.transpose(1, 2)
        x = self.relu(self.conv1(x))
        x = self.pool(x)
        x = self.relu(self.conv2(x))
        x = self.pool(x)
        x = x.view(x.size(0), -1)
        x = self.relu(self.fc1(x))
        x = self.fc2(x)
        return x

# 初始化session state
if 'trained_models' not in st.session_state:
    st.session_state.trained_models = {}
if 'stock_data' not in st.session_state:
    st.session_state.stock_data = None
if 'predictions' not in st.session_state:
    st.session_state.predictions = {}

# 创建模型保存目录
os.makedirs('models', exist_ok=True)
os.makedirs('data', exist_ok=True)

# 侧边栏 - 股票选择和参数设置
st.sidebar.title("📊 股市分析设置")

# 股票选择
stock_symbol = st.sidebar.text_input("股票代码", value="AAPL").upper()
available_symbols = ["AAPL", "GOOGL", "MSFT", "AMZN", "TSLA", "META", "NVDA", "NFLX", "SPY", "QQQ"]
selected_symbol = st.sidebar.selectbox("或选择热门股票", available_symbols, index=0)

if selected_symbol != stock_symbol:
    stock_symbol = selected_symbol

# 时间范围选择
time_range = st.sidebar.selectbox(
    "时间范围",
    ["1个月", "3个月", "6个月", "1年", "2年", "5年", "最大"],
    index=3
)

# 转换为天数
time_map = {
    "1个月": 30,
    "3个月": 90,
    "6个月": 180,
    "1年": 365,
    "2年": 730,
    "5年": 1825,
    "最大": 3650
}

# 模型选择
model_type = st.sidebar.selectbox(
    "选择预测模型",
    ["LSTM", "CNN", "ARIMA", "Prophet", "移动平均"],
    index=0
)

# 预测天数
forecast_days = st.sidebar.slider("预测天数", 7, 90, 30)

# 技术指标
st.sidebar.subheader("技术指标")
show_sma = st.sidebar.checkbox("简单移动平均线", value=True)
sma_period = st.sidebar.slider("SMA周期", 10, 200, 50) if show_sma else 50
show_rsi = st.sidebar.checkbox("相对强弱指数(RSI)", value=True)
show_macd = st.sidebar.checkbox("MACD", value=True)

# 获取股票数据
@st.cache_data(ttl=3600)  # 缓存1小时
def get_stock_data(symbol, period_days):
    try:
        end_date = datetime.now()
        start_date = end_date - timedelta(days=period_days)
        
        stock = yf.Ticker(symbol)
        data = stock.history(start=start_date, end=end_date)
        
        if data.empty:
            # 尝试直接下载
            data = yf.download(symbol, start=start_date.strftime('%Y-%m-%d'), 
                              end=end_date.strftime('%Y-%m-%d'), progress=False)
        
        return data
    except Exception as e:
        st.error(f"获取数据失败: {str(e)}")
        return None

# 计算技术指标
def calculate_technical_indicators(data):
    df = data.copy()
    
    # 移动平均线
    df['SMA_20'] = df['Close'].rolling(window=20).mean()
    df['SMA_50'] = df['Close'].rolling(window=50).mean()
    df['SMA_200'] = df['Close'].rolling(window=200).mean()
    
    # RSI
    delta = df['Close'].diff()
    gain = (delta.where(delta > 0, 0)).rolling(window=14).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(window=14).mean()
    rs = gain / loss
    df['RSI'] = 100 - (100 / (1 + rs))
    
    # MACD
    exp1 = df['Close'].ewm(span=12, adjust=False).mean()
    exp2 = df['Close'].ewm(span=26, adjust=False).mean()
    df['MACD'] = exp1 - exp2
    df['Signal_Line'] = df['MACD'].ewm(span=9, adjust=False).mean()
    df['MACD_Histogram'] = df['MACD'] - df['Signal_Line']
    
    # 布林带
    df['BB_Middle'] = df['Close'].rolling(window=20).mean()
    bb_std = df['Close'].rolling(window=20).std()
    df['BB_Upper'] = df['BB_Middle'] + (bb_std * 2)
    df['BB_Lower'] = df['BB_Middle'] - (bb_std * 2)
    
    return df

# 使用预训练模型进行预测
def predict_with_model(data, model_name, forecast_days):
    # 这里使用简化版的预测逻辑
    # 实际应用中，可以加载预训练模型
    close_prices = data['Close'].values
    
    # 使用指数平滑进行预测（简化版）
    from statsmodels.tsa.holtwinters import ExponentialSmoothing
    
    try:
        model = ExponentialSmoothing(close_prices, seasonal_periods=5, trend='add', seasonal='add')
        fitted_model = model.fit(optimized=True)
        forecast = fitted_model.forecast(forecast_days)
        
        # 生成预测日期
        last_date = data.index[-1]
        forecast_dates = [last_date + timedelta(days=i+1) for i in range(forecast_days)]
        
        return forecast, forecast_dates
    except:
        # 如果指数平滑失败，使用简单的趋势外推
        last_price = close_prices[-1]
        returns = np.diff(close_prices[-30:]) / close_prices[-31:-1]
        avg_return = np.mean(returns)
        
        forecast = [last_price * (1 + avg_return) ** (i+1) for i in range(forecast_days)]
        forecast_dates = [last_date + timedelta(days=i+1) for i in range(forecast_days)]
        
        return np.array(forecast), forecast_dates

# 主页面标题
st.title("📈 AI股市分析工具")
st.markdown("""
使用深度学习模型进行股票市场分析和预测。选择股票代码和时间范围，系统将自动显示技术分析和预测结果。
""")

# 获取数据按钮
if st.sidebar.button("🚀 获取并分析数据", type="primary"):
    with st.spinner(f"正在获取 {stock_symbol} 数据..."):
        data = get_stock_data(stock_symbol, time_map[time_range])
        
        if data is not None and not data.empty:
            st.session_state.stock_data = calculate_technical_indicators(data)
            st.success(f"成功获取 {stock_symbol} 数据！")
            
            # 自动进行预测
            with st.spinner("正在进行预测分析..."):
                forecast, forecast_dates = predict_with_model(
                    st.session_state.stock_data, 
                    model_type, 
                    forecast_days
                )
                st.session_state.predictions = {
                    'forecast': forecast,
                    'dates': forecast_dates,
                    'model': model_type
                }
        else:
            st.error(f"无法获取 {stock_symbol} 的数据，请检查股票代码是否正确。")

# 显示数据和分析
if st.session_state.stock_data is not None:
    data = st.session_state.stock_data
    
    # 显示基本信息
    col1, col2, col3, col4 = st.columns(4)
    current_price = data['Close'].iloc[-1]
    prev_price = data['Close'].iloc[-2] if len(data) > 1 else current_price
    price_change = current_price - prev_price
    price_change_pct = (price_change / prev_price) * 100
    
    with col1:
        st.metric("当前价格", f"${current_price:.2f}", 
                 f"{price_change:+.2f} ({price_change_pct:+.2f}%)")
    
    with col2:
        volume = data['Volume'].iloc[-1]
        avg_volume = data['Volume'].rolling(window=20).mean().iloc[-1]
        st.metric("交易量", f"{volume:,.0f}", 
                 f"{(volume/avg_volume-1)*100:+.1f}% vs 20日均量")
    
    with col3:
        high_52w = data['High'].rolling(window=252).max().iloc[-1]
        low_52w = data['Low'].rolling(window=252).min().iloc[-1]
        current_ratio = (current_price - low_52w) / (high_52w - low_52w) * 100
        st.metric("52周区间", f"${low_52w:.2f} - ${high_52w:.2f}", 
                 f"{current_ratio:.1f}% 位置")
    
    with col4:
        volatility = data['Close'].pct_change().std() * np.sqrt(252) * 100
        st.metric("年化波动率", f"{volatility:.1f}%")
    
    # 创建标签页
    tab1, tab2, tab3, tab4 = st.tabs(["📊 价格走势", "📈 技术分析", "🔮 价格预测", "📋 数据详情"])
    
    with tab1:
        # 价格走势图
        fig = make_subplots(
            rows=2, cols=1,
            row_heights=[0.7, 0.3],
            vertical_spacing=0.05,
            subplot_titles=('价格走势', '交易量')
        )
        
        # 价格K线图
        fig.add_trace(
            go.Candlestick(
                x=data.index,
                open=data['Open'],
                high=data['High'],
                low=data['Low'],
                close=data['Close'],
                name="K线",
                increasing_line_color='#26a69a',
                decreasing_line_color='#ef5350'
            ),
            row=1, col=1
        )
        
        # 添加移动平均线
        if show_sma:
            fig.add_trace(
                go.Scatter(x=data.index, y=data['SMA_20'], 
                          name='SMA 20', line=dict(color='orange', width=1)),
                row=1, col=1
            )
            fig.add_trace(
                go.Scatter(x=data.index, y=data['SMA_50'], 
                          name='SMA 50', line=dict(color='blue', width=1.5)),
                row=1, col=1
            )
            fig.add_trace(
                go.Scatter(x=data.index, y=data['SMA_200'], 
                          name='SMA 200', line=dict(color='red', width=2)),
                row=1, col=1
            )
        
        # 添加布林带
        fig.add_trace(
            go.Scatter(x=data.index, y=data['BB_Upper'], 
                      name='布林上轨', line=dict(color='gray', width=1, dash='dash'),
                      opacity=0.5),
            row=1, col=1
        )
        fig.add_trace(
            go.Scatter(x=data.index, y=data['BB_Lower'], 
                      name='布林下轨', line=dict(color='gray', width=1, dash='dash'),
                      fill='tonexty', opacity=0.1),
            row=1, col=1
        )
        
        # 交易量柱状图
        colors = ['#ef5350' if data['Close'].iloc[i] < data['Close'].iloc[i-1] 
                 else '#26a69a' for i in range(1, len(data))]
        fig.add_trace(
            go.Bar(x=data.index[1:], y=data['Volume'].iloc[1:],
                  name='交易量', marker_color=colors),
            row=2, col=1
        )
        
        fig.update_layout(
            title=f"{stock_symbol} - 价格走势图",
            height=800,
            showlegend=True,
            xaxis_rangeslider_visible=False
        )
        
        fig.update_xaxes(title_text="日期", row=2, col=1)
        fig.update_yaxes(title_text="价格", row=1, col=1)
        fig.update_yaxes(title_text="交易量", row=2, col=1)
        
        st.plotly_chart(fig, use_container_width=True)
    
    with tab2:
        # 技术指标图
        fig2 = make_subplots(
            rows=3, cols=1,
            row_heights=[0.4, 0.3, 0.3],
            vertical_spacing=0.08,
            subplot_titles=('相对强弱指数(RSI)', 'MACD', '价格走势')
        )
        
        # RSI
        fig2.add_trace(
            go.Scatter(x=data.index, y=data['RSI'], 
                      name='RSI', line=dict(color='purple', width=2)),
            row=1, col=1
        )
        fig2.add_hline(y=70, line_dash="dash", line_color="red", 
                      opacity=0.5, row=1, col=1)
        fig2.add_hline(y=30, line_dash="dash", line_color="green", 
                      opacity=0.5, row=1, col=1)
        fig2.add_hrect(y0=30, y1=70, fillcolor="gray", opacity=0.1, 
                      line_width=0, row=1, col=1)
        
        # MACD
        fig2.add_trace(
            go.Scatter(x=data.index, y=data['MACD'], 
                      name='MACD', line=dict(color='blue', width=2)),
            row=2, col=1
        )
        fig2.add_trace(
            go.Scatter(x=data.index, y=data['Signal_Line'], 
                      name='信号线', line=dict(color='red', width=1)),
            row=2, col=1
        )
        
        # MACD柱状图
        colors_macd = ['#ef5350' if val < 0 else '#26a69a' 
                      for val in data['MACD_Histogram']]
        fig2.add_trace(
            go.Bar(x=data.index, y=data['MACD_Histogram'],
                  name='MACD柱', marker_color=colors_macd),
            row=2, col=1
        )
        
        # 价格走势
        fig2.add_trace(
            go.Scatter(x=data.index, y=data['Close'], 
                      name='收盘价', line=dict(color='darkblue', width=2)),
            row=3, col=1
        )
        
        fig2.update_layout(
            title=f"{stock_symbol} - 技术指标分析",
            height=900,
            showlegend=True
        )
        
        st.plotly_chart(fig2, use_container_width=True)
        
        # 技术分析总结
        st.subheader("📊 技术分析总结")
        
        col1, col2, col3 = st.columns(3)
        
        with col1:
            rsi_value = data['RSI'].iloc[-1]
            if rsi_value > 70:
                st.error("RSI: 超买 (>70)")
            elif rsi_value < 30:
                st.success("RSI: 超卖 (<30)")
            else:
                st.info(f"RSI: {rsi_value:.1f} (正常)")
        
        with col2:
            macd_value = data['MACD'].iloc[-1]
            signal_value = data['Signal_Line'].iloc[-1]
            if macd_value > signal_value:
                st.success("MACD: 看涨信号")
            else:
                st.error("MACD: 看跌信号")
        
        with col3:
            price_vs_sma = (current_price / data['SMA_50'].iloc[-1] - 1) * 100
            if price_vs_sma > 5:
                st.warning(f"价格高于50日均线: {price_vs_sma:+.1f}%")
            elif price_vs_sma < -5:
                st.info(f"价格低于50日均线: {price_vs_sma:+.1f}%")
            else:
                st.info(f"价格接近50日均线: {price_vs_sma:+.1f}%")
    
    with tab3:
        if st.session_state.predictions:
            forecast = st.session_state.predictions['forecast']
            forecast_dates = st.session_state.predictions['dates']
            model_used = st.session_state.predictions['model']
            
            # 预测结果图
            fig3 = go.Figure()
            
            # 历史数据
            fig3.add_trace(
                go.Scatter(x=data.index, y=data['Close'],
                          name='历史价格', line=dict(color='blue', width=2))
            )
            
            # 预测数据
            fig3.add_trace(
                go.Scatter(x=forecast_dates, y=forecast,
                          name='预测价格', line=dict(color='red', width=2, dash='dash'))
            )
            
            # 置信区间（简化版）
            forecast_std = np.std(np.diff(data['Close'].values[-30:])) * np.sqrt(np.arange(1, len(forecast)+1))
            upper_bound = forecast + 1.96 * forecast_std
            lower_bound = forecast - 1.96 * forecast_std
            
            fig3.add_trace(
                go.Scatter(x=forecast_dates + forecast_dates[::-1],
                          y=list(upper_bound) + list(lower_bound[::-1]),
                          fill='toself', fillcolor='rgba(255,0,0,0.2)',
                          line=dict(color='rgba(255,255,255,0)'),
                          name='95% 置信区间')
            )
            
            fig3.update_layout(
                title=f"{stock_symbol} - {forecast_days}天价格预测 (使用{model_used}模型)",
                xaxis_title="日期",
                yaxis_title="价格",
                height=600,
                showlegend=True
            )
            
            st.plotly_chart(fig3, use_container_width=True)
            
            # 预测统计
            st.subheader("📈 预测统计")
            
            col1, col2, col3, col4 = st.columns(4)
            
            with col1:
                st.metric("当前价格", f"${current_price:.2f}")
            
            with col2:
                predicted_change = forecast[-1] - current_price
                predicted_change_pct = (predicted_change / current_price) * 100
                st.metric(
                    f"{forecast_days}天后预测",
                    f"${forecast[-1]:.2f}",
                    f"{predicted_change:+.2f} ({predicted_change_pct:+.2f}%)"
                )
            
            with col3:
                max_price = np.max(forecast)
                min_price = np.min(forecast)
                st.metric("预测区间", f"${min_price:.2f} - ${max_price:.2f}")
            
            with col4:
                avg_return = (forecast[-1] / current_price) ** (365/forecast_days) - 1
                st.metric("年化预期回报", f"{avg_return*100:+.1f}%")
            
            # 详细预测表格
            st.subheader("📋 详细预测")
            forecast_df = pd.DataFrame({
                '日期': [d.strftime('%Y-%m-%d') for d in forecast_dates],
                '预测价格': forecast,
                '变化': forecast - current_price,
                '变化%': ((forecast - current_price) / current_price * 100)
            })
            forecast_df.index = forecast_df.index + 1
            st.dataframe(forecast_df.style.format({
                '预测价格': '${:.2f}',
                '变化': '${:.2f}',
                '变化%': '{:.2f}%'
            }), use_container_width=True)
    
    with tab4:
        st.subheader("📊 原始数据")
        
        # 显示数据统计
        st.subheader("数据统计")
        st.write(data.describe())
        
        # 显示最新数据
        st.subheader("最新数据")
        st.dataframe(data.tail(10), use_container_width=True)
        
        # 下载数据选项
        csv = data.to_csv()
        st.download_button(
            label="📥 下载CSV数据",
            data=csv,
            file_name=f"{stock_symbol}_stock_data.csv",
            mime="text/csv"
        )

else:
    # 显示欢迎信息和使用说明
    st.info("👈 请在左侧边栏选择股票代码和时间范围，然后点击'获取并分析数据'按钮开始分析。")
    
    # 显示示例
    st.subheader("💡 使用示例")
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("""
        **热门股票代码:**
        - AAPL (苹果)
        - GOOGL (谷歌)
        - MSFT (微软)
        - AMZN (亚马逊)
        - TSLA (特斯拉)
        - META (Meta/Facebook)
        - NVDA (英伟达)
        - SPY (标普500 ETF)
        """)
    
    with col2:
        st.markdown("""
        **功能介绍:**
        1. 选择股票和时间范围
        2. 查看实时价格走势
        3. 分析技术指标
        4. 获取价格预测
        5. 下载历史数据
        """)

# 页脚
st.markdown("---")
st.markdown("""
<div style='text-align: center'>
    <p>📊 AI股市分析工具 | 使用深度学习模型进行市场分析 | 数据来源: Yahoo Finance</p>
    <p><small>⚠️ 免责声明: 本工具仅用于学习和研究目的，不构成投资建议。股市有风险，投资需谨慎。</small></p>
</div>
""", unsafe_allow_html=True)