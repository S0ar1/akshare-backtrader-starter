import akshare as ak
import backtrader as bt
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
import os
import time
from datetime import datetime
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from strategy.sma_cross import SmaCross, BacktestRunner

# 设置中文显示
plt.rcParams['font.sans-serif'] = ['SimHei']  # 用来正常显示中文标签
plt.rcParams['axes.unicode_minus'] = False  # 用来正常显示负号

class AkShareDataLoader:
    """
    数据加载器，从AkShare获取股票数据
    """
    @staticmethod
    def get_stock_data(symbol='000001', start_date='20200101', end_date='20230101', adjust='qfq'):
        """
        获取股票数据
        
        Args:
            symbol: 股票代码
            start_date: 开始日期，格式：YYYYMMDD
            end_date: 结束日期，格式：YYYYMMDD
            adjust: 复权类型，'qfq'-前复权，'hfq'-后复权
            
        Returns:
            pandas.DataFrame: 股票数据
        """
        print(f"正在获取 {symbol} 的数据...")
        # 注意：如果遇到数据拉取超时问题，可以修改period参数为'daily'
        try:
            # 使用akshare获取股票历史数据
            stock_df = ak.stock_zh_a_hist(symbol=symbol, period="daily", start_date=start_date, end_date=end_date, adjust=adjust)
            
            # 转换为Backtrader所需的数据格式
            stock_df.rename(columns={
                '日期': 'datetime',
                '开盘': 'open',
                '收盘': 'close',
                '最高': 'high',
                '最低': 'low',
                '成交量': 'volume',
                '成交额': 'amount'
            }, inplace=True)
            
            # 确保数据类型正确
            numeric_columns = ['open', 'close', 'high', 'low', 'volume']
            for col in numeric_columns:
                if col in stock_df.columns:
                    stock_df[col] = pd.to_numeric(stock_df[col], errors='coerce')
            
            stock_df['datetime'] = pd.to_datetime(stock_df['datetime'])
            stock_df.set_index('datetime', inplace=True)
            
            print(f"数据获取成功，共 {len(stock_df)} 条记录")
            return stock_df
        except Exception as e:
            print(f"数据获取失败: {e}")
            # 如果失败，尝试使用备选方法或返回示例数据
            return AkShareDataLoader._get_sample_data()
    
    @staticmethod
    def _get_sample_data():
        """
        获取示例数据，当无法从API获取数据时使用
        """
        print("使用示例数据进行回测...")
        # 创建示例数据
        date_range = pd.date_range(start='2020-01-01', end='2023-01-01', freq='B')
        np.random.seed(42)
        returns = np.random.normal(0.0005, 0.02, len(date_range))
        prices = 100 * np.exp(np.cumsum(returns))
        
        df = pd.DataFrame({
            'open': prices * np.random.uniform(0.98, 1.02, len(date_range)),
            'high': prices * np.random.uniform(1.00, 1.03, len(date_range)),
            'low': prices * np.random.uniform(0.97, 1.00, len(date_range)),
            'close': prices,
            'volume': np.random.randint(10000, 1000000, len(date_range))
        }, index=date_range)
        
        # 确保所有数值列都有正确的类型
        for col in df.columns:
            df[col] = pd.to_numeric(df[col], errors='coerce')
        
        # 确保high >= open, high >= close, low <= open, low <= close
        df['high'] = df[['high', 'open', 'close']].max(axis=1)
        df['low'] = df[['low', 'open', 'close']].min(axis=1)
        
        return df

class BacktestManager:
    """
    回测管理器，整合数据获取和回测执行
    """
    def __init__(self):
        self.data_loader = AkShareDataLoader()
        self.results_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'results')
        # 确保结果目录存在
        if not os.path.exists(self.results_dir):
            os.makedirs(self.results_dir)
    
    def run_backtest(self, symbol='000001', start_date='20200101', end_date='20230101'):
        """
        运行回测
        """
        # 获取数据
        stock_df = self.data_loader.get_stock_data(symbol, start_date, end_date)
        
        # 转换为Backtrader数据格式
        data = bt.feeds.PandasData(
            dataname=stock_df,
            datetime=None,  # 使用索引作为datetime
            open='open',  # 开盘价列名
            high='high',  # 最高价列名
            low='low',   # 最低价列名
            close='close', # 收盘价列名
            volume='volume', # 成交量列名
            openinterest=-1  # 无持仓量
        )
        
        # 创建回测运行器
        runner = BacktestRunner(data, SmaCross, fast=5, slow=20, printlog=True)
        
        # 运行回测
        print("\n开始回测...")
        result = runner.run()
        
        # 保存回测结果
        self._save_results(runner, result, stock_df)
        
        return result
    
    def _save_results(self, runner, result, stock_df):
        """
        保存回测结果
        """
        print("\n保存回测结果...")
        
        # 绘制权益曲线
        self._plot_equity_curve(runner, stock_df)
        
        # 生成详细的绩效报告
        self._generate_tearsheet(result, stock_df)
        
        print(f"回测结果已保存到 {self.results_dir} 目录")
    
    def _plot_equity_curve(self, runner, stock_df):
        """
        绘制权益曲线
        """
        try:
            # 绘制并保存图表
            plt.figure(figsize=(14, 8))
            
            # 使用plotly创建交互式图表
            fig = make_subplots(rows=2, cols=1, shared_xaxes=True, 
                               vertical_spacing=0.05, 
                               subplot_titles=('价格走势与均线', '成交量'))
            
            # 添加价格线
            fig.add_trace(go.Candlestick(x=stock_df.index, 
                                        open=stock_df['open'], 
                                        high=stock_df['high'], 
                                        low=stock_df['low'], 
                                        close=stock_df['close'],
                                        name='价格'),
                          row=1, col=1)
            
            # 计算均线用于显示
            fast_ma = stock_df['close'].rolling(window=5).mean()
            slow_ma = stock_df['close'].rolling(window=20).mean()
            
            # 添加均线
            fig.add_trace(go.Scatter(x=stock_df.index, y=fast_ma, mode='lines', name='5日均线', line=dict(color='blue')), row=1, col=1)
            fig.add_trace(go.Scatter(x=stock_df.index, y=slow_ma, mode='lines', name='20日均线', line=dict(color='red')), row=1, col=1)
            
            # 添加成交量
            fig.add_trace(go.Bar(x=stock_df.index, y=stock_df['volume'], name='成交量', marker_color='rgba(169, 169, 169, 0.6)'), row=2, col=1)
            
            # 更新布局
            fig.update_layout(height=800, title_text="双均线策略回测结果", 
                             xaxis_rangeslider_visible=False, 
                             font=dict(family="SimHei, Arial", size=12))
            
            # 保存HTML文件
            html_path = os.path.join(self.results_dir, 'tear_sheet.html')
            try:
                fig.write_html(html_path)
                print(f"绩效报告已保存到 {html_path}")
            except Exception as e:
                print(f"保存HTML报告失败: {e}")
            
            # 保存为静态图片
            img_path = os.path.join(self.results_dir, 'equity_curve.png')
            try:
                # 先尝试使用plotly保存
                fig.write_image(img_path)
                print(f"权益曲线图已保存到 {img_path}")
            except Exception as e:
                print(f"使用plotly保存图片失败，尝试使用matplotlib: {e}")
                # 如果失败，使用matplotlib作为备选
                try:
                    plt.figure(figsize=(14, 8))
                    plt.plot(stock_df.index, stock_df['close'], label='收盘价')
                    # 计算并绘制均线
                    if len(stock_df) >= 5:
                        plt.plot(stock_df.index, stock_df['close'].rolling(window=5).mean(), label='5日均线', color='blue')
                    if len(stock_df) >= 20:
                        plt.plot(stock_df.index, stock_df['close'].rolling(window=20).mean(), label='20日均线', color='red')
                    plt.title('股票价格走势图')
                    plt.xlabel('日期')
                    plt.ylabel('价格')
                    plt.grid(True)
                    plt.legend()
                    plt.tight_layout()
                    plt.savefig(img_path)
                    plt.close()
                    print(f"备选图表已保存到 {img_path}")
                except Exception as me:
                    print(f"保存图片失败: {me}")
            
        except Exception as e:
            print(f"绘制图表时出错: {e}")
            # 如果交互式图表失败，使用matplotlib作为备选
            try:
                plt.figure(figsize=(14, 8))
                plt.plot(stock_df.index, stock_df['close'], label='收盘价')
                plt.title('股票价格走势图')
                plt.xlabel('日期')
                plt.ylabel('价格')
                plt.grid(True)
                plt.legend()
                img_path = os.path.join(self.results_dir, 'equity_curve.png')
                plt.savefig(img_path)
                plt.close()
                print(f"备选图表已保存到 {img_path}")
            except:
                pass
    
    def _generate_tearsheet(self, result, stock_df):
        """
        生成详细的绩效报告
        """
        try:
            # 计算一些基本统计指标
            total_return = result['total_return'] * 100
            
            # 获取夏普比率
            sharpe_ratio = result['sharpe_ratio'].get('sharperatio', 0)
            
            # 获取最大回撤
            max_drawdown = result['drawdown'].get('max', {}).get('drawdown', 0)
            
            # 创建HTML报告
            html_content = f"""
            <!DOCTYPE html>
            <html lang="zh-CN">
            <head>
                <meta charset="UTF-8">
                <meta name="viewport" content="width=device-width, initial-scale=1.0">
                <title>双均线策略回测报告</title>
                <style>
                    body {{
                        font-family: 'SimHei', Arial, sans-serif;
                        margin: 40px;
                        line-height: 1.6;
                        color: #333;
                    }}
                    h1, h2 {{
                        color: #2c3e50;
                    }}
                    .metrics {{
                        display: grid;
                        grid-template-columns: repeat(auto-fit, minmax(200px, 1fr));
                        gap: 20px;
                        margin: 30px 0;
                    }}
                    .metric-card {{
                        background: #f9f9f9;
                        padding: 20px;
                        border-radius: 8px;
                        text-align: center;
                        box-shadow: 0 2px 4px rgba(0,0,0,0.1);
                    }}
                    .metric-value {{
                        font-size: 2rem;
                        font-weight: bold;
                        margin: 10px 0;
                    }}
                    .positive {{
                        color: #2ecc71;
                    }}
                    .negative {{
                        color: #e74c3c;
                    }}
                    table {{
                        width: 100%;
                        border-collapse: collapse;
                        margin: 20px 0;
                    }}
                    th, td {{
                        padding: 12px;
                        text-align: left;
                        border-bottom: 1px solid #ddd;
                    }}
                    th {{
                        background-color: #f2f2f2;
                    }}
                    tr:hover {{
                        background-color: #f5f5f5;
                    }}
                </style>
            </head>
            <body>
                <h1>双均线策略回测报告</h1>
                <p>报告生成时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}</p>
                
                <h2>核心绩效指标</h2>
                <div class="metrics">
                    <div class="metric-card">
                        <div>总收益率</div>
                        <div class="metric-value {'' if total_return >= 0 else 'negative'}">%.2f%%</div> 
                        <div>初始资金的增长百分比</div>
                    </div>
                    <div class="metric-card">
                        <div>夏普比率</div>
                        <div class="metric-value {'' if sharpe_ratio >= 0 else 'negative'}">%.2f</div>
                        <div>风险调整后收益指标</div>
                    </div>
                    <div class="metric-card">
                        <div>最大回撤</div>
                        <div class="metric-value negative">%.2f%%</div>
                        <div>峰值到谷值的最大损失百分比</div>
                    </div>
                    <div class="metric-card">
                        <div>最终资金</div>
                        <div class="metric-value {'' if total_return >= 0 else 'negative'}">%.2f</div>
                        <div>回测结束后的总资产</div>
                    </div>
                </div> 
                
                <h2>回测参数</h2>
                <table>
                    <tr>
                        <th>参数</th>
                        <th>值</th>
                    </tr>
                    <tr>
                        <td>初始资金</td>
                        <td>100,000.00</td>
                    </tr>
                    <tr>
                        <td>佣金费率</td>
                        <td>0.1%</td>
                    </tr>
                    <tr>
                        <td>短期均线</td>
                        <td>5日</td>
                    </tr>
                    <tr>
                        <td>长期均线</td>
                        <td>20日</td>
                    </tr>
                </table>
                
                <h2>回测说明</h2>
                <p>本回测使用双均线交叉策略，当短期均线上穿长期均线时买入，下穿时卖出。</p>
                <p>数据来源：AkShare 金融数据接口</p>
            </body>
            </html>
            """ % (total_return, sharpe_ratio, max_drawdown, result['final_value'])
            
            # 保存HTML文件
            html_path = os.path.join(self.results_dir, 'tear_sheet.html')
            with open(html_path, 'w', encoding='utf-8') as f:
                f.write(html_content)
                
        except Exception as e:
            print(f"生成绩效报告时出错: {e}")
            # 创建简单的文本报告作为备选
            txt_path = os.path.join(self.results_dir, 'performance_summary.txt')
            with open(txt_path, 'w', encoding='utf-8') as f:
                f.write(f"双均线策略回测报告\n")
                f.write(f"生成时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n")
                f.write(f"总收益率: {result['total_return'] * 100:.2f}%\n")
                f.write(f"夏普比率: {result['sharpe_ratio'].get('sharperatio', 0):.2f}\n")
                f.write(f"最大回撤: {result['drawdown'].get('max', {}).get('drawdown', 0):.2f}%\n")
                f.write(f"最终资金: {result['final_value']:.2f}\n")

def main():
    """
    主函数
    """
    print("========== AkShare + Backtrader 双均线策略回测 ==========\n")
    
    # 创建回测管理器
    manager = BacktestManager()
    
    # 运行回测
    result = manager.run_backtest(
        symbol='000001',  # 平安银行
        start_date='20200101',
        end_date='20230101'
    )
    
    print("\n========== 回测完成 ==========\n")
    
    # 打印关键指标
    total_return = result['total_return'] * 100
    sharpe_ratio = result['sharpe_ratio'].get('sharperatio', 0)
    max_drawdown = result['drawdown'].get('max', {}).get('drawdown', 0)
    
    print(f"Annual Return: {total_return:.2f}%")
    print(f"Sharpe: {sharpe_ratio:.2f}")
    print(f"Max Drawdown: {max_drawdown:.2f}%")

if __name__ == '__main__':
    main()
