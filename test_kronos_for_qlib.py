import pandas as pd
import matplotlib.pyplot as plt
import sys
import numpy as np
sys.path.append("../")
from model import Kronos, KronosTokenizer, KronosPredictor
import qlib
from qlib.data import D
from qlib.config import REG_CN

def plot_prediction(kline_df, pred_df):
    """可视化预测结果"""
    pred_df.index = kline_df.index[-pred_df.shape[0]:]
    sr_close = kline_df['close']
    sr_pred_close = pred_df['close']
    sr_close.name = 'Ground Truth'
    sr_pred_close.name = "Prediction"

    sr_volume = kline_df['volume']
    sr_pred_volume = pred_df['volume']
    sr_volume.name = 'Ground Truth'
    sr_pred_volume.name = "Prediction"

    close_df = pd.concat([sr_close, sr_pred_close], axis=1)
    volume_df = pd.concat([sr_volume, sr_pred_volume], axis=1)

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(8, 6), sharex=True)

    ax1.plot(close_df['Ground Truth'], label='Ground Truth', color='blue', linewidth=1.5)
    ax1.plot(close_df['Prediction'], label='Prediction', color='red', linewidth=1.5)
    ax1.set_ylabel('Close Price', fontsize=14)
    ax1.legend(loc='lower left', fontsize=12)
    ax1.grid(True)

    ax2.plot(volume_df['Ground Truth'], label='Ground Truth', color='blue', linewidth=1.5)
    ax2.plot(volume_df['Prediction'], label='Prediction', color='red', linewidth=1.5)
    ax2.set_ylabel('Volume', fontsize=14)
    ax2.legend(loc='upper left', fontsize=12)
    ax2.grid(True)

    plt.tight_layout()
    plt.show()

def enhanced_data_cleanup(df):
    """
    增强的数据清洗函数，处理NaN和无穷大值
    参数:
        df: 输入的DataFrame
    返回:
        cleaned_df: 清洗后的DataFrame
    """
    print("开始增强数据清洗...")
    cleaned_df = df.copy()
    
    # 检查清洗前状态
    print(f"清洗前 - NaN总数: {cleaned_df.isnull().sum().sum()}")
    print(f"清洗前 - 无穷大值总数: {(cleaned_df == np.inf).sum().sum() + (cleaned_df == -np.inf).sum().sum()}")
    
    # 处理全NaN列
    all_nan_cols = cleaned_df.columns[cleaned_df.isnull().all()].tolist()
    if all_nan_cols:
        print(f"发现全NaN列 {all_nan_cols}，尝试向前向后填充...")
        for col in all_nan_cols:
            cleaned_df[col] = cleaned_df[col].fillna(method='ffill').fillna(method='bfill').fillna(0)
    
    # 分类型处理数值列
    numeric_cols = cleaned_df.select_dtypes(include=[np.number]).columns
    
    for col in numeric_cols:
        if col in cleaned_df.columns:
            # 检查该列是否还有有效数据
            if cleaned_df[col].notna().sum() == 0:
                cleaned_df[col] = 0
                print(f"列 {col} 全无效，用0填充")
            else:
                # 处理无穷大值
                col_median = cleaned_df[col][(cleaned_df[col] != np.inf) & 
                                           (cleaned_df[col] != -np.inf) & 
                                           (cleaned_df[col].notna())].median()
                if not np.isnan(col_median):
                    cleaned_df[col] = cleaned_df[col].replace([np.inf, -np.inf], col_median)
                
                # 处理NaN值
                nan_count_before = cleaned_df[col].isnull().sum()
                if nan_count_before > 0:
                    cleaned_df[col] = cleaned_df[col].fillna(method='ffill')
                    cleaned_df[col] = cleaned_df[col].fillna(method='bfill')
                    current_median = cleaned_df[col].median()
                    if not np.isnan(current_median):
                        cleaned_df[col] = cleaned_df[col].fillna(current_median)
                    else:
                        cleaned_df[col] = cleaned_df[col].fillna(0)
                    
                    nan_count_after = cleaned_df[col].isnull().sum()
                    print(f"列 {col}: 填充了 {nan_count_before - nan_count_after} 个NaN值")
    
    # 最终检查和处理
    remaining_nans = cleaned_df.isnull().sum().sum()
    remaining_infs = (cleaned_df == np.inf).sum().sum() + (cleaned_df == -np.inf).sum().sum()
    
    print(f"清洗后 - 剩余NaN总数: {remaining_nans}")
    print(f"清洗后 - 剩余无穷大值总数: {remaining_infs}")
    
    if remaining_nans > 0 or remaining_infs > 0:
        print("⚠️ 警告: 数据清洗后仍存在无效值，进行最终清理...")
        cleaned_df = cleaned_df.fillna(0)
        cleaned_df = cleaned_df.replace([np.inf, -np.inf], 0)
    
    print("=== 数据清洗最终验证 ===")
    print(f"NaN值检查: {cleaned_df.isnull().any().any()}")
    print(f"无穷大值检查: {(cleaned_df == np.inf).any().any() or (cleaned_df == -np.inf).any().any()}")
    
    return cleaned_df

def get_qlib_data(stock_code, start_time, end_time):
    """
    从Qlib获取数据并格式化为Kronos所需的格式
    参数:
        stock_code: 股票代码，如 'SH600519'
        start_time: 数据开始时间，如 '2019-01-01'
        end_time: 数据结束时间，如 '2020-12-31'
    返回:
        df: 处理后的DataFrame
    """
    # 初始化Qlib
    qlib.init(provider_uri=r'C:\quant\data\qlib_bin', region=REG_CN)
    
    # 定义要获取的字段
    fields = ["$open", "$close", "$high", "$low", "$volume", "$amount"]
    
    # 获取数据
    df = D.features(
        instruments=[stock_code],
        fields=fields,
        start_time=start_time,
        end_time=end_time
    )
    
    # 重置索引，将日期从MultiIndex中提取出来
    df = df.reset_index()
    
    # 重命名列以符合Kronos要求
    column_mapping = {
        '$open': 'open',
        '$close': 'close', 
        '$high': 'high',
        '$low': 'low',
        '$volume': 'volume',
        '$amount': 'amount'
    }
    df = df.rename(columns=column_mapping)
    
    # 确保日期列名正确
    if 'datetime' in df.columns:
        df = df.rename(columns={'datetime': 'timestamps'})
    elif 'date' in df.columns:
        df = df.rename(columns={'date': 'timestamps'})
    
    # 确保时间戳为datetime类型
    df['timestamps'] = pd.to_datetime(df['timestamps'])
    
    # 按时间排序
    df = df.sort_values('timestamps').reset_index(drop=True)
    
    print(f"从Qlib获取了 {len(df)} 条数据")
    print(f"时间范围: {df['timestamps'].min()} 到 {df['timestamps'].max()}")
    
    return df

def main():
    # 1. 加载模型和分词器
    print("正在加载Kronos模型和分词器...")
    tokenizer = KronosTokenizer.from_pretrained("./Kronos-Tokenizer-base")
    model = Kronos.from_pretrained("./Kronos-base")
    
    # 2. 实例化预测器
    predictor = KronosPredictor(model, tokenizer, device="cuda:0", max_context=512)
    
    # 3. 从Qlib准备数据
    stock_code = "SH600519"  # 示例：贵州茅台
    start_time = "2018-01-01"
    end_time = "2020-12-31"
    
    print(f"正在从Qlib获取 {stock_code} 的数据...")
    df = get_qlib_data(stock_code, start_time, end_time)
    import pdb; pdb.set_trace()
    
    # 全局数据清洗
    print("开始全局数据清洗...")
    df_cleaned = enhanced_data_cleanup(df)
    df = df_cleaned
    
    # 检查数据是否足够
    lookback = 400
    pred_len = 100
    
    if len(df) < lookback + pred_len:
        print(f"警告: 数据量不足。需要至少 {lookback + pred_len} 条，但只有 {len(df)} 条")
        lookback = min(lookback, len(df) - pred_len)
        if lookback <= 0:
            print("错误: 数据量过少，无法进行预测")
            return
    
    # 准备输入数据
    x_df = df.loc[:lookback-1, ['open', 'high', 'low', 'close', 'volume', 'amount']].copy()
    x_timestamp = df.loc[:lookback-1, 'timestamps']
    y_timestamp = df.loc[lookback:lookback+pred_len-1, 'timestamps']
    
    print(f"使用 {lookback} 条历史数据预测未来 {pred_len} 条")
    
    # 最终发送到模型前的验证
    print("=== 发送到模型前的最终验证 ===")
    print(f"x_df 形状: {x_df.shape}")
    print(f"x_df 中NaN值: {x_df.isnull().any().any()}")
    print(f"x_df 中无穷大值: {(x_df == np.inf).any().any() or (x_df == -np.inf).any().any()}")
    
    # 如果还有问题，进行最后一道防线清洗
    if x_df.isnull().any().any() or (x_df == np.inf).any().any() or (x_df == -np.inf).any().any():
        print("进行最后一道防线清洗...")
        x_df = x_df.fillna(method='ffill').fillna(method='bfill').fillna(0)
        x_df = x_df.replace([np.inf, -np.inf], 0)
    
    print(f"最终检查 - 是否可发送到模型: {not x_df.isnull().any().any()}")
    
    # 4. 进行预测
    print("开始预测...")
    try:
        pred_df = predictor.predict(
            df=x_df,
            x_timestamp=x_timestamp,
            y_timestamp=y_timestamp,
            pred_len=pred_len,
            T=1.0,
            top_p=0.9,
            sample_count=1,
            verbose=True
        )
        
        # 5. 可视化结果
        print("预测完成，正在生成可视化...")
        kline_df = df.loc[:lookback+pred_len-1]
        plot_prediction(kline_df, pred_df)
        
        # 保存预测结果
        pred_df.to_csv(f"{stock_code}_prediction_results.csv", index=False)
        print(f"预测结果已保存至 {stock_code}_prediction_results.csv")
        
    except ValueError as e:
        print(f"预测错误: {e}")
        print("建议: 检查数据时间范围或调整预测参数")
    except Exception as e:
        print(f"未知错误: {e}")
        print("建议: 检查模型配置和数据格式")

if __name__ == "__main__":
    main()