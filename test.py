import qlib
from qlib.data import D
from qlib.config import REG_CN
import pandas as pd

def main():
    # 初始化 Qlib
    qlib.init(provider_uri=r'C:\Users\Administrator\.qlib\qlib_data\cn_data', region=REG_CN)
    
    instruments = D.instruments(market='all')  # 获取中国市场的所有股票代码
    # 修改点1：明确指定要获取的股票代码（影石创新）
    # 注意：科创板股票代码前缀为'SH'
    # SH600519	2001-08-27	2020-09-25
    stock_code = ['sh601816']
    fields = ["$open", "$close", "$high", "$low", "$volume"]
    
    # 修改点2：调整为一个数据很可能存在的历史时间范围
    start_time = "2001-08-27"
    end_time = "2020-09-25"  # 查询一个月的数-据作为示例
    
    # 获取数据
    dataset = D.features(
        instruments=instruments,  # 直接传入股票代码列表
        fields=fields,
        start_time=start_time,
        end_time=end_time
    )

    df = D.features(
        instruments=["SH600519"],  # 直接传入股票代码列表
        fields=fields,
        start_time=start_time,
        end_time=end_time
    )
    import pdb; pdb.set_trace()
    
    # 修改点3：检查数据是否为空
    if dataset.empty:
        print(f"警告：在 {start_time} 到 {end_time} 范围内未找到股票 {stock_code[0]} 的数据。")
        print("可能的原因：1) 股票尚未上市；2) 数据源中不包含该股票；3) 时间范围无数据。")
    else:
        # 直接使用 dataset 进行操作
        print("数据预览:")
        print(dataset.head())
        print("\n数据形状:", dataset.shape)
        
        # 可以很方便地保存为 CSV
        # dataset.to_csv('SH688775_data.csv', encoding='utf-8-sig')
        # print("数据已保存至 SH688775_data.csv")

if __name__ == '__main__':
    main()