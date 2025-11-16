# Kronos模型与Qlib集成：A股数据预测与回测框架

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.10%2B-blue" alt="Python">
  <img src="https://img.shields.io/badge/PyTorch-2.0%2B-red" alt="PyTorch">
  <img src="https://img.shields.io/badge/Qlib-兼容-green" alt="Qlib">
  <img src="https://img.shields.io/badge/License-MIT-yellow" alt="License">
</p>

## 项目概述

本项目提供了一个完整的端到端流程，用于将清华大学开源的**Kronos金融基础模型**与腾讯的**Qlib量化投资平台**相结合，实现对A股市场数据的加载、预测和可视化分析[1](@ref)。

Kronos是全球首个专为金融K线图分析设计的开源基础模型，其创新性地将连续的价格序列转换为离散的"词汇"，通过自回归Transformer架构学习市场"语法"，在价格预测、波动率估计等金融时序任务上表现出色[1,4](@ref)。

## 核心特性

- **🔄 无缝数据集成**: 自动从Qlib平台获取A股复权数据，支持完整的OHLCV（开高低收成交量）字段
- **🧹 智能数据清洗**: 内置强大的数据清洗流程，自动处理NaN值和异常值，确保输入数据质量
- **🤖 Kronos模型支持**: 支持使用不同规模的预训练模型（如Kronos-small, Kronos-base）进行未来K线走势预测
- **📊 结果可视化**: 提供直观的函数，将真实数据与预测结果进行对比可视化
- **⚡ 生产就绪**: 完整的异常处理机制，提供详细的运行日志，便于调试和监控

## 技术架构
## 环境要求

- Python 3.10+
- PyTorch 2.0+
- Qlib
- 建议使用GPU（CUDA）以获得更快的推理速度[2](@ref)

## 安装与配置

### 1. 克隆项目
bash

git clone <您的项目仓库>

cd <您的项目目录>

复制
### 2. 安装依赖
bash

pip install -r requirements.txt

复制
### 3. 初始化Qlib数据
确保您已正确安装并配置Qlib。修改代码中的Qlib数据路径：
python

在 get_qlib_data 函数中修改provider_uri
qlib.init(provider_uri=r'您的Qlib数据路径', region=REG_CN)

## 快速开始
完整的示例代码：
python test_kronos_for_qlib.py

### 基本使用示例
python

import pandas as pd

import matplotlib.pyplot as plt

from model import Kronos, KronosTokenizer, KronosPredictor

from qlib_integration import get_qlib_data, enhanced_data_cleanup, plot_prediction

def main():

# 1. 加载模型和分词器

print("正在加载Kronos模型和分词器...")

tokenizer = KronosTokenizer.from_pretrained("NeoQuasar/Kronos-Tokenizer-base")

model = Kronos.from_pretrained("NeoQuasar/Kronos-base")

复制
# 2. 实例化预测器
predictor = KronosPredictor(model, tokenizer, device="cuda:0", max_context=512)

# 3. 从Qlib获取数据
stock_code = "SH600519"
start_time = "2019-01-01"
end_time = "2020-12-31"

df = get_qlib_data(stock_code, start_time, end_time)

# 4. 数据清洗
df_cleaned = enhanced_data_cleanup(df)

# 5. 配置预测参数
lookback = 400
pred_len = 100

# 6. 准备输入数据
x_df = df_cleaned.loc[:lookback-1, ['open', 'high', 'low', 'close', 'volume', 'amount']]
x_timestamp = df_cleaned.loc[:lookback-1, 'timestamps']
y_timestamp = df_cleaned.loc[lookback:lookback+pred_len-1, 'timestamps']

# 7. 进行预测
pred_df = predictor.predict(
    df=x_df,
    x_timestamp=x_timestamp,
    y_timestamp=y_timestamp,
    pred_len=pred_len,
    T=1.0,
    top_p=0.9,
    sample_count=1
)

# 8. 可视化结果
plot_prediction(df_cleaned.loc[:lookback+pred_len-1], pred_df)

# 9. 保存结果
pred_df.to_csv(f"{stock_code}_prediction_results.csv", index=False)
if name== "main":

main()

复制
## 核心功能模块

### 1. 数据获取模块 (`get_qlib_data`)
从Qlib平台获取股票数据，并转换为Kronos所需的格式[1](@ref)。

**支持参数：**
- `stock_code`: 股票代码（如：SH600519）
- `start_time/end_time`: 数据时间范围
- 自动处理字段映射和时间戳转换

### 2. 数据清洗引擎 (`enhanced_data_cleanup`)
智能处理金融数据中的常见问题[2](@ref)：
python

主要清洗功能
NaN值检测与填充

无穷大值处理

数据完整性验证

自动前后向填充

复制
### 3. 预测可视化 (`plot_prediction`)
生成专业的预测结果对比图表：
- 价格序列对比（收盘价）
- 成交量对比
- 置信区间显示（可选）

## 高级用法

### 批量预测多只股票
python

准备股票列表
stock_codes = ["SH600519", "SH601318", "SZ000858"]

results = []

for code in stock_codes:

df = get_qlib_data(code, "2020-01-01", "2021-12-31")

df_cleaned = enhanced_data_cleanup(df)

复制
# ...预测代码...

results.append({
    'stock': code,
    'predictions': pred_df,
    'metrics': calculate_metrics(df_cleaned, pred_df)
})
复制
### 自定义数据清洗规则
python

from data_processing import DataCleaner

创建自定义清洗器
cleaner = DataCleaner(

fill_method='linear',    # 填充方法

outlier_threshold=3.0,  # 异常值阈值

volume_smoothing=True   # 成交量平滑

)

df_custom_cleaned = cleaner.clean_data(df)

复制
## 项目结构
Kronos-Qlib-Integration/

├── README.md

├── requirements.txt

├── main.py

├── qlib_integration.py

├── data_processing.py

├── visualization.py

├── config/

│   └── default.yaml

├── examples/

│   ├── basic_usage.py

│   └── advanced_features.py

└── tests/

├── test_data_loading.py

└── test_prediction.py

复制
## 故障排除

### 常见问题

1. **Qlib数据获取失败**
bash

检查Qlib数据路径
python -c "import qlib; print(qlib.version)"

复制
2. **GPU内存不足**
- 减小`lookback`参数（如从400降到200）
- 使用更小的模型（Kronos-small代替Kronos-base）
- 启用CPU模式：`device="cpu"`

3. **NaN值错误**
- 确保数据时间范围有效
- 检查数据清洗流程
- 验证Qlib数据完整性

### 性能优化建议

- 使用适当`lookback`长度（不超过模型max_context）[1](@ref)
- 批量处理多股票时合理安排内存
- 根据硬件选择合适模型尺寸[4](@ref)

## API参考

### KronosPredictor类
python

predictor = KronosPredictor(

model,           # Kronos模型

tokenizer,       # Kronos分词器

device="cuda:0", # 运行设备

max_context=512  # 最大上下文长度

)

预测方法
pred_df = predictor.predict(

df,              # 输入数据

pred_len,        # 预测长度

T=1.0,           # 温度参数

top_p=0.9        # 核采样参数

)

复制
## 注意事项

- **数据质量**: 确保Qlib数据源完整且更新及时
- **模型限制**: Kronos-base最大上下文长度为512，输入数据不要超过此限制[1](@ref)
- **风险提示**: 本项目为研究工具，不构成投资建议
- **性能要求**: GPU推荐用于大规模预测任务[2](@ref)

## 贡献指南

欢迎提交Issue和Pull Request来改进本项目！

1. Fork本项目
2. 创建特性分支
3. 提交更改
4. 推送到分支
5. 创建Pull Request

## 许可证

本项目采用MIT许可证。详见LICENSE文件。

## 致谢

- 感谢清华大学开源[Kronos模型](https://github.com/shiyu-coder/Kronos)[1](@ref)
- 感谢微软开源[Qlib量化投资平台](https://github.com/microsoft/qlib)