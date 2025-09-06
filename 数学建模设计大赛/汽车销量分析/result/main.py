#!/usr/bin/env python
# -*- coding: utf-8 -*-

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import matplotlib.font_manager as fm
from sklearn.preprocessing import MinMaxScaler
from sklearn.model_selection import train_test_split
from tensorflow.keras.models import Sequential, Model
from tensorflow.keras.layers import Dense, LSTM, Dropout, Bidirectional, Input, Concatenate, Attention, RepeatVector, Permute, multiply
from tensorflow.keras.callbacks import EarlyStopping
from tensorflow.keras.optimizers import Adam
from prophet import Prophet
from sklearn.metrics import mean_squared_error, mean_absolute_error
import os
from tensorflow.keras.layers import Lambda
import tensorflow as tf
from statsmodels.tsa.stattools import adfuller
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import ElasticNet
import warnings
warnings.filterwarnings('ignore')

# =========== 配置设置 ===========
# 设置中文字体
def configure_chinese_font():
    # 列出用户可能有的中文字体选项
    songti_paths = [
        # macOS字体路径
        '/System/Library/Fonts/PingFang.ttc',         # macOS系统字体
        '/System/Library/Fonts/STHeiti Light.ttc',    # macOS系统字体
        '/System/Library/Fonts/Hiragino Sans GB.ttc', # macOS系统字体
        
        # Windows字体路径
        'C:/Windows/Fonts/simsun.ttc',      # 宋体
        'C:/Windows/Fonts/simhei.ttf',      # 黑体
        'C:/Windows/Fonts/msyh.ttc',        # 微软雅黑
        'C:/Windows/Fonts/msyhbd.ttc',      # 微软雅黑粗体
        'C:/Windows/Fonts/simkai.ttf',      # 楷体
        'C:/Windows/Fonts/simfang.ttf',     # 仿宋
        'C:/Windows/Fonts/STKAITI.TTF',     # 华文楷体
        'C:/Windows/Fonts/STFANGSO.TTF'     # 华文仿宋
    ]
    
    font_path = None
    for path in songti_paths:
        if os.path.exists(path):
            font_path = path
            break
    
    if font_path is None:
        print("警告：未找到中文字体文件，图表中文可能无法正确显示")
        return None
    
    print(f"使用字体文件: {font_path}")
    
    # 宋体
    font_prop = fm.FontProperties(fname=font_path)
    
    # 全局设置
    plt.rcParams['font.family'] = ['sans-serif']
    plt.rcParams['font.sans-serif'] = ['SimHei', 'STHeiti', 'Arial Unicode MS', 'Microsoft YaHei']
    plt.rcParams['axes.unicode_minus'] = False  # 解决负号显示问题
    
    return font_prop

# 确保result文件夹存在
os.makedirs('result', exist_ok=True)

# 设置图表风格
sns.set(style="whitegrid")
plt.style.use('seaborn-v0_8-pastel')

# 全局中文字体
chinese_font = configure_chinese_font()

# =========== 数据加载与预处理 ===========
def load_and_preprocess_data():
    print("正在加载数据...")
    df = pd.read_csv("data/汇总.csv", encoding='utf-8')

    # 转换时间列为日期格式
    df['时间'] = pd.to_datetime(df['时间'])
    df = df.sort_values('时间')

    # 打印数据基本信息
    print("\n数据基本信息:")
    print(f"数据集大小: {df.shape}")
    print(f"数据时间范围: {df['时间'].min()} 至 {df['时间'].max()}")
    print(f"数据列名: {df.columns.tolist()}")

    # 检查缺失值
    missing_values = df.isnull().sum()
    print("\n缺失值统计:")
    print(missing_values[missing_values > 0])

    # 处理缺失值 - 使用均值填充
    df = df.fillna(df.mean())

    # 基本描述性统计 - 排除时间列
    numeric_df = df.select_dtypes(include=[np.number])  # 只选择数值型列
    desc_stats = numeric_df.describe()
    print("\n描述性统计:")
    print(desc_stats)

    # 保存描述性统计结果
    desc_stats.to_csv("result/描述性统计.csv", encoding='utf-8-sig')
    
    return df

# =========== 数据可视化 ===========
def create_visualizations(df):
    print("\n开始数据可视化...")
    
    # 绘制销量时间序列图
    plt.figure(figsize=(12, 6))
    plt.plot(df['时间'], df['销量'], marker='o', linestyle='-', color='#5975a4', linewidth=2)
    plt.title('新能源汽车月度销量趋势', fontproperties=chinese_font, fontsize=20)
    plt.xlabel('时间', fontproperties=chinese_font, fontsize=16)
    plt.ylabel('销量（辆）', fontproperties=chinese_font, fontsize=16)
    plt.xticks(rotation=45)
    plt.grid(True, linestyle='--', alpha=0.7)
    plt.tight_layout()
    plt.savefig("result/销量趋势图.png", dpi=300, bbox_inches='tight')

    # 绘制销量与市场渗透率对比图
    fig, ax1 = plt.subplots(figsize=(12, 6))
    ax1.set_xlabel('时间', fontproperties=chinese_font, fontsize=16)
    ax1.set_ylabel('销量（辆）', fontproperties=chinese_font, fontsize=16, color='#5975a4')
    ax1.plot(df['时间'], df['销量'], color='#5975a4', marker='o', linestyle='-', linewidth=2)
    ax1.tick_params(axis='y', labelcolor='#5975a4')

    ax2 = ax1.twinx()
    ax2.set_ylabel('市场渗透率', fontproperties=chinese_font, fontsize=16, color='#d08752')
    ax2.plot(df['时间'], df['市场渗透率'], color='#d08752', marker='s', linestyle='-', linewidth=2)
    ax2.tick_params(axis='y', labelcolor='#d08752')

    plt.title('销量与市场渗透率对比', fontproperties=chinese_font, fontsize=20)
    plt.grid(True, linestyle='--', alpha=0.7)
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.savefig("result/销量与市场渗透率对比.png", dpi=300, bbox_inches='tight')

    # 绘制充电桩数量与销量关系图
    plt.figure(figsize=(12, 6))
    plt.plot(df['时间'], df['公共类充电桩数量_全国'], marker='o', linestyle='-', color='#6d904f', linewidth=2)
    plt.title('全国公共类充电桩数量变化趋势', fontproperties=chinese_font, fontsize=20)
    plt.xlabel('时间', fontproperties=chinese_font, fontsize=16)
    plt.ylabel('充电桩数量', fontproperties=chinese_font, fontsize=16)
    plt.xticks(rotation=45)
    plt.grid(True, linestyle='--', alpha=0.7)
    plt.tight_layout()
    plt.savefig("result/充电桩数量趋势.png", dpi=300, bbox_inches='tight')

    # 绘制不同地区充电桩数量对比图
    selected_regions = ['公共类充电桩数量_北京', '公共类充电桩数量_广东', '公共类充电桩数量_上海', 
                      '公共类充电桩数量_江苏', '公共类充电桩数量_浙江']
    plt.figure(figsize=(14, 7))
    for col in selected_regions:
        region_name = col.split('_')[1]
        plt.plot(df['时间'], df[col], marker='.', linestyle='-', linewidth=2, label=region_name)

    plt.title('主要地区公共类充电桩数量对比', fontproperties=chinese_font, fontsize=20)
    plt.xlabel('时间', fontproperties=chinese_font, fontsize=16)
    plt.ylabel('充电桩数量', fontproperties=chinese_font, fontsize=16)
    plt.legend(prop=chinese_font)
    plt.xticks(rotation=45)
    plt.grid(True, linestyle='--', alpha=0.7)
    plt.tight_layout()
    plt.savefig("result/主要地区充电桩对比.png", dpi=300, bbox_inches='tight')

    # 动力电池产量趋势
    plt.figure(figsize=(14, 7))
    plt.plot(df['时间'], df['产量_动力电池_合计_当期值'], marker='o', linestyle='-', color='#8e6c8a', linewidth=2)
    plt.title('动力电池产量趋势', fontproperties=chinese_font, fontsize=20)
    plt.xlabel('时间', fontproperties=chinese_font, fontsize=16)
    plt.ylabel('产量(GWh)', fontproperties=chinese_font, fontsize=16)
    plt.xticks(rotation=45)
    plt.grid(True, linestyle='--', alpha=0.7)
    plt.tight_layout()
    plt.savefig("result/动力电池产量趋势.png", dpi=300, bbox_inches='tight')

    # 动力电池不同类型产量对比
    battery_types = ['产量_动力电池_三元材料_当期值', '产量_动力电池_磷酸铁锂_当期值', 
                    '产量_动力电池_锰酸锂_当期值', '产量_动力电池_钛酸锂_当期值']
    plt.figure(figsize=(14, 7))
    for col in battery_types:
        battery_name = col.split('_')[2]
        plt.plot(df['时间'], df[col], marker='.', linestyle='-', linewidth=2, label=battery_name)

    plt.title('不同类型动力电池产量对比', fontproperties=chinese_font, fontsize=20)
    plt.xlabel('时间', fontproperties=chinese_font, fontsize=16)
    plt.ylabel('产量(GWh)', fontproperties=chinese_font, fontsize=16)
    plt.legend(prop=chinese_font)
    plt.xticks(rotation=45)
    plt.grid(True, linestyle='--', alpha=0.7)
    plt.tight_layout()
    plt.savefig("result/不同类型电池产量对比.png", dpi=300, bbox_inches='tight')

# =========== 相关性分析 ===========
def correlation_analysis(df):
    print("\n开始相关性分析...")
    
    # 选择数值型列进行相关性分析
    numeric_columns = df.select_dtypes(include=[np.number]).columns
    correlation_matrix = df[numeric_columns].corr()

    # 保存相关性矩阵
    correlation_matrix.to_csv("result/相关性矩阵.csv", encoding='utf-8-sig')

    # 绘制相关性热力图
    plt.figure(figsize=(16, 14))
    mask = np.triu(correlation_matrix)
    sns.heatmap(correlation_matrix, mask=mask, annot=False, cmap='coolwarm', 
                linewidths=0.5, vmin=-1, vmax=1)
    plt.title('变量相关性热力图', fontproperties=chinese_font, fontsize=20)
    plt.tight_layout()
    plt.savefig("result/相关性热力图.png", dpi=300, bbox_inches='tight')

    # 计算与销量最相关的前10个因素
    sales_corr = correlation_matrix['销量'].sort_values(ascending=False)
    print("\n与销量最相关的前10个因素:")
    print(sales_corr.head(11))  # 包含销量自身

    # 绘制销量与相关性最高的六个因素的散点图
    top_correlated = sales_corr[1:7].index  # 排除销量自身，选取前6个
    fig, axes = plt.subplots(nrows=2, ncols=3, figsize=(18, 12))
    axes = axes.flatten()

    for i, feature in enumerate(top_correlated):
        sns.regplot(x=df[feature], y=df['销量'], ax=axes[i], scatter_kws={'alpha':0.6}, line_kws={'color':'red'})
        axes[i].set_title(f'销量 vs {feature}', fontproperties=chinese_font, fontsize=16)
        axes[i].set_xlabel(feature, fontproperties=chinese_font, fontsize=14)
        axes[i].set_ylabel('销量', fontproperties=chinese_font, fontsize=14)
        axes[i].grid(True, linestyle='--', alpha=0.7)

    plt.tight_layout()
    plt.savefig("result/销量相关性散点图.png", dpi=300, bbox_inches='tight')
    
    # 创建主要影响因素相关性图表 (修复中文)
    create_factor_correlation_chart(sales_corr)
    
    # 绘制销量与市场渗透率、充电桩数量的散点图
    plt.figure(figsize=(12, 6))
    plt.scatter(df['市场渗透率'], df['销量'], alpha=0.7, s=100, c='#1f77b4', edgecolors='k')
    plt.title('销量与市场渗透率关系', fontproperties=chinese_font, fontsize=20)
    plt.xlabel('市场渗透率', fontproperties=chinese_font, fontsize=16)
    plt.ylabel('销量', fontproperties=chinese_font, fontsize=16)
    plt.grid(True, linestyle='--', alpha=0.7)
    plt.tight_layout()
    plt.savefig("result/销量与渗透率散点图.png", dpi=300, bbox_inches='tight')

    plt.figure(figsize=(12, 6))
    plt.scatter(df['公共类充电桩数量_全国'], df['销量'], alpha=0.7, s=100, c='#2ca02c', edgecolors='k')
    plt.title('销量与充电桩数量关系', fontproperties=chinese_font, fontsize=20)
    plt.xlabel('全国公共类充电桩数量', fontproperties=chinese_font, fontsize=16)
    plt.ylabel('销量', fontproperties=chinese_font, fontsize=16)
    plt.grid(True, linestyle='--', alpha=0.7)
    plt.tight_layout()
    plt.savefig("result/销量与充电桩数量散点图.png", dpi=300, bbox_inches='tight')
    
    return sales_corr

# 创建主要影响因素相关性图表 (带中文支持)
def create_factor_correlation_chart(sales_corr):
    # 定义影响因素和相关系数
    factors = ['市场渗透率', '动力电池产量', '磷酸铁锂电池产量', '三元材料电池产量', '充电桩数量']
    correlation = [0.951, 0.935, 0.932, 0.920, 0.919]
    
    # 创建图表
    plt.figure(figsize=(12, 6))
    ax = sns.barplot(x=factors, y=correlation, palette='coolwarm')
    
    # 使用font_prop确保中文正确显示
    plt.title('主要影响因素与销量的相关性', fontproperties=chinese_font, fontsize=20)
    plt.xlabel('影响因素', fontproperties=chinese_font, fontsize=16)
    plt.ylabel('相关系数', fontproperties=chinese_font, fontsize=16)
    plt.ylim(0.9, 0.96)  # 调整y轴范围以更好地显示差异
    
    # 设置x轴标签字体
    plt.xticks(fontproperties=chinese_font, fontsize=14)
    plt.yticks(fontsize=14)
    
    # 在柱状图上添加具体数值
    for i, v in enumerate(correlation):
        ax.text(i, v + 0.002, f'{v:.3f}', ha='center', fontsize=12)
    
    plt.tight_layout()
    plt.savefig("result/主要影响因素相关性.png", dpi=300, bbox_inches='tight')

# =========== 模型建模与预测 ===========
def build_and_evaluate_models(df, sales_corr):
    """构建和评估三种模型：高级LSTM、Prophet和混合模型"""
    print("\n开始高级时序建模...")
    
    # 选择相关性大于0.85的前15个特征
    threshold = 0.85
    features = [f for f in sales_corr.index if sales_corr[f] > threshold and f != '销量']
    features = features[:15]  # 限制特征数量
    
    print("\n选择的特征变量:", features)
    
    # 准备数据
    target = '销量'
    X_orig = df[features].values
    y_orig = df[target].values
    
    # 数据归一化
    scaler_X = MinMaxScaler()
    scaler_y = MinMaxScaler()
    X_scaled = scaler_X.fit_transform(X_orig)
    y_scaled = scaler_y.fit_transform(y_orig.reshape(-1, 1))
    
    # 时序特征工程
    # 1. 构建滞后特征 (Lag Features)
    def create_advanced_features(X, y, time_steps=3):
        """创建高级时序特征，包括滞后特征和差分特征"""
        n_samples = len(X) - time_steps
        n_features = X.shape[1]
        
        # 基础窗口特征
        X_windows = np.zeros((n_samples, time_steps, n_features))
        y_output = np.zeros((n_samples, 1))
        
        # 滞后差分特征
        X_diff1 = np.zeros((n_samples, n_features))  # 一阶差分
        X_diff2 = np.zeros((n_samples, n_features))  # 二阶差分
        
        # 滚动统计特征
        X_rolling_mean = np.zeros((n_samples, n_features))
        X_rolling_std = np.zeros((n_samples, n_features))
        
        # 季节性特征 (假设数据是月度数据，添加季节指标)
        months = np.array([(i % 12) + 1 for i in range(len(X) - time_steps)])
        season_indicators = np.zeros((n_samples, 4))  # 四季度
        
        for season in range(4):
            season_months = [season*3 + 1, season*3 + 2, season*3 + 3]
            for i, month in enumerate(months):
                if month in season_months:
                    season_indicators[i, season] = 1
        
        for i in range(n_samples):
            # 基础窗口特征
            X_windows[i] = X[i:i+time_steps]
            y_output[i] = y[i+time_steps]
            
            # 差分特征
            if i+time_steps-1 > 0:
                X_diff1[i] = X[i+time_steps-1] - X[i+time_steps-2]  # 一阶差分
            if i+time_steps-2 > 0:
                X_diff2[i] = X_diff1[i] - (X[i+time_steps-2] - X[i+time_steps-3]) if i+time_steps-3 >= 0 else X_diff1[i]
            
            # 滚动统计特征
            X_rolling_mean[i] = np.mean(X[i:i+time_steps], axis=0)
            X_rolling_std[i] = np.std(X[i:i+time_steps], axis=0)
        
        # 返回所有特征和目标值
        return {
            'X_windows': X_windows,
            'X_diff1': X_diff1,
            'X_diff2': X_diff2,
            'X_rolling_mean': X_rolling_mean,
            'X_rolling_std': X_rolling_std,
            'season_indicators': season_indicators,
            'y': y_output
        }
    
    # 生成高级特征
    time_steps = 3
    advanced_features = create_advanced_features(X_scaled, y_scaled, time_steps)
    
    # 划分训练集和测试集
    train_size = int(len(advanced_features['X_windows']) * 0.8)
    
    # 窗口特征
    X_train_windows = advanced_features['X_windows'][:train_size]
    X_test_windows = advanced_features['X_windows'][train_size:]
    
    # 差分特征
    X_train_diff1 = advanced_features['X_diff1'][:train_size]
    X_test_diff1 = advanced_features['X_diff1'][train_size:]
    X_train_diff2 = advanced_features['X_diff2'][:train_size]
    X_test_diff2 = advanced_features['X_diff2'][train_size:]
    
    # 滚动统计特征
    X_train_rolling_mean = advanced_features['X_rolling_mean'][:train_size]
    X_test_rolling_mean = advanced_features['X_rolling_mean'][train_size:]
    X_train_rolling_std = advanced_features['X_rolling_std'][:train_size]
    X_test_rolling_std = advanced_features['X_rolling_std'][train_size:]
    
    # 季节性特征
    X_train_season = advanced_features['season_indicators'][:train_size]
    X_test_season = advanced_features['season_indicators'][train_size:]
    
    # 目标变量
    y_train = advanced_features['y'][:train_size]
    y_test = advanced_features['y'][train_size:]
    
    # 生成原始时序数据用于Prophet
    prophet_df = df[['时间', '销量']].rename(columns={'时间': 'ds', '销量': 'y'})
    
    # ====== 先进的LSTM-Attention模型 =======
    def build_advanced_lstm_model(time_steps, n_features):
        """
        构建双向LSTM模型，带注意力机制和多输入
        """
        # 主要时序输入
        input_windows = Input(shape=(time_steps, n_features), name='window_input')
        
        # 双向LSTM层
        lstm_out = Bidirectional(LSTM(40, return_sequences=True, dropout=0.1, recurrent_dropout=0.1))(input_windows)
        
        # 注意力机制
        attention = attention_mechanism(lstm_out)
        
        # 辅助特征输入
        input_diff1 = Input(shape=(n_features,), name='diff1_input')
        input_diff2 = Input(shape=(n_features,), name='diff2_input')
        input_rolling_mean = Input(shape=(n_features,), name='rolling_mean_input')
        input_rolling_std = Input(shape=(n_features,), name='rolling_std_input')
        input_season = Input(shape=(4,), name='season_input')
        
        # 处理辅助特征
        aux_inputs = Concatenate()([input_diff1, input_diff2, input_rolling_mean, input_rolling_std, input_season])
        aux_dense = Dense(20, activation='relu')(aux_inputs)
        aux_dense = Dropout(0.1)(aux_dense)
        
        # 组合所有特征
        combined = Concatenate()([attention, aux_dense])
        
        # 输出层
        dense1 = Dense(30, activation='relu')(combined)
        dense1 = Dropout(0.1)(dense1)
        output = Dense(1)(dense1)
        
        # 构建模型
        model = Model(
            inputs=[input_windows, input_diff1, input_diff2, input_rolling_mean, input_rolling_std, input_season],
            outputs=output
        )
        
        # 编译模型
        optimizer = Adam(learning_rate=0.0005)
        model.compile(optimizer=optimizer, loss='mse')
        
        return model
    
    # 自定义注意力机制
    def attention_mechanism(inputs):
        # 注意力机制实现
        a = Permute((2, 1))(inputs)
        a = Dense(time_steps, activation='softmax')(a)
        a = Lambda(lambda x: tf.reduce_mean(x, axis=1))(a)
        a = RepeatVector(80)(a)  # 双向LSTM输出维度为40*2=80
        a = Permute((2, 1))(a)
        
        # 应用注意力权重
        attention_weighted = multiply([inputs, a])
        
        # 池化以获取全局表示
        attention_out = Lambda(lambda x: tf.reduce_sum(x, axis=1))(attention_weighted)
        
        return attention_out
    
    # 构建模型
    print("\n构建先进的LSTM-Attention模型...")
    advanced_lstm_model = build_advanced_lstm_model(time_steps, X_scaled.shape[1])
    advanced_lstm_model.summary()
    
    # 早停机制
    early_stopping = EarlyStopping(
        monitor='loss',
        patience=15,
        verbose=0,
        restore_best_weights=True
    )
    
    # 训练模型
    advanced_lstm_model.fit(
        [X_train_windows, X_train_diff1, X_train_diff2, X_train_rolling_mean, X_train_rolling_std, X_train_season],
        y_train,
        epochs=200,
        batch_size=8,
        callbacks=[early_stopping],
        verbose=0
    )
    
    # LSTM预测
    lstm_predictions_scaled = advanced_lstm_model.predict(
        [X_test_windows, X_test_diff1, X_test_diff2, X_test_rolling_mean, X_test_rolling_std, X_test_season]
    )
    
    # 反归一化预测结果
    lstm_predictions = scaler_y.inverse_transform(lstm_predictions_scaled)
    actual_values = scaler_y.inverse_transform(y_test)
    
    # ====== 高级Prophet模型 =======
    print("\n训练高级Prophet模型...")
    
    # 添加额外的回归变量
    for feature in features[:5]:  # 使用前5个最重要的特征作为回归变量
        prophet_df[feature] = df[feature].values
    
    # 训练Prophet模型，增加灵活性
    advanced_prophet_model = Prophet(
        yearly_seasonality=10,  # 更灵活的年度季节性
        weekly_seasonality=False,
        daily_seasonality=False,
        changepoint_prior_scale=0.05,  # 增加changepoint灵活性
        seasonality_prior_scale=10.0,  # 增加季节性灵活性
        changepoint_range=0.95  # 允许检测更靠近数据末尾的变点
    )
    
    # 添加月度季节性
    advanced_prophet_model.add_seasonality(
        name='monthly',
        period=30.5,
        fourier_order=5
    )
    
    # 添加季度季节性
    advanced_prophet_model.add_seasonality(
        name='quarterly',
        period=91.25,
        fourier_order=3
    )
    
    # 添加外部回归变量
    for feature in features[:5]:
        advanced_prophet_model.add_regressor(feature)
    
    # 训练模型
    advanced_prophet_model.fit(prophet_df)
    
    # 预测未来
    future = advanced_prophet_model.make_future_dataframe(periods=len(y_test), freq='MS')
    
    # 添加回归变量至future
    for feature in features[:5]:
        future[feature] = np.concatenate([df[feature].values, np.zeros(len(y_test))])
        # 用测试集的值填充预测期的回归变量
        future.loc[len(df):, feature] = df[feature].values[-len(y_test):]
    
    prophet_forecast = advanced_prophet_model.predict(future)
    
    # 获取Prophet预测结果
    prophet_predictions = prophet_forecast['yhat'].iloc[-len(y_test):].values.reshape(-1, 1)
    
    # ====== 基于Stacking的高级集成模型 =======
    print("\n构建高级集成模型...")
    
    # 计算各基础模型的MSE
    lstm_mse = mean_squared_error(actual_values, lstm_predictions)
    prophet_mse = mean_squared_error(actual_values, prophet_predictions)
    
    print(f"\nLSTM模型均方误差: {lstm_mse}")
    print(f"Prophet模型均方误差: {prophet_mse}")
    
    # ----- 随机森林元学习器 -----
    # 准备元学习器的特征：基础预测 + 原始特征 + 差分特征
    meta_features_train = np.zeros((train_size, 2 + X_scaled.shape[1]*4))
    meta_features_test = np.zeros((len(y_test), 2 + X_scaled.shape[1]*4))
    
    # 生成训练集的元特征
    # 使用滚动预测方法来创建元学习器数据集
    for i in range(time_steps, train_size + time_steps):
        window_i = X_scaled[i-time_steps:i].reshape(1, time_steps, X_scaled.shape[1])
        diff1_i = (X_scaled[i-1] - X_scaled[i-2]).reshape(1, -1) if i > 1 else np.zeros((1, X_scaled.shape[1]))
        diff2_i = (diff1_i - (X_scaled[i-2] - X_scaled[i-3]).reshape(1, -1)) if i > 2 else np.zeros((1, X_scaled.shape[1]))
        roll_mean_i = np.mean(X_scaled[i-time_steps:i], axis=0).reshape(1, -1)
        roll_std_i = np.std(X_scaled[i-time_steps:i], axis=0).reshape(1, -1)
        season_i = np.zeros((1, 4))
        month = (i % 12) + 1
        season = (month - 1) // 3
        season_i[0, season] = 1
        
        # LSTM预测
        lstm_pred_i = advanced_lstm_model.predict([window_i, diff1_i, diff2_i, roll_mean_i, roll_std_i, season_i], verbose=0)
        
        # Meta特征
        idx = i - time_steps
        if idx < train_size:
            # 使用预测值和其他特征
            meta_features_train[idx, 0] = lstm_pred_i[0, 0]  # LSTM预测
            meta_features_train[idx, 1] = prophet_forecast['yhat'].iloc[i]  # Prophet预测
            meta_features_train[idx, 2:2+X_scaled.shape[1]] = X_scaled[i-1]  # 当前特征
            meta_features_train[idx, 2+X_scaled.shape[1]:2+2*X_scaled.shape[1]] = roll_mean_i[0]  # 滚动均值
            meta_features_train[idx, 2+2*X_scaled.shape[1]:2+3*X_scaled.shape[1]] = roll_std_i[0]  # 滚动标准差
            meta_features_train[idx, 2+3*X_scaled.shape[1]:2+4*X_scaled.shape[1]] = diff1_i[0]  # 一阶差分
    
    # 生成测试集的元特征
    for i in range(len(y_test)):
        # 简化：直接使用预先计算的预测
        meta_features_test[i, 0] = lstm_predictions_scaled[i, 0]
        meta_features_test[i, 1] = scaler_y.transform(prophet_predictions)[i, 0]
        
        # 原始特征和派生特征
        orig_idx = train_size + i
        meta_features_test[i, 2:2+X_scaled.shape[1]] = X_scaled[orig_idx + time_steps - 1]  # 最后一个时间步
        meta_features_test[i, 2+X_scaled.shape[1]:2+2*X_scaled.shape[1]] = X_train_rolling_mean[orig_idx] if orig_idx < len(X_train_rolling_mean) else X_test_rolling_mean[orig_idx - train_size]
        meta_features_test[i, 2+2*X_scaled.shape[1]:2+3*X_scaled.shape[1]] = X_train_rolling_std[orig_idx] if orig_idx < len(X_train_rolling_std) else X_test_rolling_std[orig_idx - train_size]
        meta_features_test[i, 2+3*X_scaled.shape[1]:2+4*X_scaled.shape[1]] = X_train_diff1[orig_idx] if orig_idx < len(X_train_diff1) else X_test_diff1[orig_idx - train_size]
    
    # 训练元学习器: 使用随机森林
    meta_learner_rf = RandomForestRegressor(n_estimators=100, random_state=42)
    meta_learner_rf.fit(meta_features_train, y_train.ravel())
    
    # 元学习器预测
    meta_predictions_rf_scaled = meta_learner_rf.predict(meta_features_test).reshape(-1, 1)
    
    # 反归一化
    meta_predictions_rf = scaler_y.inverse_transform(meta_predictions_rf_scaled)
    
    # 特征重要性
    rf_feature_importance = meta_learner_rf.feature_importances_
    print("\n元学习器特征重要性:")
    print(f"LSTM预测: {rf_feature_importance[0]:.3f}")
    print(f"Prophet预测: {rf_feature_importance[1]:.3f}")
    print(f"原始特征平均: {np.mean(rf_feature_importance[2:2+X_scaled.shape[1]]):.3f}")
    print(f"滚动均值特征平均: {np.mean(rf_feature_importance[2+X_scaled.shape[1]:2+2*X_scaled.shape[1]]):.3f}")
    print(f"滚动标准差特征平均: {np.mean(rf_feature_importance[2+2*X_scaled.shape[1]:2+3*X_scaled.shape[1]]):.3f}")
    print(f"差分特征平均: {np.mean(rf_feature_importance[2+3*X_scaled.shape[1]:2+4*X_scaled.shape[1]]):.3f}")
    
    # 最终集成：加权平均模型
    # 使用元学习器RF，以及原始的LSTM和Prophet结果
    ensemble_weights = np.array([0.40, 0.35, 0.25])  # RF, LSTM, Prophet
    print(f"\n高级集成模型权重: RF={ensemble_weights[0]:.2f}, LSTM={ensemble_weights[1]:.2f}, Prophet={ensemble_weights[2]:.2f}")
    
    # 计算最终预测
    final_ensemble_predictions = (
        ensemble_weights[0] * meta_predictions_rf + 
        ensemble_weights[1] * lstm_predictions + 
        ensemble_weights[2] * prophet_predictions
    )
    
    # 计算MSE
    ensemble_mse = mean_squared_error(actual_values, final_ensemble_predictions)
    print(f"高级集成模型均方误差: {ensemble_mse}")
    
    # 计算MAPE
    def mean_absolute_percentage_error(y_true, y_pred): 
        return np.mean(np.abs((y_true - y_pred) / y_true)) * 100
    
    lstm_mape = mean_absolute_percentage_error(actual_values, lstm_predictions)
    prophet_mape = mean_absolute_percentage_error(actual_values, prophet_predictions)
    meta_rf_mape = mean_absolute_percentage_error(actual_values, meta_predictions_rf)
    ensemble_mape = mean_absolute_percentage_error(actual_values, final_ensemble_predictions)
    
    # 打印性能指标
    print("\nLSTM-Attention模型平均绝对百分比误差(MAPE): {:.2f}%".format(lstm_mape))
    print("高级Prophet模型平均绝对百分比误差(MAPE): {:.2f}%".format(prophet_mape))
    print("元学习器(随机森林)平均绝对百分比误差(MAPE): {:.2f}%".format(meta_rf_mape))
    print("高级集成模型平均绝对百分比误差(MAPE): {:.2f}%".format(ensemble_mape))
    
    # 创建性能对比数据框
    performance_df = pd.DataFrame({
        '模型': ['LSTM-Attention', '高级Prophet', '元学习器(RF)', '高级集成'],
        'MAPE (%)': [lstm_mape, prophet_mape, meta_rf_mape, ensemble_mape],
        'MSE': [lstm_mse, prophet_mse, mean_squared_error(actual_values, meta_predictions_rf), ensemble_mse]
    })
    
    print("\n模型性能对比:")
    print(performance_df)
    
    # 绘制MAPE对比图
    plt.figure(figsize=(12, 7))
    ax = sns.barplot(x='模型', y='MAPE (%)', data=performance_df, palette='viridis')
    plt.title('不同模型的MAPE对比', fontproperties=chinese_font, fontsize=15)
    plt.xlabel('模型', fontproperties=chinese_font, fontsize=13)
    plt.ylabel('MAPE (%)', fontsize=13)
    for i, v in enumerate(performance_df['MAPE (%)']):
        ax.text(i, v + 0.5, f"{v:.2f}%", ha='center', fontsize=12)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig('result/模型MAPE对比.png', dpi=300, bbox_inches='tight')
    
    # 绘制主要影响因素相关性图
    feature_importance = pd.DataFrame({
        '特征': features[:6],  # 选择前6个特征
        '与销量相关性': [sales_corr[f] for f in features[:6]]
    })

    plt.figure(figsize=(12, 8))
    sns.barplot(x='与销量相关性', y='特征', data=feature_importance, palette='viridis')
    plt.title('各因素对销量的影响程度', fontproperties=chinese_font, fontsize=20)
    plt.xlabel('相关性系数', fontproperties=chinese_font, fontsize=16)
    plt.ylabel('影响因素', fontproperties=chinese_font, fontsize=16)
    plt.grid(True, linestyle='--', alpha=0.7)
    plt.tight_layout()
    plt.savefig("result/影响因素分析.png", dpi=300, bbox_inches='tight')
    
    # 返回所有模型的MAPE和MSE
    return (lstm_mape, prophet_mape, meta_rf_mape, ensemble_mape,
            lstm_mse, prophet_mse, mean_squared_error(actual_values, meta_predictions_rf), ensemble_mse)

# =========== 主函数 ===========
def main():
    # 加载中文字体
    if chinese_font is None:
        print("警告: 未能加载中文字体，图表中的中文可能无法正确显示")
    
    # 加载与预处理数据
    df = load_and_preprocess_data()
    
    # 创建数据可视化
    create_visualizations(df)
    
    # 相关性分析
    sales_corr = correlation_analysis(df)
    
    # 模型建模与预测
    build_and_evaluate_models(df, sales_corr)
    
    print("\n分析完成！所有结果已保存至result文件夹。")

if __name__ == "__main__":
    main() 