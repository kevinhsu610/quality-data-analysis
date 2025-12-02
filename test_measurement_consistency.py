import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import deepseek_python_20251115_940c85 as measurement_tool

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False

def test_measurement_consistency():
    """测试测量设备一致性分析功能"""
    
    print("=== 测量设备一致性分析功能测试 ===\n")
    
    # 测试数据1：优秀一致性
    print("测试案例1：优秀一致性")
    data1 = {
        '机A平均值': [10.02, 9.98, 10.05, 9.97, 10.03, 9.99, 10.01, 10.04, 9.96, 10.00],
        '机B平均值': [10.01, 9.99, 10.04, 9.98, 10.02, 10.00, 10.00, 10.03, 9.97, 10.01]
    }
    df1 = pd.DataFrame(data1)
    
    analyzer1 = measurement_tool.MeasurementConsistencyTool()
    analyzer1.load_data(df1)
    results1 = analyzer1.run_full_analysis()
    
    print(f"配对t检验P值: {results1['t_test']['p_value']:.4f}")
    print(f"Bland-Altman一致性: {results1['bland_altman']['proportion_within_limits']:.1%}")
    print(f"Pearson相关系数: {results1['correlation']['pearson_r']:.4f}")
    # print(f"综合评估: {results1['overall_conclusion']}\n")
    
    # 测试数据2：一般一致性
    print("测试案例2：一般一致性")
    data2 = {
        '机A平均值': [25.15, 24.95, 25.08, 24.92, 25.20, 25.02, 24.88, 25.10, 25.14, 24.96],
        '机B平均值': [25.05, 24.85, 24.98, 24.82, 25.10, 24.92, 24.78, 25.00, 25.04, 24.86]
    }
    df2 = pd.DataFrame(data2)
    
    analyzer2 = measurement_tool.MeasurementConsistencyTool()
    analyzer2.load_data(df2)
    results2 = analyzer2.run_full_analysis()
    
    print(f"配对t检验P值: {results2['t_test']['p_value']:.4f}")
    print(f"Bland-Altman一致性: {results2['bland_altman']['proportion_within_limits']:.1%}")
    print(f"Pearson相关系数: {results2['correlation']['pearson_r']:.4f}")
    # print(f"综合评估: {results2['overall_conclusion']}\n")
    
    # 测试数据3：一致性不足
    print("测试案例3：一致性不足")
    data3 = {
        '机A平均值': [15.20, 14.60, 15.50, 14.40, 15.80, 14.90, 14.30, 15.40, 15.10, 14.70],
        '机B平均值': [14.80, 15.40, 14.50, 15.60, 14.20, 15.10, 15.70, 14.60, 14.90, 15.30]
    }
    df3 = pd.DataFrame(data3)
    
    analyzer3 = measurement_tool.MeasurementConsistencyTool()
    analyzer3.load_data(df3)
    results3 = analyzer3.run_full_analysis()
    
    print(f"配对t检验P值: {results3['t_test']['p_value']:.4f}")
    print(f"Bland-Altman一致性: {results3['bland_altman']['proportion_within_limits']:.1%}")
    print(f"Pearson相关系数: {results3['correlation']['pearson_r']:.4f}")
    # print(f"综合评估: {results3['overall_conclusion']}\n")
    
    print("=== 测试完成 ===")

if __name__ == "__main__":
    test_measurement_consistency()