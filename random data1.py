import pandas as pd
import numpy as np

def generate_airtight_data():
    # 设置随机种子以保证结果可重现
    np.random.seed(42)
    
    # 生成诊断阀气密数据 (2500个，0-30之间的整数)
    diagnostic_valve = np.random.randint(0, 31, 2500)
    
    # 生成增压阀环形滤网0.38气密数据 (5000个，0-30之间的整数)
    filter_038 = np.random.randint(0, 31, 5000)
    
    # 生成增压阀环形滤网0.6气密数据 (5000个，0-30之间的整数)
    filter_06 = np.random.randint(0, 31, 5000)
    
    # 创建诊断阀DataFrame
    df_diagnostic = pd.DataFrame({
        '序号': range(1, 2501),
        '产品型号': '诊断阀',
        '气密测试数据': diagnostic_valve,
        '单位': 'kPa',
        '测试标准': '0-30 kPa',
        '测试结果': ['合格' if 0 <= x <= 30 else '不合格' for x in diagnostic_valve]
    })
    
    # 创建0.38滤网DataFrame
    df_filter_038 = pd.DataFrame({
        '序号': range(1, 5001),
        '产品型号': '增压阀环形滤网0.38',
        '气密测试数据': filter_038,
        '单位': 'kPa',
        '测试标准': '0-30 kPa',
        '测试结果': ['合格' if 0 <= x <= 30 else '不合格' for x in filter_038]
    })
    
    # 创建0.6滤网DataFrame
    df_filter_06 = pd.DataFrame({
        '序号': range(1, 5001),
        '产品型号': '增压阀环形滤网0.6',
        '气密测试数据': filter_06,
        '单位': 'kPa',
        '测试标准': '0-30 kPa',
        '测试结果': ['合格' if 0 <= x <= 30 else '不合格' for x in filter_06]
    })
    
    # 保存为Excel文件
    df_diagnostic.to_excel('诊断阀气密数据.xlsx', index=False)
    df_filter_038.to_excel('增压阀环形滤网0.38气密数据.xlsx', index=False)
    df_filter_06.to_excel('增压阀环形滤网0.6气密数据.xlsx', index=False)
    
    # 打印统计信息
    print("数据生成完成！")
    print("\n诊断阀气密数据统计：")
    print(f"  数据量：{len(diagnostic_valve)}")
    print(f"  平均值：{np.mean(diagnostic_valve):.1f}")
    print(f"  最小值：{np.min(diagnostic_valve)}")
    print(f"  最大值：{np.max(diagnostic_valve)}")
    print(f"  合格率：{sum(1 for x in diagnostic_valve if 0 <= x <= 30) / len(diagnostic_valve) * 100:.1f}%")
    
    print(f"\n增压阀环形滤网0.38气密数据统计：")
    print(f"  数据量：{len(filter_038)}")
    print(f"  平均值：{np.mean(filter_038):.1f}")
    print(f"  最小值：{np.min(filter_038)}")
    print(f"  最大值：{np.max(filter_038)}")
    print(f"  合格率：{sum(1 for x in filter_038 if 0 <= x <= 30) / len(filter_038) * 100:.1f}%")
    
    print(f"\n增压阀环形滤网0.6气密数据统计：")
    print(f"  数据量：{len(filter_06)}")
    print(f"  平均值：{np.mean(filter_06):.1f}")
    print(f"  最小值：{np.min(filter_06)}")
    print(f"  最大值：{np.max(filter_06)}")
    print(f"  合格率：{sum(1 for x in filter_06 if 0 <= x <= 30) / len(filter_06) * 100:.1f}%")
    
    print(f"\n文件已保存为：")
    print(f"- 诊断阀气密数据.xlsx")
    print(f"- 增压阀环形滤网0.38气密数据.xlsx")
    print(f"- 增压阀环形滤网0.6气密数据.xlsx")

# 执行数据生成
generate_airtight_data()