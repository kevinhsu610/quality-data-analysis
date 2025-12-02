import pandas as pd
import numpy as np

def generate_realistic_airtight_data():
    np.random.seed(42)
    
    # 生成更真实的数据分布（大多数数据集中在10-25之间）
    def generate_realistic_data(size, low=10, high=25):
        # 80%的数据在合格范围内，20%的数据在整个范围内
        main_data = np.random.randint(low, high+1, int(size * 0.8))
        full_range_data = np.random.randint(0, 31, size - len(main_data))
        combined = np.concatenate([main_data, full_range_data])
        np.random.shuffle(combined)
        return combined
    
    # 生成诊断阀气密数据
    diagnostic_valve = generate_realistic_data(2500, 12, 22)
    
    # 生成增压阀环形滤网0.38气密数据
    filter_038 = generate_realistic_data(5000, 8, 20)
    
    # 生成增压阀环形滤网0.6气密数据
    filter_06 = generate_realistic_data(5000, 10, 18)
    
    # 创建DataFrame
    df_diagnostic = pd.DataFrame({
        '序号': range(1, 2501),
        '产品型号': '诊断阀',
        '气密测试数据': diagnostic_valve,
        '单位': 'kPa',
        '测试标准': '0-30 kPa',
        '测试结果': ['合格' if 0 <= x <= 30 else '不合格' for x in diagnostic_valve]
    })
    
    df_filter_038 = pd.DataFrame({
        '序号': range(1, 5001),
        '产品型号': '增压阀环形滤网0.38',
        '气密测试数据': filter_038,
        '单位': 'kPa',
        '测试标准': '0-30 kPa',
        '测试结果': ['合格' if 0 <= x <= 30 else '不合格' for x in filter_038]
    })
    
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
    
    print("数据生成完成！")
    print("文件已保存为：")
    print("- 诊断阀气密数据.xlsx")
    print("- 增压阀环形滤网0.38气密数据.xlsx") 
    print("- 增压阀环形滤网0.6气密数据.xlsx")

# 执行数据生成
generate_realistic_airtight_data()