"""
测量设备一致性分析案例测试脚本
测试三个不同一致性水平的案例数据
"""

import pandas as pd
import numpy as np
import sys
import os

# 添加当前目录到路径
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

# 导入测量设备一致性分析模块
try:
    import deepseek_python_20251115_940c85 as module_measurement_consistency
    print("✓ 成功导入测量设备一致性分析模块")
except ImportError as e:
    print(f"✗ 导入模块失败: {e}")
    sys.exit(1)

def test_case(df, case_name, expected_rows):
    """测试单个案例"""
    print(f"\n{'='*60}")
    print(f"测试案例: {case_name}")
    print(f"{'='*60}")
    
    # 检查数据量
    actual_rows = len(df)
    print(f"数据行数: {actual_rows} (期望: {expected_rows})")
    
    if actual_rows < expected_rows:
        print(f"⚠️  警告: 数据量不足，期望{expected_rows}行，实际{actual_rows}行")
    
    # 创建分析器
    analyzer = module_measurement_consistency.MeasurementConsistencyTool()
    
    # 加载数据
    analyzer.load_data(df)
    
    # 运行完整分析
    results = analyzer.run_full_analysis()
    
    # 显示结果
    print("\n分析结果:")
    
    # 配对t检验
    t_results = results['t_test']
    print(f"配对t检验 P值: {t_results['p_value']:.4f}")
    print(f"平均差值: {t_results['mean_difference']:.4f}")
    if t_results['significant']:
        print("⚠️  存在显著性差异")
    else:
        print("✅ 无显著性差异")
    
    # Bland-Altman分析
    ba_results = results['bland_altman']
    print(f"Bland-Altman 一致性界限内点数: {ba_results['proportion_within_limits']:.1%}")
    print(f"平均差值: {ba_results['mean_difference']:.4f}")
    if ba_results['good_agreement']:
        print("✅ 一致性良好")
    else:
        print("⚠️  一致性不佳")
    
    # 相关性分析
    corr_results = results['correlation']
    print(f"Pearson相关系数: {corr_results['pearson_r']:.4f}")
    if corr_results['strong_correlation']:
        print("✅ 强相关性")
    else:
        print("⚠️  相关性不足")
    
    return results

def main():
    """主函数"""
    print("测量设备一致性分析案例测试")
    print("="*60)
    
    # 读取案例数据
    try:
        df_all = pd.read_csv('measurement_consistency_cases.csv')
        print(f"✓ 成功读取案例数据文件，共{len(df_all)}行数据")
    except Exception as e:
        print(f"✗ 读取案例数据失败: {e}")
        return
    
    # 测试案例1：优秀一致性
    df_case1 = df_all.iloc[0:10].copy()
    results1 = test_case(df_case1, "优秀一致性案例", 10)
    
    # 测试案例2：一般一致性
    df_case2 = df_all.iloc[10:30].copy()
    results2 = test_case(df_case2, "一般一致性案例", 20)
    
    # 测试案例3：一致性不足
    df_case3 = df_all.iloc[30:50].copy()
    results3 = test_case(df_case3, "一致性不足案例", 20)
    
    # 总结
    print(f"\n{'='*60}")
    print("测试总结")
    print(f"{'='*60}")
    print("✅ 所有案例测试完成！")
    print(f"案例1数据范围: 第1-10行")
    print(f"案例2数据范围: 第11-30行") 
    print(f"案例3数据范围: 第31-50行")
    print("\n建议在Streamlit应用中分别测试这些数据范围以获得更详细的结果")

if __name__ == "__main__":
    main()