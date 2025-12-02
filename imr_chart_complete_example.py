#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
IMR控制图使用示例 - 完整指南

这个脚本展示了IMRControlChart类的各种功能和使用场景，包括：
1. 生成随机数据并分析
2. 从CSV文件导入数据
3. 使用自定义数据
4. 数据导出功能
5. 详细的异常检测分析
"""

# 导入必要的库
import sys
import os
import importlib.util

# 获取当前脚本所在目录
current_dir = os.path.dirname(os.path.abspath(__file__))

# 动态导入IMRControlChart类
def import_imr_control_chart():
    """动态导入IMR控制图类"""
    file_path = os.path.join(current_dir, 'IMR chart_python_20251105_0fabb2.py')
    
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"找不到IMR控制图文件: {file_path}")
    
    # 使用importlib动态导入模块
    spec = importlib.util.spec_from_file_location("IMR_module", file_path)
    if spec is None:
        raise ImportError(f"无法从 {file_path} 创建模块规格")
    
    module = importlib.util.module_from_spec(spec)
    sys.modules["IMR_module"] = module
    
    try:
        spec.loader.exec_module(module)
    except Exception as e:
        raise ImportError(f"执行模块时出错: {str(e)}")
    
    # 获取IMRControlChart类
    if hasattr(module, "IMRControlChart"):
        return module.IMRControlChart
    else:
        raise AttributeError("导入的模块中没有IMRControlChart类")

# 示例1: 生成随机数据并进行完整分析
def example_1_generate_random_data():
    """示例1: 生成随机数据并进行完整分析"""
    print("=" * 60)
    print("示例1: 生成随机数据并进行完整分析")
    print("=" * 60)
    
    try:
        # 创建IMR控制图实例并生成示例数据
        imr_chart = IMRControlChart().generate_sample_data(n=40, mean=50, std=3, add_outliers=True)
        
        print("\n1. 生成的随机数据(前10个):")
        print(imr_chart.data[:10])
        
        # 检查正态性
        print("\n2. 正态性检验:")
        normality_result = imr_chart.check_normality()
        
        # 计算控制限
        print("\n3. 计算控制限:")
        control_limits = imr_chart.calculate_control_limits()
        print(f"I图控制限 - CL: {control_limits['I_chart']['center_line']:.3f}, "
              f"UCL: {control_limits['I_chart']['ucl']:.3f}, "
              f"LCL: {control_limits['I_chart']['lcl']:.3f}")
        print(f"MR图控制限 - CL: {control_limits['MR_chart']['center_line']:.3f}, "
              f"UCL: {control_limits['MR_chart']['ucl']:.3f}, "
              f"LCL: {control_limits['MR_chart']['lcl']:.3f}")
        
        # 检查违规点
        print("\n4. 检查违规点:")
        violations = imr_chart.check_violations()
        
        # 生成完整摘要
        print("\n5. 生成分析摘要:")
        summary = imr_chart.summary()
        
        # 绘制控制图
        print("\n6. 绘制控制图...")
        chart_fig = imr_chart.plot_control_charts(highlight_violations=True, figsize=(14, 10))
        
        # 保存图表
        chart_path = "imr_chart_example_1.png"
        chart_fig.savefig(chart_path, dpi=300, bbox_inches='tight')
        print(f"图表已保存至: {chart_path}")
        
        return imr_chart
        
    except Exception as e:
        print(f"示例1执行出错: {str(e)}")
        return None

# 示例2: 从CSV文件导入数据
def example_2_import_from_csv():
    """示例2: 从CSV文件导入数据"""
    print("\n" + "=" * 60)
    print("示例2: 从CSV文件导入数据")
    print("=" * 60)
    
    try:
        # 尝试导入之前保存的演示数据
        demo_data_path = "imr_demo_data.csv"
        
        if os.path.exists(demo_data_path):
            print(f"\n1. 从文件导入数据: {demo_data_path}")
            imr_chart = IMRControlChart().import_data_from_csv(demo_data_path)
            
            print("\n2. 导入的数据统计:")
            print(f"数据点数: {len(imr_chart.data)}")
            print(f"数据范围: {min(imr_chart.data):.3f} - {max(imr_chart.data):.3f}")
            
            # 快速分析
            print("\n3. 快速分析:")
            imr_chart.calculate_control_limits()
            imr_chart.check_violations()
            
            # 只显示简要统计
            total_violations = sum(len(v) for v in imr_chart.violations['I_chart_violations'].values()) + \
                               sum(len(v) for v in imr_chart.violations['MR_chart_violations'].values())
            print(f"发现的违规点总数: {total_violations}")
            
            return imr_chart
        else:
            print(f"演示数据文件不存在: {demo_data_path}")
            print("请先运行示例1或手动创建CSV文件")
            return None
            
    except Exception as e:
        print(f"示例2执行出错: {str(e)}")
        return None

# 示例3: 使用自定义数据
def example_3_custom_data():
    """示例3: 使用自定义数据"""
    print("\n" + "=" * 60)
    print("示例3: 使用自定义数据")
    print("=" * 60)
    
    try:
        # 创建自定义数据集（含异常点）
        print("\n1. 使用自定义数据集（含异常点）")
        custom_data = [10.1, 10.3, 9.9, 10.0, 10.2, 9.8, 10.4, 10.1, 9.9, 10.3,  # 正常数据
                      10.2, 10.0, 9.8, 10.1, 9.9, 10.4, 10.3, 10.1, 9.9, 10.0,  
                      15.0,  # 异常点 - 大值
                      9.8, 9.9, 10.1, 10.2, 10.0, 9.9, 10.3, 10.1, 9.8,  
                      5.0]   # 异常点 - 小值
        
        # 创建IMR控制图实例
        imr_chart = IMRControlChart(custom_data)
        
        # 分析并绘制
        print("\n2. 分析自定义数据...")
        imr_chart.calculate_control_limits()
        imr_chart.check_violations()
        
        print("\n3. 生成摘要:")
        summary = imr_chart.summary()
        
        print("\n4. 绘制控制图...")
        imr_chart.plot_control_charts(highlight_violations=True)
        
        return imr_chart
        
    except Exception as e:
        print(f"示例3执行出错: {str(e)}")
        return None

# 示例4: 数据导出功能
def example_4_export_data(imr_chart):
    """示例4: 数据导出功能"""
    if imr_chart is None:
        print("\n示例4: 无法执行数据导出，缺少有效的IMR控制图实例")
        return
    
    print("\n" + "=" * 60)
    print("示例4: 数据导出功能")
    print("=" * 60)
    
    try:
        # 导出数据到CSV
        export_path = "exported_imr_data.csv"
        print(f"\n1. 导出数据到CSV: {export_path}")
        imr_chart.save_data_to_csv(export_path, column_name='Measurements')
        
        # 验证导出是否成功
        if os.path.exists(export_path):
            print(f"\n2. 导出成功！文件大小: {os.path.getsize(export_path)} 字节")
            print("   可以在Excel或其他数据分析工具中打开此文件进行查看")
        
    except Exception as e:
        print(f"示例4执行出错: {str(e)}")

# 示例5: 详细的违规点分析
def example_5_detailed_violation_analysis(imr_chart):
    """示例5: 详细的违规点分析"""
    if imr_chart is None or imr_chart.violations is None:
        print("\n示例5: 无法执行违规点分析，缺少有效的分析结果")
        return
    
    print("\n" + "=" * 60)
    print("示例5: 详细的违规点分析")
    print("=" * 60)
    
    try:
        # 获取违规点信息
        i_violations = imr_chart.violations['I_chart_violations']
        mr_violations = imr_chart.violations['MR_chart_violations']
        
        print("\n1. I图违规点详细分析:")
        
        # 超出控制限的点
        if len(i_violations['outside_limits']) > 0:
            print(f"   超出控制限的点 ({len(i_violations['outside_limits'])}个):")
            for idx in i_violations['outside_limits']:
                value = imr_chart.data[idx]
                deviation = abs(value - imr_chart.center_line_i) / (imr_chart.ucl_i - imr_chart.center_line_i) * 100
                print(f"     序号 {idx+1}: {value:.3f} (偏离中心线 {deviation:.1f}%)")
        else:
            print("   没有超出控制限的点")
        
        # 连串分析
        if len(i_violations['runs']) > 0:
            print(f"\n   连续7点在同一侧 ({len(i_violations['runs'])}个连串):")
            for run_start in i_violations['runs']:
                print(f"     从序号 {run_start+1} 开始的连串")
        else:
            print("\n   没有发现连续7点在同一侧的情况")
        
        # 趋势分析
        if len(i_violations['trends']) > 0:
            print(f"\n   连续7点持续上升/下降 ({len(i_violations['trends'])}个趋势):")
            for trend_start in i_violations['trends']:
                print(f"     从序号 {trend_start+1} 开始的趋势")
        else:
            print("\n   没有发现连续7点持续上升/下降的趋势")
            
    except Exception as e:
        print(f"示例5执行出错: {str(e)}")

# 主函数
def main():
    """主函数 - 运行所有示例"""
    print("IMR控制图完整使用指南")
    print("这是一个展示IMR控制图各种功能的综合示例")
    
    global IMRControlChart
    
    try:
        # 导入IMRControlChart类
        print("\n正在导入IMRControlChart类...")
        IMRControlChart = import_imr_control_chart()
        print("导入成功！")
        
        # 运行所有示例
        chart1 = example_1_generate_random_data()
        chart2 = example_2_import_from_csv()
        chart3 = example_3_custom_data()
        
        # 使用chart1进行导出和详细分析
        example_4_export_data(chart1)
        example_5_detailed_violation_analysis(chart1)
        
        print("\n" + "=" * 60)
        print("IMR控制图示例演示完成！")
        print("=" * 60)
        print("\n您可以根据需要修改上述示例中的参数和数据来满足特定需求。")
        print("\n提示：")
        print("1. 对于实际应用，建议收集至少20-30个数据点以获得可靠的控制限")
        print("2. 定期更新控制图以监控过程变化")
        print("3. 当发现违规点时，应调查并采取措施消除特殊原因")
        
    except Exception as e:
        print(f"执行过程中出错: {str(e)}")
        import traceback
        traceback.print_exc()

# 如果直接运行此脚本
if __name__ == "__main__":
    main()