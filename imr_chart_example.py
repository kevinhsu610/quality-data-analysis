import numpy as np
import sys
import os
import importlib.util

# 动态导入IMR控制图类
file_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'IMR chart_python_20251105_0fabb2.py')
spec = importlib.util.spec_from_file_location('imr_module', file_path)
imr_module = importlib.util.module_from_spec(spec)
sys.modules['imr_module'] = imr_module
spec.loader.exec_module(imr_module)

# 从模块中获取IMRControlChart类
IMRControlChart = imr_module.IMRControlChart

# 示例1: 使用随机生成的数据
def example1_generate_data():
    print("\n示例1: 使用随机生成的数据")
    print("-" * 50)
    
    # 创建实例并生成示例数据
    imr = IMRControlChart().generate_sample_data(
        n=40,          # 40个数据点
        mean=50,       # 均值为50
        std=3,         # 标准差为3
        add_outliers=True,  # 添加异常点
        seed=42        # 设置随机种子以确保结果可重复
    )
    
    # 执行分析
    imr.check_normality()  # 正态性检验
    imr.summary()         # 生成摘要
    imr.plot_control_charts()  # 绘制控制图

# 示例2: 导入CSV文件数据
def example2_import_csv():
    print("\n示例2: 导入CSV文件数据")
    print("-" * 50)
    
    try:
        # 首先生成并保存示例数据
        imr_temp = IMRControlChart().generate_sample_data(n=35, mean=200, std=10)
        sample_file = "imr_demo_data.csv"
        imr_temp.save_data_to_csv(sample_file)
        print(f"\n已创建示例数据文件: {sample_file}")
        
        # 从CSV文件导入数据
        imr = IMRControlChart()
        imr.import_data_from_csv(sample_file)
        
        # 分析并绘图
        imr.summary()
        imr.plot_control_charts(save_path="imr_chart_output.png")  # 保存图表
        print("\n图表已保存为 imr_chart_output.png")
    except Exception as e:
        print(f"导入数据时出错: {e}")

# 示例3: 自定义数据
def example3_custom_data():
    print("\n示例3: 使用自定义数据")
    print("-" * 50)
    
    # 创建一些自定义数据（例如生产过程中的测量值）
    custom_data = [
        12.5, 12.8, 12.7, 12.6, 12.9, 12.4, 12.6, 12.7, 12.5, 12.8,
        12.6, 12.7, 12.5, 12.9, 12.6, 12.7, 12.8, 12.5, 12.7, 12.6,
        13.2, 12.6, 12.7, 12.5, 12.8, 12.6, 12.7, 12.4, 12.6, 12.7,
        12.3, 12.6, 12.7, 12.8, 12.6, 12.5, 12.7, 12.6, 12.8, 12.9
    ]
    
    # 创建实例并设置数据
    imr = IMRControlChart(custom_data)
    
    # 分析并绘图
    imr.summary()
    imr.plot_control_charts(highlight_violations=True, figsize=(14, 10))

# 示例4: 链式调用
def example4_chained_calls():
    print("\n示例4: 链式调用方法")
    print("-" * 50)
    
    # 使用链式调用进行一系列操作
    imr = IMRControlChart()
    
    # 生成数据 -> 检查正态性 -> 计算控制限 -> 绘制图表
    result = imr.generate_sample_data(n=30, mean=10, std=1.5, add_outliers=False) \
                .check_normality() \
                .calculate_control_limits()
    
    # 绘制图表
    imr.plot_control_charts(highlight_violations=False)
    print("\n链式调用完成!")

# 示例5: 详细分析违规点
def example5_analyze_violations():
    print("\n示例5: 详细分析违规点")
    print("-" * 50)
    
    # 创建包含明显异常的数据
    np.random.seed(123)
    normal_data = np.random.normal(100, 5, 35)
    # 添加一些明显的异常点
    normal_data[10] = 130  # 大幅偏高
    normal_data[25] = 70   # 大幅偏低
    
    imr = IMRControlChart(normal_data)
    
    # 获取违规点信息
    violations = imr.check_violations()
    
    print("\n详细违规点分析:")
    print(f"I图超出控制限的点: {violations['I_chart_violations']['outside_limits'] + 1}")
    print(f"接近控制限的点: {violations['I_chart_violations']['points_near_limits'] + 1}")
    
    # 绘制图表并高亮显示违规点
    imr.plot_control_charts(highlight_violations=True)

# 运行所有示例
def run_all_examples():
    print("IMR控制图功能使用示例")
    print("=" * 50)
    
    # 运行各个示例
    example1_generate_data()
    example2_import_csv()
    example3_custom_data()
    example4_chained_calls()
    example5_analyze_violations()
    
    print("\n所有示例运行完成!")
    print("\n您可以通过修改这些示例来满足您的具体需求:")
    print("1. 导入您自己的CSV数据文件")
    print("2. 调整图表大小和样式")
    print("3. 保存图表到文件")
    print("4. 使用不同的统计检验方法")

if __name__ == "__main__":
    run_all_examples()