import pandas as pd
import numpy as np
from scipy import stats
from bokeh.plotting import figure, output_file, save
from bokeh.layouts import column, row
from bokeh.models import Span, HoverTool, BoxAnnotation
import warnings
warnings.filterwarnings('ignore')

def create_control_chart(data, sample_size=5, usl=None, lsl=None):
    """
    创建Xbar-R控制图和Q-Q正态图
    
    参数:
        data: 数据文件路径或numpy数组
        sample_size: 子组大小
        usl: 规格上限
        lsl: 规格下限
    """
    # 读取数据
    if isinstance(data, str):
        df = pd.read_csv(data)
        values = df.iloc[:, 0].values  # 假设第一列是数据
    else:
        values = np.array(data)
    
    # 确保数据可以被sample_size整除
    n_samples = len(values) // sample_size
    values = values[:n_samples * sample_size]
    
    # 重新整形数据为子组
    subgroups = values.reshape(-1, sample_size)
    
    # 计算每个子组的均值和极差
    subgroup_means = np.mean(subgroups, axis=1)
    subgroup_ranges = np.max(subgroups, axis=1) - np.min(subgroups, axis=1)
    
    # 计算中心线和控制限
    mean_of_means = np.mean(subgroup_means)
    mean_of_ranges = np.mean(subgroup_ranges)
    
    # 计算控制限系数
    if sample_size <= 25:
        d2, d3, d4 = get_control_chart_constants(sample_size)
    else:
        d2, d3, d4 = get_control_chart_constants(25)
    
    # Xbar图控制限
    xbar_ucl = mean_of_means + 3 * (mean_of_ranges / d2)
    xbar_lcl = mean_of_means - 3 * (mean_of_ranges / d2)
    xbar_cl = mean_of_means
    
    # R图控制限
    r_ucl = d4 * mean_of_ranges
    r_lcl = max(0, d3 * mean_of_ranges)
    r_cl = mean_of_ranges
    
    # 创建数据框
    subgroup_df = pd.DataFrame({
        'subgroup': range(1, len(subgroup_means) + 1),
        'mean': subgroup_means,
        'range': subgroup_ranges,
        'xbar_outlier': (subgroup_means > xbar_ucl) | (subgroup_means < xbar_lcl),
        'r_outlier': (subgroup_ranges > r_ucl) | (subgroup_ranges < r_lcl)
    })
    
    # 计算过程能力
    overall_mean = np.mean(values)
    overall_std = np.std(values, ddof=1)
    
    # 计算Cp和Cpk
    if usl is not None and lsl is not None:
        cp = (usl - lsl) / (6 * overall_std)
        cpu = (usl - overall_mean) / (3 * overall_std)
        cpl = (overall_mean - lsl) / (3 * overall_std)
        cpk = min(cpu, cpl)
        
        # 计算Ppk
        ppk = cpk  # 简化计算
    else:
        cp = None
        cpk = None
        ppk = None
    
    # 打印统计信息
    print_statistics(mean_of_means, mean_of_ranges, xbar_ucl, xbar_lcl,
                     r_ucl, r_lcl, cpk, cp, overall_mean, overall_std, subgroup_df, values, usl, lsl, ppk)
    
    # 创建图表
    output_file("quality_control_charts.html", title="质量控制图")
    
    # 创建Xbar图
    xbar_plot = create_xbar_plot(subgroup_df, xbar_ucl, xbar_lcl, xbar_cl, usl, lsl)
    
    # 创建R图
    r_plot = create_r_plot(subgroup_df, r_ucl, r_lcl, r_cl)
    
    # 创建过程能力图
    capability_plot = create_capability_plot(values, overall_mean, overall_std, usl, lsl)
    
    # 创建数据分布直方图
    histogram_plot = create_histogram_plot(values)
    
    # 创建Q-Q正态图
    qq_plot = create_qq_plot(values)
    
    # 组合图表 - 3行2列布局
    layout = column(
        row(xbar_plot, r_plot),
        row(capability_plot, histogram_plot),
        row(qq_plot, create_summary_plot(cpk, overall_mean, overall_std, values))
    )
    
    save(layout)
    
    # 准备统计信息
    statistics = {
        'num_subgroups': len(subgroup_df),
        'overall_mean': overall_mean,
        'overall_std': overall_std,
        'xbar_ucl': xbar_ucl,
        'xbar_lcl': xbar_lcl,
        'xbar_cl': xbar_cl,
        'r_ucl': r_ucl,
        'r_lcl': r_lcl,
        'r_cl': r_cl,
        'cp': cp,
        'cpk': cpk,
        'ppk': ppk,
        'xbar_outliers': len(subgroup_df[subgroup_df['xbar_outlier']]),
        'r_outliers': len(subgroup_df[subgroup_df['r_outlier']])
    }
    
    return {
        'xbar_plot': xbar_plot,
        'r_plot': r_plot,
        'capability_plot': capability_plot,
        'histogram_plot': histogram_plot,
        'qq_plot': qq_plot,
        'subgroup_df': subgroup_df,
        'cpk': cpk,
        'cp': cp,
        'statistics': statistics
    }

def get_control_chart_constants(n):
    """获取控制图常数"""
    constants = {
        2: (1.128, 0.853, 3.267),
        3: (1.693, 0.888, 2.574),
        4: (2.059, 0.880, 2.282),
        5: (2.326, 0.864, 2.114),
        6: (2.534, 0.848, 2.004),
        7: (2.704, 0.833, 1.924),
        8: (2.847, 0.820, 1.864),
        9: (2.970, 0.808, 1.816),
        10: (3.078, 0.797, 1.777),
        11: (3.173, 0.787, 1.744),
        12: (3.258, 0.778, 1.717),
        13: (3.336, 0.770, 1.693),
        14: (3.407, 0.763, 1.672),
        15: (3.472, 0.756, 1.653),
        16: (3.532, 0.750, 1.637),
        17: (3.588, 0.744, 1.622),
        18: (3.640, 0.739, 1.608),
        19: (3.689, 0.734, 1.597),
        20: (3.735, 0.729, 1.585),
        21: (3.778, 0.724, 1.575),
        22: (3.819, 0.720, 1.566),
        23: (3.858, 0.716, 1.557),
        24: (3.895, 0.712, 1.548),
        25: (3.931, 0.708, 1.541)
    }
    return constants.get(n, (2.326, 0.864, 2.114))  # 默认n=5

def create_xbar_plot(subgroup_df, ucl, lcl, cl, usl=None, lsl=None):
    """创建Xbar控制图"""
    plot = figure(title="Xbar控制图", width=600, height=400, 
                  x_axis_label="子组", y_axis_label="均值")
    
    # 添加悬停工具
    hover = HoverTool(tooltips=[
        ("子组", "@subgroup"),
        ("均值", "@mean{0.3f}"),
        ("异常", "@xbar_outlier")
    ])
    plot.add_tools(hover)
    
    # 绘制控制限
    plot.line(subgroup_df['subgroup'], [ucl] * len(subgroup_df), 
              line_dash="dashed", line_color="red", legend_label="UCL")
    plot.line(subgroup_df['subgroup'], [lcl] * len(subgroup_df), 
              line_dash="dashed", line_color="red", legend_label="LCL")
    plot.line(subgroup_df['subgroup'], [cl] * len(subgroup_df), 
              line_color="green", legend_label="CL")
    
    # 绘制规格限（如果提供）
    if usl is not None:
        plot.line(subgroup_df['subgroup'], [usl] * len(subgroup_df), 
                  line_dash="dotted", line_color="orange", legend_label="USL")
    if lsl is not None:
        plot.line(subgroup_df['subgroup'], [lsl] * len(subgroup_df), 
                  line_dash="dotted", line_color="orange", legend_label="LSL")
    
    # 绘制数据点
    normal_data = subgroup_df[~subgroup_df['xbar_outlier']]
    outlier_data = subgroup_df[subgroup_df['xbar_outlier']]
    
    plot.circle(normal_data['subgroup'], normal_data['mean'], size=8, color="blue", legend_label="正常点")
    if len(outlier_data) > 0:
        plot.circle(outlier_data['subgroup'], outlier_data['mean'], size=10, 
                   color="red", legend_label="异常点")
    
    # 添加异常点标注
    for _, row in outlier_data.iterrows():
        plot.text(x=row['subgroup'], y=row['mean'] + 0.1, text=["异常"], 
                 text_color="red", text_align="center", text_font_size="10pt")
    
    return plot

def create_r_plot(subgroup_df, ucl, lcl, cl):
    """创建R控制图"""
    plot = figure(title="R控制图", width=600, height=400, 
                  x_axis_label="子组", y_axis_label="极差")
    
    # 添加悬停工具
    hover = HoverTool(tooltips=[
        ("子组", "@subgroup"),
        ("极差", "@range{0.3f}"),
        ("异常", "@r_outlier")
    ])
    plot.add_tools(hover)
    
    # 绘制控制限
    plot.line(subgroup_df['subgroup'], [ucl] * len(subgroup_df), 
              line_dash="dashed", line_color="red", legend_label="UCL")
    plot.line(subgroup_df['subgroup'], [max(0, lcl)] * len(subgroup_df), 
              line_dash="dashed", line_color="red", legend_label="LCL")
    plot.line(subgroup_df['subgroup'], [cl] * len(subgroup_df), 
              line_color="green", legend_label="CL")
    
    # 绘制数据点
    normal_data = subgroup_df[~subgroup_df['r_outlier']]
    outlier_data = subgroup_df[subgroup_df['r_outlier']]
    
    plot.circle(normal_data['subgroup'], normal_data['range'], size=8, color="blue", legend_label="正常点")
    if len(outlier_data) > 0:
        plot.circle(outlier_data['subgroup'], outlier_data['range'], size=10, 
                   color="red", legend_label="异常点")
    
    return plot

def create_capability_plot(values, mean, std, usl, lsl):
    """创建过程能力图"""
    plot = figure(title="过程能力分析", width=600, height=400, 
                  x_axis_label="值", y_axis_label="密度")
    
    # 创建正态分布曲线
    x = np.linspace(mean - 4*std, mean + 4*std, 100)
    y = stats.norm.pdf(x, mean, std)
    
    plot.line(x, y, line_width=2, color="blue", legend_label="正态分布")
    
    # 添加规格限线
    if usl is not None and lsl is not None:
        plot.line([usl, usl], [0, max(y)*1.1], line_dash="dashed", 
                 line_color="red", line_width=2, legend_label="USL/LSL")
        plot.line([lsl, lsl], [0, max(y)*1.1], line_dash="dashed", 
                 line_color="red", line_width=2)
        
        # 填充超出规格的区域
        x_fill_usl = x[x >= usl]
        y_fill_usl = stats.norm.pdf(x_fill_usl, mean, std)
        if len(x_fill_usl) > 0:
            plot.patch(list(x_fill_usl) + [usl, usl], list(y_fill_usl) + [0, 0], 
                      alpha=0.3, color="red", legend_label="超出规格")
        
        x_fill_lsl = x[x <= lsl]
        y_fill_lsl = stats.norm.pdf(x_fill_lsl, mean, std)
        if len(x_fill_lsl) > 0:
            plot.patch(list(x_fill_lsl) + [lsl, lsl], list(y_fill_lsl) + [0, 0], 
                      alpha=0.3, color="red")
    
    return plot

def create_histogram_plot(values):
    """创建数据分布直方图"""
    plot = figure(title="数据分布直方图", width=600, height=400, 
                  x_axis_label="值", y_axis_label="频数")
    
    # 计算直方图
    hist, edges = np.histogram(values, bins=20)
    
    # 绘制直方图
    plot.quad(top=hist, bottom=0, left=edges[:-1], right=edges[1:], 
             fill_color="skyblue", line_color="white", alpha=0.7)
    
    return plot

def create_qq_plot(data):
    """创建Q-Q正态图"""
    plot = figure(title="Q-Q正态图", width=600, height=400, 
                  x_axis_label="理论分位数", y_axis_label="样本分位数")
    
    # 计算Q-Q图数据
    sorted_data = np.sort(data)
    n = len(sorted_data)
    
    # 计算理论分位数 (使用Filliben估计)
    theoretical_quantiles = stats.norm.ppf((np.arange(1, n+1) - 0.3175) / (n + 0.365))
    
    # 计算相关系数
    correlation = np.corrcoef(sorted_data, theoretical_quantiles)[0, 1]
    
    # 绘制Q-Q散点图
    plot.circle(theoretical_quantiles, sorted_data, size=5, color="blue", alpha=0.7)
    
    # 添加理想正态线 (y = x * std + mean)
    data_std = np.std(data, ddof=1)
    data_mean = np.mean(data)
    
    min_val = min(min(theoretical_quantiles), min(sorted_data))
    max_val = max(max(theoretical_quantiles), max(sorted_data))
    
    # 理想正态线
    ideal_line_x = np.array([min_val, max_val])
    ideal_line_y = ideal_line_x * data_std + data_mean
    plot.line(ideal_line_x, ideal_line_y, line_color="red", line_dash="dashed", 
              line_width=2, legend_label="理想正态线")
    
    # 添加统计信息
    stats_text = f"样本数量: {n}\n相关系数: {correlation:.4f}"
    
    # Shapiro-Wilk正态性检验
    if n >= 3:
        shapiro_stat, shapiro_p = stats.shapiro(data)
        stats_text += f"\nShapiro-Wilk: {shapiro_stat:.4f} (p={shapiro_p:.4f})"
        
        if shapiro_p > 0.05:
            normality_conclusion = "数据符合正态分布"
            result_color = "green"
        else:
            normality_conclusion = "数据不符合正态分布"
            result_color = "red"
        
        stats_text += f"\n{normality_conclusion}"
    
    plot.text(x=[min_val + (max_val - min_val) * 0.05], 
              y=[min_val + (max_val - min_val) * 0.9], 
              text=[stats_text], text_align='left', text_baseline='top',
              text_font_size="10pt", text_color="black",
              background_fill_color='white', background_fill_alpha=0.8)
    
    plot.legend.location = "bottom_right"
    
    return plot

def create_summary_plot(cpk, mean, std, data):
    """创建汇总信息图"""
    plot = figure(title="统计汇总", width=600, height=400, 
                  x_range=(-1, 1), y_range=(-1, 1))
    
    # 隐藏坐标轴
    plot.axis.visible = False
    plot.grid.visible = False
    
    # 添加汇总文本
    summary_text = f"""
    统计汇总:
    
    样本数量: {len(data)}
    平均值: {mean:.3f}
    标准差: {std:.3f}
    
    过程能力:
    Cp: {cpk if cpk else 'N/A':.3f}
    Cpk: {cpk if cpk else 'N/A':.3f}
    
    数据范围:
    最小值: {np.min(data):.3f}
    最大值: {np.max(data):.3f}
    """
    
    plot.text(x=0, y=0, text=[summary_text], text_align='center', 
              text_baseline='middle', text_font_size="12pt")
    
    return plot

def print_statistics(mean_of_means, mean_of_ranges, xbar_ucl, xbar_lcl,
                     r_ucl, r_lcl, cpk, cp, overall_mean, overall_std, subgroup_df, data=None, usl=None, lsl=None, ppk=None):
    """Print statistical information"""
    xbar_outliers = subgroup_df[subgroup_df['xbar_outlier']]
    r_outliers = subgroup_df[subgroup_df['r_outlier']]
    
    print("=" * 60)
    print("Quality Control Statistical Report")
    print("=" * 60)
    print(f"Xbar Chart Statistics:")
    print(f"  Center Line (CL): {mean_of_means:.4f}")
    print(f"  Upper Control Limit (UCL): {xbar_ucl:.4f}")
    print(f"  Lower Control Limit (LCL): {xbar_lcl:.4f}")
    print(f"  Number of Outliers: {len(xbar_outliers)}")
    if len(xbar_outliers) > 0:
        print(f"  Outlier Subgroups: {list(xbar_outliers['subgroup'])}")
    
    print(f"R Chart Statistics:")
    print(f"  Center Line (CL): {mean_of_ranges:.4f}")
    print(f"  Upper Control Limit (UCL): {r_ucl:.4f}")
    print(f"  Lower Control Limit (LCL): {r_lcl:.4f}")
    print(f"  Number of Outliers: {len(r_outliers)}")
    if len(r_outliers) > 0:
        print(f"  Outlier Subgroups: {list(r_outliers['subgroup'])}")
    
    print(f"Process Capability:")
    print(f"  Overall Mean: {overall_mean:.4f}")
    print(f"  Overall Std Dev: {overall_std:.4f}")
    print(f"  Cp Index: {cp if cp else 'N/A':.4f}")
    print(f"  Cpk Index: {cpk if cpk else 'N/A':.4f}")
    if ppk is not None:
        print(f"  Ppk Index: {ppk:.4f}")
    
    # Cpk evaluation
    if cpk is not None:
        if cpk >= 1.67:
            evaluation = "Excellent"
        elif cpk >= 1.33:
            evaluation = "Good"
        elif cpk >= 1.0:
            evaluation = "Adequate"
        elif cpk >= 0.67:
            evaluation = "Inadequate"
        else:
            evaluation = "Poor"
        
        print(f"  Process Capability Assessment: {evaluation}")
    
    # Data distribution analysis
    if data is not None and usl is not None and lsl is not None:
        print("=" * 60)
        print("=== Data Distribution Analysis ===")
        
        # Normality test
        if len(data) >= 3:
            print(f"Normality Test:")
            
            # Shapiro-Wilk test
            shapiro_stat, shapiro_p = stats.shapiro(data)
            print(f"  Shapiro-Wilk Test:")
            print(f"    Statistic: {shapiro_stat:.4f}")
            print(f"    p-value: {shapiro_p:.4f}")
            
            # Anderson-Darling test
            try:
                anderson_result = stats.anderson(data, dist='norm')
                anderson_stat = anderson_result.statistic
                anderson_critical = anderson_result.critical_values[2]
                anderson_normal = anderson_stat < anderson_critical
                print(f"  Anderson-Darling Test:")
                print(f"    Statistic: {anderson_stat:.4f}")
                print(f"    5% Critical Value: {anderson_critical:.4f}")
                print(f"    Result: {'Normal' if anderson_normal else 'Non-normal'}")
            except:
                pass
            
            # Kolmogorov-Smirnov test
            try:
                ks_stat, ks_p = stats.kstest(data, 'norm', args=(data.mean(), data.std()))
                print(f"  Kolmogorov-Smirnov Test:")
                print(f"    Statistic: {ks_stat:.4f}")
                print(f"    p-value: {ks_p:.4f}")
            except:
                pass
            
            # Skewness and Kurtosis
            skewness = stats.skew(data)
            kurtosis = stats.kurtosis(data)
            print(f"  Skewness: {skewness:.4f} (Ideal range: -2 to 2)")
            print(f"  Kurtosis: {kurtosis:.4f} (Ideal range: -7 to 7)")
            
            # Comprehensive assessment
            normal_count = 0
            total_tests = 0
            
            if shapiro_p > 0.05:
                normal_count += 1
            total_tests += 1
            
            if abs(skewness) < 2:
                normal_count += 0.5
            total_tests += 0.5
            
            if abs(kurtosis) < 7:
                normal_count += 0.5
            total_tests += 0.5
            
            normal_ratio = normal_count / total_tests
            
            if normal_ratio >= 0.8:
                normality_conclusion = "Data follows normal distribution"
                confidence = "High"
            elif normal_ratio >= 0.6:
                normality_conclusion = "Data approximately normal"
                confidence = "Medium"
            else:
                normality_conclusion = "Data does not follow normal distribution"
                confidence = "High"
            
            print(f"  Overall Conclusion: {normality_conclusion} (Confidence: {confidence})")
        
        print(f"Data Range: {data.min():.3f} - {data.max():.3f}")
        print(f"USL: {usl}")
        print(f"LSL: {lsl}")
        
        # Check proximity to specification limits
        usl_proximity_threshold = usl - (usl - lsl) * 0.1
        lsl_proximity_threshold = lsl + (usl - lsl) * 0.1
        
        is_close_to_usl = data.max() > usl_proximity_threshold
        is_close_to_lsl = data.min() < lsl_proximity_threshold
        
        print(f"Data close to USL: {'Yes' if is_close_to_usl else 'No'}")
        print(f"Data close to LSL: {'Yes' if is_close_to_lsl else 'No'}")
        
        # Calculate proportion outside specifications
        above_usl_count = (data > usl).sum()
        below_lsl_count = (data < lsl).sum()
        total_count = len(data)
        
        if above_usl_count > 0:
            print(f"Points above USL: {above_usl_count} ({above_usl_count/total_count*100:.2f}%)")
        if below_lsl_count > 0:
            print(f"Points below LSL: {below_lsl_count} ({below_lsl_count/total_count*100:.2f}%)")
        
        print("=" * 60)
    else:
        print("=" * 60)

# Example usage
if __name__ == "__main__":
    # Replace with your data file path
    file_path = 'data.csv'
    
    # Adjustable parameters
    SUBGROUP_SIZE = 5
    USL = 3.5  # Upper Specification Limit
    LSL = 2.5  # Lower Specification Limit
    
    try:
        create_control_chart(file_path, SUBGROUP_SIZE, USL, LSL)
    except Exception as e:
        print(f"Error: {e}")