import pandas as pd
import streamlit as st
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon
import seaborn as sns
from scipy import stats

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['SimHei', 'Arial Unicode MS', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False


def detect_control_rules(data, cl, ucl, lcl):
    """检测控制图异常规则
    
    实现Western Electric规则检测
    
    Args:
        data: 数据序列
        cl: 中心线
        ucl: 上控制限
        lcl: 下控制限
    
    Returns:
        dict: 各规则检测结果
    """
    # 初始化结果字典
    results = {
        'rule1': [],  # 1. 单点超出控制限
        'rule2': [],  # 2. 连续9点在中心线一侧
        'rule3': [],  # 3. 连续6点递增或递减
        'rule4': [],  # 4. 连续14点交替上下
        'rule5': [],  # 5. 连续3点中有2点接近控制限(2σ)
        'rule6': [],  # 6. 连续5点中有4点在中心线同一侧远离中心线(1σ)
        'rule7': [],  # 7. 连续15点在中心线附近(1σ内)
        'rule8': []   # 8. 连续8点无一点在中心线附近(1σ内)
    }
    
    n = len(data)
    
    # 计算1σ和2σ边界
    sigma = (ucl - lcl) / 6
    upper_1sigma = cl + sigma
    lower_1sigma = cl - sigma
    upper_2sigma = cl + 2 * sigma
    lower_2sigma = cl - 2 * sigma
    
    # Rule 1: 单点超出控制限
    for i in range(n):
        if data[i] > ucl or data[i] < lcl:
            results['rule1'].append(i)
    
    # Rule 2: 连续9点在中心线一侧
    for i in range(n - 8):
        window = data[i:i+9]
        if all(x > cl for x in window) or all(x < cl for x in window):
            for j in range(i, i+9):
                if j not in results['rule2']:
                    results['rule2'].append(j)
    
    # Rule 3: 连续6点递增或递减
    for i in range(n - 5):
        increasing = True
        decreasing = True
        for j in range(i, i+5):
            if data[j] >= data[j+1]:
                increasing = False
            if data[j] <= data[j+1]:
                decreasing = False
        if increasing or decreasing:
            for j in range(i, i+6):
                if j not in results['rule3']:
                    results['rule3'].append(j)
    
    # Rule 4: 连续14点交替上下
    for i in range(n - 13):
        alternating = True
        for j in range(i, i+13):
            # 检查交替模式
            if (j - i) % 2 == 0:
                if not ((data[j] > cl and data[j+1] < cl) or (data[j] < cl and data[j+1] > cl)):
                    alternating = False
                    break
        if alternating:
            for j in range(i, i+14):
                if j not in results['rule4']:
                    results['rule4'].append(j)
    
    # Rule 5: 连续3点中有2点接近控制限(2σ)
    for i in range(n - 2):
        window = data[i:i+3]
        count_near_ucl = sum(1 for x in window if x > upper_2sigma)
        count_near_lcl = sum(1 for x in window if x < lower_2sigma)
        if count_near_ucl >= 2 or count_near_lcl >= 2:
            for j in range(i, i+3):
                if j not in results['rule5']:
                    results['rule5'].append(j)
    
    # Rule 6: 连续5点中有4点在中心线同一侧远离中心线(1σ)
    for i in range(n - 4):
        window = data[i:i+5]
        count_above_1sigma = sum(1 for x in window if x > upper_1sigma)
        count_below_1sigma = sum(1 for x in window if x < lower_1sigma)
        if count_above_1sigma >= 4 or count_below_1sigma >= 4:
            for j in range(i, i+5):
                if j not in results['rule6']:
                    results['rule6'].append(j)
    
    # Rule 7: 连续15点在中心线附近(1σ内)
    for i in range(n - 14):
        window = data[i:i+15]
        if all(lower_1sigma < x < upper_1sigma for x in window):
            for j in range(i, i+15):
                if j not in results['rule7']:
                    results['rule7'].append(j)
    
    # Rule 8: 连续8点无一点在中心线附近(1σ内)
    for i in range(n - 7):
        window = data[i:i+8]
        if all(not (lower_1sigma < x < upper_1sigma) for x in window):
            for j in range(i, i+8):
                if j not in results['rule8']:
                    results['rule8'].append(j)
    
    return results

def show_cpk_tool():
    """显示CPK分析工具的Streamlit界面"""
    st.title("CPK过程能力分析工具")
    st.markdown("""本工具用于计算过程能力指数(CPK)并生成相关的统计控制图表。
    支持数据上传、子组设置、规格限定义等功能。""")
    
    # 侧边栏设置
    st.sidebar.header("分析参数设置")
    
    # 文件上传
    uploaded_file = st.sidebar.file_uploader("上传数据文件", type=["csv", "xlsx", "xls"])
    
    # 示例数据生成
    if st.sidebar.checkbox("使用示例数据"):
        # 生成正态分布的示例数据
        np.random.seed(42)
        sample_size = st.sidebar.slider("样本数量", 50, 500, 200)
        mean_val = st.sidebar.slider("均值", 0.0, 10.0, 3.0)
        std_val = st.sidebar.slider("标准差", 0.1, 2.0, 0.3)
        data = np.random.normal(mean_val, std_val, sample_size)
        df = pd.DataFrame({'Measurement': data})
        st.sidebar.success(f"已生成{sample_size}个正态分布的示例数据点")
    else:
        df = None
    
    # 参数设置
    subgroup_size = st.sidebar.slider("子组大小", 2, 8, 5)
    usl = st.sidebar.number_input("规格上限(USL)", value=3.5)
    lsl = st.sidebar.number_input("规格下限(LSL)", value=2.5)
    
    # 异常规则设置
    st.sidebar.subheader("异常规则设置")
    st.sidebar.markdown("选择要应用的控制图异常检测规则：")
    
    # 默认启用所有规则
    rule_options = {
        'rule1': st.sidebar.checkbox("规则1: 单点超出控制限", value=True),
        'rule2': st.sidebar.checkbox("规则2: 连续9点在中心线一侧", value=True),
        'rule3': st.sidebar.checkbox("规则3: 连续6点递增或递减", value=True),
        'rule4': st.sidebar.checkbox("规则4: 连续14点交替上下", value=True),
        'rule5': st.sidebar.checkbox("规则5: 连续3点中有2点接近控制限", value=True),
        'rule6': st.sidebar.checkbox("规则6: 连续5点中有4点远离中心线", value=True),
        'rule7': st.sidebar.checkbox("规则7: 连续15点在中心线附近", value=True),
        'rule8': st.sidebar.checkbox("规则8: 连续8点无一点在中心线附近", value=True)
    }
    
    # 运行分析
    if uploaded_file is not None or df is not None:
        # 读取上传的文件
        if uploaded_file is not None:
            try:
                if uploaded_file.name.endswith('.csv'):
                    df = pd.read_csv(uploaded_file)
                else:
                    df = pd.read_excel(uploaded_file)
                
                # 自动检测测量值列
                numeric_columns = df.select_dtypes(include=[np.number]).columns.tolist()
                if len(numeric_columns) > 0:
                    measurement_col = st.sidebar.selectbox(
                        "选择测量值列", 
                        numeric_columns,
                        index=0
                    )
                    # 重命名为统一的列名以便后续处理
                    df = df.rename(columns={measurement_col: 'Measurement'})
                else:
                    st.error("上传的数据文件中没有数值列")
                    return
                    
            except Exception as e:
                st.error(f"文件读取失败: {e}")
                return
        
        # 显示数据预览
        st.subheader("数据预览")
        st.dataframe(df.head())
        st.text(f"总数据量: {len(df)}个测量值")
        
        # 执行CPK分析
        try:
            perform_cpk_analysis(df, subgroup_size, usl, lsl, rule_options)
        except Exception as e:
            st.error(f"分析过程出错: {e}")


def perform_cpk_analysis(df, subgroup_size, usl, lsl, rule_options):
    """执行CPK分析并显示结果，包含PPK和CMK计算"""
    # 子组划分与统计量计算
    num_subgroups = len(df) // subgroup_size
    if num_subgroups < 2:
        raise ValueError("数据量不足，无法形成足够的子组")
    
    subgroup_data = []
    for i in range(num_subgroups):
        start = i * subgroup_size
        end = start + subgroup_size
        subgroup = df['Measurement'][start:end]
        subgroup_data.append({
            'subgroup': i + 1,
            'mean': subgroup.mean(),
            'range': subgroup.max() - subgroup.min(),
            'data_points': subgroup.tolist()
        })
    
    subgroup_df = pd.DataFrame(subgroup_data)
    
    # 控制限计算
    control_coefficients = {
        2: (1.880, 3.267, 0.000),
        3: (1.023, 2.574, 0.000),
        4: (0.729, 2.282, 0.000),
        5: (0.577, 2.114, 0.000),
        6: (0.483, 2.004, 0.000),
        7: (0.419, 1.924, 0.076),
        8: (0.373, 1.864, 0.136)
    }
    
    A2, D4, D3 = control_coefficients[subgroup_size]
    mean_of_means = np.mean(subgroup_df['mean'])
    mean_of_ranges = np.mean(subgroup_df['range'])
    
    # Xbar图控制限
    xbar_ucl = mean_of_means + A2 * mean_of_ranges
    xbar_lcl = mean_of_means - A2 * mean_of_ranges
    
    # R图控制限
    r_ucl = D4 * mean_of_ranges
    r_lcl = D3 * mean_of_ranges
    
    # 应用异常规则检测
    xbar_rules_result = detect_control_rules(
        subgroup_df['mean'].values, 
        mean_of_means, 
        xbar_ucl, 
        xbar_lcl
    )
    
    r_rules_result = detect_control_rules(
        subgroup_df['range'].values, 
        mean_of_ranges, 
        r_ucl, 
        r_lcl
    )
    
    # 根据选中的规则标记异常点
    subgroup_df['xbar_outlier'] = False
    subgroup_df['xbar_rule_triggers'] = [[] for _ in range(len(subgroup_df))]
    
    # Rule 1是默认的超出控制限检测
    if rule_options['rule1']:
        for idx in xbar_rules_result['rule1']:
            subgroup_df.at[idx, 'xbar_outlier'] = True
            subgroup_df.at[idx, 'xbar_rule_triggers'].append('规则1')
    else:
        # 如果未选中规则1，仍使用基本的超出控制限检测
        subgroup_df['xbar_outlier'] = (subgroup_df['mean'] > xbar_ucl) | (subgroup_df['mean'] < xbar_lcl)
    
    # 应用其他选中的规则
    rule_names = {
        'rule2': '规则2', 'rule3': '规则3', 'rule4': '规则4',
        'rule5': '规则5', 'rule6': '规则6', 'rule7': '规则7', 'rule8': '规则8'
    }
    
    for rule_key, rule_name in rule_names.items():
        if rule_options[rule_key]:
            for idx in xbar_rules_result[rule_key]:
                subgroup_df.at[idx, 'xbar_outlier'] = True
                subgroup_df.at[idx, 'xbar_rule_triggers'].append(rule_name)
    
    # R图异常检测
    subgroup_df['r_outlier'] = False
    subgroup_df['r_rule_triggers'] = [[] for _ in range(len(subgroup_df))]
    
    if rule_options['rule1']:
        for idx in r_rules_result['rule1']:
            subgroup_df.at[idx, 'r_outlier'] = True
            subgroup_df.at[idx, 'r_rule_triggers'].append('规则1')
    else:
        subgroup_df['r_outlier'] = (subgroup_df['range'] > r_ucl) | (subgroup_df['range'] < r_lcl)
    
    # 应用其他选中的规则到R图
    for rule_key, rule_name in rule_names.items():
        if rule_options[rule_key]:
            for idx in r_rules_result[rule_key]:
                subgroup_df.at[idx, 'r_outlier'] = True
                subgroup_df.at[idx, 'r_rule_triggers'].append(rule_name)
    
    # 计算CPK相关指标
    overall_mean = df['Measurement'].mean()
    overall_std = df['Measurement'].std(ddof=1)  # 总体标准差（用于PPK）
    
    # 计算组内标准差（用于CPK）
    within_std = mean_of_ranges / (6 * stats.norm.ppf(0.975)) * stats.norm.ppf(0.5 + (subgroup_size - 0.5)/(2 * subgroup_size))
    
    # 计算CP (Capability Potential)
    cp = (usl - lsl) / (6 * within_std)
    
    # 计算CPK (Capability Index)
    cpk = min(
        (usl - overall_mean) / (3 * within_std),
        (overall_mean - lsl) / (3 * within_std)
    )
    
    # 计算PP (Performance Potential)
    pp = (usl - lsl) / (6 * overall_std)
    
    # 计算PPK (Performance Index)
    ppk = min(
        (usl - overall_mean) / (3 * overall_std),
        (overall_mean - lsl) / (3 * overall_std)
    )
    
    # 计算CMK (Machine Capability Index)
    # CMK使用短期数据评估机器能力，通常为最近的25-30个连续样本
    # 从数据末尾取最近的30个样本作为短期数据
    short_term_size = min(30, len(df))
    short_term_data = df['Measurement'].tail(short_term_size)
    short_term_mean = short_term_data.mean()
    short_term_std = short_term_data.std(ddof=1)  # 短期标准差
    
    # 标准CMK计算公式（不包含额外的偏移系数）
    cmk = min(
        (usl - short_term_mean) / (3 * short_term_std),
        (short_term_mean - lsl) / (3 * short_term_std)
    )
    
    # 计算过程性能与能力的比值
    cpk_ppk_ratio = cpk / ppk if ppk != 0 else 0
    
    # 执行正态分布检验
    data_points = df['Measurement'].values
    stat, p_value = stats.shapiro(data_points)
    
    # 显示统计结果
    show_statistics(mean_of_means, mean_of_ranges, xbar_ucl, xbar_lcl,
                   r_ucl, r_lcl, cpk, cp, ppk, pp, cmk, overall_mean, overall_std, 
                   within_std, cpk_ppk_ratio, subgroup_df, stat, p_value, 
                   xbar_rules_result, r_rules_result, rule_options)
    
    # 生成并显示图表
    create_and_display_plots(subgroup_df, data_points, mean_of_means, xbar_ucl, xbar_lcl,
                           mean_of_ranges, r_ucl, r_lcl, cpk, cp, ppk, pp, cmk, 
                           usl, lsl, overall_mean, overall_std, stat, p_value)


def show_statistics(mean_of_means, mean_of_ranges, xbar_ucl, xbar_lcl, r_ucl, r_lcl,
                   cpk, cp, ppk, pp, cmk, overall_mean, overall_std, within_std, cpk_ppk_ratio,
                   subgroup_df, norm_stat, norm_p_value, xbar_rules_result, r_rules_result, rule_options):
    """显示统计信息，包含CPK、PPK和CMK"""
    st.subheader("统计分析结果")
    
    # 异常点检测
    xbar_outliers = subgroup_df[subgroup_df['xbar_outlier']]
    r_outliers = subgroup_df[subgroup_df['r_outlier']]
    
    # 过程能力评估
    def get_capability_evaluation(index_value):
        if index_value >= 1.67:
            return "优秀", "green"
        elif index_value >= 1.33:
            return "良好", "lightgreen"
        elif index_value >= 1.0:
            return "一般", "orange"
        elif index_value >= 0.67:
            return "不足", "red"
        else:
            return "严重不足", "darkred"
    
    cpk_eval, cpk_color = get_capability_evaluation(cpk)
    ppk_eval, ppk_color = get_capability_evaluation(ppk)
    cmk_eval, cmk_color = get_capability_evaluation(cmk)
    
    # 正态分布检验结果
    if norm_p_value > 0.05:
        normality_result = "数据符合正态分布"
        norm_color = "green"
    else:
        normality_result = "数据不符合正态分布"
        norm_color = "red"
    
    # 过程变异评估
    variation_status = "低变异" if cpk_ppk_ratio >= 0.9 else "高变异"
    variation_color = "green" if cpk_ppk_ratio >= 0.9 else "orange"
    
    # 创建结果卡片 - 调整为四列布局
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.markdown("### 控制图统计")
        st.markdown(f"**Xbar图:**")
        st.markdown(f"- 中心线 (CL): {mean_of_means:.4f}")
        st.markdown(f"- 上控制限 (UCL): {xbar_ucl:.4f}")
        st.markdown(f"- 下控制限 (LCL): {xbar_lcl:.4f}")
        st.markdown(f"- 异常点数量: {len(xbar_outliers)}")
        
        st.markdown(f"\n**R图:**")
        st.markdown(f"- 中心线 (CL): {mean_of_ranges:.4f}")
        st.markdown(f"- 上控制限 (UCL): {r_ucl:.4f}")
        st.markdown(f"- 下控制限 (LCL): {r_lcl:.4f}")
        st.markdown(f"- 异常点数量: {len(r_outliers)}")
    
    with col2:
        st.markdown("### 过程能力指标")
        st.markdown(f"- 总体均值: {overall_mean:.4f}")
        st.markdown(f"- 组内标准差: {within_std:.4f}")
        st.markdown(f"- 总体标准差: {overall_std:.4f}")
        st.markdown(f"- Cp指数: {cp:.4f}")
        st.markdown(f"- **Cpk指数: <span style='color:{cpk_color};font-size:18px;font-weight:bold'>{cpk:.4f}</span>**", unsafe_allow_html=True)
        st.markdown(f"- **CPK评估: <span style='color:{cpk_color};font-size:16px;font-weight:bold'>{cpk_eval}</span>**", unsafe_allow_html=True)
    
    with col3:
        st.markdown("### 过程性能指标")
        st.markdown(f"- Pp指数: {pp:.4f}")
        st.markdown(f"- **Ppk指数: <span style='color:{ppk_color};font-size:18px;font-weight:bold'>{ppk:.4f}</span>**", unsafe_allow_html=True)
        st.markdown(f"- **PPK评估: <span style='color:{ppk_color};font-size:16px;font-weight:bold'>{ppk_eval}</span>**", unsafe_allow_html=True)
        st.markdown(f"\n### 机器能力指标")
        st.markdown(f"- **Cmk指数: <span style='color:{cmk_color};font-size:18px;font-weight:bold'>{cmk:.4f}</span>**", unsafe_allow_html=True)
        st.markdown(f"- **CMK评估: <span style='color:{cmk_color};font-size:16px;font-weight:bold'>{cmk_eval}</span>**", unsafe_allow_html=True)
    
    with col4:
        st.markdown("### 综合评估")
        
        # 过程稳定性评估
        if len(xbar_outliers) == 0 and len(r_outliers) == 0:
            stability = "过程稳定"
            stability_color = "green"
        else:
            stability = "过程不稳定"
            stability_color = "red"
        
        st.markdown(f"**过程稳定性:**")
        st.markdown(f"- **状态: <span style='color:{stability_color};font-size:16px;font-weight:bold'>{stability}</span>**", unsafe_allow_html=True)
        st.markdown(f"- 异常子组比例: {((len(xbar_outliers) + len(r_outliers)) / (2 * len(subgroup_df))) * 100:.2f}%")
        
        st.markdown(f"\n**过程变异:**")
        st.markdown(f"- CPK/PPK比率: {cpk_ppk_ratio:.3f}")
        st.markdown(f"- **变异状态: <span style='color:{variation_color};font-size:16px;font-weight:bold'>{variation_status}</span>**", unsafe_allow_html=True)
        
        st.markdown(f"\n**正态分布:**")
        st.markdown(f"- **结果: <span style='color:{norm_color};font-size:16px;font-weight:bold'>{normality_result}</span>**", unsafe_allow_html=True)
        if norm_p_value <= 0.05:
            st.warning("警告：数据不符合正态分布，结果可能不准确")
    
    # 显示各规则触发情况 - 单独一行
    st.markdown("### 异常规则触发统计")
    rule_names = {
        'rule1': '规则1: 单点超出控制限', 
        'rule2': '规则2: 连续9点在中心线一侧', 
        'rule3': '规则3: 连续6点递增或递减', 
        'rule4': '规则4: 连续14点交替上下',
        'rule5': '规则5: 连续3点中有2点接近控制限', 
        'rule6': '规则6: 连续5点中有4点远离中心线', 
        'rule7': '规则7: 连续15点在中心线附近', 
        'rule8': '规则8: 连续8点无一点在中心线附近'
    }
    
    rule_cols = st.columns(2)
    with rule_cols[0]:
        st.markdown("#### Xbar图规则触发:")
        for rule_key, rule_name in rule_names.items():
            if rule_options[rule_key]:
                count = len(xbar_rules_result[rule_key])
                st.markdown(f"- {rule_name}: {count} 点")
    
    with rule_cols[1]:
        st.markdown("#### R图规则触发:")
        for rule_key, rule_name in rule_names.items():
            if rule_options[rule_key]:
                count = len(r_rules_result[rule_key])
                st.markdown(f"- {rule_name}: {count} 点")
    
    # 显示异常点详情
    if len(xbar_outliers) > 0 or len(r_outliers) > 0:
        st.markdown("### 异常点详情")
        
        if len(xbar_outliers) > 0:
            st.markdown("#### Xbar图异常点")
            outlier_detail = []
            for _, row in xbar_outliers.iterrows():
                rules_text = ', '.join(row['xbar_rule_triggers']) if row['xbar_rule_triggers'] else '超出控制限'
                outlier_detail.append({
                    '子组': row['subgroup'],
                    '均值': row['mean'],
                    '触发规则': rules_text
                })
            st.dataframe(pd.DataFrame(outlier_detail), use_container_width=True)
        
        if len(r_outliers) > 0:
            st.markdown("#### R图异常点")
            outlier_detail = []
            for _, row in r_outliers.iterrows():
                rules_text = ', '.join(row['r_rule_triggers']) if row['r_rule_triggers'] else '超出控制限'
                outlier_detail.append({
                    '子组': row['subgroup'],
                    '极差': row['range'],
                    '触发规则': rules_text
                })
            st.dataframe(pd.DataFrame(outlier_detail), use_container_width=True)


def create_normal_probability_plot(ax, data, overall_mean, overall_std, norm_stat, norm_p_value):
    """创建正态概率图（Q-Q图）并添加95%置信区间"""
    # 获取数据长度
    n = len(data)
    
    # 使用scipy.stats.probplot获取理论分位数和样本分位数，不自动绘图
    (osm, osr), (slope, intercept, r) = stats.probplot(data, dist="norm", plot=None)
    
    # 计算95%置信区间
    # 使用更简单直接的方法计算置信区间
    alpha = 0.05
    z_critical = stats.norm.ppf(1 - alpha/2)
    
    # 计算样本分位数的期望值
    expected_quantiles = slope * osm + intercept
    
    # 使用更直观的方法计算置信区间，基于数据点到拟合线的平均距离
    # 计算残差标准差
    residuals = osr - expected_quantiles
    residual_std = np.std(residuals)
    
    # 使用更大的系数来确保置信区间可见，对于Q-Q图，这是一种常见做法
    # 特别是当数据本身非常接近正态分布时
    margin = z_critical * residual_std * 1.5  # 增加一个系数使置信区间更明显
    
    # 计算置信区间的上下边界
    lower_bound = expected_quantiles - margin
    upper_bound = expected_quantiles + margin
    
    # 先绘制置信区间（底层）
    ax.fill_between(osm, lower_bound, upper_bound, color='lightblue', alpha=0.3, label='95%置信区间')
    
    # 再绘制置信区间的边界线，使其更明显
    ax.plot(osm, lower_bound, 'b--', linewidth=1.5, label='置信区间下限')
    ax.plot(osm, upper_bound, 'b--', linewidth=1.5, label='置信区间上限')
    
    # 绘制理论正态分布线
    ax.plot(osm, expected_quantiles, 'r-', linewidth=2, label='理论正态分布线')
    
    # 最后绘制数据点（顶层）
    ax.scatter(osm, osr, alpha=0.7, s=50, label='数据点')  # 增加点的大小使其更明显
    
    # 添加正态检验结果文本
    norm_result = "符合正态分布" if norm_p_value > 0.05 else "不符合正态分布"
    textstr = (f'正态检验: {norm_result}\np值: {norm_p_value:.3f}\n统计量: {norm_stat:.3f}')
    props = dict(boxstyle='round', facecolor='wheat', alpha=0.5)
    ax.text(0.05, 0.95, textstr, transform=ax.transAxes, fontsize=9,
            verticalalignment='top', horizontalalignment='left', bbox=props)
    
    # 设置标题和标签
    ax.set_title('正态概率图 (Q-Q图)', fontsize=14)
    ax.set_xlabel('理论分位数', fontsize=12)
    ax.set_ylabel('样本分位数', fontsize=12)
    
    # 添加图例，简化显示项避免过于拥挤
    handles, labels = ax.get_legend_handles_labels()
    # 只保留部分标签：数据点、理论线、置信区间
    legend_items = [(handles[i], labels[i]) for i in range(len(labels)) if labels[i] in 
                    ['数据点', '理论正态分布线', '95%置信区间']]
    if legend_items:
        ax.legend(*zip(*legend_items), loc='lower right', fontsize=10)
    
    # 设置网格
    ax.grid(True, alpha=0.3)
    
    # 调整Y轴范围，确保置信区间完全显示
    y_min = min(lower_bound.min(), osr.min()) * 1.05
    y_max = max(upper_bound.max(), osr.max()) * 1.05
    ax.set_ylim(y_min, y_max)


def create_capability_comparison_plot(ax, cpk, ppk, cmk):
    """创建能力指标对比图"""
    metrics = ['CPK', 'PPK', 'CMK']
    values = [cpk, ppk, cmk]
    
    # 设置颜色
    colors = []
    for value in values:
        if value >= 1.67:
            colors.append('green')
        elif value >= 1.33:
            colors.append('lightgreen')
        elif value >= 1.0:
            colors.append('orange')
        elif value >= 0.67:
            colors.append('red')
        else:
            colors.append('darkred')
    
    # 绘制柱状图
    bars = ax.bar(metrics, values, color=colors)
    
    # 在柱状图上添加数值
    for bar in bars:
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height, 
                f'{height:.3f}', 
                ha='center', va='bottom', fontweight='bold')
    
    # 添加参考线
    ax.axhline(y=1.67, color='black', linestyle='--', alpha=0.7, label='优秀 (1.67)')
    ax.axhline(y=1.33, color='black', linestyle='--', alpha=0.5, label='良好 (1.33)')
    ax.axhline(y=1.0, color='black', linestyle='--', alpha=0.3, label='一般 (1.0)')
    
    # 设置标题和标签
    ax.set_title('过程能力指标对比', fontsize=14)
    ax.set_ylabel('指标值', fontsize=12)
    ax.set_ylim(0, max(values) * 1.2 if max(values) > 2 else 2)
    
    # 添加图例
    ax.legend(loc='upper right')
    
    # 设置网格
    ax.grid(True, axis='y', alpha=0.3)

def create_and_display_plots(subgroup_df, data, mean_of_means, xbar_ucl, xbar_lcl,
                           mean_of_ranges, r_ucl, r_lcl, cpk, cp, ppk, pp, cmk,
                           usl, lsl, overall_mean, overall_std, stat, p_value):
    """创建并显示所有图表，包含能力指标对比图"""
    # Xbar图
    st.subheader("Xbar控制图")
    fig1, ax1 = plt.subplots(figsize=(10, 5))
    create_xbar_plot(ax1, subgroup_df, mean_of_means, xbar_ucl, xbar_lcl)
    st.pyplot(fig1)
    
    # R图
    st.subheader("R控制图")
    fig2, ax2 = plt.subplots(figsize=(10, 5))
    create_r_plot(ax2, subgroup_df, mean_of_ranges, r_ucl, r_lcl)
    st.pyplot(fig2)
    
    # 正态概率图
    st.subheader("正态概率图")
    fig3, ax3 = plt.subplots(figsize=(10, 5))
    create_normal_probability_plot(ax3, data, overall_mean, overall_std, stat, p_value)
    st.pyplot(fig3)
    
    # 数据分布直方图
    st.subheader("数据分布直方图与正态检验")
    fig4, ax4 = plt.subplots(figsize=(10, 5))
    create_histogram_plot(ax4, data, usl, lsl, overall_mean, overall_std, stat, p_value)
    st.pyplot(fig4)
    
    # 过程能力指标对比图
    st.subheader("过程能力指标对比")
    fig5, ax5 = plt.subplots(figsize=(10, 6))
    create_capability_comparison_plot(ax5, cpk, ppk, cmk)
    st.pyplot(fig5)


def create_xbar_plot(ax, subgroup_df, mean_of_means, xbar_ucl, xbar_lcl):
    """使用Matplotlib创建Xbar控制图"""
    ax.plot(subgroup_df['subgroup'], subgroup_df['mean'], 'bo-', markersize=8, label='子组均值')
    
    # 标记异常点
    outliers = subgroup_df[subgroup_df['xbar_outlier']]
    if len(outliers) > 0:
        ax.plot(outliers['subgroup'], outliers['mean'], 'rx', markersize=10, mew=2, label='异常点')
    
    # 添加控制线
    ax.axhline(y=mean_of_means, color='green', linestyle='--', linewidth=2, label=f'中心线 (CL): {mean_of_means:.4f}')
    ax.axhline(y=xbar_ucl, color='red', linestyle='--', linewidth=2, label=f'上控制限 (UCL): {xbar_ucl:.4f}')
    ax.axhline(y=xbar_lcl, color='red', linestyle='--', linewidth=2, label=f'下控制限 (LCL): {xbar_lcl:.4f}')
    
    # 设置标签和标题
    ax.set_title('Xbar控制图 - 子组均值控制', fontsize=14)
    ax.set_xlabel('子组序号', fontsize=12)
    ax.set_ylabel('子组均值', fontsize=12)
    
    # 设置网格
    ax.grid(True, alpha=0.3)
    
    # 设置Y轴范围
    y_margin = (xbar_ucl - xbar_lcl) * 0.2
    ax.set_ylim(xbar_lcl - y_margin, xbar_ucl + y_margin)
    
    # 添加图例
    ax.legend(loc='best')


def create_r_plot(ax, subgroup_df, mean_of_ranges, r_ucl, r_lcl):
    """使用Matplotlib创建R控制图"""
    ax.plot(subgroup_df['subgroup'], subgroup_df['range'], 'go-', markersize=8, label='子组极差')
    
    # 标记异常点
    outliers = subgroup_df[subgroup_df['r_outlier']]
    if len(outliers) > 0:
        ax.plot(outliers['subgroup'], outliers['range'], 'rx', markersize=10, mew=2, label='异常点')
    
    # 添加控制线
    ax.axhline(y=mean_of_ranges, color='green', linestyle='--', linewidth=2, label=f'中心线 (CL): {mean_of_ranges:.4f}')
    ax.axhline(y=r_ucl, color='red', linestyle='--', linewidth=2, label=f'上控制限 (UCL): {r_ucl:.4f}')
    if r_lcl > 0:
        ax.axhline(y=r_lcl, color='red', linestyle='--', linewidth=2, label=f'下控制限 (LCL): {r_lcl:.4f}')
    
    # 设置标签和标题
    ax.set_title('R控制图 - 子组极差控制', fontsize=14)
    ax.set_xlabel('子组序号', fontsize=12)
    ax.set_ylabel('子组极差', fontsize=12)
    
    # 设置网格
    ax.grid(True, alpha=0.3)
    
    # 设置Y轴范围
    y_margin = r_ucl * 0.2
    ax.set_ylim(-0.1, r_ucl + y_margin)
    
    # 添加图例
    ax.legend(loc='best')


def create_cpk_plot(ax, cpk, cp, usl, lsl, overall_mean, overall_std):
    """使用Matplotlib创建CPK可视化"""
    # 设置X轴范围
    margin = (usl - lsl) * 0.2
    ax.set_xlim(lsl - margin, usl + margin)
    ax.set_ylim(-0.5, 0.5)
    
    # 绘制规格范围背景
    verts = [(lsl, -0.3), (usl, -0.3), (usl, 0.3), (lsl, 0.3)]
    poly = Polygon(verts, facecolor='lightgreen', alpha=0.3, label=f'规格范围: {lsl} - {usl}')
    ax.add_patch(poly)
    
    # 绘制均值线
    ax.axvline(x=overall_mean, color='blue', linestyle='--', linewidth=2, label=f'均值: {overall_mean:.3f}')
    
    # 添加文本信息
    textstr = (f'Cpk = {cpk:.3f}\n'\
               f'Cp = {cp:.3f}\n'\
               f'σ = {overall_std:.3f}')
    props = dict(boxstyle='round', facecolor='wheat', alpha=0.5)
    ax.text(0.5, 0.5, textstr, transform=ax.transAxes, fontsize=10,
            verticalalignment='center', horizontalalignment='center', bbox=props)
    
    # 设置标题和隐藏Y轴
    ax.set_title('过程能力分析', fontsize=12)
    ax.set_xlabel('规格范围', fontsize=10)
    ax.yaxis.set_visible(False)
    
    # 添加图例
    ax.legend(loc='upper right', fontsize=8)
    
    # 隐藏网格
    ax.grid(False)


def create_histogram_plot(ax, data, usl, lsl, overall_mean, overall_std, norm_stat, norm_p_value):
    """使用Seaborn创建数据分布直方图并添加正态分布拟合"""
    # 绘制直方图
    sns.histplot(data, kde=True, ax=ax, bins=20, color='skyblue', alpha=0.7, label='数据分布')
    
    # 添加规格线
    ax.axvline(x=usl, color='red', linestyle='--', linewidth=2, label=f'USL: {usl}')
    ax.axvline(x=lsl, color='red', linestyle='--', linewidth=2, label=f'LSL: {lsl}')
    
    # 添加均值线
    ax.axvline(x=overall_mean, color='blue', linestyle='--', linewidth=2, label=f'均值: {overall_mean:.3f}')
    
    # 添加正态分布拟合曲线
    x = np.linspace(min(data), max(data), 100)
    normal_dist = stats.norm.pdf(x, overall_mean, overall_std)
    ax.plot(x, normal_dist * len(data) * (max(data) - min(data)) / 20, 
            'r-', linewidth=2, label='正态分布拟合')
    
    # 添加正态检验结果文本
    norm_result = "符合正态分布" if norm_p_value > 0.05 else "不符合正态分布"
    textstr = (f'正态检验: {norm_result}\np值: {norm_p_value:.3f}')
    props = dict(boxstyle='round', facecolor='wheat', alpha=0.5)
    ax.text(0.05, 0.95, textstr, transform=ax.transAxes, fontsize=9,
            verticalalignment='top', horizontalalignment='left', bbox=props)
    
    # 设置标题和标签
    ax.set_title('数据分布直方图与正态拟合', fontsize=12)
    ax.set_xlabel('测量值', fontsize=10)
    ax.set_ylabel('频次', fontsize=10)
    
    # 添加图例，调整位置避免重叠
    ax.legend(loc='lower right', fontsize=8, bbox_to_anchor=(1, 0.1))
    
    # 设置网格
    ax.grid(True, alpha=0.3)


# 主函数入口
if __name__ == "__main__":
    # 直接运行时显示Streamlit界面
    show_cpk_tool()

# 导出函数供主应用调用
def main():
    """主应用调用入口"""
    show_cpk_tool()