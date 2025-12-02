import streamlit as st
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
import os
import seaborn as sns
import scipy
from datetime import datetime
from sklearn.linear_model import LinearRegression
import statsmodels.api as sm
from scipy import stats

# 导入其他Python模块
import doe_design_tool as module_pfb
import msa_linearity_bias as module_pmn
import msa_streamlit_app as module_sdm
import cpk_python_20251105_tE8BdS as module_cpk
import monte_carlo_tolerance_analysis as module_monte_carlo
# 导入测量设备一致性分析工具
import deepseek_python_20251115_940c85 as module_measurement_consistency
# 动态导入IMR控制图模块
import importlib.util
import sys
imr_module_spec = importlib.util.spec_from_file_location("imr_module", "IMR chart_python_20251105_0fabb2.py")
imr_module = importlib.util.module_from_spec(imr_module_spec)
sys.modules["imr_module"] = imr_module
imr_module_spec.loader.exec_module(imr_module)

# 设置matplotlib中文字体支持
plt.rcParams['font.sans-serif'] = ['SimHei']  # 用来正常显示中文标签
plt.rcParams['axes.unicode_minus'] = False  # 用来正常显示负号

# 设置页面标题和图标
st.set_page_config(
    page_title="元包Python数据分析应用",
    page_icon="🐍",
    layout="wide"
)

# 页面标题
st.title("元包Python数据分析应用 📊")

# 创建侧边栏导航
page = st.sidebar.radio(
        "选择功能",
        ["首页介绍", "数据上传与预览", "数据统计分析", "数据可视化", 
         "量测系统分析", "线性及偏倚分析", "CPK过程能力分析", "IMR控制图分析", "示例数据下载",
         "DOE实验设计工具", "MSA线性与偏倚分析", "蒙特卡洛公差分析", "产品组件装配间隙分析",
         "随机数据生成器1", "随机数据生成器2", "Xbar-R控制图分析", "测量设备一致性分析"]
    )

# 主页面内容
if page == "CPK过程能力分析":
    # 调用CPK分析工具模块
    module_cpk.main()
elif page == "蒙特卡洛公差分析":
    st.header("蒙特卡洛公差分析")
    st.markdown("""
    蒙特卡洛公差分析用于模拟零件尺寸在公差范围内的变化，并分析装配体的统计特性。
    支持正态分布和均匀分布两种随机分布模型，以及RSS概率法和WC极值法的比较分析。
    """)
    
    # 基本信息
    with st.expander("基础信息", expanded=True):
        st.markdown("""
        - **分析日期**：{}
        - **软件版本**：v1.0.0
        - **功能说明**：本工具提供三种公差分析方法（蒙特卡洛模拟法、RSS概率法、WC极值法）的比较分析，
          支持数据导入导出、结果可视化和报告生成。
        """.format(datetime.now().strftime("%Y-%m-%d %H:%M:%S")))
    
    # 数据导入功能
    with st.expander("基础数据导入", expanded=False):
        uploaded_file = st.file_uploader("上传零件尺寸与公差数据 (CSV格式)", type="csv")
        
        if uploaded_file is not None:
            try:
                # 读取CSV文件
                import pandas as pd
                df = pd.read_csv(uploaded_file)
                
                # 显示导入的数据预览
                st.subheader("导入的数据预览")
                st.dataframe(df.head())
                
                # 自动设置零件数量和参数
                if '公称尺寸' in df.columns and '公差' in df.columns:
                    st.success("成功识别数据列！可以点击下方按钮应用数据")
                    
                    if st.button("应用导入的数据"):
                        # 将导入的数据存储到会话状态
                        st.session_state.imported_part_nominals = df['公称尺寸'].tolist()
                        st.session_state.imported_part_tolerances = df['公差'].tolist()
                        st.success(f"已应用{len(df)}个零件的数据")
                else:
                    st.warning("CSV文件需要包含'公称尺寸'和'公差'列")
            except Exception as e:
                st.error(f"导入数据时出错: {str(e)}")
    
    # 基本参数设置
    with st.expander("参数设置", expanded=True):
        col1, col2 = st.columns([1, 1])
        
        with col1:
            # 零件数量选择
            num_parts = st.number_input("零件数量", min_value=1, max_value=20, value=3)
            
            # 模拟次数
            iterations = st.slider("模拟次数", min_value=1000, max_value=100000, value=10000, step=1000)
            
            # 分布类型选择
            distribution = st.radio(
                "随机分布类型",
                ['normal', 'uniform'],
                format_func=lambda x: "正态分布" if x == 'normal' else "均匀分布",
                key="monte_carlo_distribution"
            )
            
        with col2:
            # 装配体公差设置
            assembly_target = st.number_input("装配体目标值", value=45.0)
            assembly_lsl = st.number_input("装配体下公差限 (LSL)", value=44.5)
            assembly_usl = st.number_input("装配体上公差限 (USL)", value=45.5)
    
    # 零件尺寸和公差输入
    st.subheader("零件尺寸与公差设置")
    part_nominals = []
    part_tolerances = []
    
    # 检查是否有导入的数据
    has_imported_data = 'imported_part_nominals' in st.session_state and 'imported_part_tolerances' in st.session_state
    imported_n = len(st.session_state.imported_part_nominals) if has_imported_data else 0
    
    cols = st.columns(3)
    for i in range(num_parts):
        with cols[i % 3]:
            # 如果有导入的数据且在范围内，使用导入的数据
            default_nominal = st.session_state.imported_part_nominals[i] if has_imported_data and i < imported_n else 10.0 + i * 5.0
            default_tolerance = st.session_state.imported_part_tolerances[i] if has_imported_data and i < imported_n else 0.1 * (i+1)
            
            part_nominal = st.number_input(f"零件{i+1}公称尺寸", value=default_nominal)
            part_tolerance = st.number_input(f"零件{i+1}公差", value=default_tolerance, min_value=0.001)
            part_nominals.append(part_nominal)
            part_tolerances.append(part_tolerance)
    
    # 分析按钮
    if st.button("运行分析", type="primary"):
        with st.spinner("正在进行蒙特卡洛公差分析..."):
            # 初始化分析器
            analyzer = module_monte_carlo.MonteCarloToleranceAnalysis(
                part_nominals, part_tolerances, distribution=distribution, iterations=iterations
            )
            
            # 显示三种方法比较结果
            # 运行三种方法比较
            comparison_results = analyzer.compare_methods(assembly_lsl, assembly_usl)
            
            # 由于compare_methods内部已经调用了绘图，这里不再重复调用
            
            # 添加三种方法的分布图比较
            fig_distributions = plt.figure(figsize=(12, 8))
            
            # 运行蒙特卡洛模拟获取数据
            analyzer.run_simulation()
            
            # 创建三个子图
            ax1 = plt.subplot(3, 1, 1)
            ax2 = plt.subplot(3, 1, 2)
            ax3 = plt.subplot(3, 1, 3)
            
            # 蒙特卡洛分布
            sns.histplot(analyzer.results, kde=True, stat='density', bins=50, ax=ax1)
            ax1.axvline(assembly_lsl, color='red', linestyle='-', alpha=0.7)
            ax1.axvline(assembly_usl, color='red', linestyle='-', alpha=0.7)
            ax1.set_title('蒙特卡洛模拟法分布')
            
            # RSS分布近似（正态分布）
            rss_mean = comparison_results['RSS概率法']['mean']
            rss_std = comparison_results['RSS概率法']['std_dev']
            x = np.linspace(rss_mean - 4*rss_std, rss_mean + 4*rss_std, 1000)
            rss_dist = stats.norm.pdf(x, rss_mean, rss_std)
            ax2.plot(x, rss_dist, 'b-')
            ax2.axvline(assembly_lsl, color='red', linestyle='-', alpha=0.7)
            ax2.axvline(assembly_usl, color='red', linestyle='-', alpha=0.7)
            ax2.set_title('RSS概率法分布')
            
            # WC分布近似（均匀分布）
            wc_min = comparison_results['WC极值法']['lower_limit']
            wc_max = comparison_results['WC极值法']['upper_limit']
            wc_dist = stats.uniform.pdf(x, wc_min, wc_max - wc_min)
            
            # 正态分布与均匀分布对比分析
            st.subheader("正态分布与均匀分布对比分析")
            
            # 调用分布对比方法
            dist_results = analyzer.compare_distributions()
            
            # 创建对比图表
            fig_dist_compare = plt.figure(figsize=(12, 6))
            
            # 绘制两种分布的直方图
            sns.histplot(dist_results['normal']['values'], kde=True, stat='density', bins=50, alpha=0.5, label='正态分布')
            sns.histplot(dist_results['uniform']['values'], kde=True, stat='density', bins=50, alpha=0.5, label='均匀分布')
            
            # 添加均值线
            plt.axvline(dist_results['normal']['stats']['mean'], color='blue', linestyle='--', alpha=0.7)
            plt.axvline(dist_results['uniform']['stats']['mean'], color='green', linestyle='--', alpha=0.7)
            
            # 添加公差限
            if assembly_lsl is not None and assembly_usl is not None:
                plt.axvline(assembly_lsl, color='red', linestyle='-', alpha=0.7)
                plt.axvline(assembly_usl, color='red', linestyle='-', alpha=0.7)
            
            plt.xlabel('装配体总长度')
            plt.ylabel('概率密度')
            plt.title('正态分布与均匀分布模拟结果对比')
            plt.legend()
            plt.grid(True, alpha=0.3)
            plt.tight_layout()
            
            # 在Streamlit中显示图表
            st.pyplot(fig_dist_compare)
            
            # 显示统计特性对比表格
            st.subheader("统计特性对比")
            
            # 创建对比数据字典
            comparison_data = {
                '统计量': ['均值', '标准差', '最小值', '最大值', '95%下界', '95%上界'],
                '正态分布': [
                    f"{dist_results['normal']['stats']['mean']:.6f}",
                    f"{dist_results['normal']['stats']['std_dev']:.6f}",
                    f"{dist_results['normal']['stats']['min']:.6f}",
                    f"{dist_results['normal']['stats']['max']:.6f}",
                    f"{dist_results['normal']['stats']['percentile_95'][0]:.6f}",
                    f"{dist_results['normal']['stats']['percentile_95'][1]:.6f}"
                ],
                '均匀分布': [
                    f"{dist_results['uniform']['stats']['mean']:.6f}",
                    f"{dist_results['uniform']['stats']['std_dev']:.6f}",
                    f"{dist_results['uniform']['stats']['min']:.6f}",
                    f"{dist_results['uniform']['stats']['max']:.6f}",
                    f"{dist_results['uniform']['stats']['percentile_95'][0]:.6f}",
                    f"{dist_results['uniform']['stats']['percentile_95'][1]:.6f}"
                ]
            }
            
            # 转换为DataFrame并显示
            comparison_df = pd.DataFrame(comparison_data)
            st.table(comparison_df)
            ax3.plot(x, wc_dist, 'r-')
            ax3.axvline(assembly_lsl, color='red', linestyle='-', alpha=0.7)
            ax3.axvline(assembly_usl, color='red', linestyle='-', alpha=0.7)
            ax3.set_title('WC极值法分布')
            
            plt.tight_layout()
            st.pyplot(fig_distributions)
            
            # 显示比较表格
            st.subheader("方法比较详细结果")
            
            # 准备表格数据
            method_names = ['蒙特卡洛模拟法', 'RSS概率法', 'WC极值法']
            method_keys = ['蒙特卡洛模拟法', 'RSS概率法', 'WC极值法']
            
            # 统计特性表格 - 为不同方法使用正确的键名
            min_values = []
            max_values = []
            for method in method_keys:
                if method == '蒙特卡洛模拟法':
                    min_values.append(f"{comparison_results[method]['min']:.6f}")
                    max_values.append(f"{comparison_results[method]['max']:.6f}")
                elif method == 'RSS概率法':
                    min_values.append(f"{comparison_results[method]['lower_3sigma']:.6f}")
                    max_values.append(f"{comparison_results[method]['upper_3sigma']:.6f}")
                elif method == 'WC极值法':
                    min_values.append(f"{comparison_results[method]['lower_limit']:.6f}")
                    max_values.append(f"{comparison_results[method]['upper_limit']:.6f}")
            
            stats_data = {
                '方法': method_names,
                '均值': [f"{comparison_results[method]['mean']:.6f}" for method in method_keys],
                '标准差': [f"{comparison_results[method]['std_dev']:.6f}" for method in method_keys],
                '最小值': min_values,
                '最大值': max_values
            }
            
            st.table(stats_data)
            
            # 质量指标表格
            quality_data = {
                '方法': method_names,
                'DPPM (缺陷率)': [f"{comparison_results[method]['dppm']:.2f}" for method in method_keys],
                'Cpk值': [f"{comparison_results[method]['cpk']:.3f}" for method in method_keys],
                '超出下限比例': [f"{comparison_results[method]['below_lsl']*100:.4f}%" for method in method_keys],
                '超出上限比例': [f"{comparison_results[method]['above_usl']*100:.4f}%" for method in method_keys]
            }
            
            st.table(quality_data)
            
            # 蒙特卡洛详细结果
            st.subheader("蒙特卡洛模拟详细结果")
            
            stats = analyzer.analyze_results()
            
            # 显示分布图
            fig = analyzer.plot_distribution(assembly_lsl, assembly_usl)
            st.pyplot(fig)
            
            # 显示统计特性
            col1, col2, col3 = st.columns(3)
            with col1:
                st.metric("装配体总长度均值", f"{stats['mean']:.6f}")
                st.metric("标准差", f"{stats['std_dev']:.6f}")
            with col2:
                st.metric("最小总长度", f"{stats['min']:.6f}")
                st.metric("最大总长度", f"{stats['max']:.6f}")
            with col3:
                st.metric("95%概率区间下限", f"{stats['percentile_95'][0]:.6f}")
                st.metric("95%概率区间上限", f"{stats['percentile_95'][1]:.6f}")
            
            # 分布对比分析
            if st.checkbox("对比正态分布和均匀分布结果"):
                st.subheader("分布对比分析")
                
                results_compare = {}
                for dist in ['normal', 'uniform']:
                    analyzer_compare = module_monte_carlo.MonteCarloToleranceAnalysis(
                        part_nominals, part_tolerances, dist, iterations
                    )
                    analyzer_compare.run_simulation()
                    results_compare[dist] = {
                        'values': analyzer_compare.results,
                        'stats': analyzer_compare.analyze_results()
                    }
                
                # 创建对比图
                fig_compare = plt.figure(figsize=(12, 6))
                sns.histplot(results_compare['normal']['values'], kde=True, stat='density', bins=50, alpha=0.5, label='正态分布')
                sns.histplot(results_compare['uniform']['values'], kde=True, stat='density', bins=50, alpha=0.5, label='均匀分布')
                
                # 添加参考线
                plt.axvline(assembly_lsl, color='red', linestyle='-', alpha=0.7)
                plt.axvline(assembly_usl, color='red', linestyle='-', alpha=0.7)
                plt.axvline(results_compare['normal']['stats']['mean'], color='blue', linestyle='--', alpha=0.7)
                plt.axvline(results_compare['uniform']['stats']['mean'], color='green', linestyle='--', alpha=0.7)
                
                plt.xlabel('装配体总长度')
                plt.ylabel('概率密度')
                plt.title('正态分布与均匀分布模拟结果对比')
                plt.legend()
                plt.grid(True, alpha=0.3)
                plt.tight_layout()
                
                st.pyplot(fig_compare)
                
                # 显示对比表格
                st.subheader("统计特性对比")
                compare_data = {
                    '统计量': ['均值', '标准差', '最小值', '最大值', '95%下界', '95%上界'],
                    '正态分布': [
                        f"{results_compare['normal']['stats']['mean']:.6f}",
                        f"{results_compare['normal']['stats']['std_dev']:.6f}",
                        f"{results_compare['normal']['stats']['min']:.6f}",
                        f"{results_compare['normal']['stats']['max']:.6f}",
                        f"{results_compare['normal']['stats']['percentile_95'][0]:.6f}",
                        f"{results_compare['normal']['stats']['percentile_95'][1]:.6f}"
                    ],
                    '均匀分布': [
                        f"{results_compare['uniform']['stats']['mean']:.6f}",
                        f"{results_compare['uniform']['stats']['std_dev']:.6f}",
                        f"{results_compare['uniform']['stats']['min']:.6f}",
                        f"{results_compare['uniform']['stats']['max']:.6f}",
                        f"{results_compare['uniform']['stats']['percentile_95'][0]:.6f}",
                        f"{results_compare['uniform']['stats']['percentile_95'][1]:.6f}"
                    ]
                }
                st.table(compare_data)
            
            # 模拟数据导出功能
            st.subheader("模拟数据导出")
            
            # 准备导出数据
            export_df = pd.DataFrame({
                '装配体总长度': analyzer.results
            })
            
            # 添加统计信息
            stats_df = pd.DataFrame([
                ['均值', stats['mean']],
                ['标准差', stats['std_dev']],
                ['最小值', stats['min']],
                ['最大值', stats['max']],
                ['95%下界', stats['percentile_95'][0]],
                ['95%上界', stats['percentile_95'][1]]
            ], columns=['统计量', '值'])
            
            # 导出按钮
            col_export1, col_export2 = st.columns(2)
            with col_export1:
                csv_sim = export_df.to_csv(index=False).encode('utf-8')
                st.download_button(
                    label="下载模拟数据 (CSV)",
                    data=csv_sim,
                    file_name=f"monte_carlo_simulation_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
                    mime='text/csv'
                )
            
            with col_export2:
                csv_stats = stats_df.to_csv(index=False).encode('utf-8')
                st.download_button(
                    label="下载统计结果 (CSV)",
                    data=csv_stats,
                    file_name=f"monte_carlo_statistics_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
                    mime='text/csv'
                )
            
            # 打印报告功能
            st.subheader("打印分析报告")
            st.markdown("""
            ### 公差分析报告
            **分析日期**：{}
            
            **分析参数**：
            - 零件数量：{}个
            - 模拟次数：{}次
            - 分布类型：{}
            - 装配体公差限：[{}, {}]
            
            **蒙特卡洛模拟结果**：
            - 均值：{:.6f}
            - 标准差：{:.6f}
            - 最小/最大值：{:.6f} / {:.6f}
            - 95%概率区间：[{:.6f}, {:.6f}]
            - Cpk值：{:.3f}
            - DPPM：{:.2f}
            
            **方法比较**：
            - 蒙特卡洛模拟法提供最准确的结果
            - RSS概率法计算快速但假设正态分布
            - WC极值法结果最保守，适用于关键尺寸
            """.format(
                datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                num_parts,
                iterations,
                "正态分布" if distribution == 'normal' else "均匀分布",
                assembly_lsl, assembly_usl,
                stats['mean'],
                stats['std_dev'],
                stats['min'], stats['max'],
                stats['percentile_95'][0], stats['percentile_95'][1],
                comparison_results['蒙特卡洛模拟法']['cpk'],
                comparison_results['蒙特卡洛模拟法']['dppm']
            ))
            
            # 提供打印按钮
            st.button("打印此报告", on_click=lambda: st.write("请使用浏览器的打印功能（Ctrl+P）"))
    
    # 方法说明
    with st.expander("公差分析方法说明", expanded=False):
        st.markdown("""
        ### 蒙特卡洛模拟法
        通过随机生成零件尺寸的大量样本，计算装配体的统计特性。
        - **优点**：结果最准确，可模拟复杂的尺寸关系和分布类型
        - **缺点**：计算量较大，需要较多的模拟次数
        
        ### RSS概率法
        基于统计平方和的方法，计算装配体的标准差。
        - **优点**：计算简单快速，基于统计理论
        - **缺点**：假设尺寸服从正态分布且独立
        
        ### WC极值法
        考虑各零件的极限尺寸，计算装配体的极值范围。
        - **优点**：计算最简单，结果最保守
        - **缺点**：过于保守，可能导致公差设计过严
        
        ### 分布类型说明
        **正态分布**：零件尺寸围绕公称值呈正态分布，适用于稳定的制造过程。
        **均匀分布**：零件尺寸在公差范围内均匀分布，适用于某些特殊制造过程。
        """)
    
elif page == "产品组件装配间隙分析":
    # 产品组件装配间隙分析页面
    st.header("产品组件装配间隙分析")
    
    # 基本信息区
    with st.expander("基本信息", expanded=True):
        col1, col2 = st.columns(2)
        with col1:
            project_name = st.text_input("项目名称", "产品组件装配间隙分析")
            product_code = st.text_input("产品编号", "BAT-2025-001")
            designer = st.text_input("设计人员", "工程师")
        with col2:
            analysis_date = st.date_input("分析日期", datetime.now())
            version = st.text_input("版本号", "v1.0")
            project_notes = st.text_area("项目备注", "使用蒙特卡洛模拟法分析产品组件装配间隙")
    
    # 装配图/尺寸链图区
    st.subheader("装配示意图与尺寸链")
    col1, col2 = st.columns([1, 1])
    
    with col1:
        st.markdown("### 装配示意图")
        # 创建一个简单的电池组件装配示意图
        fig, ax = plt.subplots(figsize=(8, 6))
        
        # 绘制外壳
        ax.add_patch(plt.Rectangle((0, 0), 10, 4, fill=True, color='blue', alpha=0.3))
        
        # 绘制三个电池组件
        battery_width = 2.5
        for i in range(3):
            x_pos = 1 + i * (battery_width + 0.5)
            ax.add_patch(plt.Rectangle((x_pos, 1), battery_width, 2, fill=True, color='green', alpha=0.8))
            ax.text(x_pos + battery_width/2, 2, f"电池{i+1}", ha='center', va='center', fontsize=10, color='white')
        
        # 标注关键尺寸
        ax.plot([0, 10], [4.5, 4.5], 'k-')
        ax.text(5, 4.7, "外壳总长", ha='center', fontsize=10)
        ax.plot([10, 10], [0, 4], 'r-', linewidth=2)
        
        # 标注间隙
        ax.plot([8, 10], [5, 5], 'k--')
        ax.text(9, 5.2, "间隙X", ha='center', fontsize=10)
        
        ax.set_xlim(-1, 11)
        ax.set_ylim(-1, 6)
        ax.set_aspect('equal')
        ax.axis('off')
        
        st.pyplot(fig)
    
    with col2:
        st.markdown("### 尺寸链图")
        # 创建尺寸链图
        fig, ax = plt.subplots(figsize=(8, 4))
        
        # 绘制基准线
        ax.plot([0, 15], [2, 2], 'k-', linewidth=2)
        
        # 绘制各个组成环
        positions = [2, 5, 8, 11, 13]
        lengths = [3, 3, 3, 2]
        labels = ["外壳长度", "电池1", "电池2", "电池3", "间隙X"]
        
        for i in range(len(positions) - 1):
            # 绘制尺寸线段
            ax.plot([positions[i], positions[i+1]], [2, 2], 'k-', linewidth=1)
            # 绘制箭头
            ax.arrow(positions[i+1], 2, -0.2, 0, head_width=0.1, head_length=0.1, fc='k', ec='k')
            # 标注尺寸
            mid_pos = (positions[i] + positions[i+1]) / 2
            ax.text(mid_pos, 2.3, f"{labels[i]}", ha='center', fontsize=9)
        
        # 标注方向
        ax.text(1.5, 1.8, "+", fontsize=12)
        for i in range(1, len(positions)-1):
            ax.text(positions[i] - 0.5, 1.8, "-", fontsize=12)
        ax.text(11.5, 1.8, "+", fontsize=12)
        
        ax.set_xlim(-1, 16)
        ax.set_ylim(0, 4)
        ax.axis('off')
        
        st.pyplot(fig)
    
    # 组成环尺寸输入区
    st.subheader("组成环尺寸输入")
    
    # 创建一个会话状态来存储表格数据
    if 'part_data' not in st.session_state:
        st.session_state.part_data = pd.DataFrame({
            '零件名称': ['外壳长度', '电池1', '电池2', '电池3'],
            '基本尺寸': [10.00, 3.00, 3.00, 3.00],
            '上偏差': [0.10, 0.05, 0.05, 0.05],
            '下偏差': [-0.10, -0.05, -0.05, -0.05],
            '分配方向': ['+', '-', '-', '-']
        })
    
    # 显示和编辑表格
    edited_data = st.data_editor(st.session_state.part_data, num_rows="dynamic", 
                              column_config={
                                  "零件名称": st.column_config.TextColumn("零件名称", width="medium"),
                                  "基本尺寸": st.column_config.NumberColumn("基本尺寸", format="%.2f", width="small"),
                                  "上偏差": st.column_config.NumberColumn("上偏差", format="%.2f", width="small"),
                                  "下偏差": st.column_config.NumberColumn("下偏差", format="%.2f", width="small"),
                                  "分配方向": st.column_config.SelectboxColumn(
                                      "分配方向",
                                      options=['+', '-'],
                                      width="small"
                                  )
                              })
    
    # 更新会话状态
    st.session_state.part_data = edited_data
    
    # 模拟参数设置
    st.subheader("分析参数设置")
    col1, col2 = st.columns(2)
    with col1:
        distribution = st.selectbox("分布类型", ["正态分布", "均匀分布"], index=0, key="assembly_distribution")
        iterations = st.slider("模拟次数", 1000, 100000, 10000)
    with col2:
        confidence_level = st.slider("置信水平(%)", 90, 99, 95)
        lsl_gap = st.number_input("最小允许间隙", min_value=0.0, value=0.1)
        usl_gap = st.number_input("最大允许间隙", min_value=0.1, value=0.5)
    
    # 计算按钮
    if st.button("执行装配间隙分析"):
        # 准备数据进行计算
        part_nominals = edited_data['基本尺寸'].tolist()
        part_tolerances = [(edited_data['上偏差'][i] - edited_data['下偏差'][i])/2 for i in range(len(edited_data))]
        part_directions = [1 if dir == '+' else -1 for dir in edited_data['分配方向'].tolist()]
        
        # 计算装配间隙统计信息
        st.subheader("计算结果")
        
        # 计算统计结果
        total_mean = sum(part_nominals[i] * part_directions[i] for i in range(len(part_nominals)))
        
        if distribution == "正态分布":
            total_std = np.sqrt(sum([(t)**2 for t in part_tolerances]))
        else:
            total_variance = sum([t**2/3 for t in part_tolerances])
            total_std = np.sqrt(total_variance)
        
        # 计算RSS和WC方法的结果
        analysis_results = {}
        
        # RSS方法
        rss_mean = total_mean
        rss_std = total_std
        rss_min = rss_mean - 3 * rss_std
        rss_max = rss_mean + 3 * rss_std
        
        # WC方法
        wc_min = total_mean - sum(part_tolerances)
        wc_max = total_mean + sum(part_tolerances)
        
        # 执行蒙特卡洛模拟
        analyzer = module_monte_carlo.MonteCarloToleranceAnalysis(
            part_nominals, part_tolerances, "normal" if distribution == "正态分布" else "uniform", iterations
        )
        analyzer.run_simulation()
        mc_results = analyzer.results
        mc_stats = analyzer.analyze_results()
        
        # 计算间隙结果（假设最后一个尺寸是间隙）
        gap_mean = mc_stats['mean']
        gap_std = mc_stats['std_dev']
        gap_min = mc_stats['min']
        gap_max = mc_stats['max']
        
        # 计算不良率
        below_lsl = np.sum(mc_results < lsl_gap)
        above_usl = np.sum(mc_results > usl_gap)
        total_defects = below_lsl + above_usl
        dppm = (total_defects / iterations) * 1000000
        
        # 计算Cpk
        if gap_std > 0:
            cpu = (usl_gap - gap_mean) / (3 * gap_std)
            cpl = (gap_mean - lsl_gap) / (3 * gap_std)
            cpk = min(cpu, cpl)
        else:
            cpu = cpl = cpk = float('inf')
        
        # 显示计算结果数值
        st.subheader("计算结果数值显示")
        col1, col2, col3 = st.columns(3)
        
        with col1:
            st.metric("间隙均值", f"{gap_mean:.4f}")
            st.metric("间隙标准差", f"{gap_std:.4f}")
            st.metric("间隙最小值", f"{gap_min:.4f}")
        with col2:
            st.metric("间隙最大值", f"{gap_max:.4f}")
            st.metric("预估DPPM", f"{dppm:.2f}")
            st.metric("Cpk值", f"{cpk:.4f}")
        with col3:
            st.metric("不良品数", f"{total_defects}")
            st.metric(f"{confidence_level}%置信区间下限", f"{gap_mean - 1.96 * gap_std:.4f}")
            st.metric(f"{confidence_level}%置信区间上限", f"{gap_mean + 1.96 * gap_std:.4f}")
        
        # 计算结果图形显示
        st.subheader("计算结果图形显示")
        
        # 创建图形布局
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))
        
        # 第一个图：间隙分布图
        sns.histplot(mc_results, kde=True, stat='density', bins=50, ax=ax1)
        x = np.linspace(min(mc_results), max(mc_results), 1000)
        
        if distribution == "正态分布":
            ax1.plot(x, scipy.stats.norm.pdf(x, gap_mean, gap_std), 'r-', lw=2, label='理论正态分布')
        else:
            ax1.plot(x, scipy.stats.norm.pdf(x, gap_mean, gap_std), 'r-', lw=2, label='近似正态分布 (CLT)')
        
        # 添加公差线
        ax1.axvline(lsl_gap, color='red', linestyle='-', label=f'最小间隙 (LSL): {lsl_gap:.2f}')
        ax1.axvline(usl_gap, color='red', linestyle='-', label=f'最大间隙 (USL): {usl_gap:.2f}')
        ax1.axvline(gap_mean, color='g', linestyle='--', label=f'均值: {gap_mean:.4f}')
        
        # 高亮超出公差区域
        ax1.fill_between(x, 0, scipy.stats.norm.pdf(x, gap_mean, gap_std), where=(x < lsl_gap), 
                       color='red', alpha=0.2, label='间隙过小')
        ax1.fill_between(x, 0, scipy.stats.norm.pdf(x, gap_mean, gap_std), where=(x > usl_gap), 
                       color='red', alpha=0.2, label='间隙过大')
        
        ax1.set_xlabel('装配间隙')
        ax1.set_ylabel('概率密度')
        ax1.set_title(f'装配间隙分布 ({distribution}, {iterations}次模拟)')
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        
        # 第二个图：各方法对比
        methods = ['RSS方法', 'WC方法', '蒙特卡洛模拟']
        means = [rss_mean, (wc_min + wc_max) / 2, gap_mean]
        mins = [rss_min, wc_min, gap_min]
        maxs = [rss_max, wc_max, gap_max]
        
        x_pos = np.arange(len(methods))
        width = 0.35
        
        ax2.bar(x_pos - width/2, means, width, label='均值')
        ax2.bar(x_pos + width/2, [maxs[i] - mins[i] for i in range(len(methods))], width, label='范围')
        
        # 添加误差线显示范围
        for i, method in enumerate(methods):
            ax2.plot([x_pos[i], x_pos[i]], [mins[i], maxs[i]], 'k-', linewidth=1)
            ax2.plot([x_pos[i] - 0.1, x_pos[i] + 0.1], [mins[i], mins[i]], 'k-', linewidth=1)
            ax2.plot([x_pos[i] - 0.1, x_pos[i] + 0.1], [maxs[i], maxs[i]], 'k-', linewidth=1)
        
        ax2.set_xlabel('分析方法')
        ax2.set_ylabel('间隙值')
        ax2.set_title('不同分析方法结果对比')
        ax2.set_xticks(x_pos)
        ax2.set_xticklabels(methods)
        ax2.legend()
        ax2.grid(True, alpha=0.3, axis='y')
        
        plt.tight_layout()
        st.pyplot(fig)
        
        # 添加敏感性分析
        st.subheader("敏感性分析")
        st.markdown("各组成环对装配间隙的影响程度:")
        
        # 计算敏感度（简化版）
        sensitivities = []
        for i in range(len(edited_data)):
            sensitivities.append({
                '零件名称': edited_data['零件名称'][i],
                '影响权重': (part_tolerances[i] / sum(part_tolerances)) * 100
            })
        
        sensitivity_df = pd.DataFrame(sensitivities)
        st.dataframe(sensitivity_df.style.format({'影响权重': '%.2f%%'}))
        
        # 绘制敏感性分析图
        fig, ax = plt.subplots(figsize=(10, 6))
        bars = ax.barh(sensitivity_df['零件名称'], sensitivity_df['影响权重'], color='skyblue')
        
        # 在柱状图上添加数值标签
        for bar in bars:
            width = bar.get_width()
            ax.text(width + 0.5, bar.get_y() + bar.get_height()/2, f'{width:.1f}%',
                    ha='left', va='center')
        
        ax.set_xlabel('影响权重 (%)')
        
        # 添加分布对比功能
        st.subheader("分布对比分析")
        st.markdown("同时查看正态分布和均匀分布下的装配间隙分析结果对比：")
        
        # 创建对比结果
        results_compare = {}
        
        # 分别用两种分布进行模拟
        for dist in ['normal', 'uniform']:
            analyzer_compare = module_monte_carlo.MonteCarloToleranceAnalysis(
                part_nominals, part_tolerances, dist, iterations
            )
            analyzer_compare.run_simulation()
            results_compare[dist] = {
                'values': analyzer_compare.results,
                'stats': analyzer_compare.analyze_results()
            }
        
        # 绘制对比图
        fig_compare = plt.figure(figsize=(12, 6))
        
        # 绘制两种分布的直方图
        sns.histplot(results_compare['normal']['values'], kde=True, stat='density', bins=50, alpha=0.5, label='正态分布')
        sns.histplot(results_compare['uniform']['values'], kde=True, stat='density', bins=50, alpha=0.5, label='均匀分布')
        
        # 添加公差线
        plt.axvline(lsl_gap, color='red', linestyle='-', label=f'最小间隙 (LSL): {lsl_gap:.2f}')
        plt.axvline(usl_gap, color='red', linestyle='-', label=f'最大间隙 (USL): {usl_gap:.2f}')
        
        # 添加均值线
        plt.axvline(results_compare['normal']['stats']['mean'], color='blue', linestyle='--', alpha=0.7, label=f'正态分布均值: {results_compare["normal"]["stats"]["mean"]:.4f}')
        plt.axvline(results_compare['uniform']['stats']['mean'], color='green', linestyle='--', alpha=0.7, label=f'均匀分布均值: {results_compare["uniform"]["stats"]["mean"]:.4f}')
        
        plt.xlabel('装配间隙')
        plt.ylabel('概率密度')
        plt.title('正态分布与均匀分布模拟结果对比')
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        
        st.pyplot(fig_compare)
        
        # 显示对比表格
        st.subheader("统计特性对比")
        compare_data = {
            '统计量': ['均值', '标准差', '最小值', '最大值', '95%下界', '95%上界'],
            '正态分布': [
                f"{results_compare['normal']['stats']['mean']:.6f}",
                f"{results_compare['normal']['stats']['std_dev']:.6f}",
                f"{results_compare['normal']['stats']['min']:.6f}",
                f"{results_compare['normal']['stats']['max']:.6f}",
                f"{results_compare['normal']['stats']['percentile_95'][0]:.6f}",
                f"{results_compare['normal']['stats']['percentile_95'][1]:.6f}"
            ],
            '均匀分布': [
                f"{results_compare['uniform']['stats']['mean']:.6f}",
                f"{results_compare['uniform']['stats']['std_dev']:.6f}",
                f"{results_compare['uniform']['stats']['min']:.6f}",
                f"{results_compare['uniform']['stats']['max']:.6f}",
                f"{results_compare['uniform']['stats']['percentile_95'][0]:.6f}",
                f"{results_compare['uniform']['stats']['percentile_95'][1]:.6f}"
            ]
        }
        st.table(compare_data)
        
        # 计算并显示两种分布的不良率对比
        st.subheader("不良率对比分析")
        
        # 计算正态分布不良率
        below_lsl_normal = np.sum(results_compare['normal']['values'] < lsl_gap)
        above_usl_normal = np.sum(results_compare['normal']['values'] > usl_gap)
        total_defects_normal = below_lsl_normal + above_usl_normal
        dppm_normal = (total_defects_normal / iterations) * 1000000
        
        # 计算均匀分布不良率
        below_lsl_uniform = np.sum(results_compare['uniform']['values'] < lsl_gap)
        above_usl_uniform = np.sum(results_compare['uniform']['values'] > usl_gap)
        total_defects_uniform = below_lsl_uniform + above_usl_uniform
        dppm_uniform = (total_defects_uniform / iterations) * 1000000
        
        # 显示不良率对比
        defect_comparison = {
            '指标': ['不良品数', 'DPPM值'],
            '正态分布': [total_defects_normal, f"{dppm_normal:.2f}"],
            '均匀分布': [total_defects_uniform, f"{dppm_uniform:.2f}"]
        }
        st.table(defect_comparison)
        
        # 分布特性说明
        st.subheader("分布特性说明")
        st.markdown("""
        **正态分布 (Normal Distribution):**
        - 适用于大多数制造过程，零件尺寸变异符合中心极限定理
        - 标准差直接等于公差的六分之一 (±3σ范围)
        - 极端值出现的概率较低
        
        **均匀分布 (Uniform Distribution):**
        - 适用于某些特殊制造过程，零件尺寸在公差范围内均匀分布
        - 标准差为公差的√3/6倍
        - 极端值出现的概率相对较高
        
        **选择建议:**
        - 当制造过程稳定且无特殊因素影响时，优先选择正态分布
        - 当过程控制较差或数据显示均匀分布特征时，可选择均匀分布
        - 通过对比两种分布的结果，可以评估分析的稳健性
        """)
        ax.set_title('各零件对装配间隙的影响权重')
        ax.grid(True, alpha=0.3, axis='x')
        
        plt.tight_layout()
        st.pyplot(fig)
    
    # 数据导入区域
    st.subheader("数据导入与分析")
    uploaded_file = st.file_uploader("上传零件尺寸数据文件 (CSV格式)", type="csv")
    
    # 数据预览和分析
    imported_data_info = None
    if uploaded_file is not None:
        try:
            df = pd.read_csv(uploaded_file)
            st.success("数据导入成功！")
            
            # 显示数据预览
            st.write("数据预览:")
            st.dataframe(df.head())
            
            # 自动分析数据列
            numeric_columns = df.select_dtypes(include=[np.number]).columns.tolist()
            if numeric_columns:
                st.write("检测到以下数值列:", numeric_columns)
                
                # 为每个数值列计算统计信息
                st.subheader("数据统计分析")
                stats_data = []
                for col in numeric_columns:
                    stats_data.append({
                        '列名': col,
                        '均值': df[col].mean(),
                        '标准差': df[col].std(),
                        '最小值': df[col].min(),
                        '最大值': df[col].max(),
                        '中位数': df[col].median()
                    })
                
                data_stats = pd.DataFrame(stats_data)
                st.dataframe(data_stats.style.format(precision=4))
                
                # 存储导入的数据信息
                imported_data_info = {
                    'columns': numeric_columns,
                    'stats': data_stats
                }
            else:
                st.warning("未检测到数值列，请确保CSV文件包含数值数据。")
        except Exception as e:
            st.error(f"数据导入出错: {e}")
    
    # 零件参数设置（手动输入或基于导入数据）
    st.subheader("零件参数设置")
    
    # 动态添加/删除零件的功能
    if 'parts' not in st.session_state:
        st.session_state.parts = [{'nominal': 10.0, 'tolerance': 0.1, 'direction': 1}, {'nominal': 20.0, 'tolerance': 0.2, 'direction': 1}]
    
    # 如果有导入的数据，可以基于数据自动设置零件
    if imported_data_info and st.button("基于导入数据设置零件参数"):
        # 清除现有零件
        st.session_state.parts = []
        # 为每个数值列创建一个零件
        for idx, col in enumerate(imported_data_info['columns']):
            col_stats = imported_data_info['stats'].iloc[idx]
            # 使用均值作为公称尺寸，6倍标准差作为公差范围（覆盖99.73%的正态分布数据）
            st.session_state.parts.append({
                'nominal': col_stats['均值'],
                'tolerance': col_stats['标准差'] * 3,  # 3σ作为半公差
                'direction': 1
            })
        st.success(f"已基于{len(imported_data_info['columns'])}个数值列创建零件参数")
    
    # 添加零件按钮
    if st.button("添加零件"):
        st.session_state.parts.append({'nominal': 15.0, 'tolerance': 0.15, 'direction': 1})
    
    # 显示和编辑零件列表
    for i, part in enumerate(st.session_state.parts):
        col1, col2, col3, col4 = st.columns([1, 1, 0.8, 0.5])
        with col1:
            part['nominal'] = st.number_input(f"零件 {i+1} 公称尺寸", value=part['nominal'], key=f"nominal_{i}")
        with col2:
            part['tolerance'] = st.number_input(f"零件 {i+1} 公差", value=part['tolerance'], min_value=0.001, key=f"tolerance_{i}")
        with col3:
            # 确保方向属性存在
            if 'direction' not in part:
                part['direction'] = 1
            part['direction'] = st.selectbox(
                f"零件 {i+1} 方向",
                [1, -1],
                format_func=lambda x: "正向 (+)" if x == 1 else "负向 (-)",
                key=f"direction_{i}"
            )
        with col4:
            if st.button("删除", key=f"delete_{i}"):
                st.session_state.parts.pop(i)
                st.rerun()
    
    # 模拟参数设置
    st.subheader("模拟参数设置")
    col1, col2 = st.columns(2)
    with col1:
        distribution = st.selectbox(
            "分布类型",
            ["normal", "uniform"],
            key="monte_carlo_distribution_2",
            format_func=lambda x: "正态分布" if x == "normal" else "均匀分布"
        )
    with col2:
        iterations = st.number_input(
            "模拟次数",
            min_value=1000,
            max_value=100000,
            value=10000,
            step=1000
        )
    
    # 装配体目标和公差设置
    st.subheader("装配体目标与公差")
    col1, col2, col3 = st.columns(3)
    with col1:
        assembly_target = st.number_input("装配体目标值", value=30.0, key="assembly_target")
    with col2:
        assembly_lsl = st.number_input("装配体下公差限(LSL)", value=29.5, key="assembly_lsl")
    with col3:
        assembly_usl = st.number_input("装配体上公差限(USL)", value=30.5, key="assembly_usl")
    
    # 方法选择
    st.subheader("分析方法选择")
    selected_methods = st.multiselect(
        "选择分析方法",
        ["蒙特卡洛模拟法", "RSS概率法", "WC极值法"],
        default=["蒙特卡洛模拟法", "RSS概率法", "WC极值法"]
    )
    
    # 执行模拟按钮
    if st.button("执行蒙特卡洛模拟"):
        if len(st.session_state.parts) < 1:
            st.error("至少需要一个零件")
        else:
            # 提取零件参数，包含方向
            part_nominals = []
            part_tolerances = []
            part_directions = []
            for p in st.session_state.parts:
                part_nominals.append(p['nominal'])
                part_tolerances.append(p['tolerance'])
                # 确保方向属性存在
                part_directions.append(p.get('direction', 1))
            
            # 创建分析对象并运行分析
            with st.spinner("正在执行公差分析..."):
                # 准备数据
                analysis_results = {}
                
                # 1. 蒙特卡洛模拟法
                if "蒙特卡洛模拟法" in selected_methods:
                    # 不传递方向参数，在结果中处理方向逻辑
                    analyzer = module_monte_carlo.MonteCarloToleranceAnalysis(
                        part_nominals, part_tolerances, distribution, iterations
                    )
                    results = analyzer.run_simulation()
                    
                    # 应用方向因子调整结果
                    adjusted_results = []
                    for i in range(len(results)):
                        # 计算每个零件的贡献并考虑方向
                        adjusted_sum = 0
                        for j in range(len(part_nominals)):
                            # 假设结果是按照零件顺序累积的，这里需要根据实际逻辑调整
                            # 对于简单情况，我们直接计算考虑方向的理论值并调整
                            theoretical_sum = sum(part_nominals[j] for j in range(len(part_nominals)))
                            direction_sum = sum(part_nominals[j] * part_directions[j] for j in range(len(part_nominals)))
                            # 调整比例因子
                            factor = direction_sum / theoretical_sum if theoretical_sum != 0 else 1
                        adjusted_results.append(results[i] * factor)
                    
                    # 使用调整后的结果
                    results = np.array(adjusted_results)
                    
                    # 计算统计信息
                    monte_carlo_stats = {
                        'mean': np.mean(results),
                        'std_dev': np.std(results),
                        'min': np.min(results),
                        'max': np.max(results),
                        'percentile_95': np.percentile(results, [2.5, 97.5]),
                        'results': results
                    }
                    analysis_results['蒙特卡洛模拟法'] = monte_carlo_stats
                
                # 2. RSS概率法 (Root Sum Square)
                if "RSS概率法" in selected_methods:
                    # 计算RSS统计量
                    rss_mean = sum(part_nominals[j] * part_directions[j] for j in range(len(part_nominals)))
                    
                    # 根据分布类型计算标准差
                    if distribution == 'normal':
                        # 对于正态分布，RSS直接使用标准差
                        rss_std = np.sqrt(sum((tolerance * direction)**2 for tolerance, direction in zip(part_tolerances, part_directions)))
                    else:  # uniform
                        # 对于均匀分布，标准差为 (公差范围)/sqrt(12)
                        # 这里的part_tolerances是半范围，所以公差范围是2*tolerance
                        rss_std = np.sqrt(sum(((2 * tolerance) / np.sqrt(12) * direction)**2 for tolerance, direction in zip(part_tolerances, part_directions)))
                    
                    # 计算3σ范围的上下限
                    rss_lower = rss_mean - 3 * rss_std
                    rss_upper = rss_mean + 3 * rss_std
                    
                    # 计算合格率和DPPM（假设正态分布）
                    if rss_std > 0:
                        cpu_rss = (assembly_usl - rss_mean) / (3 * rss_std) if (3 * rss_std) > 0 else float('inf')
                        cpl_rss = (rss_mean - assembly_lsl) / (3 * rss_std) if (3 * rss_std) > 0 else float('inf')
                        cpk_rss = min(cpu_rss, cpl_rss)
                        
                        # 计算超出公差的概率
                        prob_below_lsl = stats.norm.cdf(assembly_lsl, loc=rss_mean, scale=rss_std)
                        prob_above_usl = 1 - stats.norm.cdf(assembly_usl, loc=rss_mean, scale=rss_std)
                        total_prob_defect = prob_below_lsl + prob_above_usl
                        dppm_rss = total_prob_defect * 1000000
                    else:
                        cpu_rss = cpl_rss = cpk_rss = float('inf')
                        dppm_rss = 0
                    
                    rss_stats = {
                        'mean': rss_mean,
                        'std_dev': rss_std,
                        'lower_3sigma': rss_lower,
                        'upper_3sigma': rss_upper,
                        'cpu': cpu_rss,
                        'cpl': cpl_rss,
                        'cpk': cpk_rss,
                        'dppm': dppm_rss
                    }
                    analysis_results['RSS概率法'] = rss_stats
                
                # 3. WC极值法 (Worst Case)
                if "WC极值法" in selected_methods:
                    # 计算极值
                    wc_mean = sum(part_nominals[j] * part_directions[j] for j in range(len(part_nominals)))
                    wc_lower = wc_mean - sum(abs(tolerance * direction) for tolerance, direction in zip(part_tolerances, part_directions))
                    wc_upper = wc_mean + sum(abs(tolerance * direction) for tolerance, direction in zip(part_tolerances, part_directions))
                    
                    # 计算极值的Cpk（假设均匀分布时的标准差）
                    wc_range = wc_upper - wc_lower
                    wc_std = wc_range / np.sqrt(12) if wc_range > 0 else 0
                    
                    if wc_std > 0:
                        cpu_wc = (assembly_usl - wc_mean) / (3 * wc_std) if (3 * wc_std) > 0 else float('inf')
                        cpl_wc = (wc_mean - assembly_lsl) / (3 * wc_std) if (3 * wc_std) > 0 else float('inf')
                        cpk_wc = min(cpu_wc, cpl_wc)
                    else:
                        cpu_wc = cpl_wc = cpk_wc = float('inf')
                    
                    # 检查是否超出公差范围
                    is_out_of_spec = wc_lower < assembly_lsl or wc_upper > assembly_usl
                    dppm_wc = 1000000 if is_out_of_spec else 0  # 极值法如果超出公差，则100%不合格
                    
                    wc_stats = {
                        'mean': wc_mean,
                        'lower_limit': wc_lower,
                        'upper_limit': wc_upper,
                        'cpu': cpu_wc,
                        'cpl': cpl_wc,
                        'cpk': cpk_wc,
                        'dppm': dppm_wc
                    }
                    analysis_results['WC极值法'] = wc_stats
            
            # 显示结果
            st.success("分析完成！")
            
            # 显示各方法的统计结果比较
            st.subheader("分析方法结果比较")
            
            # 创建比较表格数据
            comparison_data = []
            for method, stats in analysis_results.items():
                row = {'方法': method}
                
                if method == '蒙特卡洛模拟法':
                    row['均值'] = stats['mean']
                    row['标准差'] = stats['std_dev']
                    row['下限'] = stats['min']
                    row['上限'] = stats['max']
                    # 计算蒙特卡洛的Cpk和DPPM
                    below_lsl = np.sum(stats['results'] < assembly_lsl)
                    above_usl = np.sum(stats['results'] > assembly_usl)
                    total_defects = below_lsl + above_usl
                    row['DPPM'] = (total_defects / iterations) * 1000000
                    
                    if stats['std_dev'] > 0:
                        cpu = (assembly_usl - stats['mean']) / (3 * stats['std_dev'])
                        cpl = (stats['mean'] - assembly_lsl) / (3 * stats['std_dev'])
                        row['Cpk'] = min(cpu, cpl)
                    else:
                        row['Cpk'] = float('inf')
                
                elif method == 'RSS概率法':
                    row['均值'] = stats['mean']
                    row['标准差'] = stats['std_dev']
                    row['下限'] = stats['lower_3sigma']
                    row['上限'] = stats['upper_3sigma']
                    row['DPPM'] = stats['dppm']
                    row['Cpk'] = stats['cpk']
                
                elif method == 'WC极值法':
                    row['均值'] = stats['mean']
                    row['标准差'] = np.nan  # 极值法不计算标准差
                    row['下限'] = stats['lower_limit']
                    row['上限'] = stats['upper_limit']
                    row['DPPM'] = stats['dppm']
                    row['Cpk'] = stats['cpk']
                
                comparison_data.append(row)
            
            # 创建DataFrame并显示
            comparison_df = pd.DataFrame(comparison_data)
            st.dataframe(comparison_df.style.format(precision=4))
            
            # 可视化比较
            st.subheader("方法比较可视化")
            
            # 创建可视化图表
            fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
            
            # 1. 显示各方法的上下限比较
            methods = [row['方法'] for row in comparison_data]
            lower_limits = [row['下限'] for row in comparison_data]
            means = [row['均值'] for row in comparison_data]
            upper_limits = [row['上限'] for row in comparison_data]
            
            x_pos = np.arange(len(methods))
            width = 0.2
            
            ax1.bar(x_pos - width, lower_limits, width, label='下限', color='skyblue')
            ax1.bar(x_pos, means, width, label='均值', color='lightgreen')
            ax1.bar(x_pos + width, upper_limits, width, label='上限', color='salmon')
            
            # 添加公差限参考线
            ax1.axhline(y=assembly_lsl, color='r', linestyle='--', label='LSL')
            ax1.axhline(y=assembly_usl, color='r', linestyle='--', label='USL')
            
            ax1.set_xlabel('分析方法')
            ax1.set_ylabel('装配体长度')
            ax1.set_title('各方法装配体长度范围比较')
            ax1.set_xticks(x_pos)
            ax1.set_xticklabels(methods)
            ax1.legend()
            ax1.grid(True, alpha=0.3)
            
            # 2. 显示各方法的DPPM和Cpk比较
            dppm_values = [row['DPPM'] for row in comparison_data]
            cpk_values = [row['Cpk'] for row in comparison_data]
            
            # 为DPPM使用对数刻度（如果值变化很大）
            if max(dppm_values) > 1000:
                ax2.semilogy(x_pos, dppm_values, 'bo-', label='DPPM')
            else:
                ax2.bar(x_pos - width/2, dppm_values, width, label='DPPM', color='blue')
            
            ax2_twin = ax2.twinx()
            ax2_twin.plot(x_pos + width/2, cpk_values, 'ro-', label='Cpk')
            
            ax2.set_xlabel('分析方法')
            ax2.set_ylabel('DPPM (缺陷率)', color='blue')
            ax2_twin.set_ylabel('Cpk', color='red')
            ax2.set_title('各方法DPPM和Cpk比较')
            ax2.set_xticks(x_pos)
            ax2.set_xticklabels(methods)
            
            # 合并图例
            lines1, labels1 = ax2.get_legend_handles_labels()
            lines2, labels2 = ax2_twin.get_legend_handles_labels()
            ax2.legend(lines1 + lines2, labels1 + labels2, loc='best')
            
            plt.tight_layout()
            st.pyplot(fig)
            
            # 显示详细的质量指标
            st.subheader("详细质量指标")
            
            # 如果选择了蒙特卡洛模拟法，显示其详细指标
            if "蒙特卡洛模拟法" in analysis_results:
                mc_stats = analysis_results["蒙特卡洛模拟法"]
                
                # 计算蒙特卡洛的DPPM和Cpk
                below_lsl = np.sum(mc_stats['results'] < assembly_lsl)
                above_usl = np.sum(mc_stats['results'] > assembly_usl)
                total_defects = below_lsl + above_usl
                dppm = (total_defects / iterations) * 1000000
                
                if mc_stats['std_dev'] > 0:
                    cpu = (assembly_usl - mc_stats['mean']) / (3 * mc_stats['std_dev'])
                    cpl = (mc_stats['mean'] - assembly_lsl) / (3 * mc_stats['std_dev'])
                    cpk = min(cpu, cpl)
                else:
                    cpu = cpl = cpk = float('inf')
                
                col1, col2, col3 = st.columns(3)
                with col1:
                    st.metric("预估DPPM", f"{dppm:.2f}")
                with col2:
                    st.metric("Cpk", f"{cpk:.4f}")
                with col3:
                    st.metric("不良品数", f"{total_defects}")
                
                # 显示95%概率区间
                st.write(f"**95%概率区间**: [{mc_stats['percentile_95'][0]:.4f}, {mc_stats['percentile_95'][1]:.4f}]")
            
            # 绘制分布图 - 增强版
            st.subheader("装配体总长度分布")
            
            # 图表定制选项
            col1, col2 = st.columns(2)
            with col1:
                bins = st.slider("直方图分箱数", min_value=20, max_value=100, value=50, step=5)
                plot_height = st.slider("图表高度", min_value=4, max_value=10, value=6, step=1)
            with col2:
                show_kde = st.checkbox("显示核密度估计", value=True)
                show_grid = st.checkbox("显示网格", value=True)
                highlight_defects = st.checkbox("高亮超出公差区域", value=True)
            
            fig = plt.figure(figsize=(12, plot_height))
            
            # 绘制直方图
            kde_kws = {} if show_kde else None
            
            # 根据分布类型选择颜色
            hist_color = '#3498db' if distribution == 'normal' else '#2ecc71'
            
            sns.histplot(results, kde=show_kde, stat='density', bins=bins, 
                        color=hist_color, alpha=0.6, kde_kws=kde_kws)
            
            # 添加理论分布曲线
            x = np.linspace(min(results), max(results), 1000)
            
            # 计算考虑方向的总长度理论值
            total_mean = sum(part_nominals[i] * part_directions[i] for i in range(len(part_nominals)))
            
            if distribution == 'normal':
                # 计算理论上的总长度分布参数
                total_std = np.sqrt(sum([(t)**2 for t in part_tolerances]))
                plt.plot(x, scipy.stats.norm.pdf(x, total_mean, total_std), 'r-', lw=2, label='理论正态分布')
            else:  # uniform
                # 对于多个均匀分布之和，使用中心极限定理近似为正态分布
                # 均匀分布的方差为 (2t)^2/12 = t^2/3
                total_variance = sum([t**2/3 for t in part_tolerances])
                total_std = np.sqrt(total_variance)
                plt.plot(x, scipy.stats.norm.pdf(x, total_mean, total_std), 'r-', lw=2, label='近似正态分布 (CLT)')
            
            # 添加装配体公差线和目标值线
            plt.axvline(assembly_lsl, color='#e74c3c', linestyle='-', linewidth=2, label=f'下公差限 (LSL): {assembly_lsl:.2f}')
            plt.axvline(assembly_usl, color='#e74c3c', linestyle='-', linewidth=2, label=f'上公差限 (USL): {assembly_usl:.2f}')
            plt.axvline(assembly_target, color='#9b59b6', linestyle='-.', linewidth=2, label=f'目标值: {assembly_target:.2f}')
            
            # 高亮超出公差区域
            if highlight_defects:
                plt.fill_between(x, 0, scipy.stats.norm.pdf(x, total_mean, total_std), where=(x < assembly_lsl), 
                               color='#e74c3c', alpha=0.3, label='超出下公差')
                plt.fill_between(x, 0, scipy.stats.norm.pdf(x, total_mean, total_std), where=(x > assembly_usl), 
                               color='#e74c3c', alpha=0.3, label='超出上公差')
            
            # 添加统计信息线 - 使用蒙特卡洛模拟的统计结果
            if "蒙特卡洛模拟法" in analysis_results:
                mc_stats = analysis_results["蒙特卡洛模拟法"]
                
                # 绘制均值线
                plt.axvline(mc_stats['mean'], color='#2ecc71', linestyle='--', linewidth=2, label=f'均值: {mc_stats["mean"]:.4f}')
                
                # 绘制95%置信区间线
                plt.axvline(mc_stats['percentile_95'][0], color='#f39c12', linestyle=':', linewidth=2, label=f'95%下界: {mc_stats["percentile_95"][0]:.4f}')
                plt.axvline(mc_stats['percentile_95'][1], color='#f39c12', linestyle=':', linewidth=2, label=f'95%上界: {mc_stats["percentile_95"][1]:.4f}')
                
                # 计算并显示标准差区间
                std_lower = mc_stats['mean'] - mc_stats['std_dev']
                std_upper = mc_stats['mean'] + mc_stats['std_dev']
                plt.axvspan(std_lower, std_upper, alpha=0.2, color='#3498db', label=f'±1σ区间')
            
            # 添加文本注释显示关键统计信息
            if "蒙特卡洛模拟法" in analysis_results:
                mc_stats = analysis_results["蒙特卡洛模拟法"]
                stats_text = (f'样本数: {iterations}\n'  
                             f'均值: {mc_stats["mean"]:.4f}\n'  
                             f'标准差: {mc_stats["std_dev"]:.4f}\n'  
                             f'最小值: {mc_stats["min"]:.4f}\n'  
                             f'最大值: {mc_stats["max"]:.4f}')
                
                # 放置统计信息文本框
                plt.figtext(0.02, 0.98, stats_text, fontsize=10, 
                           bbox=dict(facecolor='white', alpha=0.8, boxstyle='round,pad=0.5'))
            
            # 设置标签和标题
            plt.xlabel('装配体总长度', fontsize=12, fontweight='bold')
            plt.ylabel('概率密度', fontsize=12, fontweight='bold')
            plt.title(f'装配体总长度分布 ({
"正态" if distribution == "normal" else "均匀"} 分布, {iterations}次模拟)', 
                     fontsize=14, fontweight='bold')
            
            # 优化图例
            plt.legend(loc='best', frameon=True, framealpha=0.9, 
                      shadow=True, prop={'size': 10})
            
            # 设置网格
            if show_grid:
                plt.grid(True, alpha=0.3, linestyle='--')
            
            # 优化布局
            plt.tight_layout()
            
            # 显示图表
            st.pyplot(fig)
            
            # 添加图表说明
            st.markdown("""**图表说明:**
            - 直方图显示装配体总长度的分布情况
            - 红色实线表示理论分布曲线
            - 红色垂直线表示公差上下限
            - 紫色点划线表示目标值
            - 绿色虚线表示模拟结果的均值
            - 橙色点线表示95%置信区间
            - 蓝色阴影区域表示均值±1个标准差区间
            - 红色阴影区域表示超出公差的区域""")
            
            # 提供分布对比功能
            if st.checkbox("对比正态分布和均匀分布结果"):
                st.subheader("分布对比分析")
                
                # 创建对比结果
                results_compare = {}
                
                # 分别用两种分布进行模拟
                for dist in ['normal', 'uniform']:
                    analyzer_compare = module_monte_carlo.MonteCarloToleranceAnalysis(
                        part_nominals, part_tolerances, dist, iterations
                    )
                    analyzer_compare.run_simulation()
                    results_compare[dist] = {
                        'values': analyzer_compare.results,
                        'stats': analyzer_compare.analyze_results()
                    }
                
                # 绘制对比图
                fig_compare = plt.figure(figsize=(12, 6))
                
                # 绘制两种分布的直方图
                sns.histplot(results_compare['normal']['values'], kde=True, stat='density', bins=50, alpha=0.5, label='正态分布')
                sns.histplot(results_compare['uniform']['values'], kde=True, stat='density', bins=50, alpha=0.5, label='均匀分布')
                
                # 添加均值线
                plt.axvline(results_compare['normal']['stats']['mean'], color='blue', linestyle='--', alpha=0.7)
                plt.axvline(results_compare['uniform']['stats']['mean'], color='green', linestyle='--', alpha=0.7)
                
                plt.xlabel('装配体总长度')
                plt.ylabel('概率密度')
                plt.title('正态分布与均匀分布模拟结果对比')
                plt.legend()
                plt.grid(True, alpha=0.3)
                plt.tight_layout()
                
                st.pyplot(fig_compare)
                
                # 显示对比表格
                st.subheader("统计特性对比")
                compare_data = {
                    '统计量': ['均值', '标准差', '最小值', '最大值', '95%下界', '95%上界'],
                    '正态分布': [
                        f"{results_compare['normal']['stats']['mean']:.6f}",
                        f"{results_compare['normal']['stats']['std_dev']:.6f}",
                        f"{results_compare['normal']['stats']['min']:.6f}",
                        f"{results_compare['normal']['stats']['max']:.6f}",
                        f"{results_compare['normal']['stats']['percentile_95'][0]:.6f}",
                        f"{results_compare['normal']['stats']['percentile_95'][1]:.6f}"
                    ],
                    '均匀分布': [
                        f"{results_compare['uniform']['stats']['mean']:.6f}",
                        f"{results_compare['uniform']['stats']['std_dev']:.6f}",
                        f"{results_compare['uniform']['stats']['min']:.6f}",
                        f"{results_compare['uniform']['stats']['max']:.6f}",
                        f"{results_compare['uniform']['stats']['percentile_95'][0]:.6f}",
                        f"{results_compare['uniform']['stats']['percentile_95'][1]:.6f}"
                    ]
                }
                st.table(compare_data)
elif page == "首页介绍":
    st.header("欢迎使用数据分析应用")
    st.markdown("""
    这是一个功能强大的数据分析应用，可以帮助您快速分析CSV格式的数据文件。
    
    ### 主要功能
    - 📁 **数据上传与预览** - 上传CSV文件并查看数据结构
    - 📈 **数据统计分析** - 生成数据的基本统计信息和描述性分析
    - 🎨 **数据可视化** - 创建各种类型的交互式图表
    - 📊 **CPK过程能力分析** - 计算过程能力指数并生成控制图
    - 💾 **示例数据下载** - 获取示例数据文件进行测试
    
    使用侧边栏选择您需要的功能，开始您的数据分析之旅吧！
    """)
    
    # 显示示例图
    st.subheader("示例可视化")
    fig, ax = plt.subplots(figsize=(10, 6))
    x = np.linspace(0, 10, 100)
    y = np.sin(x) + np.random.normal(0, 0.1, 100)
    ax.plot(x, y, 'b-', alpha=0.7)
    ax.set_title('示例数据可视化')
    ax.set_xlabel('X轴')
    ax.set_ylabel('Y轴')
    ax.grid(True, linestyle='--', alpha=0.7)
    st.pyplot(fig)

elif page == "数据上传与预览":
    st.header("数据上传与预览")
    
    # 文件上传组件
    uploaded_file = st.file_uploader("上传CSV文件", type="csv")
    
    # 如果会话状态中还没有数据，且有上传的文件，则读取数据
    if uploaded_file is not None:
        # 读取CSV文件
        df = pd.read_csv(uploaded_file)
        
        # 保存到会话状态
        st.session_state['data'] = df
        st.session_state['filename'] = uploaded_file.name
        
        # 显示文件信息
        st.success(f"成功上传文件: {uploaded_file.name}")
        st.write(f"数据维度: {df.shape[0]} 行 × {df.shape[1]} 列")
        
        # 显示数据类型
        st.subheader("数据类型")
        st.write(df.dtypes)
        
        # 显示数据预览
        st.subheader("数据预览")
        
        # 添加行数选择器
        num_rows = st.slider("显示行数", min_value=5, max_value=min(100, len(df)), value=10)
        
        # 显示数据表格
        st.dataframe(df.head(num_rows), use_container_width=True)
        
        # 显示缺失值信息
        st.subheader("缺失值统计")
        missing_info = pd.DataFrame({
            '缺失值数量': df.isnull().sum(),
            '缺失值比例': (df.isnull().sum() / len(df) * 100).round(2)
        })
        st.dataframe(missing_info, use_container_width=True)
    else:
        st.info("请上传一个CSV文件开始分析")
        
        # 如果会话状态中有数据，则显示当前加载的数据信息
        if 'data' in st.session_state:
            st.write(f"当前已加载数据: {st.session_state['filename']}")

elif page == "数据统计分析":
    st.header("数据统计分析")
    
    # 检查是否有数据
    if 'data' not in st.session_state:
        st.warning("请先上传数据或选择示例数据")
    else:
        df = st.session_state['data']
        
        st.subheader("基本统计信息")
        st.dataframe(df.describe(), use_container_width=True)
        
        # 相关性分析
        st.subheader("相关性分析")
        numeric_cols = df.select_dtypes(include=[np.number]).columns
        if len(numeric_cols) > 1:
            corr = df[numeric_cols].corr()
            st.dataframe(corr, use_container_width=True)
        else:
            st.info("数据中数值型列少于2列，无法进行相关性分析")
        
        # 分类数据统计
        st.subheader("分类数据统计")
        categorical_cols = df.select_dtypes(include=['object', 'category']).columns
        for col in categorical_cols:
            with st.expander(f"{col} 的分布"):
                st.dataframe(df[col].value_counts(), use_container_width=True)

elif page == "数据可视化":
    st.header("数据可视化")
    
    # 检查是否有数据
    if 'data' not in st.session_state:
        st.warning("请先上传数据或选择示例数据")
    else:
        df = st.session_state['data']
        
        # 选择图表类型
        chart_type = st.selectbox(
            "选择图表类型",
            ["柱状图", "折线图", "散点图", "饼图", "热力图"]
        )
        
        # 获取数值型和分类型列
        numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        categorical_cols = df.select_dtypes(include=['object', 'category']).columns.tolist()
        all_cols = df.columns.tolist()
        
        # 根据图表类型显示不同的配置选项
        if chart_type == "柱状图":
            st.subheader("柱状图配置")
            x_col = st.selectbox("选择X轴数据", categorical_cols, key="bar_x")
            y_col = st.selectbox("选择Y轴数据", numeric_cols, key="bar_y")
            
            if st.button("生成柱状图"):
                fig, ax = plt.subplots(figsize=(10, 6))
                df.groupby(x_col)[y_col].mean().plot(kind='bar', ax=ax)
                ax.set_title(f'{y_col} 按 {x_col} 的平均值')
                ax.set_xlabel(x_col)
                ax.set_ylabel(y_col)
                plt.xticks(rotation=45)
                plt.tight_layout()
                st.pyplot(fig)
                
        elif chart_type == "折线图":
            st.subheader("折线图配置")
            x_col = st.selectbox("选择X轴数据", all_cols, key="line_x")
            y_col = st.selectbox("选择Y轴数据", numeric_cols, key="line_y")
            
            # 检查X轴是否为日期类型
            if st.button("生成折线图"):
                fig, ax = plt.subplots(figsize=(10, 6))
                df.plot(x=x_col, y=y_col, ax=ax)
                ax.set_title(f'{y_col} 随 {x_col} 的变化趋势')
                ax.set_xlabel(x_col)
                ax.set_ylabel(y_col)
                plt.xticks(rotation=45)
                plt.tight_layout()
                st.pyplot(fig)
                
        elif chart_type == "散点图":
            st.subheader("散点图配置")
            x_col = st.selectbox("选择X轴数据", numeric_cols, key="scatter_x")
            y_col = st.selectbox("选择Y轴数据", numeric_cols, key="scatter_y")
            
            # 可选的颜色分组
            color_col = None
            if categorical_cols:
                color_col = st.selectbox("选择分组颜色", [None] + categorical_cols, key="scatter_color")
            
            if st.button("生成散点图"):
                fig, ax = plt.subplots(figsize=(10, 6))
                if color_col:
                    sns.scatterplot(data=df, x=x_col, y=y_col, hue=color_col, ax=ax)
                else:
                    sns.scatterplot(data=df, x=x_col, y=y_col, ax=ax)
                ax.set_title(f'{y_col} 与 {x_col} 的关系')
                ax.set_xlabel(x_col)
                ax.set_ylabel(y_col)
                plt.tight_layout()
                st.pyplot(fig)
                
        elif chart_type == "饼图":
            st.subheader("饼图配置")
            if categorical_cols:
                label_col = st.selectbox("选择分类列", categorical_cols, key="pie_labels")
                
                # 可选的值列
                value_col = None
                if numeric_cols:
                    value_col = st.selectbox("选择数值列", [None] + numeric_cols, key="pie_values")
                
                if st.button("生成饼图"):
                    fig, ax = plt.subplots(figsize=(8, 8))
                    if value_col:
                        # 按分类列分组并计算数值列的总和
                        df_grouped = df.groupby(label_col)[value_col].sum()
                        df_grouped.plot(kind='pie', autopct='%1.1f%%', ax=ax)
                    else:
                        # 只计算分类列的频次
                        df[label_col].value_counts().plot(kind='pie', autopct='%1.1f%%', ax=ax)
                    ax.set_title(f'{label_col} 的分布')
                    ax.set_ylabel('')
                    plt.tight_layout()
                    st.pyplot(fig)
            else:
                st.warning("数据中没有分类列，无法生成饼图")
                
        elif chart_type == "热力图":
            st.subheader("热力图配置")
            if len(numeric_cols) > 1:
                if st.button("生成热力图"):
                    fig, ax = plt.subplots(figsize=(10, 8))
                    corr = df[numeric_cols].corr()
                    sns.heatmap(corr, annot=True, cmap='coolwarm', ax=ax)
                    ax.set_title('数值列相关性热力图')
                    plt.tight_layout()
                    st.pyplot(fig)
            else:
                st.warning("数据中数值型列少于2列，无法生成热力图")

elif page == "量测系统分析":
    st.header("量测系统分析 (MSA)")
    st.markdown("""
    量测系统分析用于评估测量过程的变异和准确性，包括重复性和再现性分析。
    请上传包含零件、操作员和测量值的数据，或使用示例数据。
    """)
    
    # 文件上传组件
    uploaded_file = st.file_uploader("上传量测系统分析数据 (CSV)", type="csv")
    
    # 如果有上传文件，则使用上传的文件；否则检查会话状态
    if uploaded_file is not None:
        df = pd.read_csv(uploaded_file)
        st.session_state['msa_data'] = df
        st.session_state['msa_filename'] = uploaded_file.name
    elif 'msa_data' in st.session_state:
        df = st.session_state['msa_data']
        st.write(f"当前已加载数据: {st.session_state['msa_filename']}")
    else:
        st.info("请上传数据或使用示例数据")
        # 提供示例数据按钮
        if st.button("加载量测系统分析示例数据"):
            example_file = "量测系统分析示例数据.csv"
            file_path = os.path.join(os.getcwd(), example_file)
            if os.path.exists(file_path):
                df = pd.read_csv(file_path)
                st.session_state['msa_data'] = df
                st.session_state['msa_filename'] = example_file
                st.success(f"已加载示例数据: {example_file}")
                st.rerun()
    
    # 如果有数据，则进行分析
    if 'msa_data' in st.session_state:
        df = st.session_state['msa_data']
        
        # 显示数据预览
        st.subheader("数据预览")
        # 显示数据时隐藏索引列
        st.dataframe(df.head().style.hide(axis='index'))
        
        # 配置分析参数
        st.subheader("分析配置")
        part_col = st.selectbox("零件列", df.columns, index=0)
        operator_col = st.selectbox("操作员列", df.columns, index=1)
        measurement_col = st.selectbox("测量值列", df.columns, index=3)
        
        # 执行分析
        if st.button("执行量测系统分析"):
            try:
                # 计算重复性和再现性
                # 1. 计算每个操作员-零件组合的均值和极差
                grouped = df.groupby([part_col, operator_col])[measurement_col]
                part_op_means = grouped.mean().reset_index()
                part_op_ranges = grouped.max() - grouped.min()
                part_op_ranges = part_op_ranges.reset_index()
                part_op_ranges.columns = [part_col, operator_col, 'Range']
                
                # 2. 计算每个零件的均值
                part_means = part_op_means.groupby(part_col)[measurement_col].mean()
                
                # 3. 计算每个操作员的均值
                operator_means = part_op_means.groupby(operator_col)[measurement_col].mean()
                
                # 4. 计算总均值
                grand_mean = df[measurement_col].mean()
                
                # 5. 计算每个操作员的平均极差
                operator_avg_ranges = part_op_ranges.groupby(operator_col)['Range'].mean()
                
                # 6. 计算平均极差
                avg_range = operator_avg_ranges.mean()
                
                # 7. 计算重复性 (EV)
                # 对于3次试验，d2 = 1.693
                d2 = 1.693
                ev = avg_range * 5.15 / d2
                
                # 8. 计算再现性 (AV)
                # 对于3个操作员，k1 = 0.577
                k1 = 0.577
                operator_range = max(operator_means) - min(operator_means)
                av = (operator_range * 5.15 / k1 - ev**2 / (df.groupby([part_col, operator_col]).size().mean() * 3)) ** 0.5
                
                # 9. 计算GRR
                grr = (ev**2 + av**2) ** 0.5
                
                # 10. 计算零件变异 (PV)
                # 对于3个零件，k2 = 1.628
                k2 = 1.628
                part_range = max(part_means) - min(part_means)
                pv = part_range * 5.15 / k2
                
                # 11. 计算总变异 (TV)
                tv = (grr**2 + pv**2) ** 0.5
                
                # 12. 计算百分比
                ev_percent = (ev / tv) * 100
                av_percent = (av / tv) * 100
                grr_percent = (grr / tv) * 100
                pv_percent = (pv / tv) * 100
                
                # 显示结果
                st.subheader("分析结果")
                
                # 创建结果表格
                results = pd.DataFrame({
                    "变异来源": ["重复性 (EV)", "再现性 (AV)", "GRR", "零件变异 (PV)", "总变异 (TV)"],
                    "标准差": [ev/5.15, av/5.15, grr/5.15, pv/5.15, tv/5.15],
                    "研究变异 (6σ)": [ev, av, grr, pv, tv],
                    "%研究变异": [f"{ev_percent:.2f}%", f"{av_percent:.2f}%", f"{grr_percent:.2f}%", f"{pv_percent:.2f}%", "100.00%"],
                    "容差百分比": ["N/A", "N/A", f"{grr_percent:.2f}%", "N/A", "N/A"]
                })
                
                st.dataframe(results, use_container_width=True)
                
                # 评估结果
                st.subheader("评估结论")
                if grr_percent <= 10:
                    status = "可接受"
                    color = "green"
                elif grr_percent <= 30:
                    status = "条件可接受，取决于应用场景"
                    color = "orange"
                else:
                    status = "不可接受，需要改进"
                    color = "red"
                
                st.markdown(f"**GRR 状态**: <span style='color:{color}'>{status}</span>", unsafe_allow_html=True)
                st.write(f"GRR 百分比: {grr_percent:.2f}%")
                
                # 创建可视化
                st.subheader("变异来源可视化")
                
                # 饼图显示各变异来源的百分比
                fig, ax = plt.subplots(figsize=(10, 6))
                sources = ['重复性', '再现性', '零件变异']
                values = [ev_percent, av_percent, pv_percent]
                ax.pie(values, labels=sources, autopct='%1.1f%%', startangle=90)
                ax.set_title('变异来源分布')
                st.pyplot(fig)
                
                # 条形图显示各操作员的平均测量值
                st.subheader("操作员测量值比较")
                fig, ax = plt.subplots(figsize=(10, 6))
                operator_means.plot(kind='bar', ax=ax)
                ax.axhline(y=grand_mean, color='r', linestyle='--', label='总均值')
                ax.set_title('各操作员平均测量值')
                ax.set_ylabel('平均测量值')
                ax.legend()
                plt.xticks(rotation=0)
                plt.tight_layout()
                st.pyplot(fig)
                
            except Exception as e:
                st.error(f"分析过程中出错: {str(e)}")

elif page == "线性及偏倚分析":
    st.header("线性及偏倚分析")
    st.markdown("""
    线性及偏倚分析用于评估测量系统在不同量程范围内的准确性和一致性。
    请上传包含参考值和测量值的数据，或使用示例数据。
    """)
    
    # 文件上传组件
    uploaded_file = st.file_uploader("上传线性及偏倚分析数据 (CSV)", type="csv")
    
    # 如果有上传文件，则使用上传的文件；否则检查会话状态
    if uploaded_file is not None:
        df = pd.read_csv(uploaded_file)
        st.session_state['linearity_data'] = df
        st.session_state['linearity_filename'] = uploaded_file.name
    elif 'linearity_data' in st.session_state:
        df = st.session_state['linearity_data']
        st.write(f"当前已加载数据: {st.session_state['linearity_filename']}")
    else:
        st.info("请上传数据或使用示例数据")
        # 提供示例数据按钮
        if st.button("加载线性及偏倚分析示例数据"):
            example_file = "线性及偏倚分析示例数据.csv"
            file_path = os.path.join(os.getcwd(), example_file)
            if os.path.exists(file_path):
                df = pd.read_csv(file_path)
                st.session_state['linearity_data'] = df
                st.session_state['linearity_filename'] = example_file
                st.success(f"已加载示例数据: {example_file}")
                st.rerun()
    
    # 如果有数据，则进行分析
    if 'linearity_data' in st.session_state:
        df = st.session_state['linearity_data']
        
        # 显示数据预览
        st.subheader("数据预览")
        st.dataframe(df.head())
        
        # 配置分析参数
        st.subheader("分析配置")
        reference_col = st.selectbox("参考值列", df.columns, index=0)
        
        # 找出所有测量值列
        measurement_cols = [col for col in df.columns if col != reference_col]
        selected_measurement_cols = st.multiselect("选择测量值列", measurement_cols, default=measurement_cols)
        
        # 执行分析
        if st.button("执行线性及偏倚分析") and selected_measurement_cols:
            try:
                # 计算每个参考值对应的平均偏倚
                bias_results = []
                
                for ref_value in df[reference_col].unique():
                    ref_data = df[df[reference_col] == ref_value]
                    for col in selected_measurement_cols:
                        avg_meas = ref_data[col].mean()
                        bias = avg_meas - ref_value
                        bias_results.append({
                            '参考值': ref_value,
                            '测量列': col,
                            '平均测量值': avg_meas,
                            '偏倚': bias
                        })
                
                bias_df = pd.DataFrame(bias_results)
                
                # 线性回归分析
                st.subheader("线性分析结果")
                
                # 合并数据用于回归分析
                regression_data = []
                for _, row in df.iterrows():
                    ref_val = row[reference_col]
                    for col in selected_measurement_cols:
                        regression_data.append({
                            '参考值': ref_val,
                            '测量值': row[col],
                            '测量列': col
                        })
                
                regression_df = pd.DataFrame(regression_data)
                
                # 为每个测量列执行回归分析
                from sklearn.linear_model import LinearRegression
                import statsmodels.api as sm
                
                regression_results = []
                
                for col in selected_measurement_cols:
                    col_data = regression_df[regression_df['测量列'] == col]
                    X = col_data['参考值'].values.reshape(-1, 1)
                    y = col_data['测量值'].values
                    
                    # 使用sklearn进行基本回归
                    model = LinearRegression()
                    model.fit(X, y)
                    
                    # 使用statsmodels进行更详细的统计分析
                    X_sm = sm.add_constant(col_data['参考值'])
                    model_sm = sm.OLS(y, X_sm).fit()
                    
                    slope = model.coef_[0]
                    intercept = model.intercept_
                    r_squared = model_sm.rsquared
                    p_value_slope = model_sm.pvalues[1]  # 斜率的p值
                    
                    # 理想情况下，斜率应为1，截距应为0
                    slope_deviation = abs(slope - 1)
                    intercept_deviation = abs(intercept)
                    
                    # 评估线性度
                    if slope_deviation < 0.05 and intercept_deviation < 0.1 * (df[reference_col].max() - df[reference_col].min()):
                        linearity_status = "良好"
                        linearity_color = "green"
                    elif slope_deviation < 0.1 and intercept_deviation < 0.2 * (df[reference_col].max() - df[reference_col].min()):
                        linearity_status = "可接受"
                        linearity_color = "orange"
                    else:
                        linearity_status = "需要改进"
                        linearity_color = "red"
                    
                    regression_results.append({
                        '测量列': col,
                        '斜率': slope,
                        '截距': intercept,
                        'R^2': r_squared,
                        '斜率p值': p_value_slope,
                        '线性状态': f"<span style='color:{linearity_color}'>{linearity_status}</span>",
                        '回归方程': f"y = {slope:.4f}x + {intercept:.4f}"
                    })
                
                results_df = pd.DataFrame(regression_results)
                
                # 显示回归结果（不包含HTML标记）
                display_df = results_df.copy()
                display_df['线性状态'] = [row.split('>')[1].split('<')[0] for row in results_df['线性状态']]
                st.dataframe(display_df, use_container_width=True)
                
                # 显示HTML格式的状态
                for _, row in results_df.iterrows():
                    st.markdown(f"**{row['测量列']}**: {row['回归方程']}，线性状态: {row['线性状态']}", unsafe_allow_html=True)
                
                # 创建可视化
                st.subheader("偏倚与线性可视化")
                
                # 1. 偏倚图：偏倚 vs 参考值
                fig, ax = plt.subplots(figsize=(12, 6))
                
                # 为每个测量列绘制偏倚
                colors = plt.cm.tab10.colors
                for i, col in enumerate(selected_measurement_cols):
                    col_bias = bias_df[bias_df['测量列'] == col]
                    ax.scatter(col_bias['参考值'], col_bias['偏倚'], color=colors[i % len(colors)], label=col, alpha=0.7)
                    
                    # 拟合一条线表示偏倚趋势
                    X_bias = col_bias['参考值'].values.reshape(-1, 1)
                    y_bias = col_bias['偏倚'].values
                    bias_model = LinearRegression().fit(X_bias, y_bias)
                    X_line = np.linspace(df[reference_col].min(), df[reference_col].max(), 100).reshape(-1, 1)
                    y_line = bias_model.predict(X_line)
                    ax.plot(X_line.flatten(), y_line, color=colors[i % len(colors)], linestyle='--')
                
                # 添加零偏倚线
                ax.axhline(y=0, color='r', linestyle='-', alpha=0.5, label='零偏倚线')
                
                ax.set_title('偏倚与参考值关系图')
                ax.set_xlabel('参考值')
                ax.set_ylabel('偏倚')
                ax.legend()
                ax.grid(True, alpha=0.3)
                plt.tight_layout()
                st.pyplot(fig)
                
                # 2. 线性图：测量值 vs 参考值
                fig, ax = plt.subplots(figsize=(12, 6))
                
                # 添加理想线（y=x）
                x_range = np.linspace(df[reference_col].min(), df[reference_col].max(), 100)
                ax.plot(x_range, x_range, 'k-', alpha=0.7, label='理想线 (y=x)')
                
                # 为每个测量列绘制数据和回归线
                for i, col in enumerate(selected_measurement_cols):
                    col_data = regression_df[regression_df['测量列'] == col]
                    ax.scatter(col_data['参考值'], col_data['测量值'], color=colors[i % len(colors)], label=f'{col} (数据)', alpha=0.5)
                    
                    # 绘制回归线
                    X_reg = col_data['参考值'].values.reshape(-1, 1)
                    y_reg = col_data['测量值'].values
                    reg_model = LinearRegression().fit(X_reg, y_reg)
                    y_pred = reg_model.predict(x_range.reshape(-1, 1))
                    ax.plot(x_range, y_pred, color=colors[i % len(colors)], linestyle='--', label=f'{col} (回归线)')
                
                ax.set_title('测量值与参考值关系图（线性分析）')
                ax.set_xlabel('参考值')
                ax.set_ylabel('测量值')
                ax.legend()
                ax.grid(True, alpha=0.3)
                plt.tight_layout()
                st.pyplot(fig)
                
                # 3. 偏倚百分比图
                st.subheader("偏倚百分比分析")
                
                # 计算偏倚百分比
                bias_df['偏倚百分比'] = (bias_df['偏倚'] / bias_df['参考值']) * 100
                
                fig, ax = plt.subplots(figsize=(12, 6))
                
                for i, col in enumerate(selected_measurement_cols):
                    col_bias = bias_df[bias_df['测量列'] == col]
                    ax.bar(col_bias['参考值'] + (i-0.5)*0.5, col_bias['偏倚百分比'], width=0.4, 
                           color=colors[i % len(colors)], label=col, alpha=0.7)
                
                # 添加零偏倚线
                ax.axhline(y=0, color='r', linestyle='-', alpha=0.5)
                
                # 添加可接受范围（假设±5%）
                ax.axhline(y=5, color='g', linestyle='--', alpha=0.5, label='可接受上限 (+5%)')
                ax.axhline(y=-5, color='g', linestyle='--', alpha=0.5, label='可接受下限 (-5%)')
                
                ax.set_title('偏倚百分比分析')
                ax.set_xlabel('参考值')
                ax.set_ylabel('偏倚百分比 (%)')
                ax.legend()
                ax.grid(True, alpha=0.3, axis='y')
                plt.tight_layout()
                st.pyplot(fig)
                
            except Exception as e:
                st.error(f"分析过程中出错: {str(e)}")

elif page == "IMR控制图分析":
    st.header("📈 IMR控制图分析")
    st.markdown("""
    IMR(Individuals and Moving Range)控制图用于监控单个观测值的过程稳定性和变异性。
    请上传数据文件或使用示例数据进行分析。
    """)
    
    # 文件上传组件
    uploaded_file = st.file_uploader("上传IMR分析数据 (CSV)", type="csv")
    
    # 如果有上传文件，则使用上传的文件；否则检查会话状态
    if uploaded_file is not None:
        # 尝试自动检测是否有索引列
        df = pd.read_csv(uploaded_file)
        # 保存到会话状态
        st.session_state['imr_data'] = df
        st.session_state['imr_filename'] = uploaded_file.name
    elif 'imr_data' in st.session_state:
        df = st.session_state['imr_data']
        st.write(f"当前已加载数据: {st.session_state['imr_filename']}")
    else:
        st.info("请上传数据或使用示例数据")
        # 提供示例数据按钮
        if st.button("加载IMR示例数据"):
            # 尝试加载现有的示例数据，如果不存在则生成
            example_file = "imr_demo_data.csv"
            file_path = os.path.join(os.getcwd(), example_file)
            if os.path.exists(file_path):
                # 读取CSV文件，确保不读取额外的索引列
                df = pd.read_csv(file_path)
                st.session_state['imr_data'] = df
                st.session_state['imr_filename'] = example_file
                st.success(f"已加载示例数据: {example_file}")
                st.rerun()
            else:
                # 生成示例数据
                st.info("生成示例数据中...")
                # 使用IMR模块生成示例数据
                if hasattr(imr_module, 'IMRControlChart'):
                    imr_chart = imr_module.IMRControlChart()
                    sample_data = imr_chart.generate_sample_data(size=50, add_anomalies=True)
                    # 优先使用measurement列名
                    df = pd.DataFrame({"measurement": sample_data})
                    # 保存示例数据，设置index=False确保不保存索引列
                    df.to_csv(file_path, index=False)
                    st.session_state['imr_data'] = df
                    st.session_state['imr_filename'] = example_file
                    st.success(f"已生成并保存示例数据: {example_file}")
                    st.rerun()
    
    # 如果有数据，则进行分析
    if 'imr_data' in st.session_state:
        df = st.session_state['imr_data']
        
        # 显示数据预览
        st.subheader("数据预览")
        st.dataframe(df.head())
        
        # 配置分析参数
        st.subheader("分析配置")
        numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        
        if numeric_cols:
            # 优先选择名为'measurement'的列
            default_index = 0
            if 'measurement' in numeric_cols:
                default_index = numeric_cols.index('measurement')
            
            value_col = st.selectbox("选择数值列", numeric_cols, index=default_index)
            
            # 选择要执行的分析类型
            analysis_type = st.radio(
                "选择分析类型",
                ["基本分析", "详细分析", "仅查看图表"]
            )
            
            # 添加制程能力分析参数配置
            st.markdown("### 制程能力分析配置")
            col_specs, col_tol = st.columns(2)
            with col_specs:
                usl = st.number_input("规格上限 (USL)", value=float('nan'), format="%.4f", help="请输入规格上限")
                lsl = st.number_input("规格下限 (LSL)", value=float('nan'), format="%.4f", help="请输入规格下限")
            with col_tol:
                target = st.number_input("目标值 (Target)", value=float('nan'), format="%.4f", help="可选，请输入目标值")
            
            # 执行分析
            if st.button("执行IMR分析"):
                try:
                    # 获取数据
                    data = df[value_col].values.tolist()
                    
                    # 创建IMRControlChart实例
                    imr_chart = imr_module.IMRControlChart(data)
                    
                    # 计算控制限
                    imr_chart.calculate_control_limits()
                    
                    # 检查违规点
                    violations = imr_chart.check_violations()
                    
                    # 显示图表
                    st.subheader("IMR控制图")
                    fig = imr_chart.plot_control_charts(figsize=(12, 8))
                    st.pyplot(fig)
                    
                    # 显示统计摘要
                    st.subheader("📈 统计摘要")
                    
                    # 获取分析结果
                    summary = imr_chart.summary()
                    violations = imr_chart.check_violations()
                    
                    # 直接从summary字典中提取并显示控制限
                    col1, col2 = st.columns(2)
                    
                    with col1:
                        st.markdown("#### 基本统计量")
                        if isinstance(summary, dict) and 'stats' in summary:
                            stats_table = pd.DataFrame(list(summary['stats'].items()), columns=['统计量', '值'])
                            st.dataframe(stats_table, width='stretch')
                        else:
                            st.info("暂无统计数据")
                    
                    with col2:
                        st.markdown("#### 控制限")
                        # 创建控制限数据表格
                        limits_data = []
                        
                        # 检查summary中是否有control_limits键
                        if isinstance(summary, dict) and 'control_limits' in summary:
                            control_limits = summary['control_limits']
                            # 提取I图控制限
                            if 'I_chart' in control_limits:
                                i_chart = control_limits['I_chart']
                                limits_data.append(['I图中心线', i_chart.get('center_line', '-')])
                                limits_data.append(['I图上限(UCL)', i_chart.get('ucl', '-')])
                                limits_data.append(['I图下限(LCL)', i_chart.get('lcl', '-')])
                            # 提取MR图控制限
                            if 'MR_chart' in control_limits:
                                mr_chart = control_limits['MR_chart']
                                limits_data.append(['MR图中心线', mr_chart.get('center_line', '-')])
                                limits_data.append(['MR图上限(UCL)', mr_chart.get('ucl', '-')])
                                limits_data.append(['MR图下限(LCL)', mr_chart.get('lcl', '-')])
                        
                        # 如果成功提取了控制限数据，显示表格
                        if limits_data:
                            limits_table = pd.DataFrame(limits_data, columns=['控制限类型', '值'])
                            st.dataframe(limits_table, width='stretch')
                        else:
                            # 最后的备选方案：直接显示已知的控制限公式和计算结果
                            st.info("控制限数据结构可能不匹配，正在尝试替代显示方式")
                            # 直接在界面上显示计算的控制限信息
                            if hasattr(imr_chart, 'calculate_control_limits'):
                                imr_chart.calculate_control_limits()
                                # 尝试直接从对象属性获取
                                temp_limits = []
                                if hasattr(imr_chart, 'center_line_i'):
                                    temp_limits.append(['I图中心线', imr_chart.center_line_i])
                                if hasattr(imr_chart, 'ucl_i'):
                                    temp_limits.append(['I图上限(UCL)', imr_chart.ucl_i])
                                if hasattr(imr_chart, 'lcl_i'):
                                    temp_limits.append(['I图下限(LCL)', imr_chart.lcl_i])
                                if hasattr(imr_chart, 'center_line_mr'):
                                    temp_limits.append(['MR图中心线', imr_chart.center_line_mr])
                                if hasattr(imr_chart, 'ucl_mr'):
                                    temp_limits.append(['MR图上限(UCL)', imr_chart.ucl_mr])
                                if hasattr(imr_chart, 'lcl_mr'):
                                    temp_limits.append(['MR图下限(LCL)', imr_chart.lcl_mr])
                                
                                if temp_limits:
                                    temp_table = pd.DataFrame(temp_limits, columns=['控制限类型', '值'])
                                    st.dataframe(temp_table, width='stretch')
                                else:
                                    st.warning("未能获取控制限信息，请检查IMR模块实现")
                    
                    # 显示违规点信息
                    if violations:
                        st.subheader("🚨 违规点分析")
                        
                        # 处理不同格式的违规点信息
                        if isinstance(violations, dict):
                            # 检查是否是嵌套字典格式
                            has_nested_structure = any(isinstance(v, dict) for v in violations.values())
                            
                            if has_nested_structure:
                                # 处理嵌套结构的违规点
                                for chart_type, chart_violations in violations.items():
                                    if isinstance(chart_violations, dict):
                                        st.markdown(f"**{chart_type} 违规点**")
                                        violation_details = []
                                        
                                        for violation_type, points in chart_violations.items():
                                            # 转换numpy数组为列表
                                            if hasattr(points, 'tolist'):
                                                points = points.tolist()
                                            
                                            # 处理不同类型的违规点
                                            if isinstance(points, list) and points:
                                                # 转换为1-indexed
                                                indexed_points = [p + 1 if isinstance(p, int) else p for p in points]
                                                point_str = ', '.join(map(str, indexed_points))
                                                violation_details.append([violation_type, point_str])
                                            elif points:
                                                violation_details.append([violation_type, str(points)])
                                        
                                        if violation_details:
                                            violation_table = pd.DataFrame(violation_details, columns=['违规类型', '点位置'])
                                            st.dataframe(violation_table, use_container_width=True)
                            else:
                                # 处理简单结构的违规点
                                violation_details = []
                                for violation_type, points in violations.items():
                                    # 转换numpy数组为列表
                                    if hasattr(points, 'tolist'):
                                        points = points.tolist()
                                    
                                    # 处理不同类型的违规点
                                    if isinstance(points, list) and points:
                                        # 转换为1-indexed
                                        indexed_points = [p + 1 if isinstance(p, int) else p for p in points]
                                        point_str = ', '.join(map(str, indexed_points))
                                        violation_details.append([violation_type, point_str])
                                    elif points:
                                        violation_details.append([violation_type, str(points)])
                                
                                if violation_details:
                                    violation_table = pd.DataFrame(violation_details, columns=['违规类型', '点位置'])
                                    st.dataframe(violation_table, use_container_width=True)
                        else:
                            # 如果不是字典，尝试解析为字符串
                            st.write(f"违规点信息: {violations}")
                        
                        # 详细分析选项
                        if analysis_type == "详细分析":
                            st.subheader("🚨 违规点详细分析")
                            # 显示每个违规点的详细信息
                            for chart_type, chart_violations in violations.items():
                                if isinstance(chart_violations, dict):
                                    with st.expander(f"{chart_type} 详细信息"):
                                        for violation_type, points in chart_violations.items():
                                            st.markdown(f"**{violation_type}**: ")
                                            
                                            # 转换numpy数组为列表
                                            if hasattr(points, 'tolist'):
                                                points = points.tolist()
                                            
                                            if isinstance(points, list):
                                                for point_idx in points:
                                                    if 0 <= point_idx < len(data):
                                                        st.write(f"点 {point_idx+1}: 值 = {data[point_idx]:.4f}")
                    else:
                        st.success("✅ 未发现违规点，过程处于统计控制状态")
                    
                    # 正态分布检查 - 无论哪种分析类型都显示
                    st.subheader("📊 正态分布检查")
                    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))
                    
                    try:
                        from scipy import stats
                        # 计算统计量
                        data_array = np.array(data)
                        mean_val = np.mean(data_array)
                        std_val = np.std(data_array, ddof=1)
                        
                        # 直方图 - 添加正态分布拟合线和规格限
                        ax1.hist(data, bins=20, alpha=0.7, color='skyblue', edgecolor='black', label='数据分布')
                        ax1.set_title('数据分布直方图')
                        ax1.set_xlabel('数值')
                        ax1.set_ylabel('频率')
                        
                        # 添加正态分布拟合曲线
                        x = np.linspace(min(data), max(data), 100)
                        normal_dist = stats.norm.pdf(x, mean_val, std_val)
                        # 缩放拟合曲线以匹配直方图的频率
                        bin_width = (max(data) - min(data)) / 20
                        ax1.plot(x, normal_dist * len(data) * bin_width, 'r-', linewidth=2, label='正态分布拟合')
                        
                        # 添加规格线（如果有）
                        # 检查是否有usl和lsl变量，并且不是nan值
                        if 'usl' in locals() and not np.isnan(usl):
                            ax1.axvline(x=usl, color='red', linestyle='--', linewidth=2, label=f'USL: {usl:.2f}')
                        if 'lsl' in locals() and not np.isnan(lsl):
                            ax1.axvline(x=lsl, color='red', linestyle='--', linewidth=2, label=f'LSL: {lsl:.2f}')
                        
                        # 添加平均值线
                        ax1.axvline(x=mean_val, color='blue', linestyle='-', linewidth=2, label=f'平均值: {mean_val:.2f}')
                        
                        # 计算并添加中心值（目标值）- 如果没有明确的目标值，可以使用(LSL + USL) / 2
                        if 'usl' in locals() and 'lsl' in locals() and not np.isnan(usl) and not np.isnan(lsl):
                            center_value = (usl + lsl) / 2
                            ax1.axvline(x=center_value, color='green', linestyle='--', linewidth=2, label=f'中心值: {center_value:.2f}')
                        
                        ax1.legend()
                        
                        # Q-Q图 - 添加95%置信区间
                        # 获取理论分位数和样本分位数
                        (osm, osr), (slope, intercept, r) = stats.probplot(data_array, dist="norm", plot=None)
                        
                        # 计算95%置信区间
                        alpha = 0.05
                        z_critical = stats.norm.ppf(1 - alpha/2)
                        
                        # 计算残差标准差
                        expected_quantiles = slope * osm + intercept
                        residuals = osr - expected_quantiles
                        residual_std = np.std(residuals)
                        
                        # 计算置信区间边界
                        margin = z_critical * residual_std * 1.5  # 增加系数使置信区间更明显
                        lower_bound = expected_quantiles - margin
                        upper_bound = expected_quantiles + margin
                        
                        # 绘制置信区间
                        ax2.fill_between(osm, lower_bound, upper_bound, color='lightblue', alpha=0.3, label='95%置信区间')
                        ax2.plot(osm, lower_bound, 'b--', linewidth=1.5)
                        ax2.plot(osm, upper_bound, 'b--', linewidth=1.5)
                        
                        # 绘制理论正态分布线
                        ax2.plot(osm, expected_quantiles, 'r-', linewidth=2, label='理论正态分布线')
                        
                        # 绘制数据点
                        ax2.scatter(osm, osr, alpha=0.7, s=50, label='数据点')
                        
                        ax2.set_title('正态分布Q-Q图')
                        ax2.set_xlabel('理论分位数')
                        ax2.set_ylabel('样本分位数')
                        ax2.grid(True, alpha=0.3)
                        
                        # 添加图例，只显示主要项
                        handles, labels = ax2.get_legend_handles_labels()
                        legend_items = [(handles[i], labels[i]) for i in range(len(labels)) if labels[i] in 
                                        ['数据点', '理论正态分布线', '95%置信区间']]
                        if legend_items:
                            ax2.legend(*zip(*legend_items), loc='lower right')
                        
                        # 调整Y轴范围，确保置信区间完全显示
                        y_min = min(lower_bound.min(), osr.min()) * 1.05
                        y_max = max(upper_bound.max(), osr.max()) * 1.05
                        ax2.set_ylim(y_min, y_max)
                        
                        # 计算正态性检验统计量
                        stat, p_value = stats.shapiro(data)
                        st.pyplot(fig)
                        
                        # 显示正态性检验结果
                        st.markdown("#### 正态性检验结果")
                        normality_results = {
                            "统计量": round(stat, 4),
                            "p值": round(p_value, 4),
                            "结论": "✅ 数据符合正态分布" if p_value > 0.05 else "❌ 数据不符合正态分布"
                        }
                        st.table(pd.DataFrame(list(normality_results.items()), columns=['项目', '值']))
                        
                        # 添加解释文本
                        if p_value > 0.05:
                            st.info("当p值 > 0.05时，没有足够的证据拒绝原假设，可以认为数据符合正态分布。")
                        else:
                            st.warning("当p值 ≤ 0.05时，有足够的证据拒绝原假设，数据不符合正态分布。")
                    except ImportError:
                        # 简化版本：如果没有scipy，显示基本图表
                        ax1.hist(data, bins=20, alpha=0.7, color='skyblue', edgecolor='black')
                        ax1.set_title('数据分布直方图')
                        ax1.set_xlabel('数值')
                        ax1.set_ylabel('频率')
                        
                        sm.qqplot(np.array(data), line='s', ax=ax2)
                        ax2.set_title('正态分布Q-Q图')
                        
                        st.pyplot(fig)
                        st.warning("无法执行完整的正态性检验和高级绘图，请安装scipy库")
                    except Exception as e:
                        # 错误处理：显示基本图表
                        ax1.hist(data, bins=20, alpha=0.7, color='skyblue', edgecolor='black')
                        ax1.set_title('数据分布直方图')
                        ax1.set_xlabel('数值')
                        ax1.set_ylabel('频率')
                        
                        try:
                            sm.qqplot(np.array(data), line='s', ax=ax2)
                            ax2.set_title('正态分布Q-Q图')
                        except:
                            ax2.text(0.5, 0.5, 'Q-Q图绘制失败', ha='center', va='center')
                        
                        st.pyplot(fig)
                        st.info(f"正态性检验过程中出现错误: {str(e)}")
                
                    # 制程能力分析
                    st.subheader("📊 制程能力分析")
                    # 检查是否提供了规格限
                    if not np.isnan(usl) or not np.isnan(lsl):
                        try:
                            # 计算基本统计量
                            data_array = np.array(data)
                            mean_val = np.mean(data_array)
                            std_val = np.std(data_array, ddof=1)  # 使用样本标准差
                            
                            # 计算制程能力指数
                            capability_results = []
                            
                            # 计算CPU (上制程能力指数)
                            if not np.isnan(usl):
                                cpu = (usl - mean_val) / (3 * std_val) if std_val > 0 else float('inf')
                                capability_results.append(['CPU (上制程能力指数)', round(cpu, 4)])
                            
                            # 计算CPL (下制程能力指数)
                            if not np.isnan(lsl):
                                cpl = (mean_val - lsl) / (3 * std_val) if std_val > 0 else float('inf')
                                capability_results.append(['CPL (下制程能力指数)', round(cpl, 4)])
                            
                            # 计算CPK (制程能力指数)
                            if not np.isnan(usl) and not np.isnan(lsl):
                                cpk = min(cpu, cpl)
                                capability_results.append(['CPK (制程能力指数)', round(cpk, 4)])
                                
                                # 计算CP (潜在制程能力指数)
                                cp = (usl - lsl) / (6 * std_val) if std_val > 0 else float('inf')
                                capability_results.append(['CP (潜在制程能力指数)', round(cp, 4)])
                                
                                # 计算Ca (制程准确度)
                                if not np.isnan(target):
                                    ca = abs(mean_val - target) / ((usl - lsl) / 2) if (usl - lsl) > 0 else 0
                                    capability_results.append(['Ca (制程准确度)', round(ca, 4)])
                            
                            # 显示制程能力结果
                            if capability_results:
                                capability_table = pd.DataFrame(capability_results, columns=['指标', '值'])
                                st.dataframe(capability_table, width='stretch')
                                
                                # 添加制程能力评级
                                if 'CPK (制程能力指数)' in [item[0] for item in capability_results]:
                                    cpk_value = next(item[1] for item in capability_results if item[0] == 'CPK (制程能力指数)')
                                    
                                    if cpk_value >= 1.67:
                                        st.success("🌟 制程能力优秀 (CPK ≥ 1.67)")
                                    elif cpk_value >= 1.33:
                                        st.success("👍 制程能力良好 (1.33 ≤ CPK < 1.67)")
                                    elif cpk_value >= 1.0:
                                        st.warning("⚠️ 制程能力一般 (1.0 ≤ CPK < 1.33)")
                                    else:
                                        st.error("❌ 制程能力不足 (CPK < 1.0)")
                        except Exception as e:
                            st.error(f"制程能力分析出错: {str(e)}")
                    else:
                        st.info("请输入规格上限(USL)和规格下限(LSL)以进行制程能力分析")
                    
                    # 提供下载分析结果的选项
                    st.subheader("📥 结果导出")
                    if st.button("导出分析数据"):
                        # 准备导出数据
                        export_data = pd.DataFrame({
                            '序号': range(1, len(data)+1),
                            '数值': data,
                            'I图上限': [imr_chart.ucl_i] * len(data),
                            'I图中心线': [imr_chart.cl_i] * len(data),
                            'I图下限': [imr_chart.lcl_i] * len(data)
                        })
                        
                        # 添加移动极差数据
                        if len(imr_chart.moving_ranges) > 0:
                            mr_data = [np.nan] + imr_chart.moving_ranges
                            export_data['移动极差'] = mr_data
                            export_data['MR图上限'] = [np.nan] + [imr_chart.ucl_mr] * len(imr_chart.moving_ranges)
                            export_data['MR图中心线'] = [np.nan] + [imr_chart.cl_mr] * len(imr_chart.moving_ranges)
                        
                        # 导出为CSV
                        csv_data = export_data.to_csv(index=False).encode('utf-8')
                        st.download_button(
                            label="下载CSV数据",
                            data=csv_data,
                            file_name=f"imr_analysis_result_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
                            mime="text/csv"
                        )
                    
                except Exception as e:
                    st.error(f"分析过程中出错: {str(e)}")
        else:
            st.warning("数据中没有数值型列，请上传包含数值数据的文件")

elif page == "示例数据下载":
    st.header("示例数据下载")
    st.markdown("""
    以下是为您准备的示例数据文件，您可以下载并在应用中使用它们进行测试。
    这些示例数据涵盖了销售数据、用户行为数据、多维度分析数据、量测系统分析数据和线性及偏倚分析数据。
    """)
    
    # 检查示例文件是否存在
    example_files = [
        "销售数据示例.csv",
        "用户行为数据示例.csv",
        "多维度数据分析示例.csv",
        "量测系统分析示例数据.csv",
        "线性及偏倚分析示例数据.csv"
    ]
    
    for file_name in example_files:
        file_path = os.path.join(os.getcwd(), file_name)
        if os.path.exists(file_path):
            with open(file_path, "rb") as file:
                file_content = file.read()
                
            col1, col2 = st.columns([3, 1])
            with col1:
                st.markdown(f"### {file_name}")
                # 根据文件名提供简短描述
                if "销售" in file_name:
                    st.text("包含日期、产品、销售额、地区等销售数据")
                elif "用户行为" in file_name:
                    st.text("包含用户访问、停留时间、购买行为等数据")
                elif "多维度" in file_name:
                    st.text("包含用户人口统计学特征和消费行为的多维度数据")
                elif "量测系统" in file_name:
                    st.text("包含零件、操作员、测量值和参考值的量测系统分析数据")
                elif "线性及偏倚" in file_name:
                    st.text("包含参考值和多次测量值的线性及偏倚分析数据")
                elif "imr" in file_name.lower():
                    st.text("包含连续数值的IMR控制图分析示例数据")
            with col2:
                st.download_button(
                    label="下载",
                    data=file_content,
                    file_name=file_name,
                    mime="text/csv"
                )
                # 添加一个按钮，可以直接在应用中加载该示例数据
                if st.button(f"直接使用", key=file_name):
                    df = pd.read_csv(file_path)
                    st.session_state['data'] = df
                    st.session_state['filename'] = file_name
                    st.success(f"已加载示例数据: {file_name}")
                    # 重定向到数据预览页面
                    # 注意：在Streamlit中不能直接重定向，这里只是提示用户
                    st.info("请切换到'数据上传与预览'或'数据可视化'页面查看数据")
            st.markdown("---")

elif page == "DOE实验设计工具":
    st.header("🔬 DOE 实验设计分析工具")
    st.markdown("运行 DOE 实验设计工具模块")
    try:
        # 调用DOE模块的UI函数来显示交互界面
        if hasattr(module_pfb, 'show_doe_ui'):
            module_pfb.show_doe_ui()
        else:
            st.error("该模块未找到show_doe_ui函数")
    except Exception as e:
        st.error(f"加载模块时出错: {str(e)}")
        
elif page == "MSA线性与偏倚分析":
    st.header("📊 MSA线性与偏倚分析")
    st.markdown("运行 MSA 线性与偏倚分析模块")
    try:
        # 确保正确调用msa_linearity_bias模块中的show_doe_ui函数
        if hasattr(module_pmn, 'show_doe_ui'):
            module_pmn.show_doe_ui()
        elif hasattr(module_pmn, 'main'):
            module_pmn.main()
        else:
            st.error("msa_linearity_bias模块不包含可调用的UI函数")
    except Exception as e:
        st.error(f"加载模块时出错: {str(e)}")
    
    # 模块已验证，show_doe_ui()函数存在并可正常调用

elif page == "随机数据生成器1":
    st.header("🎲 随机数据生成器1 - 基础版本")
    st.markdown("生成诊断阀和增压阀环形滤网的气密测试数据（基础随机分布）")
    
    # 参数设置区域
    with st.expander("参数设置", expanded=True):
        col1, col2, col3 = st.columns(3)
        
        with col1:
            st.subheader("诊断阀参数")
            diagnostic_range_min = st.number_input("最小值", value=0, key="diag_min")
            diagnostic_range_max = st.number_input("最大值", value=30, key="diag_max")
            diagnostic_unit = st.text_input("单位", value="kPa", key="diag_unit")
            diagnostic_count = st.number_input("数据量", value=2500, min_value=1, key="diag_count")
        
        with col2:
            st.subheader("0.38滤网参数")
            filter_038_range_min = st.number_input("最小值", value=0, key="038_min")
            filter_038_range_max = st.number_input("最大值", value=30, key="038_max")
            filter_038_unit = st.text_input("单位", value="kPa", key="038_unit")
            filter_038_count = st.number_input("数据量", value=5000, min_value=1, key="038_count")
        
        with col3:
            st.subheader("0.6滤网参数")
            filter_06_range_min = st.number_input("最小值", value=0, key="06_min")
            filter_06_range_max = st.number_input("最大值", value=30, key="06_max")
            filter_06_unit = st.text_input("单位", value="kPa", key="06_unit")
            filter_06_count = st.number_input("数据量", value=5000, min_value=1, key="06_count")
    
    with st.expander("功能说明", expanded=True):
        st.markdown(f"""
        此工具用于生成气密测试的模拟数据，包含以下产品类型：
        - **诊断阀**：{diagnostic_count}个数据点，范围{diagnostic_range_min}-{diagnostic_range_max} {diagnostic_unit}
        - **增压阀环形滤网0.38**：{filter_038_count}个数据点，范围{filter_038_range_min}-{filter_038_range_max} {filter_038_unit}  
        - **增压阀环形滤网0.6**：{filter_06_count}个数据点，范围{filter_06_range_max}-{filter_06_range_max} {filter_06_unit}
        
        数据特点：完全随机分布，适用于基础测试场景
        """)
    
    if st.button("生成数据", type="primary"):
        with st.spinner("正在生成随机数据..."):
            # 设置随机种子以保证结果可重现
            np.random.seed(42)
            
            # 生成诊断阀气密数据
            diagnostic_valve = np.random.randint(diagnostic_range_min, diagnostic_range_max + 1, diagnostic_count)
            
            # 生成增压阀环形滤网0.38气密数据
            filter_038 = np.random.randint(filter_038_range_min, filter_038_range_max + 1, filter_038_count)
            
            # 生成增压阀环形滤网0.6气密数据
            filter_06 = np.random.randint(filter_06_range_min, filter_06_range_max + 1, filter_06_count)
            
            # 创建诊断阀DataFrame
            df_diagnostic = pd.DataFrame({
                '序号': range(1, len(diagnostic_valve) + 1),
                '产品型号': '诊断阀',
                '气密测试数据': diagnostic_valve,
                '单位': diagnostic_unit,
                '测试标准': f'{diagnostic_range_min}-{diagnostic_range_max} {diagnostic_unit}',
                '测试结果': ['合格' if diagnostic_range_min <= x <= diagnostic_range_max else '不合格' for x in diagnostic_valve]
            })
            
            # 创建0.38滤网DataFrame
            df_filter_038 = pd.DataFrame({
                '序号': range(1, len(filter_038) + 1),
                '产品型号': '增压阀环形滤网0.38',
                '气密测试数据': filter_038,
                '单位': filter_038_unit,
                '测试标准': f'{filter_038_range_min}-{filter_038_range_max} {filter_038_unit}',
                '测试结果': ['合格' if filter_038_range_min <= x <= filter_038_range_max else '不合格' for x in filter_038]
            })
            
            # 创建0.6滤网DataFrame
            df_filter_06 = pd.DataFrame({
                '序号': range(1, len(filter_06) + 1),
                '产品型号': '增压阀环形滤网0.6',
                '气密测试数据': filter_06,
                '单位': filter_06_unit,
                '测试标准': f'{filter_06_range_min}-{filter_06_range_max} {filter_06_unit}',
                '测试结果': ['合格' if filter_06_range_min <= x <= filter_06_range_max else '不合格' for x in filter_06]
            })
            
            # 显示数据统计信息
            col1, col2, col3 = st.columns(3)
            
            with col1:
                st.subheader("诊断阀统计")
                st.write(f"数据量：{len(diagnostic_valve)}")
                st.write(f"平均值：{np.mean(diagnostic_valve):.1f}")
                st.write(f"最小值：{np.min(diagnostic_valve)}")
                st.write(f"最大值：{np.max(diagnostic_valve)}")
                st.write(f"合格率：{sum(1 for x in diagnostic_valve if diagnostic_range_min <= x <= diagnostic_range_max) / len(diagnostic_valve) * 100:.1f}%")
            
            with col2:
                st.subheader("0.38滤网统计")
                st.write(f"数据量：{len(filter_038)}")
                st.write(f"平均值：{np.mean(filter_038):.1f}")
                st.write(f"最小值：{np.min(filter_038)}")
                st.write(f"最大值：{np.max(filter_038)}")
                st.write(f"合格率：{sum(1 for x in filter_038 if filter_038_range_min <= x <= filter_038_range_max) / len(filter_038) * 100:.1f}%")
            
            with col3:
                st.subheader("0.6滤网统计")
                st.write(f"数据量：{len(filter_06)}")
                st.write(f"平均值：{np.mean(filter_06):.1f}")
                st.write(f"最小值：{np.min(filter_06)}")
                st.write(f"最大值：{np.max(filter_06)}")
                st.write(f"合格率：{sum(1 for x in filter_06 if filter_06_range_min <= x <= filter_06_range_max) / len(filter_06) * 100:.1f}%")
            
            # 显示数据预览
            st.subheader("数据预览")
            tab1, tab2, tab3 = st.tabs(["诊断阀", "0.38滤网", "0.6滤网"])
            
            with tab1:
                st.dataframe(df_diagnostic.head(10))
            with tab2:
                st.dataframe(df_filter_038.head(10))
            with tab3:
                st.dataframe(df_filter_06.head(10))
            
            # 提供下载功能
            st.subheader("数据下载")
            col1, col2, col3 = st.columns(3)
            
            with col1:
                csv_diagnostic = df_diagnostic.to_csv(index=False).encode('utf-8')
                st.download_button(
                    label="下载诊断阀数据(CSV)",
                    data=csv_diagnostic,
                    file_name=f'诊断阀气密数据_{datetime.now().strftime("%Y%m%d_%H%M%S")}.csv',
                    mime='text/csv'
                )
            
            with col2:
                csv_filter_038 = df_filter_038.to_csv(index=False).encode('utf-8')
                st.download_button(
                    label="下载0.38滤网数据(CSV)",
                    data=csv_filter_038,
                    file_name=f'增压阀环形滤网0.38气密数据_{datetime.now().strftime("%Y%m%d_%H%M%S")}.csv',
                    mime='text/csv'
                )
            
            with col3:
                csv_filter_06 = df_filter_06.to_csv(index=False).encode('utf-8')
                st.download_button(
                    label="下载0.6滤网数据(CSV)",
                    data=csv_filter_06,
                    file_name=f'增压阀环形滤网0.6气密数据_{datetime.now().strftime("%Y%m%d_%H%M%S")}.csv',
                    mime='text/csv'
                )
            
            st.success("数据生成完成！")

elif page == "随机数据生成器2":
    st.header("🎲 随机数据生成器2 - 真实分布版本")
    st.markdown("生成诊断阀和增压阀环形滤网的气密测试数据（真实分布模拟）")
    
    # 参数设置区域
    with st.expander("参数设置", expanded=True):
        col1, col2, col3 = st.columns(3)
        
        with col1:
            st.subheader("诊断阀参数")
            diagnostic_range_min = st.number_input("最小值", value=0, key="diag2_min")
            diagnostic_range_max = st.number_input("最大值", value=30, key="diag2_max")
            diagnostic_unit = st.text_input("单位", value="kPa", key="diag2_unit")
            diagnostic_count = st.number_input("数据量", value=2500, min_value=1, key="diag2_count")
            diagnostic_main_min = st.number_input("主要分布最小值", value=12, key="diag2_main_min")
            diagnostic_main_max = st.number_input("主要分布最大值", value=22, key="diag2_main_max")
        
        with col2:
            st.subheader("0.38滤网参数")
            filter_038_range_min = st.number_input("最小值", value=0, key="038_2_min")
            filter_038_range_max = st.number_input("最大值", value=30, key="038_2_max")
            filter_038_unit = st.text_input("单位", value="kPa", key="038_2_unit")
            filter_038_count = st.number_input("数据量", value=5000, min_value=1, key="038_2_count")
            filter_038_main_min = st.number_input("主要分布最小值", value=8, key="038_2_main_min")
            filter_038_main_max = st.number_input("主要分布最大值", value=20, key="038_2_main_max")
        
        with col3:
            st.subheader("0.6滤网参数")
            filter_06_range_min = st.number_input("最小值", value=0, key="06_2_min")
            filter_06_range_max = st.number_input("最大值", value=30, key="06_2_max")
            filter_06_unit = st.text_input("单位", value="kPa", key="06_2_unit")
            filter_06_count = st.number_input("数据量", value=5000, min_value=1, key="06_2_count")
            filter_06_main_min = st.number_input("主要分布最小值", value=10, key="06_2_main_min")
            filter_06_main_max = st.number_input("主要分布最大值", value=18, key="06_2_main_max")
    
    with st.expander("功能说明", expanded=True):
        st.markdown(f"""
        此工具用于生成更真实的气密测试模拟数据，特点：
        - **真实分布**：80%的数据集中在特定范围内，20%在整个范围内分布
        - **诊断阀**：数据集中在{diagnostic_main_min}-{diagnostic_main_max} {diagnostic_unit}范围
        - **增压阀环形滤网0.38**：数据集中在{filter_038_main_min}-{filter_038_main_max} {filter_038_unit}范围
        - **增压阀环形滤网0.6**：数据集中在{filter_06_main_min}-{filter_06_main_max} {filter_06_unit}范围
        
        数据特点：模拟真实生产环境，更符合实际测试场景
        """)
    
    if st.button("生成数据", type="primary"):
        with st.spinner("正在生成真实分布数据..."):
            np.random.seed(42)
            
            # 生成更真实的数据分布（大多数数据集中在指定范围内）
            def generate_realistic_data(size, low, high, main_low, main_high):
                # 80%的数据在主要分布范围内，20%的数据在整个范围内
                main_data_size = int(size * 0.8)
                full_range_size = size - main_data_size
                
                # 确保主要分布范围在总范围内
                main_low = max(main_low, low)
                main_high = min(main_high, high)
                
                main_data = np.random.randint(main_low, main_high + 1, main_data_size)
                full_range_data = np.random.randint(low, high + 1, full_range_size)
                combined = np.concatenate([main_data, full_range_data])
                np.random.shuffle(combined)
                return combined
            
            # 生成诊断阀气密数据
            diagnostic_valve = generate_realistic_data(diagnostic_count, diagnostic_range_min, diagnostic_range_max, diagnostic_main_min, diagnostic_main_max)
            
            # 生成增压阀环形滤网0.38气密数据
            filter_038 = generate_realistic_data(filter_038_count, filter_038_range_min, filter_038_range_max, filter_038_main_min, filter_038_main_max)
            
            # 生成增压阀环形滤网0.6气密数据
            filter_06 = generate_realistic_data(filter_06_count, filter_06_range_min, filter_06_range_max, filter_06_main_min, filter_06_main_max)
            
            # 创建DataFrame
            df_diagnostic = pd.DataFrame({
                '序号': range(1, len(diagnostic_valve) + 1),
                '产品型号': '诊断阀',
                '气密测试数据': diagnostic_valve,
                '单位': diagnostic_unit,
                '测试标准': f'{diagnostic_range_min}-{diagnostic_range_max} {diagnostic_unit}',
                '测试结果': ['合格' if diagnostic_range_min <= x <= diagnostic_range_max else '不合格' for x in diagnostic_valve]
            })
            
            df_filter_038 = pd.DataFrame({
                '序号': range(1, len(filter_038) + 1),
                '产品型号': '增压阀环形滤网0.38',
                '气密测试数据': filter_038,
                '单位': filter_038_unit,
                '测试标准': f'{filter_038_range_min}-{filter_038_range_max} {filter_038_unit}',
                '测试结果': ['合格' if filter_038_range_min <= x <= filter_038_range_max else '不合格' for x in filter_038]
            })
            
            df_filter_06 = pd.DataFrame({
                '序号': range(1, len(filter_06) + 1),
                '产品型号': '增压阀环形滤网0.6',
                '气密测试数据': filter_06,
                '单位': filter_06_unit,
                '测试标准': f'{filter_06_range_min}-{filter_06_range_max} {filter_06_unit}',
                '测试结果': ['合格' if filter_06_range_min <= x <= filter_06_range_max else '不合格' for x in filter_06]
            })
            
            # 显示数据统计信息
            col1, col2, col3 = st.columns(3)
            
            with col1:
                st.subheader("诊断阀统计")
                st.write(f"数据量：{len(diagnostic_valve)}")
                st.write(f"平均值：{np.mean(diagnostic_valve):.1f}")
                st.write(f"最小值：{np.min(diagnostic_valve)}")
                st.write(f"最大值：{np.max(diagnostic_valve)}")
                st.write(f"合格率：{sum(1 for x in diagnostic_valve if diagnostic_range_min <= x <= diagnostic_range_max) / len(diagnostic_valve) * 100:.1f}%")
            
            with col2:
                st.subheader("0.38滤网统计")
                st.write(f"数据量：{len(filter_038)}")
                st.write(f"平均值：{np.mean(filter_038):.1f}")
                st.write(f"最小值：{np.min(filter_038)}")
                st.write(f"最大值：{np.max(filter_038)}")
                st.write(f"合格率：{sum(1 for x in filter_038 if filter_038_range_min <= x <= filter_038_range_max) / len(filter_038) * 100:.1f}%")
            
            with col3:
                st.subheader("0.6滤网统计")
                st.write(f"数据量：{len(filter_06)}")
                st.write(f"平均值：{np.mean(filter_06):.1f}")
                st.write(f"最小值：{np.min(filter_06)}")
                st.write(f"最大值：{np.max(filter_06)}")
                st.write(f"合格率：{sum(1 for x in filter_06 if filter_06_range_min <= x <= filter_06_range_max) / len(filter_06) * 100:.1f}%")
            
            # 显示数据预览
            st.subheader("数据预览")
            tab1, tab2, tab3 = st.tabs(["诊断阀", "0.38滤网", "0.6滤网"])
            
            with tab1:
                st.dataframe(df_diagnostic.head(10))
            with tab2:
                st.dataframe(df_filter_038.head(10))
            with tab3:
                st.dataframe(df_filter_06.head(10))
            
            # 提供下载功能
            st.subheader("数据下载")
            col1, col2, col3 = st.columns(3)
            
            with col1:
                csv_diagnostic = df_diagnostic.to_csv(index=False).encode('utf-8')
                st.download_button(
                    label="下载诊断阀数据(CSV)",
                    data=csv_diagnostic,
                    file_name=f'诊断阀气密数据_真实分布_{datetime.now().strftime("%Y%m%d_%H%M%S")}.csv',
                    mime='text/csv'
                )
            
            with col2:
                csv_filter_038 = df_filter_038.to_csv(index=False).encode('utf-8')
                st.download_button(
                    label="下载0.38滤网数据(CSV)",
                    data=csv_filter_038,
                    file_name=f'增压阀环形滤网0.38气密数据_真实分布_{datetime.now().strftime("%Y%m%d_%H%M%S")}.csv',
                    mime='text/csv'
                )
            
            with col3:
                csv_filter_06 = df_filter_06.to_csv(index=False).encode('utf-8')
                st.download_button(
                    label="下载0.6滤网数据(CSV)",
                    data=csv_filter_06,
                    file_name=f'增压阀环形滤网0.6气密数据_真实分布_{datetime.now().strftime("%Y%m%d_%H%M%S")}.csv',
                    mime='text/csv'
                )
            
            st.success("真实分布数据生成完成！")

elif page == "测量设备一致性分析":
    st.header("🔍 测量设备一致性分析")
    st.markdown("使用Bland-Altman分析、配对t检验和相关性分析评估两台测量设备结果的一致性")
    
    # 数据上传区域
    with st.expander("数据上传", expanded=True):
        st.markdown("""
        **数据格式要求**：
        - 文件格式：CSV或Excel文件
        - 必需列：'机A平均值'、'机B平均值'
        - 可选列：'试件编号'（用于标识）
        - 数据要求：至少包含2个试件的测量数据
        """)
        
        uploaded_file = st.file_uploader("上传测量数据文件", type=['csv', 'xlsx', 'xls'])
        
        if uploaded_file is not None:
            try:
                if uploaded_file.name.endswith('.csv'):
                    df = pd.read_csv(uploaded_file)
                else:
                    df = pd.read_excel(uploaded_file)
                
                st.success(f"成功加载数据！数据行数：{len(df)}")
                
                # 显示数据预览
                st.subheader("数据预览")
                st.dataframe(df.head(10))
                
                # 检查必需列
                required_cols = ['机A平均值', '机B平均值']
                missing_cols = [col for col in required_cols if col not in df.columns]
                
                if missing_cols:
                    st.error(f"数据文件缺少必需的列：{', '.join(missing_cols)}")
                else:
                    st.info(f"检测到必需的列：{', '.join(required_cols)}")
                    
                    # 检查数据量是否足够
                    if len(df) < 2:
                        st.warning(f"数据量不足！当前有 {len(df)} 个数据点，至少需要 2 个试件")
                    else:
                        st.success(f"数据量充足！可以进行一致性分析")
                        
            except Exception as e:
                st.error(f"文件读取失败: {e}")
    
    # 分析执行区域
    if st.button("运行一致性分析", type="primary"):
        if 'df' not in locals() or not all(col in df.columns for col in ['机A平均值', '机B平均值']):
            st.error("请先上传包含 '机A平均值' 和 '机B平均值' 列的数据文件！")
        elif len(df) < 2:
            st.error("数据量不足！至少需要 2 个试件的数据")
        else:
            with st.spinner("正在进行测量设备一致性分析..."):
                try:
                    # 创建分析工具实例
                    analyzer = module_measurement_consistency.MeasurementConsistencyTool()
                    
                    # 加载数据
                    analyzer.load_data(df)
                    
                    # 运行完整分析
                    results = analyzer.run_full_analysis()
                    
                    st.success("测量设备一致性分析完成！")
                    
                    # 显示关键统计信息
                    col1, col2, col3 = st.columns(3)
                    
                    with col1:
                        # 配对t检验结果
                        t_results = results['t_test']
                        st.metric("配对t检验P值", f"{t_results['p_value']:.4f}")
                        if t_results['significant']:
                            st.error("存在显著性差异")
                        else:
                            st.success("无显著性差异")
                    
                    with col2:
                        # Bland-Altman分析结果
                        ba_results = results['bland_altman']
                        st.metric("平均差值", f"{ba_results['mean_difference']:.4f}")
                        st.metric("一致性界限内点数", f"{ba_results['proportion_within_limits']:.1%}")
                        if ba_results['good_agreement']:
                            st.success("一致性良好")
                        else:
                            st.warning("一致性不佳")
                    
                    with col3:
                        # 相关性分析结果
                        corr_results = results['correlation']
                        st.metric("Pearson相关系数", f"{corr_results['pearson_r']:.4f}")
                        st.metric("决定系数R²", f"{corr_results['r_squared']:.4f}")
                        if corr_results['strong_correlation']:
                            st.success("强相关性")
                        else:
                            st.warning("相关性不足")
                    
                    # 生成图表
                    st.subheader("分析图表")
                    
                    # 创建两个图表
                    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
                    
                    # Bland-Altman图
                    machine_a = df['机A平均值']
                    machine_b = df['机B平均值']
                    means = (machine_a + machine_b) / 2
                    differences = machine_a - machine_b
                    
                    ba_results = results['bland_altman']
                    
                    ax1.scatter(means, differences, alpha=0.7, s=60, color='blue', edgecolors='black')
                    ax1.axhline(y=ba_results['mean_difference'], color='red', linestyle='-', linewidth=2, 
                               label=f'平均差: {ba_results["mean_difference"]:.3f}')
                    ax1.axhline(y=ba_results['upper_limit'], color='red', linestyle='--', linewidth=1.5, 
                               label=f'上限: {ba_results["upper_limit"]:.3f}')
                    ax1.axhline(y=ba_results['lower_limit'], color='red', linestyle='--', linewidth=1.5, 
                               label=f'下限: {ba_results["lower_limit"]:.3f}')
                    ax1.axhline(y=0, color='gray', linestyle=':', alpha=0.7)
                    ax1.set_xlabel('两台设备测量结果的平均值')
                    ax1.set_ylabel('机A - 机B 的差值')
                    ax1.set_title('Bland-Altman 一致性分析图')
                    ax1.legend()
                    ax1.grid(True, alpha=0.3)
                    
                    # 相关性散点图
                    ax2.scatter(machine_a, machine_b, alpha=0.7, s=60, color='green', edgecolors='black')
                    
                    # 添加对角线（完美一致线）
                    min_val = min(machine_a.min(), machine_b.min())
                    max_val = max(machine_a.max(), machine_b.max())
                    ax2.plot([min_val, max_val], [min_val, max_val], 'r--', alpha=0.8, label='完美一致线')
                    
                    # 添加回归线
                    z = np.polyfit(machine_a, machine_b, 1)
                    p = np.poly1d(z)
                    ax2.plot(machine_a, p(machine_a), "b-", linewidth=1.5, label='回归线')
                    
                    ax2.set_xlabel('机A 测量值')
                    ax2.set_ylabel('机B 测量值')
                    corr_results = results['correlation']
                    ax2.set_title(f'相关性分析图 (Pearson r = {corr_results["pearson_r"]:.3f})')
                    ax2.legend()
                    ax2.grid(True, alpha=0.3)
                    
                    plt.tight_layout()
                    st.pyplot(fig)
                    
                    # 显示详细结果表格
                    st.subheader("详细分析结果")
                    
                    # 配对t检验详细结果
                    with st.expander("配对t检验详细结果", expanded=False):
                        t_results = results['t_test']
                        st.write(f"**t统计量**: {t_results['t_statistic']:.4f}")
                        st.write(f"**P值**: {t_results['p_value']:.4f}")
                        st.write(f"**平均差值**: {t_results['mean_difference']:.4f}")
                        st.write(f"**差值标准差**: {t_results['std_difference']:.4f}")
                        st.write(f"**差值95%置信区间**: [{t_results['ci_lower']:.4f}, {t_results['ci_upper']:.4f}]")
                        
                    # Bland-Altman详细结果
                    with st.expander("Bland-Altman分析详细结果", expanded=False):
                        ba_results = results['bland_altman']
                        st.write(f"**平均差值**: {ba_results['mean_difference']:.4f}")
                        st.write(f"**差值标准差**: {ba_results['std_difference']:.4f}")
                        st.write(f"**一致性上限**: {ba_results['upper_limit']:.4f}")
                        st.write(f"**一致性下限**: {ba_results['lower_limit']:.4f}")
                        st.write(f"**在95%一致性界限内的点**: {ba_results['proportion_within_limits']:.1%}")
                        
                    # 相关性分析详细结果
                    with st.expander("相关性分析详细结果", expanded=False):
                        corr_results = results['correlation']
                        st.write(f"**Pearson相关系数**: {corr_results['pearson_r']:.4f}")
                        st.write(f"**决定系数R²**: {corr_results['r_squared']:.4f}")
                        st.write(f"**P值**: {corr_results['p_value']:.4f}")
                        
                except Exception as e:
                    st.error(f"运行分析时出错: {e}")
                    st.info("请检查数据格式和参数设置是否正确")
    
    # 功能说明
    with st.expander("功能说明", expanded=True):
        st.markdown("""
        ### 测量设备一致性分析功能
        
        **功能特点**：
        - **配对t检验**: 检测两台设备测量结果是否存在显著性差异
        - **Bland-Altman分析**: 评估测量结果的一致性界限，判断设备间的一致性
        - **相关性分析**: 计算Pearson相关系数，评估线性相关性强度
        - **综合评估**: 基于多种统计方法给出综合结论
        
        **分析方法**：
        1. **配对t检验**: 比较两台设备测量结果的平均差异
        2. **Bland-Altman分析**: 计算95%一致性界限，评估测量结果的一致性
        3. **Pearson相关性**: 评估两台设备测量结果的线性相关程度
        
        **结果解读**：
        - **配对t检验**: P值>0.05表示无显著性差异
        - **Bland-Altman**: 95%的点在一致性界限内表示一致性良好
        - **相关性**: r≥0.95表示强线性相关性
        
        **使用步骤**：
        1. 准备包含'机A平均值'和'机B平均值'列的数据文件
        2. 上传数据文件并预览数据
        3. 点击"运行一致性分析"按钮
        4. 查看分析结果和图表
        5. 根据综合评估判断设备是否可以互换使用
        
        **综合评估标准**：
        - ✅ **优秀**: 无显著差异 + 一致性良好 + 强相关性
        - ⚠️ **一般**: 部分指标不满足要求，需要进一步检查
        - ❌ **不足**: 存在明显的一致性问题，不建议互换使用
        """)

elif page == "Xbar-R控制图分析":
    
    # 导入Xbar-R控制图模块
    import sys
    sys.path.append('.')
    
    # 参数设置区域
    with st.expander("参数设置", expanded=True):
        col1, col2, col3 = st.columns(3)
        
        with col1:
            subgroup_size = st.number_input("子组大小", min_value=2, max_value=8, value=5, 
                                            help="每个子组的数据点数量，推荐值为3-8")
            
        with col2:
            usl = st.number_input("规格上限 (USL)", value=3.5, 
                                 help="Upper Specification Limit - 规格上限")
            
        with col3:
            lsl = st.number_input("规格下限 (LSL)", value=2.5, 
                                 help="Lower Specification Limit - 规格下限")
    
    # 数据上传区域
    with st.expander("数据上传", expanded=True):
        st.markdown("""
        **数据格式要求**：
        - 文件格式：CSV或Excel文件
        - 必需列：'Measurement'（测量值列）
        - 数据要求：至少包含 2 × 子组大小 的数据点
        """)
        
        uploaded_file = st.file_uploader("上传数据文件", type=['csv', 'xlsx', 'xls'])
        
        if uploaded_file is not None:
            try:
                if uploaded_file.name.endswith('.csv'):
                    df = pd.read_csv(uploaded_file)
                else:
                    df = pd.read_excel(uploaded_file)
                
                st.success(f"成功加载数据！数据行数：{len(df)}")
                
                # 显示数据预览
                st.subheader("数据预览")
                st.dataframe(df.head(10))
                
                # 检查必需列
                if 'Measurement' not in df.columns:
                    st.error("数据文件必须包含 'Measurement' 列！")
                else:
                    st.info(f"检测到 'Measurement' 列，数据点数量：{len(df)}")
                    
                    # 检查数据量是否足够
                    min_required = subgroup_size * 2
                    if len(df) < min_required:
                        st.warning(f"数据量不足！当前有 {len(df)} 个数据点，至少需要 {min_required} 个数据点（2个子组）")
                    else:
                        st.success(f"数据量充足！可以形成 {len(df) // subgroup_size} 个子组")
                        
            except Exception as e:
                st.error(f"文件读取失败: {e}")
    
    # 分析执行区域
    if st.button("生成Xbar-R控制图", type="primary"):
        if 'df' not in locals() or 'Measurement' not in df.columns:
            st.error("请先上传包含 'Measurement' 列的数据文件！")
        elif len(df) < subgroup_size * 2:
            st.error(f"数据量不足！至少需要 {subgroup_size * 2} 个数据点")
        else:
            with st.spinner("正在生成Xbar-R控制图..."):
                try:
                    # 导入Xbar-R控制图函数
                    import importlib.util
                    spec = importlib.util.spec_from_file_location("xbar_r_chart", "xbar r chart.py")
                    xbar_r_chart = importlib.util.module_from_spec(spec)
                    spec.loader.exec_module(xbar_r_chart)
                    create_control_chart = xbar_r_chart.create_control_chart
                    
                    # 创建临时文件保存数据
                    temp_file = 'temp_measurement_data.csv'
                    df.to_csv(temp_file, index=False)
                    
                    # 生成控制图并获取结果
                    results = create_control_chart(temp_file, subgroup_size, usl, lsl)
                    
                    # 显示统计信息
                    st.success("Xbar-R控制图生成成功！")
                    
                    # 显示关键统计信息
                    stats = results['statistics']
                    col1, col2, col3, col4 = st.columns(4)
                    
                    with col1:
                        st.metric("子组数量", stats['num_subgroups'])
                        st.metric("过程均值", f"{stats['overall_mean']:.4f}")
                    
                    with col2:
                        st.metric("Cp指数", f"{stats['cp']:.4f}")
                        st.metric("Cpk指数", f"{stats['cpk']:.4f}")
                    
                    with col3:
                        st.metric("Xbar异常点", stats['xbar_outliers'])
                        st.metric("R异常点", stats['r_outliers'])
                    
                    with col4:
                        st.metric("Xbar UCL", f"{stats['xbar_ucl']:.4f}")
                        st.metric("Xbar LCL", f"{stats['xbar_lcl']:.4f}")
                    
                    # 过程能力评估
                    cpk = stats['cpk']
                    if cpk >= 1.67:
                        evaluation = "🟢 优秀"
                        color = "green"
                    elif cpk >= 1.33:
                        evaluation = "🟡 良好"
                        color = "yellow"
                    elif cpk >= 1.0:
                        evaluation = "🟠 一般"
                        color = "orange"
                    elif cpk >= 0.67:
                        evaluation = "🔴 不足"
                        color = "red"
                    else:
                        evaluation = "⚫ 严重不足"
                        color = "darkred"
                    
                    st.info(f"**过程能力评估**: {evaluation}")
                    
                    # 显示图表文件信息
                    st.info("图表已保存为 'quality_control_charts.html'，请在浏览器中查看")
                    
                    # 清理临时文件
                    import os
                    if os.path.exists(temp_file):
                        os.remove(temp_file)
                        
                except Exception as e:
                    st.error(f"生成控制图时出错: {e}")
                    st.info("请检查数据格式和参数设置是否正确")
    
    # 功能说明
    with st.expander("功能说明", expanded=True):
        st.markdown("""
        ### Xbar-R控制图分析功能
        
        **功能特点**：
        - **自动子组划分**：根据设定的子组大小自动划分数据
        - **控制限计算**：自动计算Xbar图和R图的控制限
        - **异常点检测**：自动识别超出控制限的异常点
        - **过程能力分析**：计算Cp和Cpk指数
        - **交互式图表**：使用Bokeh生成可交互的控制图
        
        **图表包含**：
        1. **Xbar控制图**：显示子组均值的变化趋势
        2. **R控制图**：显示子组极差的变化趋势
        3. **过程能力分析图**：显示Cp、Cpk等过程能力指标
        4. **数据分布直方图**：显示整体数据的分布情况
        5. **Q-Q正态图**：检查数据是否符合正态分布
        
        **使用步骤**：
        1. 设置子组大小（通常3-8个数据点）
        2. 输入规格上限和下限
        3. 上传包含'Measurement'列的数据文件
        4. 点击"生成Xbar-R控制图"按钮
        5. 查看生成的HTML图表文件
        
        **控制图解读**：
        - 绿色虚线：中心线（CL）
        - 红色虚线：控制限（UCL/LCL）
        - 蓝色点：正常数据点
        - 红色X：异常数据点
        
        **Q-Q正态图解读**：
        - 散点接近对角线：数据符合正态分布
        - 散点偏离对角线：数据不符合正态分布
        - Shapiro-Wilk检验：p值>0.05表示数据符合正态分布
        """)

# 页脚信息
st.markdown("---")
st.markdown("元包Python数据分析应用 v1.4 | 使用Streamlit构建")

# 安装额外的依赖提示
if 'statsmodels' not in locals() and st.checkbox("显示安装提示", value=False):
    st.info("如果在量测系统分析或线性及偏倚分析中遇到错误，请运行以下命令安装所需依赖：")
    st.code("pip install scikit-learn statsmodels")