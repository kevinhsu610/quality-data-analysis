import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pyDOE2 import *
import io
from datetime import datetime
import base64

def show_doe_ui():
    """
    显示DOE实验设计工具的交互界面，支持因子名称自定义、水准值输入、数据导入导出等功能
    """
    # 初始化会话状态
    if 'factor_names' not in st.session_state:
        st.session_state['factor_names'] = []
    if 'factor_levels' not in st.session_state:
        st.session_state['factor_levels'] = []
    if 'design_matrix' not in st.session_state:
        st.session_state['design_matrix'] = None
    if 'experiment_data' not in st.session_state:
        st.session_state['experiment_data'] = None
    if 'experiment_info' not in st.session_state:
        st.session_state['experiment_info'] = {
            'title': '',
            'description': '',
            'creator': '',
            'date': datetime.now().strftime('%Y-%m-%d')
        }
    
    # 侧边栏 - 设计参数
    with st.sidebar:
        st.header("📋 实验设计参数")
        
        design_type = st.radio(
            "选择实验设计类型:",
            ["全因子设计 (Factorial)", 
             "部分因子设计 (Fractional)", 
             "Plackett-Burman (PB)", 
             "中心复合设计 (CCD)", 
             "Box-Behnken (BB)"],
            key="doe_design_type"
        )
        
        n_factors = st.slider("因子数量:", min_value=2, max_value=10, value=3, key="doe_n_factors")
        
        # 动态调整因子名称列表
        if len(st.session_state['factor_names']) != n_factors:
            if len(st.session_state['factor_names']) > n_factors:
                st.session_state['factor_names'] = st.session_state['factor_names'][:n_factors]
                st.session_state['factor_levels'] = st.session_state['factor_levels'][:n_factors]
            else:
                for i in range(len(st.session_state['factor_names']), n_factors):
                    st.session_state['factor_names'].append(f"因子{i+1}")
                    st.session_state['factor_levels'].append([-1, 1])
        
        # 因子水平数选择
        n_levels = st.selectbox("因子水平数:", [2, 3], index=0, key="doe_n_levels")
        
        # 中心点数量
        center_points = st.number_input("中心点数量 (仅CCD):", min_value=0, max_value=20, value=5, key="doe_center_points")
        
        # 因子名称和水平值输入
        st.header("🔧 因子配置")
        for i in range(n_factors):
            with st.expander(f"因子 {i+1}"):
                factor_name = st.text_input(f"因子 {i+1} 名称:", 
                                           value=st.session_state['factor_names'][i], 
                                           key=f"factor_name_{i}")
                st.session_state['factor_names'][i] = factor_name
                
                # 根据水平数设置水准值
                if n_levels == 2:
                    level1 = st.number_input(f"{factor_name} - 低水平值:", 
                                           value=float(st.session_state['factor_levels'][i][0]) if len(st.session_state['factor_levels'][i]) > 0 else -1.0,
                                           key=f"factor_level1_{i}")
                    level2 = st.number_input(f"{factor_name} - 高水平值:", 
                                           value=float(st.session_state['factor_levels'][i][1]) if len(st.session_state['factor_levels'][i]) > 1 else 1.0,
                                           key=f"factor_level2_{i}")
                    st.session_state['factor_levels'][i] = [level1, level2]
                else:  # 3水平
                    level1 = st.number_input(f"{factor_name} - 低水平值:", 
                                           value=float(st.session_state['factor_levels'][i][0]) if len(st.session_state['factor_levels'][i]) > 0 else -1.0,
                                           key=f"factor_level1_{i}")
                    level2 = st.number_input(f"{factor_name} - 中水平值:", 
                                           value=float(st.session_state['factor_levels'][i][1]) if len(st.session_state['factor_levels'][i]) > 1 else 0.0,
                                           key=f"factor_level2_{i}")
                    level3 = st.number_input(f"{factor_name} - 高水平值:", 
                                           value=float(st.session_state['factor_levels'][i][2]) if len(st.session_state['factor_levels'][i]) > 2 else 1.0,
                                           key=f"factor_level3_{i}")
                    st.session_state['factor_levels'][i] = [level1, level2, level3]
        
        # 实验基本信息
        st.header("📝 实验基本信息")
        st.session_state['experiment_info']['title'] = st.text_input("实验标题:", 
                                                                  value=st.session_state['experiment_info']['title'],
                                                                  key="exp_title")
        st.session_state['experiment_info']['description'] = st.text_area("实验描述:", 
                                                                      value=st.session_state['experiment_info']['description'],
                                                                      key="exp_desc")
        st.session_state['experiment_info']['creator'] = st.text_input("创建者:", 
                                                                    value=st.session_state['experiment_info']['creator'],
                                                                    key="exp_creator")
        st.session_state['experiment_info']['date'] = st.date_input("实验日期:", 
                                                                 datetime.strptime(st.session_state['experiment_info']['date'], '%Y-%m-%d'),
                                                                 key="exp_date").strftime('%Y-%m-%d')

    # 主界面 - 调整为三列布局
    col1, col2, col3 = st.columns([3, 2, 2])

    with col1:
        st.header("🧪 实验设计矩阵")
        
        # 生成实验设计矩阵
        if st.button("🎲 生成实验设计", key="doe_generate_button"):
            st.info("正在生成实验设计矩阵...")
            
            try:
                if design_type == "全因子设计 (Factorial)":
                    if n_levels == 2:
                        design_matrix = ff2n(n_factors)
                    else:
                        levels = [3] * n_factors
                        design_matrix = fullfact(levels)
                        design_matrix = design_matrix - 1  # 转为 -1, 0, 1

                elif design_type == "部分因子设计 (Fractional)":
                    if n_levels == 2:
                        # 简化：生成 2^(n-1) 设计
                        if n_factors <= 4:
                            try:
                                run_str = f"2^{n_factors-1}"
                                design_matrix = fracfact(run_str)
                            except:
                                design_matrix = ff2n(n_factors)[:, :2**(n_factors-1)]
                        else:
                            st.warning("部分因子设计目前主要支持 2-4 个因子")
                            design_matrix = ff2n(n_factors)[:, :4]
                    else:
                        st.warning("部分因子设计目前主要支持 2 水平")

                elif design_type == "Plackett-Burman (PB)":
                    design_matrix = pbdesign(n_factors)

                elif design_type == "中心复合设计 (CCD)":
                    if n_levels == 2:
                        # 简化实现：因子设计 + 轴向点 + 中心点
                        factorial_part = bbdesign(n_factors, center=0)
                        axial_part = []
                        if n_factors > 0:
                            axial_points = np.zeros((n_factors * 2, n_factors))
                            for i in range(n_factors):
                                temp = np.zeros(n_factors)
                                temp[i] = 1
                                axial_points[2*i, :] = temp * 1.682
                                axial_points[2*i+1, :] = temp * -1.682
                            axial_part = axial_points
                        center_part = np.zeros((center_points, n_factors))
                        design_matrix = np.vstack([factorial_part, axial_part, center_part]) if n_factors > 0 else center_part
                    else:
                        st.warning("CCD 设计目前主要支持 2 水平")

                elif design_type == "Box-Behnken (BB)":
                    if n_factors <= 15:
                        design_matrix = bbdesign(n_factors, center=0)
                    else:
                        st.warning(f"Box-Behnken 设计最多支持 15 个因子，您选择了 {n_factors} 个")

                if design_matrix is not None:
                    # 保存到会话状态
                    st.session_state['design_matrix'] = design_matrix
                    
                    # 创建带因子名称的DataFrame
                    df_design = pd.DataFrame(design_matrix, columns=st.session_state['factor_names'])
                    # 添加实验序号列
                    df_design.insert(0, '实验序号', range(1, len(df_design) + 1))
                    # 添加响应值列（空）
                    df_design['响应值'] = ''
                    
                    st.success(f"✅ 已生成 {design_matrix.shape[0]} 次实验，{design_matrix.shape[1]} 个因子")
                    st.dataframe(df_design, use_container_width=True)
                    
                    # 导出设计矩阵
                    csv = df_design.to_csv(index=False)
                    b64 = base64.b64encode(csv.encode('utf-8')).decode()
                    href = f'<a href="data:file/csv;base64,{b64}" download="doe_design_{datetime.now().strftime("%Y%m%d_%H%M%S")}.csv">下载实验设计矩阵</a>'
                    st.markdown(href, unsafe_allow_html=True)
                else:
                    st.error("❌ 未能生成设计矩阵，请检查参数")

            except Exception as e:
                st.error(f"生成设计时出错: {str(e)}")
        
        # 显示已生成的设计矩阵
        if st.session_state['design_matrix'] is not None:
            df_design = pd.DataFrame(st.session_state['design_matrix'], columns=st.session_state['factor_names'])
            df_design.insert(0, '实验序号', range(1, len(df_design) + 1))
            df_design['响应值'] = ''
            
            # 如果已有实验数据，填充响应值
            if st.session_state['experiment_data'] is not None:
                if '响应值' in st.session_state['experiment_data'].columns and len(st.session_state['experiment_data']) == len(df_design):
                    df_design['响应值'] = st.session_state['experiment_data']['响应值'].values
            
            # 提供编辑响应值的功能
            edited_df = st.data_editor(df_design, use_container_width=True, key="design_editor")
            st.session_state['experiment_data'] = edited_df
        
        # 显示实验基本信息
        if st.session_state['experiment_info']['title']:
            st.subheader("📋 实验信息")
            st.write(f"**标题:** {st.session_state['experiment_info']['title']}")
            if st.session_state['experiment_info']['description']:
                st.write(f"**描述:** {st.session_state['experiment_info']['description']}")
            st.write(f"**创建者:** {st.session_state['experiment_info']['creator']}")
            st.write(f"**日期:** {st.session_state['experiment_info']['date']}")
            st.write(f"**设计类型:** {design_type}")
            st.write(f"**因子数量:** {n_factors}")
            st.write(f"**水平数:** {n_levels}")

    with col2:
        st.header("📊 数据管理")
        
        # 上传实验数据
        uploaded_file = st.file_uploader("📁 上传实验数据 (CSV)", type=["csv"], key="doe_file_uploader")
        
        if uploaded_file is not None:
            try:
                df = pd.read_csv(uploaded_file)
                st.success(f"✅ 已加载数据，共 {len(df)} 行，{len(df.columns)} 列")
                st.dataframe(df, use_container_width=True)
                st.session_state['experiment_data'] = df
            except Exception as e:
                st.error(f"读取数据出错: {str(e)}")
        
        # 导出实验数据
        if st.session_state['experiment_data'] is not None:
            st.subheader("📥 导出数据")
            csv = st.session_state['experiment_data'].to_csv(index=False)
            b64 = base64.b64encode(csv.encode('utf-8')).decode()
            href = f'<a href="data:file/csv;base64,{b64}" download="doe_experiment_{datetime.now().strftime("%Y%m%d_%H%M%S")}.csv">下载实验数据</a>'
            st.markdown(href, unsafe_allow_html=True)
        
        # 示例数据
        st.subheader("📑 示例数据")
        if st.button("📊 生成示例数据", key="generate_sample_data"):
            if st.session_state['design_matrix'] is not None:
                # 创建示例数据
                sample_data = pd.DataFrame(st.session_state['design_matrix'], columns=st.session_state['factor_names'])
                sample_data.insert(0, '实验序号', range(1, len(sample_data) + 1))
                
                # 生成模拟响应值（简单线性模型）
                np.random.seed(42)
                coefficients = np.random.rand(n_factors)
                response = np.dot(sample_data[st.session_state['factor_names']].values, coefficients) + np.random.normal(0, 0.5, len(sample_data))
                sample_data['响应值'] = response
                
                st.session_state['experiment_data'] = sample_data
                st.success("✅ 已生成示例数据")
                st.dataframe(sample_data, use_container_width=True)
            else:
                st.warning("请先生成实验设计矩阵")
        
        # 打印功能
        st.subheader("🖨️ 打印功能")
        if st.button("打印实验报告", key="print_report"):
            st.write("正在准备打印报告...")
            # 这里可以添加更复杂的打印逻辑，目前只是提示
            st.info("请使用浏览器的打印功能 (Ctrl+P) 来打印此页面")

    with col3:
        st.header("📈 PyDOE2 图示")
        
        # 只有当有设计矩阵和实验数据时才显示图表
        if st.session_state['design_matrix'] is not None and st.session_state['experiment_data'] is not None and '响应值' in st.session_state['experiment_data'].columns:
            response_data = st.session_state['experiment_data']['响应值']
            
            # 检查响应值是否为数字
            if pd.api.types.is_numeric_dtype(response_data):
                # 1. 主效应图
                st.subheader("主效应图")
                fig, axes = plt.subplots(nrows=1, ncols=min(2, n_factors), figsize=(10, 4))
                if n_factors == 1:
                    axes = [axes]
                
                for i, (ax, factor_name) in enumerate(zip(axes, st.session_state['factor_names'])):
                    factor_data = st.session_state['experiment_data'][factor_name]
                    unique_levels = sorted(factor_data.unique())
                    means = []
                    for level in unique_levels:
                        means.append(response_data[factor_data == level].mean())
                    
                    ax.plot(unique_levels, means, 'o-', linewidth=2)
                    ax.set_title(factor_name)
                    ax.set_xlabel('水平值')
                    ax.set_ylabel('响应值均值')
                    ax.grid(True, linestyle='--', alpha=0.7)
                
                plt.tight_layout()
                st.pyplot(fig)
                
                # 2. 交互效应图（仅当有至少2个因子时）
                if n_factors >= 2:
                    st.subheader("交互效应图")
                    factor1 = st.selectbox("选择因子1:", st.session_state['factor_names'], index=0, key="int_factor1")
                    factor2 = st.selectbox("选择因子2:", st.session_state['factor_names'], index=1, key="int_factor2")
                    
                    if factor1 != factor2:
                        fig, ax = plt.subplots(figsize=(8, 6))
                        factor1_levels = sorted(st.session_state['experiment_data'][factor1].unique())
                        factor2_levels = sorted(st.session_state['experiment_data'][factor2].unique())
                        
                        for f1_level in factor1_levels:
                            subset = st.session_state['experiment_data'][st.session_state['experiment_data'][factor1] == f1_level]
                            means = []
                            for f2_level in factor2_levels:
                                means.append(subset[subset[factor2] == f2_level]['响应值'].mean())
                            ax.plot(factor2_levels, means, 'o-', label=f"{factor1}={f1_level}")
                        
                        ax.set_title(f"{factor1} 与 {factor2} 的交互效应")
                        ax.set_xlabel(factor2)
                        ax.set_ylabel('响应值均值')
                        ax.legend()
                        ax.grid(True, linestyle='--', alpha=0.7)
                        plt.tight_layout()
                        st.pyplot(fig)
                
                # 3. 残差图
                st.subheader("残差图")
                fig, ax = plt.subplots(figsize=(8, 6))
                # 简单线性回归计算预测值
                X = st.session_state['design_matrix']
                y = response_data.values
                from sklearn.linear_model import LinearRegression
                model = LinearRegression().fit(X, y)
                y_pred = model.predict(X)
                residuals = y - y_pred
                
                ax.scatter(y_pred, residuals)
                ax.axhline(y=0, color='r', linestyle='--')
                ax.set_xlabel('预测值')
                ax.set_ylabel('残差')
                ax.set_title('残差 vs 预测值')
                ax.grid(True, linestyle='--', alpha=0.7)
                plt.tight_layout()
                st.pyplot(fig)
            else:
                st.warning("请确保响应值为数值类型")
        elif st.session_state['design_matrix'] is not None:
            st.info("请输入或上传响应值数据以生成图表")
        else:
            st.info("请先生成实验设计矩阵")
        
        # 使用说明
        st.subheader("ℹ️ 使用说明")
        with st.expander("查看使用说明"):
            st.info("""
            ### 📘 DOE实验设计工具使用说明：
            
            1. **设置实验参数**
               - 选择实验设计类型（全因子、部分因子、PB、CCD、Box-Behnken）
               - 设置因子数量和水平数
               - 自定义每个因子的名称和水准值
               - 填写实验基本信息
            
            2. **生成实验设计**
               - 点击"生成实验设计"按钮
               - 查看生成的实验矩阵
               - 可下载设计矩阵到本地
            
            3. **管理实验数据**
               - 直接在表格中输入响应值
               - 或上传包含响应值的CSV文件
               - 或生成示例数据进行测试
               - 可导出完整的实验数据
            
            4. **分析与可视化**
               - 查看主效应图和交互效应图
               - 分析残差图评估模型拟合情况
            
            5. **打印报告**
               - 点击"打印实验报告"按钮
               - 使用浏览器打印功能完成打印
            """)
    
    # 页脚信息
    st.markdown("---")
    st.caption("🚀 DOE工具基于 PyDOE2 + Streamlit 构建 | 支持中文显示 | 实验设计与数据分析一体化平台")

    st.markdown("---")
    st.caption("🚀 DOE工具基于 PyDOE2 + Streamlit 构建 | 无需 tkinter，纯 Web 界面")

# 当直接运行此文件时显示完整页面
if __name__ == "__main__":
    # 页面配置
    st.set_page_config(page_title="DOE 实验设计工具", layout="wide")
    st.title("🔬 DOE 实验设计分析工具")
    st.markdown("---")
    show_doe_ui()


def main():
    """
    提供一个简单的演示，展示如何使用DOE实验设计功能。
    """
    print("DOE 实验设计工具模块已加载")
    print("该模块包含以下实验设计功能:")
    print("1. 全因子设计 (Factorial)")
    print("2. 部分因子设计 (Fractional)")
    print("3. Plackett-Burman (PB)")
    print("4. 中心复合设计 (CCD)")
    print("5. Box-Behnken (BB)")
    print("\n使用方法:")
    print("- 作为模块导入: from doe_design_tool import *")
    print("- 在Streamlit应用中使用: 调用show_doe_ui()函数")
    print("- 或直接运行: streamlit run doe_design_tool.py")


if __name__ == "__main__":
    main()