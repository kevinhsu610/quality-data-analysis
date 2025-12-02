import streamlit as st
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import scipy.stats as stats
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score
import io
import base64
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

# 设置中文字体显示
plt.rcParams['font.sans-serif'] = ['SimHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

class MSA_LinearityBias:
    def __init__(self, alpha=0.05):
        self.alpha = alpha
        self.results = {}
        
    def analyze(self, reference_values, measurements):
        # 数据预处理
        self.reference = np.array(reference_values)
        self.measurements = np.array(measurements)
        
        if len(self.reference) != len(self.measurements):
            raise ValueError("参考值和测量值长度必须一致")
        
        # 计算偏倚
        biases = self.measurements - self.reference
        
        # 计算总体偏倚平均值
        overall_bias_mean = np.mean(biases)
        
        # 计算总体偏倚的置信区间
        n = len(biases)
        bias_std = np.std(biases, ddof=1)
        t_value = stats.t.ppf(1 - self.alpha/2, n-1)
        bias_se = bias_std / np.sqrt(n)
        bias_ci_lower = overall_bias_mean - t_value * bias_se
        bias_ci_upper = overall_bias_mean + t_value * bias_se
        
        # 线性回归分析
        X = self.reference.reshape(-1, 1)
        y = biases
        
        model = LinearRegression()
        model.fit(X, y)
        y_pred = model.predict(X)
        r2 = r2_score(y, y_pred)
        
        # 统计检验
        slope, intercept, r_value, p_value_slope, std_err = stats.linregress(
            self.reference, biases
        )
        
        # 斜率检验
        slope_significant = p_value_slope < self.alpha
        
        # 截距检验
        se_intercept = std_err * np.sqrt(1/n + np.mean(self.reference)**2 / 
                                       np.sum((self.reference - np.mean(self.reference))**2))
        t_intercept = intercept / se_intercept
        p_value_intercept = 2 * (1 - stats.t.cdf(np.abs(t_intercept), n-2))
        intercept_significant = p_value_intercept < self.alpha
        
        # 自动判定
        judgment = self._auto_judgment(slope, intercept, slope_significant, 
                                     intercept_significant, r2)
        
        # 存储结果
        self.results = {
            'slope': slope,
            'intercept': intercept,
            'r_squared': r2,
            'p_value_slope': p_value_slope,
            'p_value_intercept': p_value_intercept,
            'slope_significant': slope_significant,
            'intercept_significant': intercept_significant,
            'judgment': judgment,
            'biases': biases,
            'reference_values': self.reference,
            'measurements': self.measurements,
            'overall_bias_mean': overall_bias_mean,
            'bias_confidence_interval': (bias_ci_lower, bias_ci_upper),
            'bias_std': bias_std,
            'n': n
        }
        
        return self.results
    
    def _auto_judgment(self, slope, intercept, slope_sig, intercept_sig, r2):
        SLOPE_THRESHOLD = 0.05
        INTERCEPT_THRESHOLD = 0.1
        R2_THRESHOLD = 0.8
        
        measurement_range = np.max(self.reference) - np.min(self.reference)
        
        judgments = []
        
        # 线性判定
        if slope_sig and abs(slope) > SLOPE_THRESHOLD:
            judgments.append("线性不可接受：斜率显著不为零且超出阈值")
        elif slope_sig:
            judgments.append("线性警告：斜率显著不为零但在可接受范围内")
        else:
            judgments.append("线性可接受：斜率不显著")
        
        # 偏倚判定
        relative_intercept = abs(intercept) / measurement_range if measurement_range > 0 else abs(intercept)
        if intercept_sig and relative_intercept > INTERCEPT_THRESHOLD:
            judgments.append("偏倚不可接受：存在显著偏倚且超出阈值")
        elif intercept_sig:
            judgments.append("偏倚警告：存在显著偏倚但在可接受范围内")
        else:
            judgments.append("偏倚可接受：无显著偏倚")
        
        # 拟合优度判定
        if r2 < R2_THRESHOLD:
            judgments.append(f"拟合优度不足：R^2 = {r2:.3f} < {R2_THRESHOLD}")
        else:
            judgments.append(f"拟合优度可接受：R^2 = {r2:.3f}")
        
        # 总体判定
        if ("不可接受" in " ".join(judgments)) or r2 < R2_THRESHOLD:
            overall = "测量系统不可接受"
        elif "警告" in " ".join(judgments):
            overall = "测量系统需要关注"
        else:
            overall = "测量系统可接受"
        
        judgments.insert(0, f"总体判定：{overall}")
        
        return judgments
    
    def plot_analysis(self):
        if not self.results:
            raise ValueError("请先执行analyze方法")
        
        fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(12, 10))
        
        # 1. 偏倚散点图
        ax1.scatter(self.reference, self.results['biases'], alpha=0.7, label='偏倚值')
        overall_bias = self.results['overall_bias_mean']
        ax1.axhline(y=overall_bias, color='g', linestyle='-', 
                   label=f'总体偏倚平均值: {overall_bias:.4f}')
        
        bias_ci_lower, bias_ci_upper = self.results['bias_confidence_interval']
        ax1.axhline(y=bias_ci_lower, color='g', linestyle='--', alpha=0.7,
                   label=f'95%置信区间: [{bias_ci_lower:.4f}, {bias_ci_upper:.4f}]')
        ax1.axhline(y=bias_ci_upper, color='g', linestyle='--', alpha=0.7)
        
        ax1.fill_between(ax1.get_xlim(), bias_ci_lower, bias_ci_upper, 
                        color='green', alpha=0.1)
        
        ax1.axhline(y=0, color='r', linestyle='--', alpha=0.5, label='零偏倚线')
        ax1.set_xlabel('参考值')
        ax1.set_ylabel('偏倚')
        ax1.set_title('偏倚分析（带95%置信区间）')
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        
        # 2. 线性回归图
        x_range = np.linspace(min(self.reference), max(self.reference), 100)
        y_pred = self.results['slope'] * x_range + self.results['intercept']
        
        ax2.scatter(self.reference, self.results['biases'], alpha=0.7)
        ax2.plot(x_range, y_pred, 'r-', 
                label=f'y = {self.results["slope"]:.4f}x + {self.results["intercept"]:.4f}')
        ax2.axhline(y=0, color='r', linestyle='--', alpha=0.5)
        ax2.set_xlabel('参考值')
        ax2.set_ylabel('偏倚')
        ax2.set_title('线性回归分析')
        ax2.legend()
        ax2.grid(True, alpha=0.3)
        
        # 3. 残差图
        residuals = self.results['biases'] - (self.results['slope'] * self.reference + self.results['intercept'])
        ax3.scatter(self.reference, residuals, alpha=0.7)
        ax3.axhline(y=0, color='r', linestyle='--', alpha=0.5)
        ax3.set_xlabel('参考值')
        ax3.set_ylabel('残差')
        ax3.set_title('残差分析')
        ax3.grid(True, alpha=0.3)
        
        # 4. 判定结果文本
        ax4.axis('off')
        judgment_text = "\n".join(self.results['judgment'])
        
        bias_info = f"""
偏倚统计信息:
- 总体偏倚平均值: {self.results['overall_bias_mean']:.6f}
- 偏倚标准差: {self.results['bias_std']:.6f}
- 95%置信区间: [{bias_ci_lower:.6f}, {bias_ci_upper:.6f}]
- 置信区间宽度: {bias_ci_upper - bias_ci_lower:.6f}

判定结果:
"""
        full_text = bias_info + judgment_text
        
        ax4.text(0.05, 0.95, full_text, transform=ax4.transAxes, 
                fontsize=10, verticalalignment='top', 
                bbox=dict(boxstyle="round,pad=0.3", facecolor="lightgray", alpha=0.5))
        ax4.set_title('统计分析结果')
        
        plt.tight_layout()
        return fig
    
    def generate_report(self):
        if not self.results:
            raise ValueError("请先执行analyze方法")
        
        bias_ci_lower, bias_ci_upper = self.results['bias_confidence_interval']
        
        report = f"""
量测系统分析 - 线性与偏倚分析报告
====================================

基本统计信息:
- 样本数量: {len(self.reference)}
- 参考值范围: {np.min(self.reference):.4f} ~ {np.max(self.reference):.4f}
- 测量值范围: {np.min(self.measurements):.4f} ~ {np.max(self.measurements):.4f}

偏倚分析:
- 总体偏倚平均值: {self.results['overall_bias_mean']:.6f}
- 偏倚标准差: {self.results['bias_std']:.6f}
- 95%置信区间: [{bias_ci_lower:.6f}, {bias_ci_upper:.6f}]
- 置信区间宽度: {bias_ci_upper - bias_ci_lower:.6f}

回归分析结果:
- 回归方程: y = {self.results['slope']:.6f}x + {self.results['intercept']:.6f}
- 决定系数(R^2): {self.results['r_squared']:.4f}
- 斜率p值: {self.results['p_value_slope']:.6f}
- 截距p值: {self.results['p_value_intercept']:.6f}

显著性检验(α={self.alpha}):
- 斜率显著性: {'显著' if self.results['slope_significant'] else '不显著'}
- 截距显著性: {'显著' if self.results['intercept_significant'] else '不显著'}

判定结果:
"""
        
        for judgment in self.results['judgment']:
            report += f"- {judgment}\n"
        
        report += f"""

偏倚解释:
- 总体偏倚平均值 {self.results['overall_bias_mean']:.6f} 表示测量系统平均偏离参考值的程度
- 如果95%置信区间包含0，说明偏倚在统计上不显著
- 当前置信区间 [{bias_ci_lower:.6f}, {bias_ci_upper:.6f}] {'包含' if bias_ci_lower <= 0 <= bias_ci_upper else '不包含'} 0
"""
        
        return report

# 生成示例数据
def generate_sample_data():
    np.random.seed(42)
    
    # 生成参考值(覆盖整个测量范围)
    reference_levels = np.linspace(10, 100, 5)
    n_repeats = 10
    
    reference_values = np.repeat(reference_levels, n_repeats)
    
    # 生成测量值
    true_slope = 1.05
    true_intercept = 2.0
    measurement_noise = 1.0
    
    measurements = []
    for ref in reference_values:
        measured = ref * true_slope + true_intercept + np.random.normal(0, measurement_noise)
        measurements.append(measured)
    
    df = pd.DataFrame({
        '参考值': reference_values,
        '测量值': measurements
    })
    
    return df

# 主应用
def main():
    st.set_page_config(
        page_title="MSA线性与偏倚分析系统",
        page_icon="📊",
        layout="wide",
        initial_sidebar_state="expanded"
    )
    
    st.title("📊 量测系统分析 - 线性与偏倚分析")
    st.markdown("---")
    
    # 侧边栏 - 基本信息和数据输入
    with st.sidebar:
        st.header("分析设置")
        
        # 基本信息输入
        st.subheader("基本信息")
        analysis_name = st.text_input("分析名称", "MSA线性与偏倚分析")
        analyst = st.text_input("分析人员", "张三")
        analysis_date = st.date_input("分析日期")
        alpha = st.slider("显著性水平(α)", 0.01, 0.10, 0.05, 0.01)
        
        st.subheader("数据输入")
        data_source = st.radio("数据来源", 
                              ["示例数据", "上传数据文件", "手动输入"])
        
        # 示例数据
        if data_source == "示例数据":
            if st.button("生成示例数据"):
                sample_df = generate_sample_data()
                st.session_state.df = sample_df
                st.success("示例数据已生成!")
        
        # 文件上传
        elif data_source == "上传数据文件":
            uploaded_file = st.file_uploader("上传数据文件", 
                                           type=['csv', 'xlsx', 'xls'])
            if uploaded_file is not None:
                try:
                    if uploaded_file.name.endswith('.csv'):
                        df = pd.read_csv(uploaded_file)
                    else:
                        df = pd.read_excel(uploaded_file)
                    st.session_state.df = df
                    st.success("数据上传成功!")
                except Exception as e:
                    st.error(f"文件读取错误: {e}")
        
        # 手动输入
        else:
            st.info("请在主界面手动输入数据")
    
    # 主界面
    col1, col2 = st.columns([1, 1])
    
    with col1:
        st.header("数据输入")
        
        # 手动数据输入
        if data_source == "手动输入":
            st.subheader("手动输入数据")
            num_points = st.number_input("数据点数", min_value=3, max_value=1000, value=10)
            
            data_input = []
            for i in range(num_points):
                col1, col2 = st.columns(2)
                with col1:
                    ref = st.number_input(f"参考值 {i+1}", value=float(i+1)*10, key=f"ref_{i}")
                with col2:
                    meas = st.number_input(f"测量值 {i+1}", value=float(i+1)*10.5, key=f"meas_{i}")
                data_input.append((ref, meas))
            
            if st.button("确认数据"):
                df = pd.DataFrame(data_input, columns=['参考值', '测量值'])
                st.session_state.df = df
                st.success("数据已确认!")
        
        # 数据显示和编辑
        if 'df' in st.session_state:
            st.subheader("数据预览")
            st.dataframe(st.session_state.df, use_container_width=True)
            
            # 数据统计
            st.subheader("数据统计")
            col1, col2, col3 = st.columns(3)
            with col1:
                st.metric("数据点数", len(st.session_state.df))
            with col2:
                st.metric("参考值范围", 
                         f"{st.session_state.df['参考值'].min():.2f} - {st.session_state.df['参考值'].max():.2f}")
            with col3:
                st.metric("测量值范围", 
                         f"{st.session_state.df['测量值'].min():.2f} - {st.session_state.df['测量值'].max():.2f}")
    
    with col2:
        st.header("分析执行")
        
        if 'df' in st.session_state:
            if st.button("执行分析", type="primary"):
                with st.spinner("分析中..."):
                    try:
                        # 执行分析
                        msa = MSA_LinearityBias(alpha=alpha)
                        results = msa.analyze(
                            st.session_state.df['参考值'].values,
                            st.session_state.df['测量值'].values
                        )
                        
                        # 保存结果到session state
                        st.session_state.results = results
                        st.session_state.msa = msa
                        
                        st.success("分析完成!")
                    except Exception as e:
                        st.error(f"分析错误: {e}")
        
        # 结果显示
        if 'results' in st.session_state:
            st.subheader("分析结果")
            
            # 关键指标
            col1, col2, col3, col4 = st.columns(4)
            with col1:
                st.metric("总体偏倚", f"{st.session_state.results['overall_bias_mean']:.4f}")
            with col2:
                st.metric("线性斜率", f"{st.session_state.results['slope']:.4f}")
            with col3:
                st.metric("R^2", f"{st.session_state.results['r_squared']:.4f}")
            with col4:
                status_color = {"测量系统可接受": "🟢", "测量系统需要关注": "🟡", "测量系统不可接受": "🔴"}
                status_text = st.session_state.results['judgment'][0].replace("总体判定：", "")
                st.metric("系统状态", status_text)
            
            # 判定结果
            st.subheader("详细判定")
            for judgment in st.session_state.results['judgment']:
                if "总体判定" in judgment:
                    st.info(judgment)
                elif "不可接受" in judgment:
                    st.error(judgment)
                elif "警告" in judgment:
                    st.warning(judgment)
                else:
                    st.success(judgment)
    
    # 图表和报告区域
    if 'results' in st.session_state:
        st.markdown("---")
        st.header("分析图表")
        
        # 显示图表
        fig = st.session_state.msa.plot_analysis()
        st.pyplot(fig)
        
        # 详细报告
        st.header("详细分析报告")
        report = st.session_state.msa.generate_report()
        st.text_area("分析报告", report, height=300)
        
        # 导出功能
        st.header("导出结果")
        col1, col2, col3 = st.columns(3)
        
        with col1:
            # 导出数据
            csv = st.session_state.df.to_csv(index=False)
            st.download_button(
                label="导出数据(CSV)",
                data=csv,
                file_name=f"msa_data_{analysis_date}.csv",
                mime="text/csv"
            )
        
        with col2:
            # 导出图表
            if st.button("导出图表"):
                buf = io.BytesIO()
                fig.savefig(buf, format="png", dpi=300, bbox_inches="tight")
                buf.seek(0)
                
                st.download_button(
                    label="下载图表(PNG)",
                    data=buf,
                    file_name=f"msa_charts_{analysis_date}.png",
                    mime="image/png"
                )
        
        with col3:
            # 导出报告
            if st.button("生成报告"):
                # 创建HTML报告
                html_report = f"""
                <html>
                <head>
                    <title>MSA分析报告 - {analysis_name}</title>
                    <style>
                        body {{ font-family: Arial, sans-serif; margin: 40px; }}
                        .header {{ text-align: center; border-bottom: 2px solid #333; padding-bottom: 20px; }}
                        .section {{ margin: 30px 0; }}
                        .judgment {{ padding: 10px; margin: 5px 0; border-radius: 5px; }}
                        .acceptable {{ background-color: #d4edda; }}
                        .warning {{ background-color: #fff3cd; }}
                        .unacceptable {{ background-color: #f8d7da; }}
                    </style>
                </head>
                <body>
                    <div class="header">
                        <h1>量测系统分析报告 - {analysis_name}</h1>
                        <p>分析人员: {analyst} | 分析日期: {analysis_date} | 显著性水平: α={alpha}</p>
                    </div>
                    
                    <div class="section">
                        <h2>分析结果</h2>
                        <p>{report.replace(chr(10), '<br>')}</p>
                    </div>
                    
                    <div class="section">
                        <h2>数据摘要</h2>
                        {st.session_state.df.describe().to_html()}
                    </div>
                </body>
                </html>
                """
                
                st.download_button(
                    label="下载报告(HTML)",
                    data=html_report,
                    file_name=f"msa_report_{analysis_date}.html",
                    mime="text/html"
                )
        
        # 打印功能
        st.markdown("---")
        st.header("打印报告")
        if st.button("🖨️ 打印友好视图"):
            # 使用JavaScript打开打印对话框
            print_js = """
            <script>
            window.print();
            </script>
            """
            st.components.v1.html(print_js, height=0)

# 运行应用
if __name__ == "__main__":
    main()