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
import streamlit as st
warnings.filterwarnings('ignore')

# 设置中文字体显示
# 设置中文字体支持，增加更多备选字体以确保兼容性
plt.rcParams['font.sans-serif'] = ['SimHei', 'WenQuanYi Micro Hei', 'Heiti TC', 'Arial Unicode MS', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False
# 确保文本渲染使用正确的字体缓存
plt.rcParams['pdf.fonttype'] = 42
plt.rcParams['ps.fonttype'] = 42

class MSA_LinearityBias:
    def __init__(self, alpha=0.05):
        """
        初始化MSA线性与偏倚分析类
        
        参数:
        alpha: 显著性水平，默认0.05
        """
        self.alpha = alpha
        self.results = {}
        
    def analyze(self, reference_values, measurements, operator=None, part=None):
        """
        执行线性与偏倚分析
        
        参数:
        reference_values: 参考值数组
        measurements: 测量值数组或多维数组(支持一个参考值对应多个测量值)
        operator: 操作员信息(可选)
        part: 部件信息(可选)
        """
        # 数据预处理
        self.reference = np.array(reference_values)
        
        # 处理多测量值情况
        measurements_array = np.array(measurements)
        
        # 判断是否为多测量值情况
        if len(measurements_array.shape) == 1:
            # 单测量值情况
            self.measurements = measurements_array
            if len(self.reference) != len(self.measurements):
                raise ValueError("参考值和测量值长度必须一致")
            
            # 计算偏倚
            biases = self.measurements - self.reference
            
            # 为每个参考值计算单个测量值的统计
            measurement_means = self.measurements
            measurement_stds = np.zeros_like(self.reference)
        else:
            # 多测量值情况
            if len(self.reference) != measurements_array.shape[0]:
                raise ValueError("参考值数量必须与测量值组数一致")
            
            self.measurements = measurements_array
            
            # 计算每个参考值的测量均值和标准差
            measurement_means = np.mean(measurements_array, axis=1)
            measurement_stds = np.std(measurements_array, axis=1, ddof=1)
            
            # 使用均值计算偏倚
            biases = measurement_means - self.reference
            
            # 展开数据用于回归分析(每个测量值单独作为一个数据点)
            expanded_reference = np.repeat(self.reference, measurements_array.shape[1])
            expanded_measurements = measurements_array.flatten()
            expanded_biases = expanded_measurements - expanded_reference
            
            # 使用展开数据进行线性回归
            X_expanded = expanded_reference.reshape(-1, 1)
            y_expanded = expanded_biases
        
        # 线性回归分析
        if len(measurements_array.shape) == 1:
            # 单测量值情况
            X = self.reference.reshape(-1, 1)
            y = biases
        else:
            # 多测量值情况使用展开数据
            X = X_expanded
            y = y_expanded
        
        model = LinearRegression()
        model.fit(X, y)
        
        # 预测使用原始参考值
        X_pred = self.reference.reshape(-1, 1)
        y_pred = model.predict(X_pred)
        
        # 使用原始参考值和对应偏倚(均值)计算R²
        if len(measurements_array.shape) == 1:
            r2 = r2_score(biases, y_pred)
        else:
            # 对于多测量值，使用均值偏倚计算R²
            r2 = r2_score(biases, y_pred)
        
        # 统计检验
        if len(measurements_array.shape) == 1:
            slope, intercept, r_value, p_value_slope, std_err = stats.linregress(
                self.reference, biases
            )
        else:
            # 使用展开数据进行统计检验
            slope, intercept, r_value, p_value_slope, std_err = stats.linregress(
                expanded_reference, expanded_biases
            )
        
        # 计算置信区间
        n = len(X)
        t_critical = stats.t.ppf(1 - self.alpha/2, n-2)
        
        # 斜率检验
        slope_significant = p_value_slope < self.alpha
        
        # 截距检验(偏倚显著性)
        se_intercept = std_err * np.sqrt(1/n + np.mean(X)**2 / 
                                       np.sum((X.flatten() - np.mean(X))**2))
        t_intercept = intercept / se_intercept
        p_value_intercept = 2 * (1 - stats.t.cdf(np.abs(t_intercept), n-2))
        intercept_significant = p_value_intercept < self.alpha
        
        # 计算总体偏倚均值
        overall_bias_mean = np.mean(biases)
        
        # 计算偏倚的置信区间
        bias_std = np.std(biases, ddof=1)
        bias_se = bias_std / np.sqrt(len(biases))
        bias_confidence_interval = (
            overall_bias_mean - t_critical * bias_se,
            overall_bias_mean + t_critical * bias_se
        )
        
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
            'measurement_means': measurement_means,
            'measurement_stds': measurement_stds,
            'overall_bias_mean': overall_bias_mean,
            'bias_confidence_interval': bias_confidence_interval
        }
        
        return self.results
    
    def _auto_judgment(self, slope, intercept, slope_sig, intercept_sig, r2):
        """
        自动判定测量系统是否可接受
        """
        # 判定标准(可根据实际情况调整)
        SLOPE_THRESHOLD = 0.05  # 斜率阈值
        INTERCEPT_THRESHOLD = 0.1  # 截距阈值(相对于量程)
        R2_THRESHOLD = 0.8  # R²阈值
        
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
    
    def plot_analysis(self, figsize=(14, 10)):
        """
        绘制分析图表，优化排版和可读性，包含95%偏倚置信区间
        
        Returns:
            fig: matplotlib Figure对象
        """
        if not self.results:
            raise ValueError("请先执行analyze方法")
        
        # 创建新的figure对象，增大尺寸以提高可读性
        fig = plt.figure(figsize=figsize)
        gs = fig.add_gridspec(2, 2, hspace=0.3, wspace=0.25)  # 增加间距以改善布局
        ((ax1, ax2), (ax3, ax4)) = gs.subplots()
        
        # 计算95%置信区间
        n = len(self.reference)
        if 'rmse' in self.results:
            rmse = self.results['rmse']
        else:
            # 如果没有rmse，计算标准误差
            residuals = self.results['biases'] - (self.results['slope'] * self.reference + self.results['intercept'])
            rmse = np.sqrt(np.mean(residuals**2))
        
        # 95%置信区间的t值 (自由度 = n-2)
        t_value = 1.96  # 近似值，对于大样本
        if n > 2:
            from scipy.stats import t
            t_value = t.ppf(0.975, n-2)  # 975是因为双侧检验
        
        # 计算置信区间
        std_error = rmse / np.sqrt(n)
        margin = t_value * std_error
        
        # 设置全局字体大小
        title_fontsize = 14
        label_fontsize = 12
        tick_fontsize = 10
        legend_fontsize = 10
        
        # 1. 偏倚散点图（带置信区间）
        
        # 检查是否有多测量值数据
        if len(self.measurements.shape) > 1:
            # 多测量值情况：显示每个参考值的所有测量值
            for i, ref_value in enumerate(self.reference):
                # 对每个参考值，显示所有测量值的偏倚
                for meas_value in self.measurements[i]:
                    bias = meas_value - ref_value
                    ax1.scatter(ref_value, bias, alpha=0.6, s=60, 
                               edgecolor='k', facecolor='#1f77b4')
                
                # 显示均值偏倚和误差棒（表示测量标准差）
                mean_bias = self.results['biases'][i]
                meas_std = self.results['measurement_stds'][i]
                ax1.errorbar(ref_value, mean_bias, yerr=meas_std, fmt='D', 
                           ecolor='red', color='#ff7f0e', markersize=8, capsize=5, capthick=2)
        else:
            # 单测量值情况
            ax1.scatter(self.reference, self.results['biases'], alpha=0.8, s=80, 
                       edgecolor='k', facecolor='#1f77b4', label='偏倚')
        
        # 绘制每个偏倚值的95%置信区间
        if 'bias_confidence_interval' in self.results:
            # 对于多测量值，使用测量标准差作为误差
            if len(self.measurements.shape) > 1:
                for x, y, std in zip(self.reference, self.results['biases'], self.results['measurement_stds']):
                    ax1.errorbar(x, y, yerr=std, fmt='none', ecolor='gray', alpha=0.6, capsize=5, capthick=1.5)
            else:
                for x, y in zip(self.reference, self.results['biases']):
                    ax1.errorbar(x, y, yerr=margin, fmt='none', ecolor='gray', alpha=0.6, capsize=5, capthick=1.5)
        
        # 添加零偏倚线，使用更粗的线条
        ax1.axhline(y=0, color='r', linestyle='--', linewidth=2, alpha=0.7, label='零偏倚线')
        
        # 添加图例说明
        if len(self.measurements.shape) > 1:
            from matplotlib.lines import Line2D
            custom_lines = [
                Line2D([0], [0], marker='o', color='w', markerfacecolor='#1f77b4', markeredgecolor='k', markersize=8, label='单个测量值偏倚'),
                Line2D([0], [0], marker='D', color='w', markerfacecolor='#ff7f0e', markeredgecolor='k', markersize=8, label='均值偏倚'),
                Line2D([0], [0], color='r', linestyle='--', linewidth=2, label='零偏倚线')
            ]
            ax1.legend(handles=custom_lines, loc='best', fontsize=legend_fontsize, frameon=True, framealpha=0.9)
        else:
            ax1.legend(loc='best', fontsize=legend_fontsize, frameon=True, framealpha=0.9)
        
        # 增强标签和标题
        ax1.set_xlabel('参考值', fontsize=label_fontsize, fontweight='bold')
        ax1.set_ylabel('偏倚', fontsize=label_fontsize, fontweight='bold')
        ax1.set_title('偏倚散点图 (带95%置信区间)', fontsize=title_fontsize, fontweight='bold', pad=15)
        
        # 优化图例和网格
        ax1.legend(loc='best', fontsize=legend_fontsize, frameon=True, framealpha=0.9)
        ax1.grid(True, alpha=0.4, linestyle=':')
        ax1.tick_params(axis='both', labelsize=tick_fontsize)
        
        # 2. 线性回归图（带置信区间）
        x_range = np.linspace(min(self.reference), max(self.reference), 100)
        y_pred = self.results['slope'] * x_range + self.results['intercept']
        
        # 计算预测的标准误差
        x_mean = np.mean(self.reference)
        x_var = np.sum((self.reference - x_mean)**2)
        pred_std_error = rmse * np.sqrt(1/n + (x_range - x_mean)**2 / x_var)
        
        # 计算预测区间
        lower_bound = y_pred - t_value * pred_std_error
        upper_bound = y_pred + t_value * pred_std_error
        
        # 散点图使用相同的样式以保持一致性
        ax2.scatter(self.reference, self.results['biases'], alpha=0.8, s=80, 
                   edgecolor='k', facecolor='#1f77b4', label='偏倚')
        
        # 改进回归线的显示
        ax2.plot(x_range, y_pred, 'r-', linewidth=2.5, 
                label=f'y = {self.results["slope"]:.4f}x + {self.results["intercept"]:.4f}')
        
        # 绘制95%置信区间带，使用更醒目的颜色
        ax2.fill_between(x_range, lower_bound, upper_bound, color='#ff7f0e', alpha=0.3, 
                        label='95%预测区间')
        
        # 添加零偏倚线
        ax2.axhline(y=0, color='r', linestyle='--', linewidth=2, alpha=0.7, label='零偏倚线')
        
        # 增强标签和标题
        ax2.set_xlabel('参考值', fontsize=label_fontsize, fontweight='bold')
        ax2.set_ylabel('偏倚', fontsize=label_fontsize, fontweight='bold')
        ax2.set_title('线性回归分析 (带95%预测区间)', fontsize=title_fontsize, fontweight='bold', pad=15)
        
        # 优化图例和网格
        ax2.legend(loc='best', fontsize=legend_fontsize, frameon=True, framealpha=0.9)
        ax2.grid(True, alpha=0.4, linestyle=':')
        ax2.tick_params(axis='both', labelsize=tick_fontsize)
        
        # 3. 残差图
        residuals = self.results['biases'] - (self.results['slope'] * self.reference + self.results['intercept'])
        
        # 使用不同颜色的散点图以区分
        ax3.scatter(self.reference, residuals, alpha=0.8, s=80, 
                   edgecolor='k', facecolor='#2ca02c', label='残差')
        
        # 添加零线
        ax3.axhline(y=0, color='r', linestyle='--', linewidth=2, alpha=0.7)
        
        # 增强标签和标题
        ax3.set_xlabel('参考值', fontsize=label_fontsize, fontweight='bold')
        ax3.set_ylabel('残差', fontsize=label_fontsize, fontweight='bold')
        ax3.set_title('残差分析', fontsize=title_fontsize, fontweight='bold', pad=15)
        
        # 添加残差统计信息
        residual_mean = np.mean(residuals)
        residual_std = np.std(residuals)
        residual_info = f'残差均值: {residual_mean:.4f}\n残差标准差: {residual_std:.4f}'
        ax3.text(0.05, 0.95, residual_info, transform=ax3.transAxes, 
                verticalalignment='top', fontsize=10, 
                bbox=dict(boxstyle='round,pad=0.5', facecolor='white', alpha=0.7))
        
        # 优化网格
        ax3.grid(True, alpha=0.4, linestyle=':')
        ax3.tick_params(axis='both', labelsize=tick_fontsize)
        
        # 4. 判定结果和关键统计信息
        ax4.axis('off')
        
        # 准备判定结果文本
        judgment_text = "\n".join(self.results['judgment']) if isinstance(self.results['judgment'], list) else str(self.results['judgment'])
        
        # 准备关键统计信息
        # 使用Unicode平方符号确保正确显示
        stats_text = "统计结果:\n"
        stats_text += f"斜率: {self.results['slope']:.6f}\n"
        stats_text += f"截距: {self.results['intercept']:.6f}\n"
        stats_text += f"R^2值: {self.results['r_squared']:.3f}\n"
        if 'overall_bias_mean' in self.results:
            stats_text += f"总体偏倚均值: {self.results['overall_bias_mean']:.6f}\n"
        stats_text += f"RMSE: {rmse:.6f}\n\n"
        
        # 准备显著性检验结果
        sig_text = f"显著性检验:\n"
        sig_text += f"斜率显著性: {'显著' if self.results['slope_significant'] else '不显著'}\n"
        sig_text += f"截距显著性: {'显著' if self.results['intercept_significant'] else '不显著'}\n"
        if 'bias_confidence_interval' in self.results:
            sig_text += f"偏倚置信区间: [{self.results['bias_confidence_interval'][0]:.6f}, {self.results['bias_confidence_interval'][1]:.6f}]"
        
        # 组合所有文本
        combined_text = stats_text + sig_text + "\n\n" + "判定结果:\n" + judgment_text
        
        # 使用更美观的文本显示，添加背景框，并为中文设置合适的字体
        ax4.text(0.05, 0.95, combined_text, transform=ax4.transAxes, 
                fontsize=11, verticalalignment='top', fontfamily='SimHei',  # 显式指定中文字体
                bbox=dict(boxstyle='round,pad=1', facecolor='#f0f0f0', alpha=0.9, edgecolor='#d0d0d0'))
        
        # 添加标题
        ax4.set_title('分析结果概览', fontsize=title_fontsize, fontweight='bold', pad=10)
        
        # 添加主标题，显式指定中文字体
        fig.suptitle('MSA线性与偏倚分析结果', fontsize=16, fontweight='bold', y=0.98, fontfamily='SimHei')
        
        plt.tight_layout(rect=[0, 0, 1, 0.97])  # 为suptitle留出空间
        
        return fig  # 返回figure对象，便于在Streamlit中显示
    
    def generate_report(self):
        """
        生成详细分析报告
        """
        if not self.results:
            raise ValueError("请先执行analyze方法")
        
        report = f"""
        ====================================
        量测系统分析 - 线性与偏倚分析报告
        ====================================
        
        基本统计信息:
        - 样本数量: {len(self.reference)}
        - 参考值范围: {np.min(self.reference):.4f} ~ {np.max(self.reference):.4f}
        - 测量值范围: {np.min(self.measurements):.4f} ~ {np.max(self.measurements):.4f}
        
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
        
        return report

# 使用示例
def generate_sample_data():
    """生成示例数据"""
    np.random.seed(42)
    reference_values = np.linspace(10, 100, 15)
    # 添加小的线性偏差和随机噪声
    measurements = reference_values * 1.02 + 0.5 + np.random.normal(0, 0.8, len(reference_values))
    df = pd.DataFrame({
        '参考值': reference_values,
        '测量值': measurements
    })
    return df

def show_doe_ui():
    """显示MSA线性与偏倚分析的Streamlit UI界面"""
    st.title("📊 MSA线性与偏倚分析")
    st.markdown("---")
    
    # 侧边栏 - 基本信息和数据输入
    with st.sidebar:
        st.header("分析设置")
        
        # 基本信息输入
        st.subheader("基本信息")
        analysis_name = st.text_input("分析名称", "MSA线性与偏倚分析", key="msa_name")
        analyst = st.text_input("分析人员", "张三", key="msa_analyst")
        analysis_date = st.date_input("分析日期", key="msa_date")
        alpha = st.slider("显著性水平(α)", 0.01, 0.10, 0.05, 0.01, key="msa_alpha")
        
        st.subheader("数据输入")
        data_source = st.radio("数据来源", 
                              ["示例数据", "上传数据文件", "手动输入"],
                              key="msa_data_source")
        
        # 示例数据
        if data_source == "示例数据":
            if st.button("生成示例数据", key="msa_gen_sample"):
                sample_df = generate_sample_data()
                st.session_state.msa_df = sample_df
                st.success("示例数据已生成!")
        
        # 文件上传
        elif data_source == "上传数据文件":
            uploaded_file = st.file_uploader("上传数据文件", 
                                           type=['csv', 'xlsx', 'xls'],
                                           key="msa_upload_file")
            if uploaded_file is not None:
                try:
                    if uploaded_file.name.endswith('.csv'):
                        df = pd.read_csv(uploaded_file)
                    else:
                        df = pd.read_excel(uploaded_file)
                    st.session_state.msa_df = df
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
            num_points = st.number_input("数据点数", min_value=3, max_value=1000, value=10, key="msa_num_points")
            
            data_input = []
            for i in range(num_points):
                col1_input, col2_input = st.columns(2)
                with col1_input:
                    ref = st.number_input(f"参考值 {i+1}", value=float(i+1)*10, key=f"msa_ref_{i}")
                with col2_input:
                    meas = st.number_input(f"测量值 {i+1}", value=float(i+1)*10.5, key=f"msa_meas_{i}")
                data_input.append((ref, meas))
            
            if st.button("确认数据", key="msa_confirm_data"):
                df = pd.DataFrame(data_input, columns=['参考值', '测量值'])
                st.session_state.msa_df = df
                st.success("数据已确认!")
        
        # 数据显示和编辑
        if 'msa_df' in st.session_state:
            st.subheader("数据预览")
            st.dataframe(st.session_state.msa_df, use_container_width=True)
            
            # 数据统计
            measurement_cols = [col for col in st.session_state.msa_df.columns 
                              if col.startswith('测量') or col.startswith('测值')]
            
            if len(measurement_cols) > 0:
                all_measurements = st.session_state.msa_df[measurement_cols].values.flatten()
                stat_col1, stat_col2, stat_col3 = st.columns(3)
                with stat_col1:
                    st.metric("数据点数", len(st.session_state.msa_df))
                with stat_col2:
                    st.metric("参考值范围", 
                             f"{st.session_state.msa_df['参考值'].min():.2f} - {st.session_state.msa_df['参考值'].max():.2f}")
                with stat_col3:
                    st.metric("测量值范围", 
                             f"{all_measurements.min():.2f} - {all_measurements.max():.2f}")
            else:
                stat_col1, stat_col2 = st.columns(2)
                with stat_col1:
                    st.metric("数据点数", len(st.session_state.msa_df))
                with stat_col2:
                    st.metric("参考值范围", 
                             f"{st.session_state.msa_df['参考值'].min():.2f} - {st.session_state.msa_df['参考值'].max():.2f}")
    
    with col2:
        st.header("分析执行")
        
        if 'msa_df' in st.session_state:
            if st.button("执行分析", type="primary", key="msa_run_analysis"):
                with st.spinner("分析中..."):
                    try:
                        # 执行分析
                        msa = MSA_LinearityBias(alpha=alpha)
                        
                        # 检查是否有多列测量值
                        measurement_cols = [col for col in st.session_state.msa_df.columns 
                                          if col.startswith('测量') or col.startswith('测值')]
                        
                        if len(measurement_cols) == 1:
                            # 单列测量值情况
                            results = msa.analyze(
                                st.session_state.msa_df['参考值'].values,
                                st.session_state.msa_df[measurement_cols[0]].values
                            )
                        else:
                            # 多列测量值情况
                            measurements_data = st.session_state.msa_df[measurement_cols].values
                            results = msa.analyze(
                                st.session_state.msa_df['参考值'].values,
                                measurements_data
                            )
                        
                        # 保存结果到session state
                        st.session_state.msa_results = results
                        st.session_state.msa_instance = msa
                        
                        st.success("分析完成!")
                    except Exception as e:
                        st.error(f"分析错误: {e}")
        
        # 显示分析结果
        if 'msa_results' in st.session_state:
            st.subheader("分析结果")
            
            results = st.session_state.msa_results
            msa = st.session_state.msa_instance
            
            # 结果概览
            result_cols = st.columns(2)
            with result_cols[0]:
                st.write("### 统计结果")
                st.write(f"**斜率:** {results['slope']:.6f}")
                st.write(f"**截距:** {results['intercept']:.6f}")
                st.write(f"**R^2值:** {results['r_squared']:.6f}")
                # 添加总体偏倚均值（如果可用）
                if 'overall_bias_mean' in results:
                    st.write(f"**总体偏倚均值:** {results['overall_bias_mean']:.6f}")
            
            with result_cols[1]:
                st.write("### 显著性检验")
                st.write(f"**斜率显著性:** {'显著' if results['slope_significant'] else '不显著'}")
                st.write(f"**截距显著性:** {'显著' if results['intercept_significant'] else '不显著'}")
                # 添加偏倚置信区间（如果可用）
                if 'bias_confidence_interval' in results:
                    st.write(f"**偏倚置信区间:** [{results['bias_confidence_interval'][0]:.6f}, {results['bias_confidence_interval'][1]:.6f}]")
                
                # 显示判定结果
                st.write("### 判定结果")
                if isinstance(results['judgment'], list) and len(results['judgment']) > 0:
                    # 提取总体判定
                    overall_judgment = results['judgment'][0].split("：")[-1] if "：" in results['judgment'][0] else results['judgment'][0]
                    if "可接受" in overall_judgment:
                        st.success(f"判定结果: {overall_judgment}")
                    else:
                        st.error(f"判定结果: {overall_judgment}")
                else:
                    # 处理字符串格式的判定结果
                    if isinstance(results['judgment'], str) and "可接受" in results['judgment']:
                        st.success(f"判定结果: {results['judgment']}")
                    else:
                        st.error(f"判定结果: {results['judgment']}")
            
            # 绘制分析图
            st.subheader("分析图表")
            try:
                # 调用修改后的plot_analysis方法，它现在会返回fig对象
                fig = msa.plot_analysis(figsize=(12, 8))
                st.pyplot(fig)
                plt.close(fig)
            except Exception as e:
                st.error(f"绘图错误: {str(e)}")
                # 提供一个简单的备选绘图方法
                try:
                    st.warning("使用简化绘图方法")
                    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
                    
                    # 偏倚散点图
                    ax1.scatter(results['reference_values'], results['biases'], alpha=0.7)
                    ax1.axhline(y=0, color='r', linestyle='--', alpha=0.5)
                    ax1.set_xlabel('参考值')
                    ax1.set_ylabel('偏倚')
                    ax1.set_title('偏倚散点图')
                    ax1.grid(True, alpha=0.3)
                    
                    # 线性回归图
                    x_range = np.linspace(min(results['reference_values']), max(results['reference_values']), 100)
                    y_pred = results['slope'] * x_range + results['intercept']
                    ax2.scatter(results['reference_values'], results['biases'], alpha=0.7)
                    ax2.plot(x_range, y_pred, 'r-', 
                            label=f'y = {results["slope"]:.4f}x + {results["intercept"]:.4f}')
                    ax2.axhline(y=0, color='r', linestyle='--', alpha=0.5)
                    ax2.set_xlabel('参考值')
                    ax2.set_ylabel('偏倚')
                    ax2.set_title('线性回归分析')
                    ax2.legend()
                    ax2.grid(True, alpha=0.3)
                    
                    plt.tight_layout()
                    st.pyplot(fig)
                    plt.close(fig)
                except Exception as inner_e:
                    st.error(f"备选绘图方法也失败: {str(inner_e)}")
            except Exception as e:
                st.error(f"绘图错误: {e}")
            
            # 生成报告
            st.subheader("报告生成")
            if st.button("生成分析报告", key="msa_gen_report"):
                try:
                    report = msa.generate_report()
                    st.text_area("分析报告", report, height=300)
                    
                    # 将报告转换为可下载的格式
                    buffer = io.BytesIO()
                    plt.figure(figsize=(10, 6))
                    plt.text(0.5, 0.5, "MSA线性与偏倚分析报告\n\n" + 
                             f"分析名称: {analysis_name}\n" +
                             f"分析人员: {analyst}\n" +
                             f"分析日期: {analysis_date}\n\n" +
                             f"判定结果: {overall_judgment if 'overall_judgment' in locals() else '分析完成'}",
                             horizontalalignment='center',
                             verticalalignment='center',
                             fontsize=12)
                    plt.axis('off')
                    plt.savefig(buffer, format='png')
                    buffer.seek(0)
                    
                    # 提供下载链接
                    st.download_button(
                        label="下载分析报告",
                        data=buffer,
                        file_name=f"msa_linearity_bias_report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.png",
                        mime="image/png",
                        key="msa_download_report"
                    )
                except Exception as e:
                    st.error(f"报告生成错误: {e}")

def main():
    """
    主函数，用于演示MSA线性与偏倚分析功能。
    生成示例数据并执行分析，展示结果报告和可视化图表。
    """
    print("MSA 线性与偏倚分析模块已加载")
    print("该模块提供量测系统分析中的线性与偏倚评估功能")
    
    # 示例用法
    np.random.seed(42)
    
    # 创建示例数据
    reference_values = np.linspace(10, 100, 10)
    
    # 模拟有偏倚和线性误差的测量数据
    true_slope = 1.05  # 5%的线性误差
    true_intercept = 2.0  # 固定偏倚
    measurement_noise = 1.0
    
    measurements = []
    for ref in reference_values:
        # 添加线性误差、固定偏倚和随机噪声
        measured = ref * true_slope + true_intercept + np.random.normal(0, measurement_noise)
        measurements.append(measured)
    
    # 执行分析
    msa = MSA_LinearityBias(alpha=0.05)
    results = msa.analyze(reference_values, measurements)
    
    # 显示结果
    print(msa.generate_report())
    print("\n可视化图表已生成")
    # msa.plot_analysis()  # 可选：取消注释以显示图表


if __name__ == "__main__":
    main()