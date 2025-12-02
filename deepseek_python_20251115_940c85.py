import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
import warnings
warnings.filterwarnings('ignore')

class MeasurementConsistencyTool:
    """
    网页一致性检验工具
    用于评估两台测量设备结果的一致性
    """
    
    def __init__(self, alpha=0.05):
        self.alpha = alpha
        self.results = {}
        
    def load_data(self, data):
        """
        加载数据
        data: 包含'机A平均值'和'机B平均值'的DataFrame或字典
        """
        if isinstance(data, dict):
            self.df = pd.DataFrame(data)
        else:
            self.df = data.copy()
        
        # 检查必要的列是否存在
        required_cols = ['机A平均值', '机B平均值']
        for col in required_cols:
            if col not in self.df.columns:
                raise ValueError(f"数据中必须包含'{col}'列")
        
        print(f"数据加载成功，共 {len(self.df)} 个试件")
        
    def paired_t_test(self):
        """执行配对t检验"""
        machine_a = self.df['机A平均值']
        machine_b = self.df['机B平均值']
        
        # 计算差值
        differences = machine_a - machine_b
        
        # 执行配对t检验
        t_stat, p_value = stats.ttest_rel(machine_a, machine_b)
        
        # 计算描述性统计
        mean_diff = differences.mean()
        std_diff = differences.std()
        ci_lower, ci_upper = stats.t.interval(0.95, len(differences)-1, 
                                            loc=mean_diff, scale=std_diff/np.sqrt(len(differences)))
        
        # 存储结果
        self.results['t_test'] = {
            't_statistic': t_stat,
            'p_value': p_value,
            'mean_difference': mean_diff,
            'std_difference': std_diff,
            'ci_lower': ci_lower,
            'ci_upper': ci_upper,
            'significant': p_value <= self.alpha
        }
        
        return self.results['t_test']
    
    def bland_altman_analysis(self):
        """执行Bland-Altman分析"""
        machine_a = self.df['机A平均值']
        machine_b = self.df['机B平均值']
        
        # 计算平均值和差值
        means = (machine_a + machine_b) / 2
        differences = machine_a - machine_b
        
        # 计算一致性界限
        mean_diff = differences.mean()
        std_diff = differences.std()
        upper_limit = mean_diff + 1.96 * std_diff
        lower_limit = mean_diff - 1.96 * std_diff
        
        # 计算在界限内的点数比例
        within_limits = np.sum((differences >= lower_limit) & (differences <= upper_limit))
        proportion_within = within_limits / len(differences)
        
        # 存储结果
        self.results['bland_altman'] = {
            'mean_difference': mean_diff,
            'std_difference': std_diff,
            'upper_limit': upper_limit,
            'lower_limit': lower_limit,
            'proportion_within_limits': proportion_within,
            'good_agreement': proportion_within >= 0.95
        }
        
        return self.results['bland_altman']
    
    def correlation_analysis(self):
        """执行相关系数分析"""
        machine_a = self.df['机A平均值']
        machine_b = self.df['机B平均值']
        
        # 计算Pearson相关系数
        r_value, p_value = stats.pearsonr(machine_a, machine_b)
        
        # 计算决定系数
        r_squared = r_value ** 2
        
        # 存储结果
        self.results['correlation'] = {
            'pearson_r': r_value,
            'r_squared': r_squared,
            'p_value': p_value,
            'strong_correlation': abs(r_value) >= 0.95
        }
        
        return self.results['correlation']
    
    def plot_bland_altman(self, figsize=(10, 6)):
        """绘制Bland-Altman图"""
        if 'bland_altman' not in self.results:
            self.bland_altman_analysis()
            
        machine_a = self.df['机A平均值']
        machine_b = self.df['机B平均值']
        
        means = (machine_a + machine_b) / 2
        differences = machine_a - machine_b
        
        ba_results = self.results['bland_altman']
        
        plt.figure(figsize=figsize)
        
        # 绘制散点图
        plt.scatter(means, differences, alpha=0.7, s=60, color='blue', edgecolors='black')
        
        # 绘制平均差线和一致性界限
        plt.axhline(y=ba_results['mean_difference'], color='red', linestyle='-', 
                   linewidth=2, label=f'平均差: {ba_results["mean_difference"]:.3f}')
        plt.axhline(y=ba_results['upper_limit'], color='red', linestyle='--', 
                   linewidth=1.5, label=f'上限: {ba_results["upper_limit"]:.3f}')
        plt.axhline(y=ba_results['lower_limit'], color='red', linestyle='--', 
                   linewidth=1.5, label=f'下限: {ba_results["lower_limit"]:.3f}')
        plt.axhline(y=0, color='gray', linestyle=':', alpha=0.7)
        
        # 添加标签和标题
        plt.xlabel('两台设备测量结果的平均值')
        plt.ylabel('机A - 机B 的差值')
        plt.title('Bland-Altman 图\n一致性分析')
        plt.legend()
        plt.grid(True, alpha=0.3)
        
        # 添加文本说明
        text_str = f'在一致性界限内的点: {ba_results["proportion_within_limits"]:.1%}'
        plt.annotate(text_str, xy=(0.05, 0.95), xycoords='axes fraction', 
                    bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="gray", alpha=0.8))
        
        plt.tight_layout()
        plt.show()
    
    def plot_correlation(self, figsize=(8, 6)):
        """绘制相关性散点图"""
        machine_a = self.df['机A平均值']
        machine_b = self.df['机B平均值']
        
        if 'correlation' not in self.results:
            self.correlation_analysis()
            
        corr_results = self.results['correlation']
        
        plt.figure(figsize=figsize)
        
        # 绘制散点图
        plt.scatter(machine_a, machine_b, alpha=0.7, s=60, color='green', edgecolors='black')
        
        # 添加对角线（完美一致线）
        min_val = min(machine_a.min(), machine_b.min())
        max_val = max(machine_a.max(), machine_b.max())
        plt.plot([min_val, max_val], [min_val, max_val], 'r--', alpha=0.8, label='完美一致线')
        
        # 添加回归线
        z = np.polyfit(machine_a, machine_b, 1)
        p = np.poly1d(z)
        plt.plot(machine_a, p(machine_a), "b-", linewidth=1.5, label='回归线')
        
        plt.xlabel('机A 测量值')
        plt.ylabel('机B 测量值')
        plt.title(f'相关性分析\nPearson r = {corr_results["pearson_r"]:.3f}')
        plt.legend()
        plt.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.show()
    
    def run_full_analysis(self):
        """执行完整的一致性分析"""
        print("=" * 50)
        print("       网页一致性检验工具 - 完整分析报告")
        print("=" * 50)
        
        # 1. 配对t检验
        t_results = self.paired_t_test()
        print("\n1. 配对t检验结果:")
        print(f"   t统计量: {t_results['t_statistic']:.4f}")
        print(f"   P值: {t_results['p_value']:.4f}")
        print(f"   平均差值: {t_results['mean_difference']:.4f}")
        print(f"   差值95%CI: [{t_results['ci_lower']:.4f}, {t_results['ci_upper']:.4f}]")
        
        if t_results['significant']:
            print("   ✅ 结论: 两台设备测量结果存在显著性差异 (P ≤ 0.05)")
        else:
            print("   ✅ 结论: 两台设备测量结果无显著性差异 (P > 0.05)")
        
        # 2. Bland-Altman分析
        ba_results = self.bland_altman_analysis()
        print("\n2. Bland-Altman分析结果:")
        print(f"   平均差值: {ba_results['mean_difference']:.4f}")
        print(f"   差值标准差: {ba_results['std_difference']:.4f}")
        print(f"   一致性上限: {ba_results['upper_limit']:.4f}")
        print(f"   一致性下限: {ba_results['lower_limit']:.4f}")
        print(f"   在95%CI内的点: {ba_results['proportion_within_limits']:.1%}")
        
        if ba_results['good_agreement']:
            print("   ✅ 结论: 两台设备测量结果具有较好的一致性")
        else:
            print("   ⚠️  结论: 两台设备测量结果一致性不佳")
        
        # 3. 相关系数分析
        corr_results = self.correlation_analysis()
        print("\n3. 相关系数分析结果:")
        print(f"   Pearson相关系数 (r): {corr_results['pearson_r']:.4f}")
        print(f"   决定系数 (R²): {corr_results['r_squared']:.4f}")
        print(f"   P值: {corr_results['p_value']:.4f}")
        
        if corr_results['strong_correlation']:
            print("   ✅ 结论: 两台设备测量结果线性相关性很强 (r ≥ 0.95)")
        else:
            print("   ⚠️  结论: 两台设备测量结果线性相关性不足 (r < 0.95)")
        
        # 综合结论
        print("\n" + "=" * 50)
        print("           综合结论")
        print("=" * 50)
        
        good_agreement = (not t_results['significant'] and 
                         ba_results['good_agreement'] and 
                         corr_results['strong_correlation'])
        
        if good_agreement:
            print("✅ 综合评估: 两台设备测量结果具有良好的一致性，可以互换使用")
        else:
            print("⚠️  综合评估: 两台设备测量结果一致性存在问题，建议进一步检查")
            
            issues = []
            if t_results['significant']:
                issues.append("存在系统性偏差")
            if not ba_results['good_agreement']:
                issues.append("一致性界限内点数不足")
            if not corr_results['strong_correlation']:
                issues.append("线性相关性不足")
                
            print(f"   主要问题: {', '.join(issues)}")
        
        return self.results

# 示例使用
def example_usage():
    """使用示例"""
    # 生成示例数据
    np.random.seed(42)  # 保证结果可重现
    
    n_samples = 30
    true_values = np.random.normal(50, 10, n_samples)  # 真实值
    
    # 机器A的测量值（有些随机误差）
    machine_a = true_values + np.random.normal(0, 1, n_samples)
    # 机器B的测量值（有些随机误差和小的系统偏差）
    machine_b = true_values + np.random.normal(0.5, 1.2, n_samples)
    
    # 创建数据框
    data = pd.DataFrame({
        '试件编号': range(1, n_samples + 1),
        '机A平均值': machine_a,
        '机B平均值': machine_b
    })
    
    # 创建分析工具实例
    analyzer = MeasurementConsistencyTool()
    
    # 加载数据
    analyzer.load_data(data)
    
    # 运行完整分析
    results = analyzer.run_full_analysis()
    
    # 绘制图表
    print("\n正在生成图表...")
    analyzer.plot_bland_altman()
    analyzer.plot_correlation()
    
    return results, data

# 运行示例
if __name__ == "__main__":
    results, example_data = example_usage()