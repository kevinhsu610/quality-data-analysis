import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats

class MonteCarloToleranceAnalysis:
    """
    蒙特卡洛公差分析类，用于模拟零件尺寸在公差范围内的变化，并分析装配体的统计特性。
    支持正态分布和均匀分布两种随机分布模型。
    """
    
    def __init__(self, part_nominals, part_tolerances, distribution='normal', iterations=10000):
        """
        初始化蒙特卡洛分析对象
        
        参数:
        part_nominals: 列表，各零件的公称尺寸
        part_tolerances: 列表，各零件的公差值
            - 对于正态分布，公差值为标准差
            - 对于均匀分布，公差值为半范围（±公差）
        distribution: 字符串，分布类型，'normal'（正态分布）或'uniform'（均匀分布）
        iterations: 整数，模拟次数
        """
        self.part_nominals = part_nominals
        self.part_tolerances = part_tolerances
        self.distribution = distribution
        self.iterations = iterations
        
        # 验证输入
        if len(part_nominals) != len(part_tolerances):
            raise ValueError("零件公称尺寸和公差列表长度必须相同")
        
        if distribution not in ['normal', 'uniform']:
            raise ValueError("分布类型必须是'normal'或'uniform'")
        
        # 存储模拟结果
        self.results = None
        self.part_dimensions = None
    
    def run_simulation(self):
        """
        执行蒙特卡洛模拟，生成零件尺寸并计算装配体总长度
        """
        n_parts = len(self.part_nominals)
        # 创建存储零件尺寸的数组
        self.part_dimensions = np.zeros((self.iterations, n_parts))
        
        # 根据选择的分布生成随机尺寸
        for i in range(n_parts):
            nominal = self.part_nominals[i]
            tolerance = self.part_tolerances[i]
            
            if self.distribution == 'normal':
                # 正态分布：均值为公称尺寸，标准差为公差
                self.part_dimensions[:, i] = np.random.normal(nominal, tolerance, self.iterations)
            else:  # uniform
                # 均匀分布：范围为[公称尺寸-公差, 公称尺寸+公差]
                self.part_dimensions[:, i] = np.random.uniform(
                    nominal - tolerance, nominal + tolerance, self.iterations)
        
        # 计算总长度（所有零件尺寸之和）
        self.results = np.sum(self.part_dimensions, axis=1)
        
        return self.results
    
    def analyze_results(self):
        """
        分析模拟结果的统计特性
        
        返回:
        dict: 包含均值、标准差、最小值、最大值和95%置信区间的字典
        """
        if self.results is None:
            raise ValueError("请先运行模拟")
        
        # 计算统计量
        mean = np.mean(self.results)
        std_dev = np.std(self.results)
        min_val = np.min(self.results)
        max_val = np.max(self.results)
        
        # 计算95%置信区间
        confidence_level = 0.95
        alpha = 1 - confidence_level
        ci_lower, ci_upper = stats.norm.interval(
            confidence_level, loc=mean, scale=std_dev/np.sqrt(self.iterations))
        
        # 计算实际装配体长度的95%概率区间（不是均值的置信区间）
        # 这表示有95%的装配体总长度落在这个区间内
        lower_percentile = (1-confidence_level)/2 * 100
        upper_percentile = (1 - (1-confidence_level)/2) * 100
        percentiles = np.percentile(self.results, [lower_percentile, upper_percentile])
        
        return {
            'mean': mean,
            'std_dev': std_dev,
            'min': min_val,
            'max': max_val,
            'confidence_interval': (ci_lower, ci_upper),
            'percentile_95': percentiles
        }
    
    def plot_distribution(self, lsl=None, usl=None, title=None):
        """
        绘制装配体总长度的分布图
        
        参数:
        lsl: 装配体下公差限
        usl: 装配体上公差限
        title: 字符串，图表标题
        
        返回:
        matplotlib.figure.Figure: 图表对象
        """
        if self.results is None:
            raise ValueError("请先运行模拟")
        
        # 显式创建figure和axes对象
        fig, ax = plt.subplots(figsize=(10, 6))
        
        # 绘制直方图
        sns.histplot(self.results, kde=True, stat='density', bins=50, ax=ax)
        
        # 添加理论分布曲线
        x = np.linspace(min(self.results), max(self.results), 1000)
        
        if self.distribution == 'normal':
            # 计算理论上的总长度分布参数
            total_mean = sum(self.part_nominals)
            total_std = np.sqrt(sum([t**2 for t in self.part_tolerances]))
            ax.plot(x, stats.norm.pdf(x, total_mean, total_std), 'r-', lw=2, label='理论正态分布')
        else:  # uniform
            # 对于多个均匀分布之和，使用中心极限定理近似为正态分布
            total_mean = sum(self.part_nominals)
            # 均匀分布的方差为 (2t)^2/12 = t^2/3
            total_variance = sum([t**2/3 for t in self.part_tolerances])
            total_std = np.sqrt(total_variance)
            ax.plot(x, stats.norm.pdf(x, total_mean, total_std), 'r-', lw=2, label='近似正态分布 (CLT)')
        
        # 添加统计信息
        stats_info = self.analyze_results()
        ax.axvline(stats_info['mean'], color='g', linestyle='--', label=f'均值: {stats_info["mean"]:.4f}')
        ax.axvline(stats_info['percentile_95'][0], color='orange', linestyle=':', label=f'95%下界: {stats_info["percentile_95"][0]:.4f}')
        ax.axvline(stats_info['percentile_95'][1], color='orange', linestyle=':', label=f'95%上界: {stats_info["percentile_95"][1]:.4f}')
        
        # 添加公差限
        if lsl is not None:
            ax.axvline(lsl, color='r', linestyle='-', lw=2, label=f'下公差限: {lsl:.4f}')
        if usl is not None:
            ax.axvline(usl, color='r', linestyle='-', lw=2, label=f'上公差限: {usl:.4f}')
        
        ax.set_xlabel('装配体总长度')
        ax.set_ylabel('概率密度')
        ax.set_title(title or f'装配体总长度分布 ({self.distribution} 分布, {self.iterations}次模拟)')
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        # 调整布局
        plt.tight_layout()
        
        # 返回figure对象而不是显示
        return fig
    
    def calculate_rss(self):
        """
        使用RSS概率法（Root Sum Square）计算装配体的统计特性
        
        返回:
        dict: 包含RSS方法计算的均值、标准差、3σ范围和统计特性
        """
        # 计算RSS统计量
        rss_mean = sum(self.part_nominals)
        
        # 根据分布类型计算标准差
        if self.distribution == 'normal':
            # 对于正态分布，RSS直接使用标准差平方和的平方根
            rss_std = np.sqrt(sum([t**2 for t in self.part_tolerances]))
        else:  # uniform
            # 对于均匀分布，标准差为 (公差范围)/sqrt(12) = (2*tolerance)/sqrt(12) = tolerance/sqrt(3)
            rss_std = np.sqrt(sum([t**2/3 for t in self.part_tolerances]))
        
        # 计算3σ范围的上下限
        rss_lower = rss_mean - 3 * rss_std
        rss_upper = rss_mean + 3 * rss_std
        
        # 计算95%概率区间（基于正态分布假设）
        percentile_95 = [rss_mean - 1.96 * rss_std, rss_mean + 1.96 * rss_std]
        
        return {
            'mean': rss_mean,
            'std_dev': rss_std,
            'lower_3sigma': rss_lower,
            'upper_3sigma': rss_upper,
            'percentile_95': percentile_95
        }
    
    def calculate_wc(self):
        """
        使用WC极值法（Worst Case）计算装配体的统计特性
        
        返回:
        dict: 包含WC方法计算的均值、极值范围等特性
        """
        # 计算均值
        wc_mean = sum(self.part_nominals)
        
        # 计算极值范围（所有零件公差之和）
        wc_lower = wc_mean - sum(self.part_tolerances)
        wc_upper = wc_mean + sum(self.part_tolerances)
        
        # 计算极值的标准差（假设均匀分布）
        wc_range = wc_upper - wc_lower
        wc_std = wc_range / np.sqrt(12) if wc_range > 0 else 0
        
        # 计算95%概率区间（基于均匀分布假设）
        percentile_95 = [wc_mean - 1.96 * wc_std, wc_mean + 1.96 * wc_std]
        
        return {
            'mean': wc_mean,
            'std_dev': wc_std,
            'lower_limit': wc_lower,
            'upper_limit': wc_upper,
            'percentile_95': percentile_95
        }
    
    def compare_methods(self, lsl=None, usl=None):
        """
        比较三种方法：蒙特卡洛模拟法、RSS概率法和WC极值法
        
        参数:
        lsl: 装配体下公差限
        usl: 装配体上公差限
        
        返回:
        dict: 包含三种方法计算结果的字典
        """
        # 确保已运行蒙特卡洛模拟
        if self.results is None:
            self.run_simulation()
        
        # 计算三种方法的结果
        mc_stats = self.analyze_results()
        rss_stats = self.calculate_rss()
        wc_stats = self.calculate_wc()
        
        # 计算质量指标（如果提供了公差限）
        if lsl is not None and usl is not None:
            # 蒙特卡洛的Cpk和DPPM
            if mc_stats['std_dev'] > 0:
                cpu_mc = (usl - mc_stats['mean']) / (3 * mc_stats['std_dev'])
                cpl_mc = (mc_stats['mean'] - lsl) / (3 * mc_stats['std_dev'])
                cpk_mc = min(cpu_mc, cpl_mc)
            else:
                cpu_mc = cpl_mc = cpk_mc = float('inf')
            
            # 计算蒙特卡洛的不良率
            below_lsl = np.sum(self.results < lsl)
            above_usl = np.sum(self.results > usl)
            total_defects = below_lsl + above_usl
            dppm_mc = (total_defects / self.iterations) * 1000000
            
            # RSS的Cpk和DPPM（假设正态分布）
            if rss_stats['std_dev'] > 0:
                cpu_rss = (usl - rss_stats['mean']) / (3 * rss_stats['std_dev'])
                cpl_rss = (rss_stats['mean'] - lsl) / (3 * rss_stats['std_dev'])
                cpk_rss = min(cpu_rss, cpl_rss)
                
                # 计算超出公差的概率
                prob_below_lsl = stats.norm.cdf(lsl, loc=rss_stats['mean'], scale=rss_stats['std_dev'])
                prob_above_usl = 1 - stats.norm.cdf(usl, loc=rss_stats['mean'], scale=rss_stats['std_dev'])
                total_prob_defect = prob_below_lsl + prob_above_usl
                dppm_rss = total_prob_defect * 1000000
            else:
                cpu_rss = cpl_rss = cpk_rss = float('inf')
                dppm_rss = 0
            
            # WC的Cpk和DPPM
            if wc_stats['std_dev'] > 0:
                cpu_wc = (usl - wc_stats['mean']) / (3 * wc_stats['std_dev'])
                cpl_wc = (wc_stats['mean'] - lsl) / (3 * wc_stats['std_dev'])
                cpk_wc = min(cpu_wc, cpl_wc)
            else:
                cpu_wc = cpl_wc = cpk_wc = float('inf')
            
            # 检查极值法是否超出公差范围
            is_out_of_spec = wc_stats['lower_limit'] < lsl or wc_stats['upper_limit'] > usl
            dppm_wc = 1000000 if is_out_of_spec else 0
            
            # 添加质量指标到结果中
            mc_stats['cpu'] = cpu_mc
            mc_stats['cpl'] = cpl_mc
            mc_stats['cpk'] = cpk_mc
            mc_stats['dppm'] = dppm_mc
            mc_stats['below_lsl'] = below_lsl / self.iterations
            mc_stats['above_usl'] = above_usl / self.iterations
            
            rss_stats['cpu'] = cpu_rss
            rss_stats['cpl'] = cpl_rss
            rss_stats['cpk'] = cpk_rss
            rss_stats['dppm'] = dppm_rss
            rss_stats['below_lsl'] = prob_below_lsl if 'prob_below_lsl' in locals() else 0
            rss_stats['above_usl'] = prob_above_usl if 'prob_above_usl' in locals() else 0
            
            wc_stats['cpu'] = cpu_wc
            wc_stats['cpl'] = cpl_wc
            wc_stats['cpk'] = cpk_wc
            wc_stats['dppm'] = dppm_wc
            wc_stats['below_lsl'] = 1.0 if wc_stats['lower_limit'] < lsl else 0.0
            wc_stats['above_usl'] = 1.0 if wc_stats['upper_limit'] > usl else 0.0
        
        # 创建比较结果字典
        comparison_results = {
            '蒙特卡洛模拟法': mc_stats,
            'RSS概率法': rss_stats,
            'WC极值法': wc_stats
        }
        
        return comparison_results
    
    def _plot_methods_comparison(self, lsl=None, usl=None):
        """
        可视化三种公差分析方法的比较结果
        
        Args:
            lsl: 装配体下公差限（可选）
            usl: 装配体上公差限（可选）
        
        Returns:
            matplotlib.figure.Figure: 包含比较结果的图表
        """
        # 准备数据用于可视化
        method_names = ['蒙特卡洛模拟法', 'RSS概率法', 'WC极值法']
        
        # 运行三种方法比较
        results = self.compare_methods(lsl, usl)
        
        # 创建图表
        fig, axes = plt.subplots(2, 1, figsize=(12, 10))
        
        # 第一个图：均值和范围比较
        ax1 = axes[0]
        
        # 绘制均值
        ax1.bar(0, results[method_names[0]]['mean'], color='blue', alpha=0.7, label=method_names[0])
        ax1.bar(1, results[method_names[1]]['mean'], color='green', alpha=0.7, label=method_names[1])
        ax1.bar(2, results[method_names[2]]['mean'], color='red', alpha=0.7, label=method_names[2])
        
        # 获取各方法的范围
        mc_min = results[method_names[0]].get('min', results[method_names[0]]['mean'] - 1)
        mc_max = results[method_names[0]].get('max', results[method_names[0]]['mean'] + 1)
        rss_min = results[method_names[1]].get('lower_3sigma', results[method_names[1]]['mean'] - 1)
        rss_max = results[method_names[1]].get('upper_3sigma', results[method_names[1]]['mean'] + 1)
        wc_min = results[method_names[2]].get('lower_limit', results[method_names[2]]['mean'] - 1)
        wc_max = results[method_names[2]].get('upper_limit', results[method_names[2]]['mean'] + 1)
        
        # 添加误差线表示范围
        ax1.errorbar(0, results[method_names[0]]['mean'], 
                    yerr=[[results[method_names[0]]['mean'] - mc_min], 
                          [mc_max - results[method_names[0]]['mean']]],
                    fmt='none', ecolor='black', capsize=5)
        ax1.errorbar(1, results[method_names[1]]['mean'], 
                    yerr=[[results[method_names[1]]['mean'] - rss_min], 
                          [rss_max - results[method_names[1]]['mean']]],
                    fmt='none', ecolor='black', capsize=5)
        ax1.errorbar(2, results[method_names[2]]['mean'], 
                    yerr=[[results[method_names[2]]['mean'] - wc_min], 
                          [wc_max - results[method_names[2]]['mean']]],
                    fmt='none', ecolor='black', capsize=5)
        
        # 添加公差限参考线
        if lsl is not None:
            ax1.axhline(y=lsl, color='r', linestyle='-', alpha=0.5, label='LSL')
        if usl is not None:
            ax1.axhline(y=usl, color='r', linestyle='-', alpha=0.5, label='USL')
        
        ax1.set_xticks([0, 1, 2])
        ax1.set_xticklabels(method_names)
        ax1.set_ylabel('装配体总长度')
        ax1.set_title('三种公差分析方法的均值和范围比较')
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        
        # 第二个图：质量指标比较（DPPM和Cpk）
        ax2 = axes[1]
        
        # 设置条形宽度
        width = 0.35
        
        # 绘制DPPM
        dppm_values = [results[method]['dppm'] for method in method_names]
        ax2.bar([i - width/2 for i in range(3)], dppm_values, width, color='orange', alpha=0.7, label='DPPM')
        
        # 创建第二个Y轴绘制Cpk
        ax2_twin = ax2.twinx()
        cpk_values = [results[method]['cpk'] for method in method_names]
        ax2_twin.bar([i + width/2 for i in range(3)], cpk_values, width, color='purple', alpha=0.7, label='Cpk')
        
        # 设置坐标轴
        ax2.set_xticks(range(3))
        ax2.set_xticklabels(method_names)
        ax2.set_ylabel('DPPM (缺陷率)')
        ax2_twin.set_ylabel('Cpk值')
        ax2.set_title('三种公差分析方法的质量指标比较')
        
        # 合并图例
        lines1, labels1 = ax2.get_legend_handles_labels()
        lines2, labels2 = ax2_twin.get_legend_handles_labels()
        ax2.legend(lines1 + lines2, labels1 + labels2, loc='upper right')
        
        ax2.grid(True, alpha=0.3)
        
        plt.tight_layout()
        return fig
        
        # 打印比较结果
        print("\n三种公差分析方法结果对比:")
        print("-" * 80)
        
        # 打印统计量对比
        print(f"{'统计量':<15} {'蒙特卡洛模拟法':<20} {'RSS概率法':<20} {'WC极值法':<20}")
        print("-" * 80)
        
        # 均值
        print(f"{'均值':<15} {results['蒙特卡洛模拟法']['mean']:<20.6f} "
              f"{results['RSS概率法']['mean']:<20.6f} {results['WC极值法']['mean']:<20.6f}")
        
        # 标准差
        print(f"{'标准差':<15} {results['蒙特卡洛模拟法']['std_dev']:<20.6f} "
              f"{results['RSS概率法']['std_dev']:<20.6f} {results['WC极值法']['std_dev']:<20.6f}")
        
        # 下界
        mc_lower = results['蒙特卡洛模拟法']['min']
        rss_lower = results['RSS概率法']['lower_3sigma']
        wc_lower = results['WC极值法']['lower_limit']
        print(f"{'下界':<15} {mc_lower:<20.6f} {rss_lower:<20.6f} {wc_lower:<20.6f}")
        
        # 上界
        mc_upper = results['蒙特卡洛模拟法']['max']
        rss_upper = results['RSS概率法']['upper_3sigma']
        wc_upper = results['WC极值法']['upper_limit']
        print(f"{'上界':<15} {mc_upper:<20.6f} {rss_upper:<20.6f} {wc_upper:<20.6f}")
        
        # 95%下界
        print(f"{'95%下界':<15} {results['蒙特卡洛模拟法']['percentile_95'][0]:<20.6f} "
              f"{results['RSS概率法']['percentile_95'][0]:<20.6f} "
              f"{results['WC极值法']['percentile_95'][0]:<20.6f}")
        
        # 95%上界
        print(f"{'95%上界':<15} {results['蒙特卡洛模拟法']['percentile_95'][1]:<20.6f} "
              f"{results['RSS概率法']['percentile_95'][1]:<20.6f} "
              f"{results['WC极值法']['percentile_95'][1]:<20.6f}")
        
        # 打印质量指标（如果存在）
        if 'cpk' in results['蒙特卡洛模拟法']:
            print("\n质量指标对比:")
            print(f"{'指标':<15} {'蒙特卡洛模拟法':<20} {'RSS概率法':<20} {'WC极值法':<20}")
            print("-" * 80)
            print(f"{'Cpk':<15} {results['蒙特卡洛模拟法']['cpk']:<20.4f} "
                  f"{results['RSS概率法']['cpk']:<20.4f} {results['WC极值法']['cpk']:<20.4f}")
            print(f"{'DPPM':<15} {results['蒙特卡洛模拟法']['dppm']:<20.2f} "
                  f"{results['RSS概率法']['dppm']:<20.2f} {results['WC极值法']['dppm']:<20.2f}")
    
    def compare_distributions(self):
        """
        对比正态分布和均匀分布的模拟结果
        
        返回:
        dict: 包含两种分布模拟结果的字典
        """
        # 保存当前分布设置
        original_distribution = self.distribution
        
        # 分别用两种分布进行模拟
        results = {}
        
        for dist in ['normal', 'uniform']:
            self.distribution = dist
            self.run_simulation()
            results[dist] = {
                'values': self.results.copy(),
                'stats': self.analyze_results()
            }
        
        # 恢复原始设置
        self.distribution = original_distribution
        
        # 绘制对比图
        plt.figure(figsize=(12, 6))
        
        # 绘制两种分布的直方图
        sns.histplot(results['normal']['values'], kde=True, stat='density', bins=50, alpha=0.5, label='正态分布')
        sns.histplot(results['uniform']['values'], kde=True, stat='density', bins=50, alpha=0.5, label='均匀分布')
        
        # 添加均值线
        plt.axvline(results['normal']['stats']['mean'], color='blue', linestyle='--', alpha=0.7)
        plt.axvline(results['uniform']['stats']['mean'], color='green', linestyle='--', alpha=0.7)
        
        plt.xlabel('装配体总长度')
        plt.ylabel('概率密度')
        plt.title('正态分布与均匀分布模拟结果对比')
        plt.legend()
        plt.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.show()
        
        # 打印统计对比
        print("\n统计特性对比:")
        print(f"{'统计量':<15} {'正态分布':<15} {'均匀分布':<15}")
        print("-" * 50)
        for key in ['mean', 'std_dev', 'min', 'max']:
            normal_val = results['normal']['stats'][key]
            uniform_val = results['uniform']['stats'][key]
            print(f"{key:<15} {normal_val:<15.6f} {uniform_val:<15.6f}")
        
        # 打印95%概率区间
        print(f"{'95%下界':<15} {results['normal']['stats']['percentile_95'][0]:<15.6f} {results['uniform']['stats']['percentile_95'][0]:<15.6f}")
        print(f"{'95%上界':<15} {results['normal']['stats']['percentile_95'][1]:<15.6f} {results['uniform']['stats']['percentile_95'][1]:<15.6f}")
        
        return results


def main():
    """
    主函数，演示蒙特卡洛公差分析的使用，包括三种方法的比较
    """
    # 示例数据：三个零件的公称尺寸和公差
    part_nominals = [10, 20, 15]  # 公称尺寸
    part_tolerances = [0.1, 0.2, 0.15]  # 公差（正态分布为标准差，均匀分布为半范围）
    iterations = 10000  # 模拟次数
    
    # 装配体公差限设置
    assembly_target = sum(part_nominals)  # 装配体目标值
    assembly_lsl = assembly_target - 0.5  # 装配体下公差限
    assembly_usl = assembly_target + 0.5  # 装配体上公差限
    
    print("蒙特卡洛公差分析示例")
    print("=" * 80)
    print(f"零件数量: {len(part_nominals)}")
    print(f"零件公称尺寸: {part_nominals}")
    print(f"零件公差: {part_tolerances}")
    print(f"模拟次数: {iterations}")
    print(f"装配体目标值: {assembly_target}")
    print(f"装配体公差限: [{assembly_lsl}, {assembly_usl}]")
    print("=" * 80)
    
    # 1. 正态分布下的三种方法比较
    print("\n1. 正态分布下的三种公差分析方法比较:")
    print("-" * 80)
    
    normal_analysis = MonteCarloToleranceAnalysis(
        part_nominals, part_tolerances, distribution='normal', iterations=iterations)
    
    # 运行三种方法比较
    normal_comparison = normal_analysis.compare_methods(assembly_lsl, assembly_usl)
    
    # 2. 均匀分布下的三种方法比较
    print("\n\n2. 均匀分布下的三种公差分析方法比较:")
    print("-" * 80)
    
    uniform_analysis = MonteCarloToleranceAnalysis(
        part_nominals, part_tolerances, distribution='uniform', iterations=iterations)
    
    # 运行三种方法比较
    uniform_comparison = uniform_analysis.compare_methods(assembly_lsl, assembly_usl)
    
    # 3. 对比两种分布下的蒙特卡洛结果
    print("\n\n3. 对比正态分布和均匀分布的蒙特卡洛模拟结果:")
    print("-" * 80)
    
    # 使用正态分析对象进行分布对比
    distribution_comparison = normal_analysis.compare_distributions()
    
    # 4. 方法特点总结
    print("\n\n4. 三种公差分析方法特点总结:")
    print("-" * 80)
    print("蒙特卡洛模拟法:")
    print("  • 优点: 结果最准确，可模拟复杂的尺寸关系和分布类型")
    print("  • 优点: 可以计算实际的不良率和统计特性")
    print("  • 缺点: 需要较多的计算资源，模拟次数影响精度")
    print("  • 适用场景: 复杂装配体，需要高精度分析")
    print()
    print("RSS概率法:")
    print("  • 优点: 计算简单快速，基于统计理论")
    print("  • 优点: 考虑了各零件变异的统计特性")
    print("  • 缺点: 假设尺寸服从正态分布且独立")
    print("  • 适用场景: 初步设计阶段，快速评估")
    print()
    print("WC极值法:")
    print("  • 优点: 计算最简单，结果最保守")
    print("  • 优点: 保证100%的装配成功率（如果不超出公差）")
    print("  • 缺点: 过于保守，可能导致公差设计过严")
    print("  • 适用场景: 关键尺寸，安全性要求极高的场合")
    print()
    print("建议使用策略:")
    print("  1. 设计初期: 使用WC极值法确保基本可行性")
    print("  2. 优化阶段: 使用RSS概率法进行快速迭代优化")
    print("  3. 最终验证: 使用蒙特卡洛模拟法进行精确分析")
    print("  4. 敏感性分析: 比较不同分布假设对结果的影响")


if __name__ == "__main__":
    # 确保中文显示正常
    plt.rcParams["font.family"] = ["SimHei", "WenQuanYi Micro Hei", "Heiti TC"]
    plt.rcParams["axes.unicode_minus"] = False  # 解决负号显示问题
    
    # 运行主函数
    main()