import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import stats
import os
# 设置Matplotlib中文字体支持
plt.rcParams['font.sans-serif'] = ['SimHei', 'DejaVu Sans']  # 用来正常显示中文标签
plt.rcParams['axes.unicode_minus'] = False  # 用来正常显示负号

class IMRControlChart:
    def __init__(self, data=None):
        """
        初始化IMR控制图
        
        参数:
        data: 包含单个数据点的列表或数组，可选
        """
        self.data = np.array(data) if data is not None else np.array([])
        self.n = len(self.data)
        self.center_line_i = None
        self.ucl_i = None
        self.lcl_i = None
        self.center_line_mr = None
        self.ucl_mr = None
        self.lcl_mr = None
        self.moving_ranges = None
        self.violations = None
        self.control_limits = None
    
    def set_data(self, data):
        """设置或更新数据"""
        self.data = np.array(data)
        self.n = len(self.data)
        self.center_line_i = None
        self.ucl_i = None
        self.lcl_i = None
        self.center_line_mr = None
        self.ucl_mr = None
        self.lcl_mr = None
        self.moving_ranges = None
        self.violations = None
        self.control_limits = None
        return self
    
    def calculate_moving_ranges(self):
        """计算移动极差"""
        if self.n < 2:
            raise ValueError("数据点数必须至少为2才能计算移动极差")
        self.moving_ranges = np.abs(np.diff(self.data))
        return self.moving_ranges
    
    def calculate_control_limits(self):
        """计算控制限"""
        if self.n < 2:
            raise ValueError("数据点数必须至少为2才能计算控制限")
            
        # I图控制限
        self.center_line_i = np.mean(self.data)
        mr_bar = np.mean(self.calculate_moving_ranges())
        
        # 使用常数d2=1.128（n=2时的值）
        self.ucl_i = self.center_line_i + 2.66 * mr_bar
        self.lcl_i = self.center_line_i - 2.66 * mr_bar
        
        # MR图控制限
        self.center_line_mr = mr_bar
        self.ucl_mr = 3.267 * mr_bar
        self.lcl_mr = 0  # 移动极差的下控制限通常设为0
        
        self.control_limits = {
            'I_chart': {
                'center_line': self.center_line_i,
                'ucl': self.ucl_i,
                'lcl': self.lcl_i
            },
            'MR_chart': {
                'center_line': self.center_line_mr,
                'ucl': self.ucl_mr,
                'lcl': self.lcl_mr
            }
        }
        
        return self.control_limits
    
    def plot_control_charts(self, highlight_violations=True, figsize=(12, 10), save_path=None):
        """绘制IMR控制图并标记违规点"""
        if self.center_line_i is None:
            self.calculate_control_limits()
        
        if self.violations is None:
            self.violations = self.check_violations()
        
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=figsize)
        
        # I图
        ax1.plot(range(1, self.n+1), self.data, 'bo-', markersize=6, linewidth=1.5, alpha=0.7)
        ax1.axhline(y=self.center_line_i, color='g', linestyle='-', linewidth=2, label=f'CL: {self.center_line_i:.2f}')
        ax1.axhline(y=self.ucl_i, color='r', linestyle='--', linewidth=1.5, label=f'UCL: {self.ucl_i:.2f}')
        ax1.axhline(y=self.lcl_i, color='r', linestyle='--', linewidth=1.5, label=f'LCL: {self.lcl_i:.2f}')
        
        # 高亮显示违规点
        if highlight_violations:
            # 超出控制限的点
            outlier_indices = self.violations['I_chart_violations']['outside_limits']
            if len(outlier_indices) > 0:
                ax1.plot(outlier_indices + 1, self.data[outlier_indices], 'ro', markersize=10, 
                         label=f'异常点: {len(outlier_indices)}个')
            
            # 标记连串和趋势
            runs = self.violations['I_chart_violations']['runs']
            trends = self.violations['I_chart_violations']['trends']
            for run_start in runs:
                ax1.axvspan(run_start + 1, run_start + 8, alpha=0.2, color='orange', 
                           label='连串' if run_start == runs[0] else "")
            for trend_start in trends:
                ax1.axvspan(trend_start + 1, trend_start + 8, alpha=0.2, color='purple', 
                           label='趋势' if trend_start == trends[0] else "")
        
        ax1.set_title('I Chart (单值图)', fontsize=14, fontweight='bold')
        ax1.set_ylabel('数值', fontsize=12)
        ax1.set_xticks(range(1, self.n+1, max(1, self.n // 10)))
        ax1.legend(loc='best')
        ax1.grid(True, linestyle='--', alpha=0.7)
        ax1.minorticks_on()
        
        # MR图
        ax2.plot(range(2, self.n+1), self.moving_ranges, 'ro-', markersize=6, linewidth=1.5, alpha=0.7)
        ax2.axhline(y=self.center_line_mr, color='g', linestyle='-', linewidth=2, label=f'CL: {self.center_line_mr:.2f}')
        ax2.axhline(y=self.ucl_mr, color='r', linestyle='--', linewidth=1.5, label=f'UCL: {self.ucl_mr:.2f}')
        ax2.axhline(y=self.lcl_mr, color='r', linestyle='--', linewidth=1.5, label=f'LCL: {self.lcl_mr:.2f}')
        
        # 高亮显示违规点
        if highlight_violations:
            # 超出控制限的点
            outlier_indices = self.violations['MR_chart_violations']['outside_limits']
            if len(outlier_indices) > 0:
                ax2.plot(outlier_indices + 1, self.moving_ranges[outlier_indices - 1], 'ro', markersize=10, 
                         label=f'异常点: {len(outlier_indices)}个')
        
        ax2.set_title('MR Chart (移动极差图)', fontsize=14, fontweight='bold')
        ax2.set_ylabel('移动极差', fontsize=12)
        ax2.set_xlabel('样本序号', fontsize=12)
        ax2.set_xticks(range(1, self.n+1, max(1, self.n // 10)))
        ax2.legend(loc='best')
        ax2.grid(True, linestyle='--', alpha=0.7)
        ax2.minorticks_on()
        
        plt.tight_layout()
        
        # 保存图表（如果指定了路径）
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"图表已保存至: {save_path}")
        
        plt.show()
        return fig
    
    def check_violations(self):
        """检查控制图违规点，使用更全面的规则"""
        if self.center_line_i is None:
            self.calculate_control_limits()
        
        violations_i = {
            'outside_limits': np.where((self.data > self.ucl_i) | (self.data < self.lcl_i))[0],
            'runs': self._check_runs(self.data, self.center_line_i),
            'trends': self._check_trends(self.data),
            'points_near_limits': self._check_points_near_limits(self.data, self.center_line_i, 
                                                               self.ucl_i, self.lcl_i),
            'mixtures': self._check_mixtures(self.data, self.center_line_i)
        }
        
        violations_mr = {
            'outside_limits': np.where((self.moving_ranges > self.ucl_mr) | (self.moving_ranges < self.lcl_mr))[0] + 1,
            'runs': self._check_runs(self.moving_ranges, self.center_line_mr),
            'trends': self._check_trends(self.moving_ranges)
        }
        
        self.violations = {
            'I_chart_violations': violations_i,
            'MR_chart_violations': violations_mr
        }
        
        return self.violations
    
    def _check_runs(self, data, center_line, n=7):
        """检查连串规则（连续n点在中心线同一侧）"""
        runs = []
        current_run = 0
        current_side = 0  # 0: 无, 1: 上方, -1: 下方
        
        for i, value in enumerate(data):
            if value > center_line:
                if current_side == 1:
                    current_run += 1
                else:
                    current_side = 1
                    current_run = 1
            elif value < center_line:
                if current_side == -1:
                    current_run += 1
                else:
                    current_side = -1
                    current_run = 1
            else:
                current_side = 0
                current_run = 0
            
            if current_run >= n:
                # 只记录连串开始的位置
                if i - n + 1 not in runs:
                    runs.append(i - n + 1)
        
        return runs
    
    def _check_trends(self, data, n=7):
        """检查趋势规则（连续n点持续上升或下降）"""
        trends = []
        
        for i in range(len(data) - n + 1):
            segment = data[i:i+n]
            # 检查是否持续上升（严格单调递增）
            if all(segment[j] < segment[j+1] for j in range(n-1)):
                trends.append(i)
            # 检查是否持续下降（严格单调递减）
            elif all(segment[j] > segment[j+1] for j in range(n-1)):
                trends.append(i)
        
        return trends
    
    def _check_points_near_limits(self, data, center_line, ucl, lcl):
        """检查接近控制限的点（在2σ和3σ之间）"""
        sigma = (ucl - center_line) / 3  # 计算标准差估计值
        upper_zone = center_line + 2 * sigma
        lower_zone = center_line - 2 * sigma
        
        return np.where((data > upper_zone) | (data < lower_zone))[0]
    
    def _check_mixtures(self, data, center_line):
        """检查混合模式（长期在中心线一侧后突然跳到另一侧）"""
        mixtures = []
        if len(data) < 10:  # 需要足够的数据点来检测混合
            return mixtures
        
        # 简化的混合检测：寻找长期在一侧后突然跳到另一侧
        for i in range(5, len(data) - 4):
            left_side = np.mean(data[i-5:i] > center_line)
            right_side = np.mean(data[i:i+5] > center_line)
            
            # 如果一侧几乎都在上方，另一侧几乎都在下方，可能存在混合
            if (left_side > 0.8 and right_side < 0.2) or (left_side < 0.2 and right_side > 0.8):
                if i not in mixtures:
                    mixtures.append(i)
        
        return mixtures
    
    def summary(self):
        """生成IMR控制图摘要"""
        if self.center_line_i is None:
            self.calculate_control_limits()
        
        if self.violations is None:
            self.violations = self.check_violations()
        
        # 统计信息
        stats_info = {
            '均值': np.mean(self.data),
            '中位数': np.median(self.data),
            '标准差': np.std(self.data, ddof=1),
            '最小值': np.min(self.data),
            '最大值': np.max(self.data),
            '范围': np.max(self.data) - np.min(self.data)
        }
        
        print("IMR控制图分析摘要")
        print("=" * 60)
        print(f"数据点数: {self.n}")
        
        print("\n统计概要:")
        for key, value in stats_info.items():
            print(f"  {key}: {value:.4f}")
        
        print("\nI图 (单值图):")
        print(f"  中心线 (CL): {self.control_limits['I_chart']['center_line']:.4f}")
        print(f"  上控制限 (UCL): {self.control_limits['I_chart']['ucl']:.4f}")
        print(f"  下控制限 (LCL): {self.control_limits['I_chart']['lcl']:.4f}")
        
        print("\nMR图 (移动极差图):")
        print(f"  中心线 (CL): {self.control_limits['MR_chart']['center_line']:.4f}")
        print(f"  上控制限 (UCL): {self.control_limits['MR_chart']['ucl']:.4f}")
        print(f"  下控制限 (LCL): {self.control_limits['MR_chart']['lcl']:.4f}")
        
        print("\n违规点检测:")
        print("I图:")
        i_violations = self.violations['I_chart_violations']
        print(f"  超出控制限: {i_violations['outside_limits'] + 1}" if len(i_violations['outside_limits']) > 0 else "  超出控制限: 无")
        print(f"  接近控制限的点: {i_violations['points_near_limits'] + 1}" if len(i_violations['points_near_limits']) > 0 else "  接近控制限的点: 无")
        print(f"  连续7点在同一侧: {[r+1 for r in i_violations['runs']]}" if len(i_violations['runs']) > 0 else "  连续7点在同一侧: 无")
        print(f"  连续7点持续上升/下降: {[t+1 for t in i_violations['trends']]}" if len(i_violations['trends']) > 0 else "  连续7点持续上升/下降: 无")
        print(f"  混合模式: {[m+1 for m in i_violations['mixtures']]}" if len(i_violations['mixtures']) > 0 else "  混合模式: 无")
        
        print("\nMR图:")
        mr_violations = self.violations['MR_chart_violations']
        print(f"  超出控制限: {mr_violations['outside_limits']}" if len(mr_violations['outside_limits']) > 0 else "  超出控制限: 无")
        print(f"  连续7点在同一侧: {[r+1 for r in mr_violations['runs']]}" if len(mr_violations['runs']) > 0 else "  连续7点在同一侧: 无")
        print(f"  连续7点持续上升/下降: {[t+1 for t in mr_violations['trends']]}" if len(mr_violations['trends']) > 0 else "  连续7点持续上升/下降: 无")
        
        # 总体判定
        total_violations = sum(len(v) for v in i_violations.values()) + sum(len(v) for v in mr_violations.values())
        if total_violations == 0:
            print("\n总体判定: 过程处于统计控制状态 ✓")
        else:
            print("\n总体判定: 过程存在异常，需要调查原因 ✗")
        
        return {
            'stats': stats_info,
            'control_limits': self.control_limits,
            'violations': self.violations,
            'total_violations': total_violations
        }
    
    def import_data_from_csv(self, file_path, column_name=None):
        """
        从CSV文件导入数据
        
        参数:
        file_path: CSV文件路径
        column_name: 要导入的列名，如果为None则使用第一列
        
        返回:
        self: 返回实例本身以支持链式调用
        """
        if not os.path.exists(file_path):
            raise FileNotFoundError(f"文件不存在: {file_path}")
        
        try:
            df = pd.read_csv(file_path)
            
            if column_name is None:
                # 使用第一列
                data = df.iloc[:, 0].values
            else:
                if column_name not in df.columns:
                    raise ValueError(f"列 '{column_name}' 在文件中不存在")
                data = df[column_name].values
            
            # 过滤非数值数据
            data = data[pd.to_numeric(data, errors='coerce').notna()]
            if len(data) == 0:
                raise ValueError("文件中没有有效的数值数据")
            
            self.set_data(data)
            print(f"成功从 {file_path} 导入 {len(data)} 个数据点")
            return self
        except Exception as e:
            raise Exception(f"导入数据失败: {str(e)}")
    
    def save_data_to_csv(self, file_path, column_name='Measurement'):
        """
        将数据保存到CSV文件
        
        参数:
        file_path: 保存路径
        column_name: 列名
        """
        if len(self.data) == 0:
            raise ValueError("没有数据可保存")
        
        df = pd.DataFrame({column_name: self.data})
        df.to_csv(file_path, index_label='Index')
        print(f"数据已保存至: {file_path}")
    
    def generate_sample_data(self, n=30, mean=50, std=2, add_outliers=True, seed=42):
        """
        生成示例数据
        
        参数:
        n: 数据点数
        mean: 正态分布均值
        std: 正态分布标准差
        add_outliers: 是否添加异常点
        seed: 随机种子
        
        返回:
        self: 返回实例本身以支持链式调用
        """
        np.random.seed(seed)
        
        # 生成正态分布数据
        data = np.random.normal(mean, std, n)
        
        # 添加异常点
        if add_outliers and n >= 30:
            # 在数据末尾添加一些异常点
            num_outliers = min(5, n // 6)  # 最多5个异常点
            outlier_indices = np.random.choice(range(n - num_outliers, n), size=num_outliers, replace=False)
            
            for idx in outlier_indices:
                # 随机生成大或小的异常值
                if np.random.random() > 0.5:
                    data[idx] = mean + 5 * std  # 大异常值
                else:
                    data[idx] = mean - 5 * std  # 小异常值
        
        self.set_data(data)
        print(f"已生成 {n} 个示例数据点")
        return self
    
    def check_normality(self):
        """检查数据是否符合正态分布"""
        if self.n < 8:
            return {"status": "数据点太少，无法进行正态性检验", "p_value": None}
        
        # 使用Shapiro-Wilk检验
        stat, p_value = stats.shapiro(self.data)
        
        # 解释结果
        alpha = 0.05
        if p_value > alpha:
            status = "数据符合正态分布 (p值 > 0.05)"
        else:
            status = "数据不符合正态分布 (p值 ≤ 0.05)"
        
        print(f"正态性检验 (Shapiro-Wilk):")
        print(f"  统计量: {stat:.4f}")
        print(f"  p值: {p_value:.4f}")
        print(f"  结论: {status}")
        
        return {
            "status": status,
            "p_value": p_value,
            "statistic": stat
        }

# 示例使用
def demo_imr_chart():
    """演示IMR控制图的使用"""
    print("IMR控制图演示")
    print("=" * 30)
    
    print("\n示例1: 使用随机生成的数据")
    print("-" * 30)
    # 创建IMR控制图实例并生成示例数据
    imr_chart = IMRControlChart().generate_sample_data(n=50, mean=100, std=5, add_outliers=True)
    
    # 进行正态性检验
    normality_result = imr_chart.check_normality()
    
    # 生成摘要
    summary = imr_chart.summary()
    
    # 绘制控制图
    print("\n绘制控制图...")
    imr_chart.plot_control_charts(highlight_violations=True)
    
    # 保存数据示例
    try:
        sample_data_path = "imr_demo_data.csv"
        imr_chart.save_data_to_csv(sample_data_path)
        print(f"\n示例数据已保存至 {sample_data_path}")
        print("\n示例2: 从CSV文件导入数据")
        print("-" * 30)
        print("您可以使用以下代码导入刚才保存的数据:")
        print(f"imr_chart.import_data_from_csv('{sample_data_path}')")
        
        # 实际演示导入数据
        print("\n正在演示数据导入...")
        new_chart = IMRControlChart().import_data_from_csv(sample_data_path)
        print("数据导入成功，准备绘制图表...")
        # 这里可以选择不显示第二个图表，避免过多弹窗
        # new_chart.calculate_control_limits()
        # new_chart.plot_control_charts()
        
        print("\n示例3: 使用自定义数据")
        print("-" * 30)
        print("您可以使用自己的数据:")
        print("custom_data = [100, 102, 98, 101, 99, ...]")
        print("imr_chart = IMRControlChart(custom_data)")
        
    except Exception as e:
        print(f"保存或导入示例数据失败: {str(e)}")

if __name__ == "__main__":
    demo_imr_chart()