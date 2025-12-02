# 方法1: 使用字典
your_data = {
    '机A平均值': [10.2, 15.8, 12.1, 8.5, 20.3],
    '机B平均值': [10.5, 15.6, 12.3, 8.7, 20.1]
}

# 方法2: 使用DataFrame
import pandas as pd
your_data = pd.DataFrame({
    '机A平均值': [10.2, 15.8, 12.1, 8.5, 20.3],
    '机B平均值': [10.5, 15.6, 12.3, 8.7, 20.1]
})

# 进行分析
analyzer = MeasurementConsistencyTool()
analyzer.load_data(your_data)
results = analyzer.run_full_analysis()
analyzer.plot_bland_altman()
analyzer.plot_correlation()