import os
import pandas as pd

# 替换为你的CSV文件所在路径
folder_path = r'G:\PINN\PINN4SOH\data\MIT data\2017-05-12'

results = []

for filename in os.listdir(folder_path):
    if filename.endswith('.csv'):
        file_path = os.path.join(folder_path, filename)

        # 使用pandas读取csv文件
        df = pd.read_csv(file_path)

        # 计算行数（不包括首行）
        row_count = len(df.index)

        # 提取数字部分
        number_part = filename.split('-')[-1].replace('.csv', '')

        results.append({'File': number_part, 'Row Count': row_count})

# 转换成DataFrame
results_df = pd.DataFrame(results)

# 确保'File'列是整数类型以便正确排序
results_df['File'] = results_df['File'].astype(int)

# 按照'File'列排序
results_df.sort_values(by='File', inplace=True)

# 将'File'列转回字符串（如果需要在Excel中显示为文本格式）
results_df['File'] = results_df['File'].astype(str)

# 写入结果到Excel文件
output_excel_path = 'file_row_counts1.xlsx'
results_df.to_excel(output_excel_path, index=False, engine='openpyxl')

print(f"结果已保存至 {output_excel_path}")