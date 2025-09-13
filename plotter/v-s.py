import matplotlib.pyplot as plt
import pandas as pd

# 读取CSV文件
df = pd.read_csv(r'G:\PINN\PINN4SOH\data\MIT data\2017-05-12\2017-05-12_battery-1.csv')
df1= pd.read_csv(r'G:\PINN\PINN4SOH\data\MIT data\2017-05-12\2017-05-12_battery-2.csv')
df['cycle_index'] = range(1, len(df) + 1)
df1['cycle_index'] = range(1, len(df1) + 1)
plt.figure(figsize=(12, 6))
plt.plot(df['cycle_index'], df['voltage skewness'], label='Voltage Skewness', color='skyblue')
plt.plot(df1['cycle_index'], df1['voltage skewness'], label='Voltage Skewness', color='orange')
plt.title('Voltage Skewness Over Time')
plt.xlabel('Time')
plt.ylabel('Voltage Skewness')
plt.xticks(rotation=45)  # 旋转x轴标签以便显示时间
plt.tight_layout()
plt.legend()
plt.grid(True)
plt.show()