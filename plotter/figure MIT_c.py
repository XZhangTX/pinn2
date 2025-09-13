import pandas as pd
import os
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import scienceplots

# 设置绘图风格
plt.style.use(['science', 'nature'])
plt.rcParams['text.usetex'] = False

# 定义 MIT 数据集路径
mit_paths = [
    '../data/MIT data/2017-05-12',
    '../data/MIT data/2017-06-30',
    '../data/MIT data/2018-04-12'
]

# 定义颜色、标记和图例
colors = ['#80A6E2', '#7BDFF2', '#FBDD85', '#F46F43', '#403990', '#CF3D3E']
markers = ['o', 'v', 'D', 'p', 's', '^']
legends = ['batch 1', 'batch 2', 'batch 3', 'batch 4', 'batch 5', 'batch 6']

# 创建图形
fig, ax = plt.subplots(figsize=(4, 2), dpi=200)
line_width = 1.0

# 遍历 MIT 数据集路径并绘制曲线
for i, mit_path in enumerate(mit_paths):
    files = os.listdir(mit_path)
    for f in files:
        path = os.path.join(mit_path, f)
        try:
            data = pd.read_csv(path)
            capacity = data['capacity'].values
            ax.plot(capacity[1:], color=colors[i], alpha=1, linewidth=line_width,
                    marker=markers[i], markersize=2, markevery=50, label=f'{mit_path[-10:]}')
        except Exception as e:
            print(f"Error processing file {f}: {e}")

# 设置坐标轴标签
ax.set_xlabel('Cycle')
ax.set_ylabel('Capacity (Ah)')

# 设置 y 轴范围
ax.set_ylim([0.5, 1.5])

# 自定义图例
custom_lines = [
    Line2D([0], [0], color=colors[i], linewidth=line_width, marker=markers[i], markersize=2.5)
    for i in range(len(mit_paths))
]
ax.legend(custom_lines, [path[-10:] for path in mit_paths], loc='upper right',
          bbox_to_anchor=(1.0, 1), frameon=False,
          ncol=1, fontsize=6)

# 调整布局并显示图形
plt.tight_layout()
plt.show()

# 如果需要保存图形，取消注释以下代码
plt.savefig('MIT_trajectory.png', format='png')