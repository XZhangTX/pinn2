'''
绘制 MIT 数据集的预测结果
English:
Plot the prediction results of the MIT dataset
'''
import numpy as np
import matplotlib.pyplot as plt
import scienceplots
from sklearn.metrics import r2_score

# 设置绘图风格
plt.style.use(['science', 'nature'])

# 禁用 LaTeX 渲染
plt.rcParams['text.usetex'] = False

# 定义颜色映射
color_list = [
    '#74AED4',
    '#7BDFF2',
    '#FBDD85',
    '#F46F43',
    '#CF3D3E'
]
colors = plt.cm.colors.LinearSegmentedColormap.from_list(
    'custom_cmap', color_list, N=256
)

# 只绘制 MIT 数据集的结果
data = 'MIT'
batches = [0]  # MIT 只有一个批次

for batch in batches:
    # 读取数据
    # root = f'../results_small2/MIT results (small sample 4)/CNN/battery4/Experiment1/'
    # root = fr'../results_small2/MIT results (small sample 2)/MLP/battery2/Experiment1/'
    # root = fr'../results_small2/MIT results (small sample 7)/BiLSTM/battery7/Experiment4/'
    # root = f'../results of reviewer/MIT-Ours results/full/Experiment3/'
    # root = f'../results/Ours/MIT results/Experiment1/'
    # root = f'../revise_results/MIT results/Experiment1/'
    root = fr'../results_small2/MIT results (small sample 13)/MLP/battery13/Experiment1/'
    title_base = f'{data} dataset'

    try:
        pred_label = np.load(root + 'pred_label.npy')
        true_label = np.load(root + 'true_label.npy')
    except FileNotFoundError:
        print(f"File not found for {data} batch {batch}")
        continue

    # 计算 R² 分数

    r2 = r2_score(true_label, pred_label)

    # 更新标题以包含 R² 值
    title = f'{title_base}, R² = {r2:.4f}'

    # 计算绝对误差
    error = np.abs(pred_label - true_label)
    vmin, vmax = error.min(), error.max()

    # 设置坐标轴范围
    lims = {'HUST': [0.79, 1.105],
            'MIT': [0.79, 1.005],
            'XJTU': [0.79, 1.005],
            'TJU': [0.69, 0.97]}

    # 创建图形
    fig, ax = plt.subplots(figsize=(6, 6), dpi=150)

    # 绘制散点图
    sc = ax.scatter(true_label, pred_label, c=error, cmap=colors, s=5, alpha=0.7, vmin=0, vmax=0.1)

    # 添加对角线
    ax.plot([0.65, 1.15], [0.65, 1.15], '--', c='#ff4d4e', alpha=1, linewidth=1)

    # 设置图形属性
    ax.set_aspect('equal')
    ax.set_xlabel('True SOH')
    ax.set_ylabel('Prediction')

    ax.set_xticks([0.7, 0.75, 0.8, 0.85, 0.9, 0.95, 1.0, 1.05, 1.1])
    ax.set_yticks([0.7, 0.75, 0.8, 0.85, 0.9, 0.95, 1.0, 1.05, 1.1])

    ax.set_xlim(lims[data])
    ax.set_ylim(lims[data])

    # 设置标题（包含 R² 值）
    ax.set_title(title)

    # 添加颜色条
    cbar = fig.colorbar(sc, ax=ax, label='Absolute error', fraction=0.046, pad=0.04)

# 调整布局并显示图形
plt.tight_layout()
plt.show()