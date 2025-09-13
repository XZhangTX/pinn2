import matplotlib.pyplot as plt
import scienceplots
import pandas as pd
import seaborn as sns
import numpy as np
import os
from matplotlib.ticker import FuncFormatter
from matplotlib.lines import Line2D
from sklearn.metrics import mean_absolute_error, mean_squared_error

plt.style.use(['science', 'nature'])

# 设置字体不使用 LaTeX
plt.rcParams['text.usetex'] = False

# 定义颜色映射
colors = ['#b8dff2', '#abeadb', '#ffb2b4', '#7a6fa4']


def calculate_metrics(true_labels, pred_labels):
    """计算评估指标"""
    mae = mean_absolute_error(true_labels, pred_labels)
    rmse = np.sqrt(mean_squared_error(true_labels, pred_labels))
    mape = np.mean(np.abs((true_labels - pred_labels) / true_labels)) * 100
    return mae, mape, rmse


def load_experiment_results(base_path, model_name, num_experiments=10):
    """加载指定模型的所有实验结果"""
    results = {'MAE': [], 'MAPE': [], 'RMSE': []}

    for exp_num in range(1, num_experiments + 1):
        exp_path = os.path.join(base_path, model_name, 'full', f'Experiment{exp_num}')
        true_label_path = os.path.join(exp_path, 'true_label.npy')
        pred_label_path = os.path.join(exp_path, 'pred_label.npy')

        if os.path.exists(true_label_path) and os.path.exists(pred_label_path):
            try:
                true_labels = np.load(true_label_path)
                pred_labels = np.load(pred_label_path)

                mae, mape, rmse = calculate_metrics(true_labels, pred_labels)
                results['MAE'].append(mae)
                results['MAPE'].append(mape / 100)  # 转换为小数形式以匹配原代码格式
                results['RMSE'].append(rmse)
            except Exception as e:
                print(f"Error loading {exp_path}: {e}")
        else:
            print(f"Missing files in {exp_path}")

    return results


# 格式化函数：将y轴数值转换为百分比显示
def percentage_formatter(x, pos):
    return f'{x * 100:.1f}%'


# 设置路径
base_path = r'G:\PINN\PINN4SOH\results of reviewer'
data = 'MIT'

# 创建图形，调整宽度以适应四个模型
fig, ax = plt.subplots(figsize=(8, 4), dpi=200)

df_list = []
models = ['MIT-Ours results', 'MIT-CNN results', 'MIT-BiLSTM results', 'MIT-MLP results']

for model in models:
    # 加载实验结果
    results = load_experiment_results(base_path, model)

    if not results['MAE']:  # 如果没有加载到数据
        print(f"No results found for {model}")
        continue

    # 创建DataFrame
    model_data = []
    for metric in ['MAE', 'MAPE', 'RMSE']:
        for value in results[metric]:
            model_data.append({
                'model': model,
                'metric': metric,
                'error': value
            })

    model_df = pd.DataFrame(model_data)
    df_list.append(model_df)

if not df_list:
    print("No data found. Please check the file paths.")
    exit()

# 合并所有模型的数据
df = pd.concat(df_list, axis=0)
df = df.reset_index(drop=True)

# 将metric转换为数值编码以便绘图
metric_mapping = {'MAE': 0, 'MAPE': 1, 'RMSE': 2}
df['metric_code'] = df['metric'].map(metric_mapping)

# 绘制小提琴图
sns.violinplot(x='metric_code', y='error', hue='model', data=df,
               scale='count',
               inner='point',
               dodge=True,
               saturation=1,
               palette=colors,
               linewidth=0,
               ax=ax)

# 添加均值线、标准差线及数值标签
models = ['MIT-Ours results', 'MIT-CNN results', 'MIT-BiLSTM results', 'MIT-MLP results']

# 获取seaborn自动生成的小提琴图位置
# 当有4个模型时，seaborn会在每个metric位置周围生成4个小提琴
for i, metric in enumerate(['MAE', 'MAPE', 'RMSE']):
    for j, model in enumerate(models):
        model_data = df[(df['model'] == model) & (df['metric_code'] == i)]['error']
        if not model_data.empty:
            model_mean = model_data.mean()
            model_std = model_data.std()

            # 根据seaborn的dodge布局计算精确位置
            # seaborn在dodge=True时，4个模型的相对位置大约是：
            n_models = len(models)
            width = 0.8  # seaborn默认的总宽度
            positions = []

            if n_models == 4:
                # 四个模型的精确位置偏移
                offsets = [-0.3, -0.1, 0.1, 0.3]
                x_pos = i + offsets[j]
            else:
                # 通用计算方法
                model_width = width / n_models
                x_pos = i - width / 2 + model_width / 2 + j * model_width

            # 标准差线（垂直线）
            std_line_y = [model_mean - model_std, model_mean + model_std]
            ax.plot([x_pos, x_pos], std_line_y,
                    color='black', linestyle='-', linewidth=0.5)

            # 均值线（水平线）
            line_half_width = 0.06  # 固定的线长度
            ax.plot([x_pos - line_half_width, x_pos + line_half_width], [model_mean, model_mean],
                    color='red', linestyle='-', linewidth=0.8)

            # 格式化数值标签
            mean_text = f'{model_mean * 100:.2f}%'
            std_text = f'±{model_std * 100:.2f}%'

            # 均值标签位置
            mean_label_y = model_mean + abs(model_mean) * 0.05
            std_label_y = model_mean - abs(model_mean) * 0.1 if model_mean > 0 else model_mean - abs(model_mean) * 0.1

            # 添加均值标签
            ax.text(x_pos, mean_label_y, mean_text,
                    ha='center', va='bottom', fontsize=7, color='black', weight='bold',
                    bbox=dict(facecolor='white', alpha=0.8, edgecolor='none', pad=1),
                    zorder=10)

            # 添加标准差标签
            ax.text(x_pos, std_label_y, std_text,
                    ha='center', va='top', fontsize=6, color='black',
                    bbox=dict(facecolor='white', alpha=0.7, edgecolor='none', pad=1),
                    zorder=10)

# 设置 x 轴标签
ax.set_xticklabels(['MAE', 'MAPE', 'RMSE'])
ax.set_xlabel(None)

# 设置 y 轴格式为百分比
ax.yaxis.set_major_formatter(FuncFormatter(percentage_formatter))
ax.set_ylabel("Error (%)")

# 设置标题
ax.set_title(f'{data} dataset')

# 关闭默认图例
if ax.get_legend():
    ax.get_legend().remove()

# 添加图例
legend_elements = []
legend_labels = ['Ours', 'CNN', 'BiLSTM', 'MLP']
for i, label in enumerate(legend_labels):
    legend_elements.append(
        plt.Rectangle((0, 0), 1, 1, facecolor=colors[i], label=label)
    )

# 添加均值和标准差线的图例
legend_elements.extend([
    Line2D([0], [0], color='red', linestyle='-', linewidth=1, label='Mean'),
    Line2D([0], [0], color='black', linestyle='-', linewidth=1, label='Mean ± Std')
])

# 在右上角添加图例，并且缩小图例的整体大小
ax.legend(handles=legend_elements,
          loc='upper left',  # 图例位置设置为右上角
          fontsize=8,  # 减小字体大小到8
          frameon=True,  # 显示图例边框
          fancybox=True,  # 圆角边框
          shadow=True,  # 添加阴影效果
          handlelength=1.0,  # 缩小图标长度
          handletextpad=0.4,  # 缩小图标与文字之间的距离
          ncol=2)  # 分两列显示图例以节省空间

# 调整布局并保存图像
plt.tight_layout()
plt.savefig('MIT_small_sample_violin_plot.png', dpi=300, bbox_inches='tight')
plt.show()

# 打印统计信息
print("\n=== Small Sample Results Summary ===")
for model in models:
    print(f"\n{model} Model:")
    model_results = load_experiment_results(base_path, model)
    if model_results['MAE']:
        for metric in ['MAE', 'MAPE', 'RMSE']:
            values = model_results[metric]
            if metric == 'MAPE':
                mean_val = np.mean(values) * 100
                std_val = np.std(values) * 100
                print(f"  {metric}: {mean_val:.2f}% ± {std_val:.2f}%")
            else:
                mean_val = np.mean(values)
                std_val = np.std(values)
                print(f"  {metric}: {mean_val:.4f} ± {std_val:.4f}")