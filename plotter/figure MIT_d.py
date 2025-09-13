import matplotlib.pyplot as plt
import scienceplots
import pandas as pd
import seaborn as sns
from matplotlib.ticker import FuncFormatter
from matplotlib.lines import Line2D

plt.style.use(['science', 'nature'])

# 设置字体不使用 LaTeX
plt.rcParams['text.usetex'] = False

# 定义颜色映射
colors = ['#b8dff2', '#abeadb', '#ffb2b4']

# 只处理 MIT 数据集
data = 'MIT'
batches = [0]  # MIT 只有一个批次

# 创建图形
fig, ax = plt.subplots(figsize=(6, 4), dpi=200)

for batch in batches:
    df_list = []
    for model in ['Ours', 'MLP', 'CNN']:
        # 加载数据
        try:
            df1 = pd.read_excel(f'../results analysis/processed results/{model}-{data}-results.xlsx',
                                engine='openpyxl',
                                sheet_name=f'battery_mean_{batch}')
        except FileNotFoundError:
            print(f"File not found for {model} on {data} batch {batch}")
            continue

        df1['model'] = [model] * df1.shape[0]
        melted_df1 = pd.melt(df1, id_vars=['model'],
                             value_vars=['MAE', 'MAPE', 'RMSE'],
                             var_name='metric', value_name='error')
        df_list.append(melted_df1)

    # 合并所有模型的数据
    df = pd.concat(df_list, axis=0)
    df = df.reset_index()
    df.drop('index', axis=1, inplace=True)
    df['metric'] = df['metric'].astype('category').cat.set_categories(['MAE', 'MAPE', 'RMSE']).cat.codes

    # 绘制小提琴图
    sns.violinplot(x='metric', y='error', hue='model', data=df,
                   scale='count',
                   inner='point',
                   dodge=True,
                   saturation=1,
                   palette=colors,
                   linewidth=0,
                   ax=ax)

    # 添加均值线、标准差线及数值标签
    for i, metric in enumerate(['MAE', 'MAPE', 'RMSE']):
        for model in ['Ours', 'MLP', 'CNN']:
            model_data = df[(df['model'] == model) & (df['metric'] == i)]['error']
            if not model_data.empty:
                model_mean = model_data.mean()
                model_std = model_data.std()

                offset = 0.27
                x_pos = i + (model == 'CNN') * offset - (model == 'Ours') * offset

                # 标准差线
                std_line_y = [model_mean - model_std, model_mean + model_std]
                ax.plot([x_pos, x_pos], std_line_y,
                        color='black', linestyle='-', linewidth=0.5)

                # 标准差数值标签

                std_text = f'±{model_std * 100:.2f}%'
                std_label_y_pos = model_mean - 0.00018  # 稍微偏移一点
                ax.text(x_pos, std_label_y_pos, std_text,
                        ha='center', va='bottom', fontsize=6, color='black',
                        bbox=dict(facecolor='white', alpha=0.7, edgecolor='none', pad=1),
                        zorder=10)

                # 均值线
                ax.plot([x_pos - 0.1, x_pos + 0.1], [model_mean, model_mean],
                        color='red', linestyle='-', linewidth=0.6)

                # 均值数值标签
                mean_text = f'{model_mean * 100:.2f}%'
                mean_label_y_pos = model_mean + 0.00005
                ax.text(x_pos, mean_label_y_pos, mean_text,
                        ha='center', va='bottom', fontsize=7, color='black', weight='bold',
                        bbox=dict(facecolor='white', alpha=0.7, edgecolor='none', pad=1),
                        zorder=10)

    # 设置 x 轴标签
    ax.set_xticklabels(['MAE', 'MAPE', 'RMSE'])
    ax.set_xlabel(None)

    # 设置 y 轴格式为百分比
    def percentage(x, pos):
        return f'{x * 100:.1f}%'

    ax.yaxis.set_major_formatter(FuncFormatter(percentage))

    # 在 y 轴顶端添加百分号文本标签
    x_min, x_max = ax.get_xlim()
    y_max = ax.get_ylim()[1]
    ax.annotate('(\%)', xy=(x_min, y_max), xytext=(-2, 3),
                textcoords='offset points', ha='center', fontsize=8)

    # 设置标题和标签
    ax.set_title(f'{data} dataset')
    ax.set_ylabel("Error")

    # 关闭图例
    ax.get_legend().remove()

# 添加图例
handles = []
for c in colors:
    box = plt.Rectangle((0, 0), 1, 1, fc=c)
    handles.append(box)
mean_line = Line2D([0], [0], color='red', linestyle='-', linewidth=1)
std_line = Line2D([0, 0], [0, 1], color='black', linestyle='-', linewidth=1)
handles.append(mean_line)
handles.append(std_line)
legend_labels = ['Ours', 'MLP', 'CNN', 'Mean', 'Mean ± Std']

ax.legend(handles=handles, labels=legend_labels, loc='upper right',
          handlelength=1, handleheight=1, fontsize=8)

# 调整布局并保存图像
plt.tight_layout()
plt.savefig('MIT_violin_plot_with_values_and_std.png', dpi=300, bbox_inches='tight')
plt.show()