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

# 定义颜色映射 - 保持原有颜色
colors = ['#b8dff2', '#abeadb', '#ffb2b4','#7a6fa4']


def calculate_metrics(true_labels, pred_labels):
    """计算评估指标"""
    mae = mean_absolute_error(true_labels, pred_labels)
    rmse = np.sqrt(mean_squared_error(true_labels, pred_labels))
    mape = np.mean(np.abs((true_labels - pred_labels) / true_labels)) * 100
    return mae, mape, rmse


def load_experiment_results(base_path, model_name, battery_num, num_experiments=10):
    """加载指定模型和电池数量的所有实验结果"""
    results = {'MAE': [], 'MAPE': [], 'RMSE': []}

    for exp_num in range(1, num_experiments + 1):
        exp_path = os.path.join(base_path, f'MIT results (small sample {battery_num})',
                                model_name, f'battery{battery_num}', f'Experiment{exp_num}')
        true_label_path = os.path.join(exp_path, 'true_label.npy')
        pred_label_path = os.path.join(exp_path, 'pred_label.npy')

        if os.path.exists(true_label_path) and os.path.exists(pred_label_path):
            try:
                true_labels = np.load(true_label_path)
                pred_labels = np.load(pred_label_path)

                mae, mape, rmse = calculate_metrics(true_labels, pred_labels)
                results['MAE'].append(mae)
                results['MAPE'].append(mape / 100)  # 转换为小数形式
                results['RMSE'].append(rmse)
            except Exception as e:
                print(f"Error loading {exp_path}: {e}")
        else:
            print(f"Missing files in {exp_path}")

    return results


def create_single_metric_plot(metric='MAE'):
    """为单个指标创建小提琴图"""

    # 设置路径
    base_path = r'G:\PINN\PINN4SOH\results_small2'
    battery_nums = [2, 3, 4]
    models = ['PINN', 'MLP', 'CNN','BiLSTM']  # 添加BiLSTM模型
    # models = ['PINN', 'BiLSTM']

    # 收集指定指标的数据
    all_data = []

    for model in models:
        for battery_num in battery_nums:
            results = load_experiment_results(base_path, model, battery_num)

            if results[metric]:  # 如果有数据
                for value in results[metric]:
                    all_data.append({
                        'model': f'{model}' if model != 'PINN' else 'Ours',  # 将PINN重命名为Ours
                        'battery_num': f'{battery_num} batteries',
                        'error': value
                    })

    if not all_data:
        print(f"No data found for {metric}. Please check the file paths.")
        return None

    # 创建DataFrame
    df = pd.DataFrame(all_data)

    # 创建图形
    fig, ax = plt.subplots(1, 1, figsize=(10, 6), dpi=200)

    # 创建小提琴图
    model_order = ['PINN', 'MLP', 'CNN','BiLSTM']
    sns.violinplot(
        data=df,
        x='model',
        y='error',
        hue='battery_num',
        ax=ax,
        scale='count',
        inner='point',
        dodge=True,
        saturation=1,
        palette=colors,
        linewidth=0,
        order=model_order
    )

    # 添加均值线和标准差线
    unique_models = df['model'].unique()
    unique_batteries = df['battery_num'].unique()

    for j, model in enumerate(model_order):
        if model in unique_models:
            base_x = j
            # 为每个电池数量计算x位置偏移
            for k, battery in enumerate(['2 batteries', '3 batteries', '4 batteries']):
                if battery in unique_batteries:
                    offset = (k - 1) * 0.27  # 调整偏移量
                    x_pos = base_x + offset

                    # 获取该模型和电池数量的数据
                    model_battery_data = df[
                        (df['model'] == model) &
                        (df['battery_num'] == battery)
                        ]['error']

                    if not model_battery_data.empty:
                        model_mean = model_battery_data.mean()
                        model_std = model_battery_data.std()

                        # 绘制标准差线
                        std_line_y = [model_mean - model_std, model_mean + model_std]
                        ax.plot([x_pos, x_pos], std_line_y,
                                color='black', linestyle='-', linewidth=0.5)

                        # 绘制均值线
                        ax.plot([x_pos - 0.08, x_pos + 0.08], [model_mean, model_mean],
                                color='red', linestyle='-', linewidth=0.8)

                        # 添加数值标签
                        if metric == 'MAPE':
                            mean_text = f'{model_mean * 100:.2f}%'
                            std_text = f'±{model_std * 100:.2f}%'
                        else:
                            mean_text = f'{model_mean:.4f}'
                            std_text = f'±{model_std:.4f}'

                        # 均值标签位置
                        mean_label_y = model_mean + abs(model_mean) * 0.05
                        std_label_y = model_mean - abs(model_mean) * 0.1 if model_mean > 0 else model_mean - abs(
                            model_mean) * 0.1

                        # 添加均值标签
                        ax.text(x_pos, mean_label_y, mean_text,
                                ha='center', va='bottom', fontsize=8, color='black', weight='bold',
                                bbox=dict(facecolor='white', alpha=0.8, edgecolor='none', pad=1),
                                zorder=10)

                        # 添加标准差标签
                        ax.text(x_pos, std_label_y, std_text,
                                ha='center', va='top', fontsize=7, color='black',
                                bbox=dict(facecolor='white', alpha=0.7, edgecolor='none', pad=1),
                                zorder=10)

    # 设置标题和标签
    ax.set_title(f'MIT dataset - {metric}', fontsize=14, fontweight='bold')
    ax.set_xlabel('Model', fontsize=12)
    ax.set_ylabel('Error', fontsize=12)

    # 移除默认图例
    if ax.get_legend():
        ax.get_legend().remove()

    # 添加图例
    legend_elements = []
    battery_labels = ['2 batteries', '3 batteries', '4 batteries']
    for i, battery_label in enumerate(battery_labels):
        legend_elements.append(
            plt.Rectangle((0, 0), 1, 1, facecolor=colors[i],
                          label=battery_label)
        )

    # 添加均值和标准差线的图例
    legend_elements.extend([
        Line2D([0], [0], color='red', linestyle='-', linewidth=1, label='mean'),
        Line2D([0], [0], color='black', linestyle='-', linewidth=1, label='mean ± std')
    ])

    # 在右上角添加图例
    ax.legend(handles=legend_elements, loc='upper right',
              fontsize=10, frameon=True, fancybox=True, shadow=True)

    # 调整布局
    plt.tight_layout()

    # 保存图像
    plt.savefig(f'MIT_{metric}_violin_plot.png', dpi=300, bbox_inches='tight')
    plt.show()

    return fig


def create_all_metric_plots():
    """创建所有指标的独立小提琴图"""

    metrics = ['MAE', 'MAPE', 'RMSE']

    print("Creating separate violin plots for each metric...")

    for metric in metrics:
        print(f"\nCreating {metric} plot...")
        fig = create_single_metric_plot(metric)
        if fig is not None:
            print(f"{metric} plot saved as MIT_{metric}_violin_plot.png")
        else:
            print(f"Failed to create {metric} plot")


def print_summary_statistics():
    """打印汇总统计信息"""
    base_path = r'G:\PINN\PINN4SOH\results_small2'
    battery_nums = [2, 3, 4]
    models = ['PINN', 'MLP', 'CNN','BiLSTM']

    print("\n" + "=" * 80)
    print("SUMMARY STATISTICS - MIT DATASET")
    print("=" * 80)

    for metric in ['MAE', 'MAPE', 'RMSE']:
        print(f"\n{metric}:")
        print("-" * 50)
        print(f"{'Model':<8} {'2 Batteries':<15} {'3 Batteries':<15} {'4 Batteries':<15}")
        print("-" * 50)

        for model in models:
            model_name = 'Ours' if model == 'PINN' else model
            row = f"{model_name:<8} "

            for battery_num in battery_nums:
                results = load_experiment_results(base_path, model, battery_num)

                if results['MAE']:
                    if metric == 'MAPE':
                        mean_val = np.mean(results[metric]) * 100
                        std_val = np.std(results[metric]) * 100
                        cell_text = f"{mean_val:.2f}±{std_val:.2f}%"
                    else:
                        mean_val = np.mean(results[metric])
                        std_val = np.std(results[metric])
                        cell_text = f"{mean_val:.4f}±{std_val:.4f}"
                else:
                    cell_text = "No data"

                row += f"{cell_text:<15} "

            print(row)


if __name__ == "__main__":
    # 创建所有指标的独立图
    create_all_metric_plots()

    print("\nGenerating summary statistics...")
    print_summary_statistics()

    print("\nAll visualizations completed!")