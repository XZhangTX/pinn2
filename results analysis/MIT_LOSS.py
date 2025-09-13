import pandas as pd
import numpy as np
import os
import sys

sys.path.append(r'G:\PINN\PINN4SOH')
from utils.util import eval_metrix
import matplotlib.pyplot as plt
import scienceplots

plt.style.use('science')
plt.rcParams['text.usetex'] = False
colors = ['#abeadb', '#ffb2b4']


class Results:
    def __init__(self, model_configs):
        """
        初始化多模型结果分析器
        model_configs: dict, 格式为 {'model_name': 'path_to_results'}
        例如: {'PINN': '../results/PINN/', 'Other_Model': '../results/Other/'}
        """
        self.model_configs = model_configs
        self.current_model = None
        self.current_root = None
        self.log_dir = None
        self.pred_label = None
        self.true_label = None

    def _update_experiments(self, model_name, e):
        """更新当前模型和实验路径"""
        self.current_model = model_name
        self.current_root = self.model_configs[model_name]
        experiment = 'Experiment' + str(e)
        self.log_dir = os.path.join(self.current_root, experiment, 'logging.txt')
        self.pred_label = os.path.join(self.current_root, experiment, 'pred_label.npy')
        self.true_label = os.path.join(self.current_root, experiment, 'true_label.npy')

    def parser_log_pinn(self):
        """解析PINN模型的日志格式"""
        data_dict = {}
        with open(self.log_dir, 'r') as f:
            lines = f.readlines()

        # 解析超参数
        for line in lines:
            if 'CRITICAL' in line:
                params = line.split('\t')[-1].split('\n')[0]
                if ':' in params:
                    k, v = params.split(':', 1)
                    data_dict[k] = v

        # 解析loss
        train_total_loss = []
        train_epochs = []
        valid_data_loss = []
        valid_epochs = []
        test_mse = []
        test_epoch = []

        for i in range(len(lines)):
            line = lines[i]

            # PINN格式: [Train] epoch:1, lr:0.002000, total loss:0.118741
            if ('[train] epoch:1 iter:1 data' in line or '[Train]' in line) and 'total loss:' in line:
                try:
                    loss_value = float(line.split('total loss:')[1].strip())
                    train_total_loss.append(loss_value)
                    # 提取epoch信息
                    if 'epoch:' in line:
                        epoch_num = int(line.split('epoch:')[1].split(',')[0])
                        train_epochs.append(epoch_num)
                    else:
                        train_epochs.append(len(train_total_loss))
                except (IndexError, ValueError):
                    continue

            # PINN格式: [Valid] epoch:1, MSE: 0.002721750643104315
            elif '[Valid]' in line and 'MSE:' in line:
                try:
                    loss_value = float(line.split('MSE:')[1].split(',')[0].strip())
                    valid_data_loss.append(loss_value)
                    # 提取epoch信息
                    if 'epoch:' in line:
                        epoch_num = int(line.split('epoch:')[1].split(',')[0])
                        valid_epochs.append(epoch_num)
                    else:
                        valid_epochs.append(len(valid_data_loss))
                except (IndexError, ValueError):
                    continue

            # PINN格式: [Test] MSE: 0.00314157, MAE: 0.040809, MAPE: 0.046942, RMSE: 0.056050
            elif '[Test]' in line and 'MSE:' in line:
                try:
                    test_mse.append(float(line.split('MSE:')[1].split(',')[0].strip()))
                    test_epoch.append(len(test_mse))  # 使用序号作为epoch
                except (IndexError, ValueError):
                    continue

        data_dict['train_total_loss'] = train_total_loss
        data_dict['train_epochs'] = train_epochs
        data_dict['valid_data_loss'] = valid_data_loss
        data_dict['valid_epochs'] = valid_epochs
        data_dict['test_mse'] = test_mse
        data_dict['test_epoch'] = test_epoch

        # 解析数据路径
        self._parse_data_paths(lines, data_dict)
        return data_dict

    def parser_log_other(self):
        """解析其他模型的日志格式（原始格式）"""
        data_dict = {}
        with open(self.log_dir, 'r') as f:
            lines = f.readlines()

        # 解析超参数
        for line in lines:
            if 'CRITICAL' in line:
                params = line.split('\t')[-1].split('\n')[0]
                if ':' in params:
                    k, v = params.split(':', 1)
                    data_dict[k] = v

        # 解析loss
        train_total_loss = []
        train_epochs = []
        valid_data_loss = []
        valid_epochs = []
        test_mse = []
        test_epoch = []

        for i in range(len(lines)):
            line = lines[i]

            # 其他模型格式: 包含data loss
            if ('[train] epoch:1 iter:1 data' in line or '[Train]' in line) and 'data loss:' in line:
                try:
                    loss_value = float(line.split('data loss:')[1].split('\n')[0])
                    train_total_loss.append(loss_value)
                    # 提取epoch信息
                    if 'epoch:' in line:
                        epoch_num = int(line.split('epoch:')[1].split(',')[0])
                        train_epochs.append(epoch_num)
                    else:
                        train_epochs.append(len(train_total_loss))
                except (IndexError, ValueError):
                    continue

            elif '[Valid]' in line and 'data loss:' in line:
                try:
                    loss_value = float(line.split('data loss:')[1].split('\n')[0])
                    valid_data_loss.append(loss_value)
                    # 提取epoch信息
                    if 'epoch:' in line:
                        epoch_num = int(line.split('epoch:')[1].split(',')[0])
                        valid_epochs.append(epoch_num)
                    else:
                        valid_epochs.append(len(valid_data_loss))
                except (IndexError, ValueError):
                    continue

            elif '[Test]' in line and 'MSE:' in line:
                try:
                    test_mse.append(float(line.split('MSE:')[1].split(',')[0]))
                    if i > 0 and 'epoch:' in lines[i - 1]:
                        test_epoch.append(int(lines[i - 1].split('epoch:')[1].split(',')[0]))
                    else:
                        test_epoch.append(len(test_mse))
                except (IndexError, ValueError):
                    continue

        data_dict['train_total_loss'] = train_total_loss
        data_dict['train_epochs'] = train_epochs
        data_dict['valid_data_loss'] = valid_data_loss
        data_dict['valid_epochs'] = valid_epochs
        data_dict['test_mse'] = test_mse
        data_dict['test_epoch'] = test_epoch

        # 解析数据路径
        self._parse_data_paths(lines, data_dict)
        return data_dict

    def _parse_data_paths(self, lines, data_dict):
        """解析数据路径"""
        if len(lines) > 1:
            line1 = lines[1]
            if '.csv' in line1:
                try:
                    line = line1[1:-2]
                    line_list = line.replace('data/MIT data/', '').replace('.csv', '').replace('\'', '').split(', ')
                    data_dict['IDs_1'] = line_list
                except Exception:
                    pass

        if len(lines) > 3:
            line2 = lines[3]
            if '.csv' in line2:
                try:
                    line = line2[1:-2]
                    line_list = line.replace('data/MIT data/', '').replace('.csv', '').replace('\'', '').split(', ')
                    for i in range(len(line_list)):
                        line_list[i] = line_list[i].split('\\')[-1]
                    data_dict['IDs_2'] = line_list
                except Exception:
                    pass

    def parser_log(self, model_name):
        """根据模型名称选择对应的解析器"""
        if model_name == 'PINN':
            return self.parser_log_pinn()
        else:
            return self.parser_log_other()

    def parser_label(self):
        """解析预测标签（通用）"""
        pred_label = np.load(self.pred_label).reshape(-1)
        true_label = np.load(self.true_label).reshape(-1)
        [MAE, MAPE, MSE, RMSE] = eval_metrix(pred_label, true_label)

        pred_label_list = []
        true_label_list = []
        MAE_list = []
        MAPE_list = []
        MSE_list = []
        RMSE_list = []

        diff = np.diff(true_label)
        split_point = np.where(diff > 0.05)[0]
        local_minima = np.concatenate((split_point, [len(true_label)]))

        start = 0
        for i in range(len(local_minima)):
            end = local_minima[i]
            pred_i = pred_label[start:end]
            true_i = true_label[start:end]
            [MAE_i, MAPE_i, MSE_i, RMSE_i] = eval_metrix(pred_i, true_i)
            start = end + 1

            pred_label_list.append(pred_i)
            true_label_list.append(true_i)
            MAE_list.append(MAE_i)
            MAPE_list.append(MAPE_i)
            MSE_list.append(MSE_i)
            RMSE_list.append(RMSE_i)

        results_dict = {
            'pred_label': pred_label_list,
            'true_label': true_label_list,
            'MAE': MAE_list,
            'MAPE': MAPE_list,
            'RMSE': RMSE_list
        }
        return results_dict

    def get_test_results(self, model_name, e):
        """获取指定模型和实验的测试结果"""
        self._update_experiments(model_name, e)
        log_dict = self.parser_log(model_name)
        results_dict = self.parser_label()

        # 添加通道信息
        if 'IDs_2' in log_dict:
            results_dict['channel'] = log_dict['IDs_2']
        else:
            # 如果没有通道信息，生成默认通道名
            results_dict['channel'] = [f'Battery_{i + 1}' for i in range(len(results_dict['MAE']))]

        # 添加训练信息
        results_dict['train_loss'] = log_dict.get('train_total_loss', [])
        results_dict['train_epochs'] = log_dict.get('train_epochs', [])
        results_dict['valid_loss'] = log_dict.get('valid_data_loss', [])
        results_dict['valid_epochs'] = log_dict.get('valid_epochs', [])

        return results_dict

    def debug_experiment_data(self, model_name, experiment_num):
        """调试函数：检查实验数据结构"""
        try:
            res = self.get_test_results(model_name, experiment_num)
            print(f"\n=== Debug {model_name} Experiment {experiment_num} ===")
            for key, value in res.items():
                if isinstance(value, list):
                    print(f"{key}: length={len(value)}, type=list")
                    if value:  # 如果列表不为空
                        print(f"  First few values: {value[:min(3, len(value))]}")
                elif isinstance(value, np.ndarray):
                    print(f"{key}: shape={value.shape}, type=ndarray")
                else:
                    print(f"{key}: {type(value)}")
            return res
        except Exception as e:
            print(f"Error debugging {model_name} experiment {experiment_num}: {e}")
            return None

    def get_model_battery_average(self, model_name, num_experiments=10):
        """获取指定模型所有实验的电池平均结果"""
        df_mean_values = []
        for e in range(1, num_experiments + 1):
            try:
                res = self.get_test_results(model_name, e)

                # 检查关键指标是否存在且长度一致
                required_metrics = ['MAE', 'MAPE', 'RMSE']
                if not all(metric in res for metric in required_metrics):
                    print(f"Warning: Missing metrics in {model_name} experiment {e}")
                    continue

                # 检查所有指标列表长度是否一致
                lengths = [len(res[metric]) for metric in required_metrics]
                if len(set(lengths)) > 1:
                    print(f"Warning: Inconsistent metric lengths in {model_name} experiment {e}: {lengths}")
                    continue

                # 创建DataFrame并计算均值
                metrics_dict = {metric: res[metric] for metric in required_metrics}
                df_i = pd.DataFrame(metrics_dict)
                df_i_mean = df_i.mean(axis=0)
                df_mean_values.append(df_i_mean.values)

            except Exception as ex:
                print(f"Warning: Could not process {model_name} experiment {e}: {ex}")
                continue

        if not df_mean_values:
            print(f"Warning: No valid experiments found for {model_name}")
            return pd.DataFrame()

        df_mean_values = np.array(df_mean_values)
        df_mean = pd.DataFrame(df_mean_values, columns=['MAE', 'MAPE', 'RMSE'])
        df_mean.insert(0, 'experiment', range(1, len(df_mean_values) + 1))
        df_mean.insert(0, 'model', model_name)
        return df_mean

    def get_all_models_comparison(self, num_experiments=10):
        """获取所有模型的对比结果"""
        all_results = []
        for model_name in self.model_configs.keys():
            model_results = self.get_model_battery_average(model_name, num_experiments)
            if not model_results.empty:
                all_results.append(model_results)

        if all_results:
            return pd.concat(all_results, ignore_index=True)
        else:
            return pd.DataFrame()


def plot_training_loss_comparison(results_dict_list, model_names, experiment_num, max_epochs=30):
    """绘制多模型训练损失对比图 - 限制为前max_epochs个epoch"""
    plt.figure(figsize=(15, 8))

    # 创建两个子图：训练损失和验证损失
    plt.subplot(1, 2, 1)
    for i, (results_dict, model_name) in enumerate(zip(results_dict_list, model_names)):
        if 'train_loss' in results_dict and results_dict['train_loss']:
            epochs = results_dict.get('train_epochs', range(1, len(results_dict['train_loss']) + 1))
            losses = results_dict['train_loss']

            # 限制为前max_epochs个epoch
            if len(epochs) > max_epochs:
                epochs = epochs[:max_epochs]
                losses = losses[:max_epochs]

            color = colors[i % len(colors)]
            plt.plot(epochs, losses, label=f'{model_name}', color=color, linewidth=2)

            # 在最后一个epoch标记
            if epochs and losses:
                last_epoch = epochs[-1]
                last_loss = losses[-1]
                plt.scatter(last_epoch, last_loss, color=color, s=100, marker='*',
                            edgecolors='black', linewidth=1, zorder=5)
                plt.annotate(f'Epoch {last_epoch}: {last_loss:.4f}',
                             xy=(last_epoch, last_loss),
                             xytext=(5, 5), textcoords='offset points',
                             fontsize=8, color=color)

    plt.title(f'Training Loss Comparison (First {max_epochs} Epochs) - Experiment {experiment_num}')
    plt.xlabel('Epoch')
    plt.ylabel('Training Loss')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.xlim(1, max_epochs)  # 设置x轴范围

    # 验证损失图
    plt.subplot(1, 2, 2)
    for i, (results_dict, model_name) in enumerate(zip(results_dict_list, model_names)):
        if 'valid_loss' in results_dict and results_dict['valid_loss']:
            epochs = results_dict.get('valid_epochs', range(1, len(results_dict['valid_loss']) + 1))
            losses = results_dict['valid_loss']

            # 限制为前max_epochs个epoch
            if len(epochs) > max_epochs:
                epochs = epochs[:max_epochs]
                losses = losses[:max_epochs]

            color = colors[i % len(colors)]
            plt.plot(epochs, losses, label=f'{model_name}', color=color, linewidth=2)

            # 在最后一个epoch标记
            if epochs and losses:
                last_epoch = epochs[-1]
                last_loss = losses[-1]
                plt.scatter(last_epoch, last_loss, color=color, s=100, marker='*',
                            edgecolors='black', linewidth=1, zorder=5)
                plt.annotate(f'Epoch {last_epoch}: {last_loss:.4f}',
                             xy=(last_epoch, last_loss),
                             xytext=(5, 5), textcoords='offset points',
                             fontsize=8, color=color)

    plt.title(f'Validation Loss Comparison (First {max_epochs} Epochs) - Experiment {experiment_num}')
    plt.xlabel('Epoch')
    plt.ylabel('Validation Loss')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.xlim(1, max_epochs)  # 设置x轴范围

    plt.tight_layout()
    plt.show()


# Update the function call in your main section:
# Replace this line:
# plot_training_loss_comparison(results_list, model_names, experiment_num)
#
# With this line:
# plot_training_loss_comparison(results_list, model_names, experiment_num, max_epochs=30)


def plot_models_comparison(comparison_df):
    """绘制多模型对比图"""
    if comparison_df.empty:
        print("No data to plot")
        return

    models = comparison_df['model'].unique()

    plt.figure(figsize=(15, 10))

    metrics = ['MAE', 'MAPE', 'RMSE']
    metric_titles = ['Mean Absolute Error (MAE)', 'Mean Absolute Percentage Error (MAPE)',
                     'Root Mean Square Error (RMSE)']

    for i, (metric, title) in enumerate(zip(metrics, metric_titles)):
        plt.subplot(3, 1, i + 1)

        for j, model in enumerate(models):
            model_data = comparison_df[comparison_df['model'] == model]
            if not model_data.empty:
                x = model_data['experiment']
                y = model_data[metric]
                color = colors[j % len(colors)]
                plt.plot(x, y, marker='o', label=model, color=color, linewidth=2)

        plt.title(f'{title} Comparison Across Models')
        plt.xlabel('Experiment')
        plt.ylabel(metric)
        plt.legend()
        plt.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.show()


def plot_battery_trends_comparison(results_dict_list, model_names):
    """绘制多模型的单次实验电池趋势对比"""
    plt.figure(figsize=(15, 12))

    metrics = ['MAE', 'MAPE', 'RMSE']
    metric_titles = ['MAE Trend', 'MAPE Trend', 'RMSE Trend']

    for i, (metric, title) in enumerate(zip(metrics, metric_titles)):
        plt.subplot(3, 1, i + 1)

        for j, (results_dict, model_name) in enumerate(zip(results_dict_list, model_names)):
            if metric in results_dict:
                channels = results_dict['channel']
                metric_values = results_dict[metric]
                x = np.arange(len(channels))

                color = colors[j % len(colors)]
                plt.plot(x, metric_values, marker='o', label=f'{model_name}',
                         color=color, linewidth=2)

        plt.title(title + ' - Model Comparison')
        plt.xlabel('Battery Channel')
        plt.ylabel(metric)
        plt.legend()
        plt.grid(True, alpha=0.3)

        # 使用第一个模型的通道名作为x轴标签
        if results_dict_list:
            channels = results_dict_list[0]['channel']
            plt.xticks(np.arange(len(channels)), channels, rotation=45)

    plt.tight_layout()
    plt.show()


if __name__ == '__main__':
    # 定义多个模型的配置
    model_configs = {
        'PINN': '../results_small2/MIT results (small sample 7)/PINN/battery7/',
        'BiLSTM': '../results_small2/MIT results (small sample 7)/BiLSTM/battery7/',  # 替换为你的其他模型路径
        # 可以添加更多模型
        # 'Model3': 'path/to/model3/results/'
    }

    # 创建整合的结果分析器
    results = Results(model_configs)

    # 0. 调试：检查第一个实验的数据结构
    print("=== Debugging Data Structure ===")
    for model_name in model_configs.keys():
        debug_data = results.debug_experiment_data(model_name, 1)
        if debug_data:
            break  # 只调试第一个成功的模型

    # 1. 绘制训练损失对比图
    print("\n=== Plotting training loss comparison... ===")
    experiment_num = 1
    results_list = []
    model_names = []

    for model_name in model_configs.keys():
        try:
            res = results.get_test_results(model_name, experiment_num)
            results_list.append(res)
            model_names.append(model_name)
        except Exception as e:
            print(f"Could not load {model_name} experiment {experiment_num}: {e}")

    if results_list:
        plot_training_loss_comparison(results_list, model_names, experiment_num, max_epochs=30)

    # 2. 绘制单次实验的多模型对比
    print("\n=== Plotting single experiment comparison... ===")
    if results_list:
        plot_battery_trends_comparison(results_list, model_names)

    # 3. 绘制所有实验的模型对比
    print("\n=== Plotting all experiments comparison... ===")
    comparison_df = results.get_all_models_comparison(num_experiments=10)
    if not comparison_df.empty:
        plot_models_comparison(comparison_df)
    else:
        print("No comparison data available - skipping comparison plots")

    # 4. 打印统计信息
    if not comparison_df.empty:
        print("\nModel Performance Summary:")
        summary = comparison_df.groupby('model')[['MAE', 'MAPE', 'RMSE']].agg(['mean', 'std'])
        print(summary)
    else:
        print("No summary statistics available")