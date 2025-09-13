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

class Results:
    def __init__(self, root='../results/MIT results/'):
        self.root = root
        self.experiments = os.listdir(root)

        self.log_dir = None
        self.pred_label = None
        self.true_label = None
        self._update_experiments(1)

    def _update_experiments(self, e):
        experiment = 'Experiment' + str(e)
        self.log_dir = os.path.join(self.root, experiment, 'logging.txt')
        self.pred_label = os.path.join(self.root, experiment, 'pred_label.npy')
        self.true_label = os.path.join(self.root, experiment, 'true_label.npy')

    # def parser_log(self):
    #     data_dict = {}
    #     with open(self.log_dir, 'r') as f:
    #         lines = f.readlines()
    #
    #     # 解析超参数
    #     for line in lines:
    #         if 'CRITICAL' in line:
    #             params = line.split('\t')[-1].split('\n')[0]
    #             k, v = params.split(':')
    #             data_dict[k] = v
    #
    #     # 解析loss
    #     train_data_loss = []
    #     train_PDE_loss = []
    #     train_phy_loss = []
    #     train_total_loss = []
    #     valid_data_loss = []
    #     test_mse = []
    #     test_epoch = []
    #
    #     for i in range(len(lines)):
    #         line = lines[i]
    #         if '[train] epoch:1 iter:1 data' in line or '[Train]' in line:
    #             train_total_loss.append(float(line.split('data loss:')[1].split('\n')[0]))
    #         elif '[Valid]' in line:
    #             valid_data_loss.append(float(line.split('data loss:')[1].split('\n')[0]))
    #         elif '[Test]' in line:
    #             test_mse.append(float(line.split('MSE:')[1].split(',')[0]))
    #             test_epoch.append(int(lines[i - 1].split('epoch:')[1].split(',')[0]))
    #
    #     data_dict['train_data_loss'] = train_data_loss
    #     data_dict['train_PDE_loss'] = train_PDE_loss
    #     data_dict['train_phy_loss'] = train_phy_loss
    #     data_dict['train_total_loss'] = train_total_loss
    #     data_dict['valid_data_loss'] = valid_data_loss
    #     data_dict['test_mse'] = test_mse
    #     data_dict['test_epoch'] = test_epoch
    #
    #     # 解析数据路径
    #     line1 = lines[1]
    #     if '.csv' in line1:
    #         line = line1[1:-2]
    #         line_list = line.replace('data/MIT data/', '').replace('.csv', '').replace('\'', '').split(', ')
    #         data_dict['IDs_1'] = line_list
    #
    #     line2 = lines[3]
    #     if '.csv' in line2:
    #         line = line2[1:-2]
    #         line_list = line.replace('data/MIT data/', '').replace('.csv', '').replace('\'', '').split(', ')
    #         for i in range(len(line_list)):
    #             line_list[i] = line_list[i].split('\\')[-1]
    #         data_dict['IDs_2'] = line_list
    #
    #     return data_dict
    def parser_log(self):
        data_dict = {}
        with open(self.log_dir, 'r') as f:
            lines = f.readlines()

        # 解析超参数
        for line in lines:
            if 'CRITICAL' in line:
                params = line.split('\t')[-1].split('\n')[0]
                if ':' in params:  # 添加检查
                    k, v = params.split(':', 1)  # 使用split(, 1)防止多个冒号
                    data_dict[k] = v

        # 解析loss
        train_data_loss = []
        train_PDE_loss = []
        train_phy_loss = []
        train_total_loss = []
        valid_data_loss = []
        test_mse = []
        test_epoch = []

        for i in range(len(lines)):
            line = lines[i]

            # 修复训练损失解析
            if ('[train] epoch:1 iter:1 data' in line or '[Train]' in line) and 'total loss:' in line:
                try:
                    train_total_loss.append(float(line.split('total loss:')[1].strip()))
                except (IndexError, ValueError) as e:
                    print(f"Warning: Could not parse train loss from line: {line.strip()}")
                    continue

            # 修复验证损失解析 - Valid行包含MSE而不是total loss
            elif '[Valid]' in line and 'MSE:' in line:
                try:
                    valid_data_loss.append(float(line.split('MSE:')[1].split(',')[0].strip()))
                except (IndexError, ValueError) as e:
                    print(f"Warning: Could not parse valid MSE from line: {line.strip()}")
                    continue

            # 修复测试MSE解析
            elif '[Test]' in line and 'MSE:' in line:
                try:
                    test_mse.append(float(line.split('MSE:')[1].split(',')[0].strip()))
                    # 从当前行解析epoch信息（如果存在）
                    if 'epoch:' in line:
                        epoch_part = line.split('epoch:')[1].split(',')[0].strip()
                        test_epoch.append(int(epoch_part))
                    else:
                        test_epoch.append(len(test_mse))  # 使用序号作为默认epoch
                except (IndexError, ValueError) as e:
                    print(f"Warning: Could not parse test MSE from line: {line.strip()}")
                    continue

        data_dict['train_data_loss'] = train_data_loss
        data_dict['train_PDE_loss'] = train_PDE_loss
        data_dict['train_phy_loss'] = train_phy_loss
        data_dict['train_total_loss'] = train_total_loss
        data_dict['valid_data_loss'] = valid_data_loss
        data_dict['test_mse'] = test_mse
        data_dict['test_epoch'] = test_epoch

        # 解析数据路径 - 添加边界检查
        if len(lines) > 1:
            line1 = lines[1]
            if '.csv' in line1:
                try:
                    line = line1[1:-2]
                    line_list = line.replace('data/MIT data/', '').replace('.csv', '').replace('\'', '').split(', ')
                    data_dict['IDs_1'] = line_list
                except Exception as e:
                    print(f"Warning: Could not parse IDs_1 from line: {line1.strip()}")

        if len(lines) > 3:
            line2 = lines[3]
            if '.csv' in line2:
                try:
                    line = line2[1:-2]
                    line_list = line.replace('data/MIT data/', '').replace('.csv', '').replace('\'', '').split(', ')
                    for i in range(len(line_list)):
                        line_list[i] = line_list[i].split('\\')[-1]
                    data_dict['IDs_2'] = line_list
                except Exception as e:
                    print(f"Warning: Could not parse IDs_2 from line: {line2.strip()}")

        return data_dict
    def parser_label(self):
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
        end = 0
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

        results_dict = {}
        results_dict['pred_label'] = pred_label_list
        results_dict['true_label'] = true_label_list
        results_dict['MAE'] = MAE_list
        results_dict['MAPE'] = MAPE_list
        results_dict['RMSE'] = RMSE_list
        return results_dict

    def get_test_results(self, e):
        self._update_experiments(e)
        log_dict = self.parser_log()
        results_dict = self.parser_label()
        results_dict['channel'] = log_dict['IDs_2']
        return results_dict

    def get_battery_average(self):
        df_mean_values = []
        for e in range(1, 11):
            res = self.get_test_results(e)
            df_i = pd.DataFrame(res)
            df_i = df_i[['MAE', 'MAPE', 'RMSE']]
            df_i_mean = df_i.mean(axis=0)
            df_mean_values.append(df_i_mean.values)
        df_mean_values = np.array(df_mean_values)
        df_mean = pd.DataFrame(df_mean_values, columns=['MAE', 'MAPE', 'RMSE'])
        df_mean.insert(0, 'experiment', range(1, 11))
        return df_mean

    def get_experiment_average(self):
        df_value_list = []
        for i in range(1, 11):
            res = self.get_test_results(i)
            df = pd.DataFrame(res)
            df = df[['channel', 'MAE', 'MAPE', 'RMSE']]
            df = df.sort_values(by='channel')
            df.reset_index(drop=True, inplace=True)
            df_value_list.append(df[['MAE', 'MAPE', 'RMSE']].values)
        channel = df['channel']
        columns = ['MAE', 'MAPE', 'RMSE']

        np_array = np.array(df_value_list)
        np_mean = np.mean(np_array, axis=0)
        df_mean = pd.DataFrame(np_mean, columns=columns)
        df_mean.insert(0, column='channel', value=channel)
        return df_mean


def plot_battery_trends(results_dict):
    channels = results_dict['channel']
    MAE_list = results_dict['MAE']
    MAPE_list = results_dict['MAPE']
    RMSE_list = results_dict['RMSE']

    x = np.arange(len(channels))

    plt.figure(figsize=(12, 8))

    plt.subplot(3, 1, 1)
    plt.plot(x, MAE_list, marker='o', label='MAE')
    plt.xticks(x, channels, rotation=45)
    plt.title('MAE Trend')
    plt.xlabel('Battery Channel')
    plt.ylabel('MAE')
    plt.legend()

    plt.subplot(3, 1, 2)
    plt.plot(x, MAPE_list, marker='o', label='MAPE', color='orange')
    plt.xticks(x, channels, rotation=45)
    plt.title('MAPE Trend')
    plt.xlabel('Battery Channel')
    plt.ylabel('MAPE (%)')
    plt.legend()

    plt.subplot(3, 1, 3)
    plt.plot(x, RMSE_list, marker='o', label='RMSE', color='green')
    plt.xticks(x, channels, rotation=45)
    plt.title('RMSE Trend')
    plt.xlabel('Battery Channel')
    plt.ylabel('RMSE')
    plt.legend()

    plt.tight_layout()
    plt.show()


def plot_experiment_trends(df_mean):
    experiments = df_mean['experiment']
    MAE_mean = df_mean['MAE']
    MAPE_mean = df_mean['MAPE']
    RMSE_mean = df_mean['RMSE']

    x = np.arange(len(experiments))

    plt.figure(figsize=(12, 8))

    plt.subplot(3, 1, 1)
    plt.plot(x, MAE_mean, marker='o', label='MAE')
    plt.xticks(x, experiments)
    plt.title('Average MAE Trend across Experiments')
    plt.xlabel('Experiment')
    plt.ylabel('MAE')
    plt.legend()

    plt.subplot(3, 1, 2)
    plt.plot(x, MAPE_mean, marker='o', label='MAPE', color='orange')
    plt.xticks(x, experiments)
    plt.title('Average MAPE Trend across Experiments')
    plt.xlabel('Experiment')
    plt.ylabel('MAPE (%)')
    plt.legend()

    plt.subplot(3, 1, 3)
    plt.plot(x, RMSE_mean, marker='o', label='RMSE', color='green')
    plt.xticks(x, experiments)
    plt.title('Average RMSE Trend across Experiments')
    plt.xlabel('Experiment')
    plt.ylabel('RMSE')
    plt.legend()

    plt.tight_layout()
    plt.show()


def plot_battery_experiment_trends(df_mean):
    channels = df_mean['channel']
    MAE_mean = df_mean['MAE']
    MAPE_mean = df_mean['MAPE']
    RMSE_mean = df_mean['RMSE']

    x = np.arange(len(channels))

    plt.figure(figsize=(12, 8))

    plt.subplot(3, 1, 1)
    plt.plot(x, MAE_mean, marker='o', label='MAE')
    plt.xticks(x, channels, rotation=45)
    plt.title('Average MAE Trend across Batteries')
    plt.xlabel('Battery Channel')
    plt.ylabel('MAE')
    plt.legend()

    plt.subplot(3, 1, 2)
    plt.plot(x, MAPE_mean, marker='o', label='MAPE', color='orange')
    plt.xticks(x, channels, rotation=45)
    plt.title('Average MAPE Trend across Batteries')
    plt.xlabel('Battery Channel')
    plt.ylabel('MAPE (%)')
    plt.legend()

    plt.subplot(3, 1, 3)
    plt.plot(x, RMSE_mean, marker='o', label='RMSE', color='green')
    plt.xticks(x, channels, rotation=45)
    plt.title('Average RMSE Trend across Batteries')
    plt.xlabel('Battery Channel')
    plt.ylabel('RMSE')
    plt.legend()

    plt.tight_layout()
    plt.show()


if __name__ == '__main__':
    # root = '../revise_results/MIT results1/'
    root = '../results_small2/MIT results (small sample 7)/PINN/battery7/'
    results = Results(root)

    # 绘制单次实验的趋势图
    res = results.get_test_results(e=1)  # e 是实验编号
    plot_battery_trends(res)
    print(1)

    # 绘制每次实验中所有电池的平均指标变化趋势图
    df_mean1 = results.get_battery_average()
    plot_experiment_trends(df_mean1)
    print(1)
    # 绘制每个电池在所有实验中的平均指标变化趋势图
    df_mean2 = results.get_experiment_average()
    plot_battery_experiment_trends(df_mean2)
    print(1)