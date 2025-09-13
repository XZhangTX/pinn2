'''
Author: Fujin Wang (Modified)
Date: 2024.05
Github: https://github.com/wang-fujin

Description:
该代码用于读取MIT电池数据集，方便后续预处理和分析。
Fixed for compatibility with newer h5py versions.
'''

import pandas as pd
import numpy as np
import h5py
import pprint
import matplotlib.pyplot as plt
# 设置中文字体和解决负号显示问题
plt.rcParams['font.sans-serif'] = ['SimHei', 'FangSong']  # 使用黑体或仿宋等支持中文的字体
plt.rcParams['axes.unicode_minus'] = False  # 解决负号 '-' 显示为方块的问题

class BatchBattery:
    def __init__(self, path):
        self.path = path
        self.f = h5py.File(path, 'r')
        self.batch = self.f['batch']
        # Fixed: replaced .value with [()]
        self.date = self.f['batch_date'][()].tobytes()[::2].decode()
        self.num_cells = self.batch['summary'].shape[0]

        print('date: ', self.date)
        print('num_cells: ', self.num_cells)

    def get_one_battery(self, cell_num):
        '''
        读取一个电池的数据
        :param cell_num: 电池序号
        :return:
        '''
        i = cell_num
        f = self.f
        batch = self.batch
        # Fixed: replaced .value with [()]
        cl = f[batch['cycle_life'][i, 0]][()][0][0]
        policy = f[batch['policy_readable'][i, 0]][()].tobytes()[::2].decode()
        # barcode = f[batch['barcode'][i, 0]][()].tobytes()[::2].decode()
        # channel_ID = f[batch['channel_id'][i, 0]][()].tobytes()[::2].decode()
        # summary_IR = np.hstack(f[batch['summary'][i, 0]]['IR'][0, :].tolist())
        # summary_QC = np.hstack(f[batch['summary'][i, 0]]['QCharge'][0, :].tolist())
        # summary_TA = np.hstack(f[batch['summary'][i, 0]]['Tavg'][0, :].tolist())
        # summary_TM = np.hstack(f[batch['summary'][i, 0]]['Tmin'][0, :].tolist())
        # summary_TX = np.hstack(f[batch['summary'][i, 0]]['Tmax'][0, :].tolist())
        # summary_CT = np.hstack(f[batch['summary'][i, 0]]['chargetime'][0, :].tolist())

        # Fixed: replaced .value with [()]
        summary_QD = np.hstack(f[batch['summary'][i, 0]]['QDischarge'][0, 1:].tolist())
        summary_CY = np.hstack(f[batch['summary'][i, 0]]['cycle'][0, 1:].tolist())
        true_cl = len(summary_QD)
        summary = {'QD': summary_QD, 'cycle_life': true_cl, 'policy': policy,
                   'cycle_index': summary_CY.astype(int)}
        cycles = f[batch['cycles'][i, 0]]

        # 解析cycle的数据
        cycle_dict = {}
        for j in range(1, cycles['I'].shape[0]):
            # Fixed: replaced .value with [()]
            I = np.hstack((f[cycles['I'][j, 0]][()]))
            V = np.hstack((f[cycles['V'][j, 0]][()]))
            Qc = np.hstack((f[cycles['Qc'][j, 0]][()]))
            Qd = np.hstack((f[cycles['Qd'][j, 0]][()]))
            t = np.hstack((f[cycles['t'][j, 0]][()]))
            one_cycle = {'current (A)': I, 'voltage (V)': V, 'charge Q (Ah)': Qc,
                         'discharge Q (Ah)': Qd, 'time (min)': t}
            cycle_dict[j] = one_cycle

        return summary, cycle_dict

    def get_one_battery_one_cycle(self, cell_num, cycle_num):
        '''
        读取一个电池的某个cycle的数据
        :param cell_num: 电池序号
        :param cycle_num: cycle序号
        :return: DataFrame
        '''
        i = cell_num
        f = self.f
        batch = self.batch

        cycles = f[batch['cycles'][i, 0]]
        # 检查cycle_num是否合法
        if cycle_num >= cycles['I'].shape[0] or cycle_num < 1:
            raise ValueError('cycle_num must be in [1,{}]'.format(cycles['I'].shape[0]))

        # 解析cycle的数据
        j = cycle_num
        # Fixed: replaced .value with [()]
        I = np.hstack((f[cycles['I'][j, 0]][()]))
        V = np.hstack((f[cycles['V'][j, 0]][()]))
        Qc = np.hstack((f[cycles['Qc'][j, 0]][()]))
        Qd = np.hstack((f[cycles['Qd'][j, 0]][()]))
        t = np.hstack((f[cycles['t'][j, 0]][()]))
        one_cycle = {'current (A)': I, 'voltage (V)': V, 'charge Q (Ah)': Qc,
                     'discharge Q (Ah)': Qd, 'time (min)': t}
        cycle_df = pd.DataFrame(one_cycle)
        return cycle_df

    def get_one_battery_one_cycle_charge(self, cell_num, cycle_num):
        '''
        读取某个电池的某个cycle的充电阶段的数据
        :param cell_num: int: 电池序号
        :param cycle_num: int: cycle序号
        :return: DataFrame
        '''
        cycle_df = self.get_one_battery_one_cycle(cell_num, cycle_num)
        cycle_df = cycle_df[cycle_df['current (A)'] > -1e-1]  # Modified the lower bound for bettery CCCV picking.
        index = cycle_df.index
        # 判断index是否连续。如果index分段连续，则取第一段index
        diff = np.diff(index)
        continuous_index = np.where(diff != 1)[0]

        if len(continuous_index) > 0:
            cycle_df = cycle_df.loc[:continuous_index[0]]
        else:
            cycle_df = cycle_df.loc[:]
        # cycle_df.plot(x='time (min)',y='current (A)',c='r',linewidth=2)
        # plt.show()
        # cycle_df.plot(x='time (min)',y='voltage (V)',c='r',linewidth=2)
        # plt.show()
        return cycle_df

    def get_one_battery_one_cycle_CCCV_stage(self, cell_num, cycle_num):
        '''
        读取某个电池的某个cycle的CCCV阶段的数据（SOC>80%的数据）
        :param cell_num: int: 电池序号
        :param cycle_num: int: cycle序号
        :return: DataFrame
        '''
        charge_df = self.get_one_battery_one_cycle_charge(cell_num, cycle_num)
        rough_CCCV_df = charge_df[charge_df['charge Q (Ah)'] >= 0.79 * charge_df['charge Q (Ah)'].max()]
        CCCV_df = rough_CCCV_df[rough_CCCV_df['current (A)'] > 0.01]

        diff = np.diff(CCCV_df.index)
        continuous_index = np.where(diff != 1)[0]

        if len(continuous_index) > 0:
            start_index = CCCV_df.index[continuous_index[0] + 1]
            CCCV_df = CCCV_df.loc[start_index:]

        # CCCV_df.plot(x='time (min)',y='current (A)',c='r',linewidth=2)
        # plt.tight_layout()
        # plt.show()
        # CCCV_df.plot(x='time (min)',y='voltage (V)',c='b',linewidth=2)
        # plt.tight_layout()
        # plt.show()

        return CCCV_df

    def get_one_battery_one_cycle_CC_stage(self, cell_num, cycle_num, voltage_range=[3.4, 3.595]):
        '''
        读取某个电池的某个cycle的CC阶段的数据（SOC>80%的数据）
        :param cell_num: int: 电池序号
        :param cycle_num: int: cycle序号
        :param voltage_range: tuple: 电压范围, 如 [3.4,3.595]
        :return: DataFrame
        '''
        CCCV_df = self.get_one_battery_one_cycle_CCCV_stage(cell_num, cycle_num)
        CC_df = CCCV_df[(CCCV_df['voltage (V)'] > voltage_range[0]) & (CCCV_df['voltage (V)'] < voltage_range[1])]
        return CC_df

    def get_one_battery_one_cycle_CV_stage(self, cell_num, cycle_num, current_range=[0.5, 0.1]):
        '''
        读取某个电池的某个cycle的CV阶段的数据（SOC>80%的数据）
        :param cell_num: int: 电池序号
        :param cycle_num: int: cycle序号
        :param current_range: tuple: 电流范围, 如 [0.5,0.1]
        :return: DataFrame
        '''
        CCCV_df = self.get_one_battery_one_cycle_CCCV_stage(cell_num, cycle_num)
        CV_df = CCCV_df[CCCV_df['voltage (V)'] > 3.595]
        if current_range is not None:
            CV_df = CV_df[(CV_df['current (A)'] > current_range[1]) & (CV_df['current (A)'] < current_range[0])]
        return CV_df

    def plot_one_battery_one_cycle_CCCV_stage(self, cell_num, cycle_num):
        '''
        在一个4行1列的图中画出一个电池的某个cycle的CCCV阶段的数据
        :param cell_num: int: 电池序号
        :param cycle_num: int: cycle序号
        :return: None
        '''
        CC_df = self.get_one_battery_one_cycle_CC_stage(cell_num, cycle_num)
        CV_df = self.get_one_battery_one_cycle_CV_stage(cell_num, cycle_num, current_range=None)

        fig, axes = plt.subplots(4, 1, figsize=(6, 6), dpi=200)
        axes[0].plot(CC_df['time (min)'], CC_df['current (A)'], c='r', linewidth=2)
        axes[0].plot(CV_df['time (min)'], CV_df['current (A)'], c='b', linewidth=2)
        axes[0].axvline(x=CC_df['time (min)'].values[-1], c='g', linewidth=1, linestyle='--')
        axes[0].set_ylabel('current (A)')

        axes[1].plot(CC_df['time (min)'], CC_df['voltage (V)'], c='r', linewidth=2)
        axes[1].plot(CV_df['time (min)'], CV_df['voltage (V)'], c='b', linewidth=2)
        axes[1].axvline(x=CC_df['time (min)'].values[-1], c='g', linewidth=1, linestyle='--')
        axes[1].set_ylabel('voltage (V)')

        axes[2].plot(CC_df['time (min)'], CC_df['charge Q (Ah)'], c='r', linewidth=2)
        axes[2].plot(CV_df['time (min)'], CV_df['charge Q (Ah)'], c='b', linewidth=2)
        axes[2].axvline(x=CC_df['time (min)'].values[-1], c='g', linewidth=1, linestyle='--')
        axes[2].set_ylabel('charge Q (Ah)')

        axes[3].plot(CC_df['time (min)'], CC_df['discharge Q (Ah)'], c='r', linewidth=2)
        axes[3].plot(CV_df['time (min)'], CV_df['discharge Q (Ah)'], c='b', linewidth=2)
        axes[3].axvline(x=CC_df['time (min)'].values[-1], c='g', linewidth=1, linestyle='--')
        axes[3].set_ylabel('discharge Q (Ah)')
        axes[3].set_xlabel('time (min)')

        plt.tight_layout()
        plt.show()

    def plot_one_battery_one_cycle(self, cell_num, cycle_num):
        '''
        在一个4行1列的图中画出一个电池的某个cycle的数据
        :param cell_num: int: 电池序号
        :param cycle_num: int: cycle序号
        :return:
        '''
        cycle_df = self.get_one_battery_one_cycle(cell_num, cycle_num)
        fig, axes = plt.subplots(4, 1, figsize=(6, 6), dpi=200)
        axes[0].plot(cycle_df['time (min)'], cycle_df['current (A)'], c='r', linewidth=2)
        axes[0].set_ylabel('current (A)')
        axes[1].plot(cycle_df['time (min)'], cycle_df['voltage (V)'], c='b', linewidth=2)
        axes[1].set_ylabel('voltage (V)')
        axes[2].plot(cycle_df['time (min)'], cycle_df['charge Q (Ah)'], c='g', linewidth=2)
        axes[2].set_ylabel('charge Q (Ah)')
        axes[3].plot(cycle_df['time (min)'], cycle_df['discharge Q (Ah)'], c='k', linewidth=2)
        axes[3].set_ylabel('discharge Q (Ah)')
        axes[3].set_xlabel('time (min)')
        plt.tight_layout()
        plt.show()

    def plot_battery_metrics_vs_time(self, cell_num, cycle_num, metrics=None, style='separate', figsize=(10, 8)):
        '''
        可视化电池指标随时间的变化

        参数:
        cell_num: int - 电池序号
        cycle_num: int - 循环序号
        metrics: list - 要可视化的指标名称列表，可选值包括 'current', 'voltage', 'charge', 'discharge'
                 如果为 None，则可视化所有指标
        style: str - 可视化风格，可选值为 'separate'（分开显示）或 'combined'（在一张图上显示）
        figsize: tuple - 图形尺寸

        返回: None
        '''
        # 获取电池循环数据
        cycle_df = self.get_one_battery_one_cycle(cell_num, cycle_num)

        # 准备可视化的指标
        all_metrics = {
            'current': {'data': cycle_df['current (A)'], 'color': 'r', 'label': 'Current (A)'},
            'voltage': {'data': cycle_df['voltage (V)'], 'color': 'b', 'label': 'Voltage (V)'},
            'charge': {'data': cycle_df['charge Q (Ah)'], 'color': 'g', 'label': 'Charge Q (Ah)'},
            'discharge': {'data': cycle_df['discharge Q (Ah)'], 'color': 'k', 'label': 'Discharge Q (Ah)'}
        }

        # 如果未指定指标，则使用所有指标
        if metrics is None:
            metrics = list(all_metrics.keys())

        # 确保所有指定的指标都是有效的
        for metric in metrics:
            if metric not in all_metrics:
                raise ValueError(f"无效的指标: {metric}. 可用指标: {list(all_metrics.keys())}")

        # 根据指定的风格绘图
        if style == 'separate':
            # 分开显示每个指标
            fig, axes = plt.subplots(len(metrics), 1, figsize=figsize, sharex=True)

            # 如果只有一个指标，确保axes是一个数组
            if len(metrics) == 1:
                axes = [axes]

            for i, metric in enumerate(metrics):
                metric_info = all_metrics[metric]
                axes[i].plot(cycle_df['time (min)'], metric_info['data'],
                             color=metric_info['color'], linewidth=2)
                axes[i].set_ylabel(metric_info['label'])
                axes[i].grid(True, linestyle='--', alpha=0.7)

                # 高亮充电和放电阶段
                charging_mask = cycle_df['current (A)'] > 0
                discharging_mask = cycle_df['current (A)'] < 0

                if any(charging_mask):
                    axes[i].axvspan(cycle_df.loc[charging_mask, 'time (min)'].min(),
                                    cycle_df.loc[charging_mask, 'time (min)'].max(),
                                    alpha=0.1, color='green', label='充电阶段')

                if any(discharging_mask):
                    axes[i].axvspan(cycle_df.loc[discharging_mask, 'time (min)'].min(),
                                    cycle_df.loc[discharging_mask, 'time (min)'].max(),
                                    alpha=0.1, color='red', label='放电阶段')

                if i == 0:
                    axes[i].legend()

            # 设置最后一个子图的 x 轴标签
            axes[-1].set_xlabel('Time (min)')

            # 设置标题
            plt.suptitle(f'Battery {cell_num}, Cycle {cycle_num}', fontsize=16)

        elif style == 'combined':
            # 在一张图上显示所有指标
            fig, ax = plt.subplots(figsize=figsize)

            # 为每个指标创建不同的y轴
            axes = [ax]
            for i in range(1, len(metrics)):
                axes.append(ax.twinx())
                # 如果有多于2个指标，需要调整位置
                if i >= 2:
                    axes[i].spines['right'].set_position(('outward', (i - 1) * 60))

            lines = []
            labels = []

            for i, metric in enumerate(metrics):
                metric_info = all_metrics[metric]
                line, = axes[i].plot(cycle_df['time (min)'], metric_info['data'],
                                     color=metric_info['color'], linewidth=2)
                axes[i].set_ylabel(metric_info['label'], color=metric_info['color'])
                axes[i].tick_params(axis='y', labelcolor=metric_info['color'])
                axes[i].grid(True, linestyle='--', alpha=0.3)

                lines.append(line)
                labels.append(metric_info['label'])

            # 高亮充电和放电阶段
            charging_mask = cycle_df['current (A)'] > 0
            discharging_mask = cycle_df['current (A)'] < 0

            if any(charging_mask):
                ax.axvspan(cycle_df.loc[charging_mask, 'time (min)'].min(),
                           cycle_df.loc[charging_mask, 'time (min)'].max(),
                           alpha=0.1, color='green', label='充电阶段')

            if any(discharging_mask):
                ax.axvspan(cycle_df.loc[discharging_mask, 'time (min)'].min(),
                           cycle_df.loc[discharging_mask, 'time (min)'].max(),
                           alpha=0.1, color='red', label='放电阶段')

            # 添加图例
            ax.legend(lines + [plt.Rectangle((0, 0), 1, 1, fc='green', alpha=0.1),
                               plt.Rectangle((0, 0), 1, 1, fc='red', alpha=0.1)],
                      labels + ['充电阶段', '放电阶段'],
                      loc='upper left')

            # 设置x轴标签和标题
            ax.set_xlabel('Time (min)')
            ax.set_title(f'Battery {cell_num}, Cycle {cycle_num}', fontsize=16)

        else:
            raise ValueError("style 必须是 'separate' 或 'combined'")

        plt.tight_layout()
        plt.show()

    def plot_metrics_evolution(self, cell_num, cycles, metrics=None, figsize=(12, 8)):
        '''
        可视化电池指标随循环次数的演变

        参数:
        cell_num: int - 电池序号
        cycles: list - 要可视化的循环次数列表
        metrics: list - 要可视化的指标名称列表，可选值包括 'current', 'voltage', 'charge', 'discharge'
                 如果为 None，则可视化所有指标
        figsize: tuple - 图形尺寸

        返回: None
        '''
        # 准备可视化的指标
        all_metrics = {
            'current': {'ylabel': 'Current (A)', 'color': 'r'},
            'voltage': {'ylabel': 'Voltage (V)', 'color': 'b'},
            'charge': {'ylabel': 'Charge Q (Ah)', 'color': 'g'},
            'discharge': {'ylabel': 'Discharge Q (Ah)', 'color': 'k'}
        }

        # 如果未指定指标，则使用所有指标
        if metrics is None:
            metrics = list(all_metrics.keys())

        # 确保所有指定的指标都是有效的
        for metric in metrics:
            if metric not in all_metrics:
                raise ValueError(f"无效的指标: {metric}. 可用指标: {list(all_metrics.keys())}")

        # 设置子图
        fig, axes = plt.subplots(len(metrics), 1, figsize=figsize, sharex=True)

        # 如果只有一个指标，确保axes是一个数组
        if len(metrics) == 1:
            axes = [axes]

        # 为每个循环获取数据并绘制
        colors = plt.cm.viridis(np.linspace(0, 1, len(cycles)))

        for cycle_idx, cycle_num in enumerate(cycles):
            cycle_df = self.get_one_battery_one_cycle(cell_num, cycle_num)

            for i, metric in enumerate(metrics):
                if metric == 'current':
                    data = cycle_df['current (A)']
                elif metric == 'voltage':
                    data = cycle_df['voltage (V)']
                elif metric == 'charge':
                    data = cycle_df['charge Q (Ah)']
                elif metric == 'discharge':
                    data = cycle_df['discharge Q (Ah)']

                axes[i].plot(cycle_df['time (min)'], data,
                             color=colors[cycle_idx], linewidth=1.5,
                             label=f'Cycle {cycle_num}')
                axes[i].set_ylabel(all_metrics[metric]['ylabel'])
                axes[i].grid(True, linestyle='--', alpha=0.7)

        # 添加图例（只在第一个子图中）
        axes[0].legend(loc='best', fontsize='small')

        # 设置最后一个子图的x轴标签
        axes[-1].set_xlabel('Time (min)')

        # 设置标题
        plt.suptitle(f'Battery {cell_num}, Metrics Evolution Across Cycles', fontsize=16)

        plt.tight_layout()
        plt.show()

    def plot_metrics_comparison(self, cell_nums, cycle_num, metrics=None, figsize=(12, 8)):
        '''
        比较不同电池在同一循环次数下的指标

        参数:
        cell_nums: list - 要比较的电池序号列表
        cycle_num: int - 循环次号
        metrics: list - 要可视化的指标名称列表，可选值包括 'current', 'voltage', 'charge', 'discharge'
                 如果为 None，则可视化所有指标
        figsize: tuple - 图形尺寸

        返回: None
        '''
        # 准备可视化的指标
        all_metrics = {
            'current': {'ylabel': 'Current (A)', 'color': 'r'},
            'voltage': {'ylabel': 'Voltage (V)', 'color': 'b'},
            'charge': {'ylabel': 'Charge Q (Ah)', 'color': 'g'},
            'discharge': {'ylabel': 'Discharge Q (Ah)', 'color': 'k'}
        }

        # 如果未指定指标，则使用所有指标
        if metrics is None:
            metrics = list(all_metrics.keys())

        # 确保所有指定的指标都是有效的
        for metric in metrics:
            if metric not in all_metrics:
                raise ValueError(f"无效的指标: {metric}. 可用指标: {list(all_metrics.keys())}")

        # 设置子图
        fig, axes = plt.subplots(len(metrics), 1, figsize=figsize, sharex=True)

        # 如果只有一个指标，确保axes是一个数组
        if len(metrics) == 1:
            axes = [axes]

        # 为每个电池获取数据并绘制
        colors = plt.cm.tab10(np.linspace(0, 1, len(cell_nums)))

        for cell_idx, cell_num in enumerate(cell_nums):
            try:
                cycle_df = self.get_one_battery_one_cycle(cell_num, cycle_num)

                for i, metric in enumerate(metrics):
                    if metric == 'current':
                        data = cycle_df['current (A)']
                    elif metric == 'voltage':
                        data = cycle_df['voltage (V)']
                    elif metric == 'charge':
                        data = cycle_df['charge Q (Ah)']
                    elif metric == 'discharge':
                        data = cycle_df['discharge Q (Ah)']

                    axes[i].plot(cycle_df['time (min)'], data,
                                 color=colors[cell_idx], linewidth=1.5,
                                 label=f'Battery {cell_num}')
                    axes[i].set_ylabel(all_metrics[metric]['ylabel'])
                    axes[i].grid(True, linestyle='--', alpha=0.7)
            except Exception as e:
                print(f"Error processing Battery {cell_num}: {e}")

        # 添加图例（只在第一个子图中）
        axes[0].legend(loc='best', fontsize='small')

        # 设置最后一个子图的x轴标签
        axes[-1].set_xlabel('Time (min)')

        # 设置标题
        plt.suptitle(f'Battery Comparison for Cycle {cycle_num}', fontsize=16)

        plt.tight_layout()
        plt.show()

    def plot_capacity_fade(self, cell_nums=None, figsize=(10, 6)):
        '''
        可视化电池容量衰减曲线

        参数:
        cell_nums: list - 要可视化的电池序号列表，如果为None，则可视化所有电池
        figsize: tuple - 图形尺寸

        返回: None
        '''
        fig, ax = plt.subplots(figsize=figsize)

        # 如果未指定电池序号，则使用所有电池
        if cell_nums is None:
            cell_nums = range(self.num_cells)

        colors = plt.cm.tab10(np.linspace(0, 1, len(cell_nums)))

        for idx, cell_num in enumerate(cell_nums):
            try:
                summary, _ = self.get_one_battery(cell_num)
                discharge_capacity = summary['QD']
                cycle_index = summary['cycle_index']

                ax.plot(cycle_index, discharge_capacity,
                        marker='o', markersize=3, linestyle='-',
                        color=colors[idx], label=f'Battery {cell_num}')

                # 显示电池循环寿命
                ax.text(cycle_index[-1], discharge_capacity[-1],
                        f" {summary['cycle_life']} cycles",
                        fontsize=9)
            except Exception as e:
                print(f"Error processing Battery {cell_num}: {e}")

        ax.set_xlabel('Cycle Number')
        ax.set_ylabel('Discharge Capacity (Ah)')
        ax.set_title('Battery Capacity Fade')
        ax.grid(True, linestyle='--', alpha=0.7)
        ax.legend(fontsize='small')

        plt.tight_layout()
        plt.show()




# 使用示例:
if __name__ == '__main__':
    path = r'G:\PINN\PINN4SOH\data\MIT data\2017-05-12.mat'
    battery = 5
    cycle_num = 1000

    bb = BatchBattery(path)

    # 可视化单个电池在单个循环中的所有指标
    bb.plot_battery_metrics_vs_time(battery, cycle_num)

    # 可视化单个电池在单个循环中的特定指标
    bb.plot_battery_metrics_vs_time(battery, cycle_num, metrics=['current', 'voltage'], style='combined')

    # 可视化单个电池在多个循环中的指标演变
    bb.plot_metrics_evolution(battery, [100, 200, 300], metrics=['discharge'])

    # 比较不同电池在同一循环次数下的指标
    bb.plot_metrics_comparison([4, 5, 6], 100, metrics=['voltage', 'current'])

    # 可视化电池容量衰减曲线
    bb.plot_capacity_fade([4, 5 , 6])