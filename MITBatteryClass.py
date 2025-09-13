"""
MIT电池数据集分析工具
包含原始BatchBattery类和扩展的BatchBatteryEnhanced类
更新版本：修复了h5py API更改导致的错误
"""

import pandas as pd
import numpy as np
import h5py
import pprint
import matplotlib.pyplot as plt
import seaborn as sns
from matplotlib.gridspec import GridSpec


class BatchBattery:
    def __init__(self, path):
        self.path = path
        self.f = h5py.File(path, 'r')
        self.batch = self.f['batch']

        # 修复h5py API更改：使用[()] 替代 .value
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
        cl = f[batch['cycle_life'][i, 0]][()][0][0]  # 修复 .value
        policy = f[batch['policy_readable'][i, 0]][()].tobytes()[::2].decode()  # 修复 .value
        # barcode = f[batch['barcode'][i, 0]][()].tobytes()[::2].decode()
        # channel_ID = f[batch['channel_id'][i, 0]][()].tobytes()[::2].decode()
        # summary_IR = np.hstack(f[batch['summary'][i, 0]]['IR'][0, :].tolist())
        # summary_QC = np.hstack(f[batch['summary'][i, 0]]['QCharge'][0, :].tolist())
        # summary_TA = np.hstack(f[batch['summary'][i, 0]]['Tavg'][0, :].tolist())
        # summary_TM = np.hstack(f[batch['summary'][i, 0]]['Tmin'][0, :].tolist())
        # summary_TX = np.hstack(f[batch['summary'][i, 0]]['Tmax'][0, :].tolist())
        # summary_CT = np.hstack(f[batch['summary'][i, 0]]['chargetime'][0, :].tolist())
        summary_QD = np.hstack(f[batch['summary'][i, 0]]['QDischarge'][0, 1:].tolist())
        summary_CY = np.hstack(f[batch['summary'][i, 0]]['cycle'][0, 1:].tolist())
        true_cl = len(summary_QD)
        summary = {'QD': summary_QD, 'cycle_life': true_cl, 'policy': policy,
                   'cycle_index': summary_CY.astype(int)}
        cycles = f[batch['cycles'][i, 0]]

        # 解析cycle的数据
        cycle_dict = {}
        for j in range(1, cycles['I'].shape[0]):
            I = np.hstack((f[cycles['I'][j, 0]][()]))  # 修复 .value
            V = np.hstack((f[cycles['V'][j, 0]][()]))  # 修复 .value
            Qc = np.hstack((f[cycles['Qc'][j, 0]][()]))  # 修复 .value
            Qd = np.hstack((f[cycles['Qd'][j, 0]][()]))  # 修复 .value
            t = np.hstack((f[cycles['t'][j, 0]][()]))  # 修复 .value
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
        I = np.hstack((f[cycles['I'][j, 0]][()]))  # 修复 .value
        V = np.hstack((f[cycles['V'][j, 0]][()]))  # 修复 .value
        Qc = np.hstack((f[cycles['Qc'][j, 0]][()]))  # 修复 .value
        Qd = np.hstack((f[cycles['Qd'][j, 0]][()]))  # 修复 .value
        t = np.hstack((f[cycles['t'][j, 0]][()]))  # 修复 .value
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
        cycle_df = cycle_df[cycle_df['current (A)'] > -1e-1]  # Modified the lower bound for better CCCV picking.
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


class BatchBatteryEnhanced(BatchBattery):
    """扩展BatchBattery类，添加批量分析所有电池的功能"""

    def get_all_batteries_summary(self):
        """获取所有电池的摘要信息"""
        all_summaries = []

        for i in range(self.num_cells):
            try:
                summary, _ = self.get_one_battery(i)
                summary['cell_id'] = i
                all_summaries.append(summary)
                print(f"读取电池 {i} 的数据成功")
            except Exception as e:
                print(f"读取电池 {i} 的数据失败: {e}")

        return all_summaries

    def analyze_all_batteries(self):
        """分析所有电池的性能并返回数据框"""
        summaries = self.get_all_batteries_summary()

        # 提取关键信息到DataFrame
        df_list = []
        for summary in summaries:
            df = pd.DataFrame({
                'cell_id': summary['cell_id'],
                'cycle': summary['cycle_index'],
                'QDischarge': summary['QD'],
                'policy': summary['policy']
            })
            df_list.append(df)

        all_battery_df = pd.concat(df_list, ignore_index=True)
        return all_battery_df

    def plot_all_batteries_discharge_capacity(self):
        """绘制所有电池的放电容量随循环次数的变化"""
        df = self.analyze_all_batteries()

        plt.figure(figsize=(12, 8), dpi=200)

        # 按电池ID分组并绘制
        cell_groups = df.groupby('cell_id')
        for cell_id, group in cell_groups:
            plt.plot(group['cycle'], group['QDischarge'],
                     label=f'Cell {cell_id} ({group["policy"].iloc[0]})')

        plt.xlabel('Cycle Number')
        plt.ylabel('Discharge Capacity (Ah)')
        plt.title('Discharge Capacity vs. Cycle Number for All Batteries')
        plt.grid(True, alpha=0.3)

        # 处理图例
        if len(cell_groups) > 15:
            plt.legend(loc='upper center', bbox_to_anchor=(0.5, -0.15),
                       ncol=5, fontsize='small')
        else:
            plt.legend(fontsize='small')

        plt.tight_layout()
        plt.show()

    def plot_battery_health_comparison(self):
        """比较所有电池的健康状态"""
        df = self.analyze_all_batteries()

        # 计算每个电池的SOH (State of Health)
        cell_groups = df.groupby('cell_id')

        # 创建SOH数据框
        soh_data = []
        cycle_life_data = []

        for cell_id, group in cell_groups:
            # 首先排序确保取到正确的初始值
            group = group.sort_values('cycle')

            # 获取初始容量和最终容量
            initial_capacity = group['QDischarge'].iloc[0]
            final_capacity = group['QDischarge'].iloc[-1]
            policy = group['policy'].iloc[0]
            cycle_life = len(group)

            soh_data.append({
                'cell_id': cell_id,
                'initial_capacity': initial_capacity,
                'final_capacity': final_capacity,
                'capacity_retention': final_capacity / initial_capacity * 100,
                'policy': policy,
                'cycle_life': cycle_life
            })

            # 记录每个电池的循环寿命
            cycle_life_data.append({
                'cell_id': cell_id,
                'cycle_life': cycle_life,
                'policy': policy
            })

        soh_df = pd.DataFrame(soh_data)
        cycle_life_df = pd.DataFrame(cycle_life_data)

        # 创建多子图
        fig = plt.figure(figsize=(18, 12), dpi=200)
        gs = GridSpec(2, 2, figure=fig)

        # 1. 容量保持率条形图
        ax1 = fig.add_subplot(gs[0, 0])
        sns.barplot(x='cell_id', y='capacity_retention', hue='policy', data=soh_df, ax=ax1)
        ax1.set_xlabel('Battery Cell ID')
        ax1.set_ylabel('Capacity Retention (%)')
        ax1.set_title('Capacity Retention by Battery Cell')
        ax1.grid(True, alpha=0.3)

        # 2. 循环寿命条形图
        ax2 = fig.add_subplot(gs[0, 1])
        sns.barplot(x='cell_id', y='cycle_life', hue='policy', data=cycle_life_df, ax=ax2)
        ax2.set_xlabel('Battery Cell ID')
        ax2.set_ylabel('Cycle Life')
        ax2.set_title('Cycle Life by Battery Cell')
        ax2.grid(True, alpha=0.3)

        # 3. 政策分组的容量保持率箱形图
        ax3 = fig.add_subplot(gs[1, 0])
        sns.boxplot(x='policy', y='capacity_retention', data=soh_df, ax=ax3)
        ax3.set_xlabel('Charging Policy')
        ax3.set_ylabel('Capacity Retention (%)')
        ax3.set_title('Capacity Retention by Charging Policy')
        ax3.grid(True, alpha=0.3)

        # 4. 政策分组的循环寿命箱形图
        ax4 = fig.add_subplot(gs[1, 1])
        sns.boxplot(x='policy', y='cycle_life', data=cycle_life_df, ax=ax4)
        ax4.set_xlabel('Charging Policy')
        ax4.set_ylabel('Cycle Life')
        ax4.set_title('Cycle Life by Charging Policy')
        ax4.grid(True, alpha=0.3)

        plt.tight_layout()
        plt.show()

        return soh_df, cycle_life_df

    def plot_capacity_fade_rate(self):
        """分析所有电池的容量衰减率"""
        df = self.analyze_all_batteries()

        plt.figure(figsize=(14, 10), dpi=200)

        # 按电池ID分组
        cell_groups = df.groupby('cell_id')

        # 创建颜色循环
        colors = plt.cm.tab20(np.linspace(0, 1, min(20, len(cell_groups))))
        color_idx = 0

        for cell_id, group in cell_groups:
            # 排序确保数据按循环次数排列
            group = group.sort_values('cycle')

            # 计算相对容量 (归一化)
            initial_capacity = group['QDischarge'].iloc[0]
            relative_capacity = group['QDischarge'] / initial_capacity

            # 计算每个循环的相对容量损失率
            capacity_fade = 1 - relative_capacity

            plt.plot(group['cycle'], capacity_fade,
                     label=f'Cell {cell_id} ({group["policy"].iloc[0]})',
                     color=colors[color_idx % len(colors)])
            color_idx += 1

        plt.xlabel('Cycle Number')
        plt.ylabel('Capacity Fade (1 - Q/Q0)')
        plt.title('Capacity Fade vs. Cycle Number for All Batteries')
        plt.grid(True, alpha=0.3)

        # 处理图例
        if len(cell_groups) > 15:
            plt.legend(loc='upper center', bbox_to_anchor=(0.5, -0.15),
                      ncol=5, fontsize='small')
        else:
            plt.legend(fontsize='small')

        plt.tight_layout()
        plt.show()

    def analyze_soh_by_policy(self):
        """根据充电策略对电池健康状态进行分组分析"""
        df = self.analyze_all_batteries()

        # 按电池ID分组
        cell_groups = df.groupby('cell_id')

        # 收集SOH数据
        soh_data = []

        for cell_id, group in cell_groups:
            # 排序确保数据按循环次数排列
            group = group.sort_values('cycle')

            # 获取数据
            initial_capacity = group['QDischarge'].iloc[0]
            cycles = group['cycle'].values
            capacities = group['QDischarge'].values
            policy = group['policy'].iloc[0]

            # 计算SOH (放电容量/初始容量)
            soh = capacities / initial_capacity * 100

            # 保存数据
            cell_df = pd.DataFrame({
                'cell_id': cell_id,
                'cycle': cycles,
                'soh': soh,
                'policy': policy
            })

            soh_data.append(cell_df)

        # 合并所有电池的SOH数据
        soh_df = pd.concat(soh_data, ignore_index=True)

        # 创建一个图表，按充电策略分组展示SOH衰减
        plt.figure(figsize=(14, 10), dpi=200)

        # 按政策分组
        policy_groups = soh_df.groupby('policy')

        # 设置颜色
        colors = plt.cm.Set1(np.linspace(0, 1, len(policy_groups)))

        # 绘制SOH vs 循环次数，按政策分组
        for i, (policy, group) in enumerate(policy_groups):
            # 进一步按电池ID分组
            cell_groups = group.groupby('cell_id')

            # 对每个cell_id画一条线，透明度为0.3
            for cell_id, cell_group in cell_groups:
                plt.plot(cell_group['cycle'], cell_group['soh'],
                         color=colors[i], alpha=0.3, linewidth=1)

            # 计算该政策下所有电池的平均SOH
            cycle_means = group.groupby('cycle')['soh'].mean().reset_index()

            # 绘制平均线，较粗
            plt.plot(cycle_means['cycle'], cycle_means['soh'],
                     color=colors[i], linewidth=3, label=f'{policy} (avg)')

        plt.xlabel('Cycle Number')
        plt.ylabel('State of Health (SOH %)')
        plt.title('Battery SOH Degradation by Charging Policy')
        plt.grid(True, alpha=0.3)
        plt.legend()
        plt.tight_layout()
        plt.show()

        return soh_df

    def export_to_csv(self, filename='battery_analysis_results.csv'):
        """将分析结果导出到CSV文件"""
        df = self.analyze_all_batteries()
        df.to_csv(filename, index=False)
        print(f"数据已导出到 {filename}")
        return df


# 使用示例
if __name__ == '__main__':
    path = r'G:\PINN\PINN4SOH\data\MIT data\2017-05-12.mat'  # 替换为您的数据路径

    # 创建增强版的电池分析器
    bb_enhanced = BatchBatteryEnhanced(path)

    # 分析所有电池
    print(f"分析批次中的 {bb_enhanced.num_cells} 个电池...")

    # 1. 绘制所有电池的放电容量曲线
    bb_enhanced.plot_all_batteries_discharge_capacity()

    # 2. 比较所有电池的健康状态
    soh_df, cycle_life_df = bb_enhanced.plot_battery_health_comparison()

    # 3. 分析容量衰减率
    bb_enhanced.plot_capacity_fade_rate()

    # 4. 按充电策略分析SOH
    soh_by_policy_df = bb_enhanced.analyze_soh_by_policy()

    # 5. 导出数据到CSV
    bb_enhanced.export_to_csv()

    # 输出统计摘要
    print("\n电池健康状态统计摘要:")
    print(soh_df.describe())

    print("\n不同充电策略的性能比较:")
    policy_comparison = cycle_life_df.groupby('policy').agg({
        'cycle_life': ['mean', 'std', 'min', 'max']
    })
    print(policy_comparison)