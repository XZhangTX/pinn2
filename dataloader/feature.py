import pandas as pd
import numpy as np
import torch
from torch.utils.data import TensorDataset
from torch.utils.data import DataLoader
import os
import random
from sklearn.model_selection import train_test_split
import sys
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE

sys.path.append(r"G:\PINN\PINN4SOH")
from utils.util import write_to_txt


class DF():
    def __init__(self, args):
        self.normalization = True
        self.normalization_method = args.normalization_method  # min-max, z-score
        self.args = args

    def _3_sigma(self, Ser1):
        '''
        :param Ser1:
        :return: index
        '''
        rule = (Ser1.mean() - 3 * Ser1.std() > Ser1) | (Ser1.mean() + 3 * Ser1.std() < Ser1)
        index = np.arange(Ser1.shape[0])[rule]
        return index

    def delete_3_sigma(self, df):
        '''
        :param df: DataFrame
        :return: DataFrame
        '''
        df = df.replace([np.inf, -np.inf], np.nan)
        df = df.dropna()
        df = df.reset_index(drop=True)
        out_index = []
        for col in df.columns:
            index = self._3_sigma(df[col])
            out_index.extend(index)
        out_index = list(set(out_index))
        df = df.drop(out_index, axis=0)
        df = df.reset_index(drop=True)
        return df

    def read_one_csv(self, file_name, nominal_capacity=None):
        '''
        read a csv file and return a DataFrame
        :param file_name: str
        :return: DataFrame
        '''
        df = pd.read_csv(file_name)
        df.insert(df.shape[1] - 1, 'cycle index', np.arange(df.shape[0]))

        df = self.delete_3_sigma(df)

        if nominal_capacity is not None:
            # print(f'nominal_capacity:{nominal_capacity}, capacity max:{df["capacity"].max()}',end=',')
            df['capacity'] = df['capacity'] / nominal_capacity
            # print(f'SOH max:{df["capacity"].max()}')
            f_df = df.iloc[:, :-1]
            if self.normalization_method == 'min-max':
                f_df = 2 * (f_df - f_df.min()) / (f_df.max() - f_df.min()) - 1
            elif self.normalization_method == 'z-score':
                f_df = (f_df - f_df.mean()) / f_df.std()

            df.iloc[:, :-1] = f_df

        return df

    def load_one_battery(self, path, nominal_capacity=None):
        '''
        Read a csv file and divide the data into x and y
        :param path:
        :param nominal_capacity:
        :return:
        '''
        df = self.read_one_csv(path, nominal_capacity)
        x = df.iloc[:, :-1].values
        y = df.iloc[:, -1].values
        x1 = x[:-1]
        x2 = x[1:]
        y1 = y[:-1]
        y2 = y[1:]
        return (x1, y1), (x2, y2), df

    def load_all_battery(self, path_list, nominal_capacity):
        '''
        Read multiple csv files, divide the data into X and Y, and then package it into a dataloader
        :param path_list: list of file paths
        :param nominal_capacity: nominal capacity, used to calculate SOH
        :param batch_size: batch size
        :return: Dataloader
        '''
        X1, X2, Y1, Y2 = [], [], [], []
        all_dfs = []  # Store all dataframes for visualization
        battery_ids = []  # Store battery IDs for visualization

        if self.args.log_dir is not None and self.args.save_folder is not None:
            save_name = os.path.join(self.args.save_folder, self.args.log_dir)
            write_to_txt(save_name, 'data path:')
            write_to_txt(save_name, str(path_list))

        for i, path in enumerate(path_list):
            (x1, y1), (x2, y2), df = self.load_one_battery(path, nominal_capacity)
            # print(path)
            # print(x1.shape, x2.shape, y1.shape, y2.shape)
            X1.append(x1)
            X2.append(x2)
            Y1.append(y1)
            Y2.append(y2)
            all_dfs.append(df)
            # Extract battery ID from path for visualization
            battery_id = os.path.basename(path).split('.')[0]
            battery_ids.extend([battery_id] * len(df))

        X1 = np.concatenate(X1, axis=0)
        X2 = np.concatenate(X2, axis=0)
        Y1 = np.concatenate(Y1, axis=0)
        Y2 = np.concatenate(Y2, axis=0)

        # Combine all dataframes for visualization
        combined_df = pd.concat(all_dfs, ignore_index=True)
        combined_df['battery_id'] = battery_ids[:len(combined_df)]  # Add battery ID column

        tensor_X1 = torch.from_numpy(X1).float()
        tensor_X2 = torch.from_numpy(X2).float()
        tensor_Y1 = torch.from_numpy(Y1).float().view(-1, 1)
        tensor_Y2 = torch.from_numpy(Y2).float().view(-1, 1)
        print('X shape:', tensor_X1.shape)
        print('Y shape:', tensor_Y1.shape)

        # 有时候需要指定训练集和测试集的电池ID，因此这个函数返回一个字典，里面包含多种情况，
        # 可根据需要选择
        # 1. 传入的path_list是【训练集】、【验证集】和【测试集】的电池ID，这时候按照前80%训练，后20%测试划分，再从训练集中随机划分出验证集，比例为8:2
        # 2. 传入的path_list是【训练集】和【测试集】的电池ID，这种情况只需要按照8:2随机化划分训练集和测试集即可
        # 3. 传入的path_list是【测试集】的电池ID，则不需要划分，直接封装成dataloader即可

        # Condition 1
        # 1.1 划分训练集和测试集
        split = int(tensor_X1.shape[0] * 0.8)
        train_X1, test_X1 = tensor_X1[:split], tensor_X1[split:]
        train_X2, test_X2 = tensor_X2[:split], tensor_X2[split:]
        train_Y1, test_Y1 = tensor_Y1[:split], tensor_Y1[split:]
        train_Y2, test_Y2 = tensor_Y2[:split], tensor_Y2[split:]
        # 1.2 划分训练集和验证集
        train_X1, valid_X1, train_X2, valid_X2, train_Y1, valid_Y1, train_Y2, valid_Y2 = \
            train_test_split(train_X1, train_X2, train_Y1, train_Y2, test_size=0.2, random_state=420)

        train_loader = DataLoader(TensorDataset(train_X1, train_X2, train_Y1, train_Y2),
                                  batch_size=self.args.batch_size,
                                  shuffle=True)
        valid_loader = DataLoader(TensorDataset(valid_X1, valid_X2, valid_Y1, valid_Y2),
                                  batch_size=self.args.batch_size,
                                  shuffle=True)
        test_loader = DataLoader(TensorDataset(test_X1, test_X2, test_Y1, test_Y2),
                                 batch_size=self.args.batch_size,
                                 shuffle=False)

        # Condition 2
        train_X1, valid_X1, train_X2, valid_X2, train_Y1, valid_Y1, train_Y2, valid_Y2 = \
            train_test_split(tensor_X1, tensor_X2, tensor_Y1, tensor_Y2, test_size=0.2, random_state=420)
        train_loader_2 = DataLoader(TensorDataset(train_X1, train_X2, train_Y1, train_Y2),
                                    batch_size=self.args.batch_size,
                                    shuffle=True)
        valid_loader_2 = DataLoader(TensorDataset(valid_X1, valid_X2, valid_Y1, valid_Y2),
                                    batch_size=self.args.batch_size,
                                    shuffle=True)

        # Condition 3
        test_loader_3 = DataLoader(TensorDataset(tensor_X1, tensor_X2, tensor_Y1, tensor_Y2),
                                   batch_size=self.args.batch_size,
                                   shuffle=False)

        loader = {'train': train_loader, 'valid': valid_loader, 'test': test_loader,
                  'train_2': train_loader_2, 'valid_2': valid_loader_2,
                  'test_3': test_loader_3, 'combined_df': combined_df}
        return loader

    # =============== Feature Visualization Methods ===============
    def visualize_features(self, combined_df, save_path=None):
        """
        Visualize features in the dataset
        :param combined_df: Combined DataFrame containing all batteries
        :param save_path: Path to save visualizations
        """
        if save_path is None and self.args.save_folder is not None:
            save_path = os.path.join(self.args.save_folder, 'visualizations')
        
        # 确保目录存在
        if save_path is not None:
            os.makedirs(save_path, exist_ok=True)
            print(f"Created directory: {save_path}")

        self._plot_feature_distributions(combined_df, save_path)
        self._plot_feature_correlations(combined_df, save_path)
        self._plot_capacity_trends(combined_df, save_path)
        self._plot_feature_importance(combined_df, save_path)
        self._plot_dimensionality_reduction(combined_df, save_path)
        self._plot_feature_correlations_with_soh(combined_df, save_path)

    def _plot_feature_distributions(self, df, save_path):
        """Plot distributions of each feature"""
        print("Plotting feature distributions...")

        # Get feature columns (excluding cycle index, capacity, and battery_id)
        feature_cols = [col for col in df.columns if col not in ['cycle index', 'capacity', 'battery_id']]

        # Create figure for distribution plots
        n_features = len(feature_cols)
        n_cols = 3
        n_rows = (n_features + n_cols - 1) // n_cols

        plt.figure(figsize=(15, n_rows * 4))

        for i, feature in enumerate(feature_cols):
            plt.subplot(n_rows, n_cols, i + 1)
            sns.histplot(df[feature], kde=True)
            plt.title(f'Distribution of {feature}')
            plt.tight_layout()

        if save_path:
            plt.savefig(os.path.join(save_path, 'feature_distributions'), dpi=300, bbox_inches='tight')
            plt.close()
        else:
            plt.show()

    def _plot_feature_correlations(self, df, save_path):
        """Plot correlations between features"""
        print("Plotting feature correlations...")

        # Calculate correlations
        corr = df.drop('battery_id', axis=1).corr()

        # Create heatmap
        plt.figure(figsize=(12, 10))
        mask = np.triu(np.ones_like(corr, dtype=bool))
        sns.heatmap(corr, mask=mask, annot=False, cmap='coolwarm', vmin=-1, vmax=1,
                    linewidths=0.5, cbar_kws={"shrink": 0.8})
        plt.title('Feature Correlation Matrix')
        plt.tight_layout()

        if save_path:
            plt.savefig(os.path.join(save_path, 'feature_correlations.png'), dpi=300, bbox_inches='tight')
            plt.close()
        else:
            plt.show()

        # Plot correlation with capacity specifically
        plt.figure(figsize=(10, 6))
        capacity_corr = corr['capacity'].drop('capacity').sort_values(ascending=False)
        sns.barplot(x=capacity_corr.values, y=capacity_corr.index)
        plt.title('Feature Correlation with Capacity')
        plt.tight_layout()

        if save_path:
            plt.savefig(os.path.join(save_path, 'capacity_correlations.png'), dpi=300, bbox_inches='tight')
            plt.close()
        else:
            plt.show()

    def _plot_capacity_trends(self, df, save_path):
        """Plot capacity degradation trends for different batteries"""
        print("Plotting capacity degradation trends...")

        plt.figure(figsize=(12, 8))

        # Get unique battery IDs
        unique_batteries = df['battery_id'].unique()
        num_batteries = len(unique_batteries)

        # Use a colormap to distinguish different batteries
        colors = plt.cm.viridis(np.linspace(0, 1, num_batteries))

        for i, battery in enumerate(unique_batteries):
            battery_data = df[df['battery_id'] == battery]
            plt.plot(battery_data['cycle index'], battery_data['capacity'],
                     label=battery, color=colors[i], alpha=0.7)

        plt.title('Capacity Degradation Across Different Batteries')
        plt.xlabel('Cycle Index')
        plt.ylabel('Capacity (normalized)')

        # If there are many batteries, don't show all labels
        if num_batteries <= 10:
            plt.legend()
        else:
            plt.legend(['Multiple batteries'])

        plt.grid(True, linestyle='--', alpha=0.7)
        plt.tight_layout()

        if save_path:
            plt.savefig(os.path.join(save_path, 'capacity_trends.png'), dpi=300, bbox_inches='tight')
            plt.close()
        else:
            plt.show()

    def _plot_feature_importance(self, df, save_path):
        """
        Calculate and plot feature importance based on correlation with capacity
        and feature variance
        """
        print("Plotting feature importance metrics...")

        # Get feature columns (excluding cycle index, capacity, and battery_id)
        feature_cols = [col for col in df.columns if col not in ['cycle index', 'capacity', 'battery_id']]

        # Calculate absolute correlation with capacity
        corr = df[feature_cols + ['capacity']].corr()
        abs_corr = abs(corr['capacity'].drop('capacity'))

        # Calculate feature variance (normalized)
        variances = df[feature_cols].var()
        norm_var = variances / variances.max()

        # Combined score (correlation * normalized variance)
        combined_score = abs_corr * norm_var
        combined_score = combined_score.sort_values(ascending=False)

        # Plot
        plt.figure(figsize=(12, 8))

        plt.subplot(3, 1, 1)
        sns.barplot(x=abs_corr.values, y=abs_corr.index, palette='viridis')
        plt.title('Feature Importance (Correlation with Capacity)')
        plt.tight_layout()

        plt.subplot(3, 1, 2)
        sns.barplot(x=norm_var.values, y=norm_var.index, palette='viridis')
        plt.title('Feature Importance (Normalized Variance)')
        plt.tight_layout()

        plt.subplot(3, 1, 3)
        sns.barplot(x=combined_score.values, y=combined_score.index, palette='viridis')
        plt.title('Feature Importance (Combined Score)')
        plt.tight_layout()

        plt.subplots_adjust(hspace=0.4)

        if save_path:
            plt.savefig(os.path.join(save_path, 'feature_importance.png'), dpi=300, bbox_inches='tight')
            plt.close()
        else:
            plt.show()

    def _plot_dimensionality_reduction(self, df, save_path):
        """Apply dimensionality reduction and visualize data clusters"""
        print("Plotting dimensionality reduction visualizations...")

        # Get feature columns (excluding cycle index, capacity, and battery_id)
        feature_cols = [col for col in df.columns if col not in ['cycle index', 'capacity', 'battery_id']]

        # Sample data if there are too many rows (for faster computation)
        if len(df) > 5000:
            sampled_df = df.sample(5000, random_state=42)
        else:
            sampled_df = df.copy()

        X = sampled_df[feature_cols].values
        y = sampled_df['capacity'].values

        # Apply PCA
        pca = PCA(n_components=2)
        X_pca = pca.fit_transform(X)

        # Apply t-SNE
        tsne = TSNE(n_components=2, random_state=42, perplexity=min(30, len(X) // 10))
        X_tsne = tsne.fit_transform(X)

        # Create plots
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(20, 8))

        # PCA plot
        scatter1 = ax1.scatter(X_pca[:, 0], X_pca[:, 1], c=y, cmap='viridis',
                               alpha=0.7, s=30, edgecolors='none')
        ax1.set_title('PCA Projection of Battery Features')
        ax1.set_xlabel(f'PC1 ({pca.explained_variance_ratio_[0]:.2%} variance)')
        ax1.set_ylabel(f'PC2 ({pca.explained_variance_ratio_[1]:.2%} variance)')
        ax1.grid(True, linestyle='--', alpha=0.7)
        fig.colorbar(scatter1, ax=ax1, label='Capacity')

        # t-SNE plot
        scatter2 = ax2.scatter(X_tsne[:, 0], X_tsne[:, 1], c=y, cmap='viridis',
                               alpha=0.7, s=30, edgecolors='none')
        ax2.set_title('t-SNE Projection of Battery Features')
        ax2.set_xlabel('t-SNE Dimension 1')
        ax2.set_ylabel('t-SNE Dimension 2')
        ax2.grid(True, linestyle='--', alpha=0.7)
        fig.colorbar(scatter2, ax=ax2, label='Capacity')

        plt.tight_layout()

        if save_path:
            plt.savefig(os.path.join(save_path, 'dimensionality_reduction.png'), dpi=300, bbox_inches='tight')
            plt.close()
        else:
            plt.show()

    def _plot_feature_correlations_with_soh(self, df, save_path):
        """
        Plot correlation matrix including capacity (SOH) and bar plot of feature vs capacity correlations
        :param df: DataFrame containing features and 'capacity'
        :param save_path: Path to save visualizations
        """
        print("Plotting feature correlations with SOH...")

        # 确保 capacity 存在
        if 'capacity' not in df.columns:
            raise ValueError("DataFrame must contain 'capacity' column for SOH analysis")

        # 包含 capacity 在内的所有特征
        cols = [col for col in df.columns if col != 'battery_id']
        corr = df[cols].corr()

        # =============================
        # 1. 绘制完整相关性热力图（包括 capacity）
        # =============================
        plt.figure(figsize=(14, 12))
        mask = np.triu(np.ones_like(corr, dtype=bool))  # 上三角遮罩
        sns.heatmap(corr, mask=mask, annot=False, cmap='coolwarm', vmin=-1, vmax=1,
                    linewidths=0.5, cbar_kws={"shrink": 0.8})
        plt.title('Feature Correlation Matrix (Including SOH)', fontsize=16)
        plt.tight_layout()
        if save_path:
            plt.savefig(os.path.join(save_path, 'feature_correlation_with_soh_heatmap.png'),
                        dpi=300, bbox_inches='tight')
            plt.close()
        else:
            plt.show()

        # =============================
        # 2. 单独绘制每个特征与 capacity 的相关性条形图
        # =============================
        capacity_corr = corr['capacity'].drop('capacity').sort_values(ascending=False)

        plt.figure(figsize=(10, 6))
        sns.barplot(x=capacity_corr.values, y=capacity_corr.index, palette='viridis')
        plt.title('Feature Correlation with SOH (Capacity)', fontsize=14)
        plt.xlabel('Correlation Coefficient')
        plt.ylabel('Features')
        plt.grid(True, linestyle='--', alpha=0.6)
        plt.tight_layout()
        if save_path:
            plt.savefig(os.path.join(save_path, 'feature_correlation_with_soh_bar.png'),
                        dpi=300, bbox_inches='tight')
            plt.close()
        else:
            plt.show()


class XJTUdata(DF):
    def __init__(self, root, args):
        super(XJTUdata, self).__init__(args)
        self.root = root
        self.file_list = os.listdir(root)
        self.variables = pd.read_csv(os.path.join(root, self.file_list[0])).columns
        self.num = len(self.file_list)
        self.batch_names = ['2C', '3C', 'R2.5', 'R3', 'RW', 'satellite']
        self.batch_size = args.batch_size

        if self.normalization:
            self.nominal_capacity = 2.0
        else:
            self.nominal_capacity = None
        # print('-'*20,'XJTU data','-'*20)

    def read_one_batch(self, batch='2C'):
        '''
        读取一个批次的csv文件,并把数据分成x1,y1,x2,y2四部分，并封装成dataloader
        English version: Read a batch of csv files, divide the data into four parts: x1, y1, x2, y2, and encapsulate it into a dataloader
        :param batch: int or str:batch
        :return: dict
        '''
        if isinstance(batch, int):
            batch = self.batch_names[batch]
        assert batch in self.batch_names, 'batch must be in {}'.format(self.batch_names)
        file_list = []
        for i in range(self.num):
            if batch in self.file_list[i]:
                path = os.path.join(self.root, self.file_list[i])
                file_list.append(path)
        loader = self.load_all_battery(path_list=file_list, nominal_capacity=self.nominal_capacity)

        # Add feature visualization if requested
        if hasattr(self.args, 'visualize_features') and self.args.visualize_features:
            self.visualize_features(loader['combined_df'],
                                    os.path.join(self.args.save_folder, f'xjtu_{batch}_visualizations'))
        return loader

    def read_all(self, specific_path_list=None):
        '''
        读取所有csv文件，并把数据分成x1,y1,x2,y2四部分，并封装成dataloader
        English version: Read all csv files, divide the data into four parts: x1, y1, x2, y2, and encapsulate it into a dataloader
        :return: dict
        '''
        if specific_path_list is None:
            file_list = []
            for file in self.file_list:
                path = os.path.join(self.root, file)
                file_list.append(path)
            loader = self.load_all_battery(path_list=file_list, nominal_capacity=self.nominal_capacity)
        else:
            loader = self.load_all_battery(path_list=specific_path_list, nominal_capacity=self.nominal_capacity)

        # Add feature visualization if requested
        if hasattr(self.args, 'visualize_features') and self.args.visualize_features:
            self.visualize_features(loader['combined_df'],
                                    os.path.join(self.args.save_folder, 'xjtu_all_visualizations'))
        return loader


class HUSTdata(DF):
    def __init__(self, root='../data/HUST data', args=None):
        super(HUSTdata, self).__init__(args)
        self.root = root
        if self.normalization:
            self.nominal_capacity = 1.1
        else:
            self.nominal_capacity = None
        # print('-'*20,'HUST data','-'*20)

    def read_all(self, specific_path_list=None):
        '''
        读取所有csv文件:如果指定了specific_path_list,则读取指定的文件；否则读取所有文件；
        把数据分成x1,y1,x2,y2四部分，并封装成dataloader
        English version:
        Read all csv files.
        If specific_path_list is not None, read the specified file;
        otherwise read all files;
        :param self:
        :param specific_path:
        :return: dict
        '''
        if specific_path_list is None:
            file_list = []
            files = os.listdir(self.root)
            for file in files:
                path = os.path.join(self.root, file)
                file_list.append(path)
            loader = self.load_all_battery(path_list=file_list, nominal_capacity=self.nominal_capacity)
        else:
            loader = self.load_all_battery(path_list=specific_path_list, nominal_capacity=self.nominal_capacity)

        # Add feature visualization if requested
        if hasattr(self.args, 'visualize_features') and self.args.visualize_features:
            self.visualize_features(loader['combined_df'],
                                    os.path.join(self.args.save_folder, 'hust_visualizations'))
        return loader


class MITdata(DF):
    def __init__(self, root='../data/MIT data', args=None):
        super(MITdata, self).__init__(args)
        self.root = root
        self.batchs = ['2017-05-12', '2017-06-30', '2018-04-12']
        if self.normalization:
            self.nominal_capacity = 1.1
        else:
            self.nominal_capacity = None
        # print('-' * 20, 'MIT data', '-' * 20)

    def read_one_batch(self, batch):
        '''
        读取一个批次的csv文件
        English version: Read a batch of csv files
        :param batch: int,可选[1,2,3]
        :return: dict
        '''
        assert batch in [1, 2, 3], 'batch must be in {}'.format([1, 2, 3])
        root = os.path.join(self.root, self.batchs[batch - 1])
        file_list = os.listdir(root)
        path_list = []
        for file in file_list:
            file_name = os.path.join(root, file)
            path_list.append(file_name)
        loader = self.load_all_battery(path_list=path_list, nominal_capacity=self.nominal_capacity)

        # Add feature visualization if requested
        if hasattr(self.args, 'visualize_features') and self.args.visualize_features:
            self.visualize_features(loader['combined_df'],
                                    os.path.join(self.args.save_folder, f'mit_batch{batch}_visualizations'))
        return loader

    def read_all(self, specific_path_list=None):
        '''
        读取所有csv文件。如果指定了specific_path_list,则读取指定的文件；否则读取所有文件；封装成dataloader
        English version:
        Read all csv files.
        If specific_path_list is not None, read the specified file; otherwise read all files;
        :param self:
        :return: dict
        '''
        if specific_path_list is None:
            file_list = []
            for batch in self.batchs:
                root = os.path.join(self.root, batch)
                files = os.listdir(root)
                for file in files:
                    path = os.path.join(root, file)
                    file_list.append(path)
            loader = self.load_all_battery(path_list=file_list, nominal_capacity=self.nominal_capacity)
        else:
            loader = self.load_all_battery(path_list=specific_path_list, nominal_capacity=self.nominal_capacity)

        # Add feature visualization if requested
        if hasattr(self.args, 'visualize_features') and self.args.visualize_features:
            self.visualize_features(loader['combined_df'],
                                    os.path.join(self.args.save_folder, 'mit_all_visualizations'))
        return loader


class TJUdata(DF):
    def __init__(self, root='../data/TJU data', args=None):
        super(TJUdata, self).__init__(args)
        self.root = root
        self.batchs = ['Dataset_1_NCA_battery', 'Dataset_2_NCM_battery', 'Dataset_3_NCM_NCA_battery']
        if self.normalization:
            self.nominal_capacities = [3.5, 3.5, 2.5]
        else:
            self.nominal_capacities = [None, None, None]
        # print('-' * 20, 'TJU data', '-' * 20)

    def read_one_batch(self, batch):
        '''
        读取一个批次的csv文件
        English version: Read a batch of csv files
        :param batch: int,可选[1,2,3]; optional[1,2,3]
        :return: DataFrame
        '''
        assert batch in [1, 2, 3], 'batch must be in {}'.format([1, 2, 3])
        root = os.path.join(self.root, self.batchs[batch - 1])
        file_list = os.listdir(root)
        df = pd.DataFrame()
        path_list = []
        for file in file_list:
            file_name = os.path.join(root, file)
            path_list.append(file_name)
        loader = self.load_all_battery(path_list=path_list, nominal_capacity=self.nominal_capacities[batch - 1])

        # Add feature visualization if requested
        if hasattr(self.args, 'visualize_features') and self.args.visualize_features:
            self.visualize_features(loader['combined_df'],
                                    os.path.join(self.args.save_folder, f'tju_batch{batch}_visualizations'))
        return loader

    def read_all(self, specific_path_list):
        '''
        读取所有csv文件,封装成dataloader
        English version: Read all csv files and encapsulate them into a dataloader
        :param self:
        :return: dict
        '''
        for i, batch in enumerate(self.batchs):
            if batch in specific_path_list[0]:
                normal_capacity = self.nominal_capacities[i]
                break
        loader = self.load_all_battery(path_list=specific_path_list, nominal_capacity=normal_capacity)

        # Add feature visualization if requested
        if hasattr(self.args, 'visualize_features') and self.args.visualize_features:
            self.visualize_features(loader['combined_df'],
                                    os.path.join(self.args.save_folder, 'tju_specific_visualizations'))
        return loader


if __name__ == '__main__':
    import argparse


    def get_args():
        parser = argparse.ArgumentParser()
        parser.add_argument('--data', type=str, default='MIT', help='XJTU, HUST, MIT, TJU')
        parser.add_argument('--batch', type=int, default=1, help='1,2,3')
        parser.add_argument('--batch_size', type=int, default=256, help='batch size')
        parser.add_argument('--normalization_method', type=str, default='z-score', help='min-max,z-score')
        parser.add_argument('--log_dir', type=str, default='test.txt', help='log dir')
        parser.add_argument('--save_folder', type=str, default=r'G:\PINN\PINN4SOH\results\image results',
                            help='save folder')
        parser.add_argument('--visualize_features', type=bool, default=True, help='whether to visualize features')
        parser.add_argument('--visualization_format', type=str, default='png', help='png,jpg,pdf,svg')
        parser.add_argument('--visualization_dpi', type=int, default=300, help='dpi of saved figures')
        parser.add_argument('--max_samples_visualization', type=int, default=10000,
                            help='max samples for visualization')
        return parser.parse_args()


    args = get_args()


    # Create visualization directory if it doesn't exist
    if args.visualize_features:
        vis_dir = os.path.join(args.save_folder, 'visualizations')
        os.makedirs(vis_dir, exist_ok=True)
        print(f"Visualizations will be saved to: {vis_dir}")

    if args.data == 'XJTU':
        data_loader = XJTUdata(root='../data/XJTU data', args=args)
        if args.batch == 0:  # Read all batches
            loader = data_loader.read_all()
            print("Loaded all XJTU data")
        else:
            # Convert batch number to batch name if needed
            if isinstance(args.batch, int) and args.batch > 0 and args.batch <= len(data_loader.batch_names):
                batch_name = data_loader.batch_names[args.batch - 1]
            else:
                batch_name = args.batch
            loader = data_loader.read_one_batch(batch_name)
            print(f"Loaded XJTU data batch: {batch_name}")

    elif args.data == 'HUST':
        data_loader = HUSTdata(args=args)
        loader = data_loader.read_all()
        print("Loaded HUST data")

    elif args.data == 'MIT':
        data_loader = MITdata(args=args)
        if args.batch == 0:  # Read all batches
            loader = data_loader.read_all()
            print("Loaded all MIT data")
        else:
            loader = data_loader.read_one_batch(batch=args.batch)
            print(f"Loaded MIT data batch: {args.batch}")

    elif args.data == 'TJU':
        data_loader = TJUdata(args=args)
        if args.batch == 0:  # Read all batches
            # For TJU, we need specific paths for read_all
            file_list = []
            for batch_name in data_loader.batchs:
                batch_dir = os.path.join(data_loader.root, batch_name)
                files = os.listdir(batch_dir)
                for file in files:
                    path = os.path.join(batch_dir, file)
                    file_list.append(path)
            loader = data_loader.read_all(specific_path_list=file_list)
            print("Loaded all TJU data")
        else:
            loader = data_loader.read_one_batch(batch=args.batch)
            print(f"Loaded TJU data batch: {args.batch}")

    # Load and process data
    train_loader = loader['train']
    test_loader = loader['test']
    valid_loader = loader['valid']
    all_loader = loader['test_3']
    print('train_loader:', len(train_loader),
          'test_loader:', len(test_loader),
          'valid_loader:', len(valid_loader),
          'all_loader:', len(all_loader))

    # Display sample data batch
    print("\nSample data batch:")
    for iter, (x1, x2, y1, y2) in enumerate(train_loader):
        print('x1 shape:', x1.shape)
        print('x2 shape:', x2.shape)
        print('y1 shape:', y1.shape)
        print('y2 shape:', y2.shape)
        print('y1 max:', y1.max().item())
        print('Feature vector sample:', x1[0][:5])  # Show first 5 values of first sample
        break

    # Visualize features if requested
    if args.visualize_features:
        print("\nVisualizing features...")

        # Get feature names
        if args.data == 'XJTU':
            # Extract features from the combined dataframe
            combined_df = loader['combined_df']
            feature_names = [col for col in combined_df.columns
                             if col not in ['cycle index', 'capacity', 'battery_id']]
            print(f"Dataset has {len(feature_names)} features: {feature_names}")

            # Create additional feature comparison visualizations
            print("Creating additional feature visualizations...")

            # 1. Feature vs. Cycle plot for key features
            num_features_to_plot = min(5, len(feature_names))
            top_features = feature_names[:num_features_to_plot]

            plt.figure(figsize=(15, 10))
            for i, feature in enumerate(top_features):
                plt.subplot(num_features_to_plot, 1, i + 1)

                # Sample batteries to plot (for clarity)
                sample_batteries = combined_df['battery_id'].unique()[:3]

                for battery in sample_batteries:
                    battery_data = combined_df[combined_df['battery_id'] == battery]
                    plt.plot(battery_data['cycle index'], battery_data[feature],
                             label=f"{battery}" if i == 0 else "", alpha=0.7)

                plt.title(f'{feature} vs. Cycle Index')
                plt.ylabel(feature)
                if i == num_features_to_plot - 1:
                    plt.xlabel('Cycle Index')
                plt.grid(True, linestyle='--', alpha=0.7)

            if num_features_to_plot > 0:
                plt.legend(loc='upper right')
            plt.tight_layout()
            plt.savefig(os.path.join(vis_dir, f'{args.data}_features_vs_cycle.{args.visualization_format}'),
                        dpi=args.visualization_dpi, bbox_inches='tight')
            plt.close()

            # 2. Parallel coordinates plot for selected features
            from pandas.plotting import parallel_coordinates

            # Select a subset of data for the parallel coordinates plot
            sample_size = min(500, len(combined_df))
            sampled_data = combined_df.sample(sample_size, random_state=42)

            # Bin the capacity into categories for better visualization
            sampled_data['capacity_bin'] = pd.qcut(sampled_data['capacity'], 4,
                                                   labels=['Low', 'Medium-Low', 'Medium-High', 'High'])

            # Select features to include
            selected_features = top_features + ['capacity_bin']
            plt.figure(figsize=(15, 8))
            parallel_coordinates(sampled_data[selected_features], 'capacity_bin', colormap=plt.cm.viridis)
            plt.title('Parallel Coordinates Plot of Key Features by Capacity Level')
            plt.grid(True, linestyle='--', alpha=0.7)
            plt.tight_layout()
            plt.savefig(os.path.join(vis_dir, f'{args.data}_parallel_coords.{args.visualization_format}'),
                        dpi=args.visualization_dpi, bbox_inches='tight')
            plt.close()

            # 3. Joint plots for top correlated features with capacity
            # Calculate correlation with capacity
            corr_with_capacity = combined_df.corr()['capacity'].drop('capacity').abs().sort_values(ascending=False)
            top_correlated = corr_with_capacity.index[:3]  # Top 3 correlated features

            for feature in top_correlated:
                plt.figure(figsize=(12, 8))
                sns.jointplot(
                    data=sampled_data,
                    x=feature,
                    y='capacity',
                    kind='scatter',
                    joint_kws={'alpha': 0.5, 's': 30, 'edgecolor': 'k', 'linewidth': 0.5},
                    height=8
                )
                plt.suptitle(f'Joint Distribution of {feature} and Capacity', y=1.02)
                plt.tight_layout()
                plt.savefig(os.path.join(vis_dir, f'{args.data}_{feature}_jointplot.{args.visualization_format}'),
                            dpi=args.visualization_dpi, bbox_inches='tight')
                plt.close()

            # 4. 3D scatter plot of top features and capacity
            if len(top_correlated) >= 2:
                from mpl_toolkits.mplot3d import Axes3D

                fig = plt.figure(figsize=(12, 10))
                ax = fig.add_subplot(111, projection='3d')

                scatter = ax.scatter(
                    sampled_data[top_correlated[0]],
                    sampled_data[top_correlated[1]],
                    sampled_data['capacity'],
                    c=sampled_data['cycle index'],
                    cmap='viridis',
                    s=30,
                    alpha=0.7
                )

                ax.set_xlabel(top_correlated[0])
                ax.set_ylabel(top_correlated[1])
                ax.set_zlabel('Capacity')
                ax.set_title(f'3D Relationship between Top Features and Capacity')

                cbar = fig.colorbar(scatter, ax=ax, pad=0.1)
                cbar.set_label('Cycle Index')

                plt.tight_layout()
                plt.savefig(os.path.join(vis_dir, f'{args.data}_3d_feature_capacity.{args.visualization_format}'),
                            dpi=args.visualization_dpi, bbox_inches='tight')
                plt.close()



            print(f"All visualizations saved to {vis_dir}")