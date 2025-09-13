import torch
import torch.nn as nn
import numpy as np
import os
from utils.util import AverageMeter, get_logger
from Model.Compare_Models import MLP, CNN
from Model.Model import LR_Scheduler, PINN
from dataloader.dataloader import XJTUdata, HUSTdata, MITdata, TJUdata
import argparse
from sklearn.svm import SVR
from sklearn.multioutput import MultiOutputRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error
import joblib

class BiLSTMEncoder_O(nn.Module):
    def __init__(self, input_dim=17, output_dim=1, hidden_dim=60, dropout=0.2):
        super(BiLSTMEncoder, self).__init__()
        # 将输入特征转换为序列形式处理
        self.fc_in = nn.Linear(input_dim, hidden_dim)
        self.lstm = nn.LSTM(input_size=hidden_dim,
                            hidden_size=hidden_dim,
                            num_layers=2,
                            batch_first=True,
                            bidirectional=True)
        self.dropout = nn.Dropout(p=dropout)
        self.fc_out = nn.Linear(hidden_dim * 2, output_dim)

    def forward(self, x):
        # x形状为[batch, features]
        batch_size = x.shape[0]

        # 通过线性层转换特征
        x = self.fc_in(x)  # [batch, hidden_dim]

        # 将特征重塑为序列形式 [batch, seq_len=1, hidden_dim]
        x = x.unsqueeze(1)

        # 通过LSTM
        lstm_out, _ = self.lstm(x)  # [batch, 1, hidden_dim*2]
        lstm_out = lstm_out.squeeze(1)  # [batch, hidden_dim*2]

        # Dropout和输出层
        lstm_out = self.dropout(lstm_out)
        output = self.fc_out(lstm_out)  # [batch, output_dim]
        return output



class Sin(nn.Module):
    def __init__(self):
        super(Sin, self).__init__()

    def forward(self, x):
        return torch.sin(x)


class LSTMEncoder(nn.Module):
    def __init__(self, input_dim=17, output_dim=32, hidden_dim=60, dropout=0.2):
        super(LSTMEncoder, self).__init__()
        # 将输入特征转换为序列形式处理
        self.fc_in = nn.Linear(input_dim, hidden_dim)
        self.lstm = nn.LSTM(input_size=hidden_dim,
                            hidden_size=hidden_dim,
                            num_layers=2,
                            batch_first=True,
                            bidirectional=False)  # 单向LSTM
        self.dropout = nn.Dropout(p=dropout)
        self.fc_out = nn.Linear(hidden_dim, output_dim)  # 输出32维特征编码

    def forward(self, x):
        # x形状为[batch, features]
        batch_size = x.shape[0]

        # 通过线性层转换特征
        x = self.fc_in(x)  # [batch, hidden_dim]

        # 将特征重塑为序列形式 [batch, seq_len=1, hidden_dim]
        x = x.unsqueeze(1)

        # 通过LSTM
        lstm_out, _ = self.lstm(x)  # [batch, 1, hidden_dim]
        lstm_out = lstm_out.squeeze(1)  # [batch, hidden_dim]

        # Dropout和输出层
        lstm_out = self.dropout(lstm_out)
        output = self.fc_out(lstm_out)  # [batch, output_dim=32]
        return output


class BiLSTMEncoder(nn.Module):
    def __init__(self, input_dim=17, output_dim=32, hidden_dim=60, dropout=0.2):
        super(BiLSTMEncoder, self).__init__()
        # 将输入特征转换为序列形式处理
        self.fc_in = nn.Linear(input_dim, hidden_dim)
        self.lstm = nn.LSTM(input_size=hidden_dim,
                            hidden_size=hidden_dim,
                            num_layers=2,
                            batch_first=True,
                            bidirectional=True)
        self.dropout = nn.Dropout(p=dropout)
        self.fc_out = nn.Linear(hidden_dim * 2, output_dim)  # 输出32维特征编码

    def forward(self, x):
        # x形状为[batch, features]
        batch_size = x.shape[0]

        # 通过线性层转换特征
        x = self.fc_in(x)  # [batch, hidden_dim]

        # 将特征重塑为序列形式 [batch, seq_len=1, hidden_dim]
        x = x.unsqueeze(1)

        # 通过LSTM
        lstm_out, _ = self.lstm(x)  # [batch, 1, hidden_dim*2]
        lstm_out = lstm_out.squeeze(1)  # [batch, hidden_dim*2]

        # Dropout和输出层
        lstm_out = self.dropout(lstm_out)
        output = self.fc_out(lstm_out)  # [batch, output_dim=32]
        return output


class Predictor(nn.Module):
    def __init__(self, input_dim=32):
        super(Predictor, self).__init__()
        self.net = nn.Sequential(
            nn.Dropout(p=0.2),
            nn.Linear(input_dim, 32),
            Sin(),
            nn.Linear(32, 1)
        )
        self.input_dim = input_dim

    def forward(self, x):
        return self.net(x)
class Solution_u_LSTM(nn.Module):
    def __init__(self):
        super(Solution_u_LSTM, self).__init__()
        self.encoder = LSTMEncoder(input_dim=17, output_dim=32, hidden_dim=60, dropout=0.2)
        self.predictor = Predictor(input_dim=32)
        self._init_()

    def get_embedding(self, x):
        return self.encoder(x)

    def forward(self, x):
        x = self.encoder(x)
        x = self.predictor(x)
        return x

    def _init_(self):
        for layer in self.modules():
            if isinstance(layer, nn.Linear):
                nn.init.xavier_normal_(layer.weight)
                nn.init.constant_(layer.bias, 0)
            elif isinstance(layer, nn.LSTM):
                for name, param in layer.named_parameters():
                    if 'weight' in name:
                        nn.init.xavier_normal_(param)
                    elif 'bias' in name:
                        nn.init.constant_(param, 0)


class Solution_u_BiLSTM(nn.Module):
    def __init__(self):
        super(Solution_u_BiLSTM, self).__init__()
        self.encoder = BiLSTMEncoder(input_dim=17, output_dim=32, hidden_dim=60, dropout=0.2)
        self.predictor = Predictor(input_dim=32)
        self._init_()

    def get_embedding(self, x):
        return self.encoder(x)

    def forward(self, x):
        x = self.encoder(x)
        x = self.predictor(x)
        return x

    def _init_(self):
        for layer in self.modules():
            if isinstance(layer, nn.Linear):
                nn.init.xavier_normal_(layer.weight)
                nn.init.constant_(layer.bias, 0)
            elif isinstance(layer, nn.LSTM):
                for name, param in layer.named_parameters():
                    if 'weight' in name:
                        nn.init.xavier_normal_(param)
                    elif 'bias' in name:
                        nn.init.constant_(param, 0)

class SVMTrainer():
    def __init__(self, train_loader, valid_loader, test_loader, args):
        self.args = args
        self.train_loader = train_loader
        self.valid_loader = valid_loader
        self.test_loader = test_loader

        self.save_dir = args.save_folder
        if not os.path.exists(self.save_dir):
            os.makedirs(self.save_dir)

        self.logger = get_logger(os.path.join(args.save_folder, args.log_dir))

        # SVM模型和预处理器
        self.scaler_X = StandardScaler()
        self.scaler_y = StandardScaler()
        self.model = MultiOutputRegressor(SVR(kernel='rbf', C=1.0, gamma='scale'))

    def clear_logger(self):
        if self.logger.handlers:
            self.logger.removeHandler(self.logger.handlers[0])
            self.logger.handlers.clear()

    def prepare_data(self, loader):
        """将DataLoader转换为numpy数组"""
        X_list = []
        y_list = []

        for (x1, _, y1, _) in loader:
            X_list.append(x1.numpy())
            y_list.append(y1.numpy())

        X = np.concatenate(X_list, axis=0)
        y = np.concatenate(y_list, axis=0)

        return X, y

    def train(self):
        # 准备训练数据
        X_train, y_train = self.prepare_data(self.train_loader)
        X_valid, y_valid = self.prepare_data(self.valid_loader)

        # 数据标准化
        X_train_scaled = self.scaler_X.fit_transform(X_train)
        X_valid_scaled = self.scaler_X.transform(X_valid)
        y_train_scaled = self.scaler_y.fit_transform(y_train)

        self.logger.info(f"Training data shape: X={X_train_scaled.shape}, y={y_train_scaled.shape}")

        # 训练SVM模型
        self.logger.info("开始训练SVM模型...")
        self.model.fit(X_train_scaled, y_train_scaled)

        # 验证
        y_valid_pred_scaled = self.model.predict(X_valid_scaled)
        y_valid_pred = self.scaler_y.inverse_transform(y_valid_pred_scaled)

        valid_mse = mean_squared_error(y_valid, y_valid_pred)
        self.logger.info(f"验证集MSE: {valid_mse:.6f}")

        # 保存模型和预处理器
        joblib.dump(self.model, os.path.join(self.save_dir, 'svm_model.pkl'))
        joblib.dump(self.scaler_X, os.path.join(self.save_dir, 'scaler_X.pkl'))
        joblib.dump(self.scaler_y, os.path.join(self.save_dir, 'scaler_y.pkl'))

        self.clear_logger()

    def test(self):
        # 准备测试数据
        X_test, y_test = self.prepare_data(self.test_loader)

        # 数据标准化
        X_test_scaled = self.scaler_X.transform(X_test)

        # 预测
        y_pred_scaled = self.model.predict(X_test_scaled)
        y_pred = self.scaler_y.inverse_transform(y_pred_scaled)

        # 保存结果
        if self.save_dir is not None:
            np.save(os.path.join(self.save_dir, 'true_label.npy'), y_test)
            np.save(os.path.join(self.save_dir, 'pred_label.npy'), y_pred)

        return y_test, y_pred


class Trainer():
    def __init__(self, model, train_loader, valid_loader, test_loader, args):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = model.to(self.device)
        self.args = args
        self.train_loader = train_loader
        self.valid_loader = valid_loader
        self.test_loader = test_loader

        self.save_dir = args.save_folder
        if not os.path.exists(self.save_dir):
            os.makedirs(self.save_dir)
        self.epochs = args.epochs
        self.logger = get_logger(os.path.join(args.save_folder, args.log_dir))

        self.loss_meter = AverageMeter()
        self.loss_func = nn.MSELoss()
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=args.warmup_lr)
        self.scheduler = LR_Scheduler(optimizer=self.optimizer,
                                      warmup_epochs=args.warmup_epochs,
                                      warmup_lr=args.warmup_lr,
                                      num_epochs=args.epochs,
                                      base_lr=args.lr,
                                      final_lr=args.final_lr)

    def clear_logger(self):
        if self.logger.handlers:
            self.logger.removeHandler(self.logger.handlers[0])
            self.logger.handlers.clear()

    def train_one_epoch(self, epoch):
        self.model.train()
        self.loss_meter.reset()
        for (x1, _, y1, _) in self.train_loader:
            x1 = x1.to(self.device)
            y1 = y1.to(self.device)

            y_pred = self.model(x1)
            loss = self.loss_func(y_pred, y1)
            self.optimizer.zero_grad()
            loss.backward()
            self.optimizer.step()

            self.loss_meter.update(loss.item())
        info = '[Train] epoch:{:0>3d}, data loss:{:.6f}'.format(epoch, self.loss_meter.avg)
        self.logger.info(info)
        return self.loss_meter.avg

    def valid(self, epoch):
        self.model.eval()
        self.loss_meter.reset()
        with torch.no_grad():
            for (x1, _, y1, _) in self.valid_loader:
                x1 = x1.to(self.device)
                y1 = y1.to(self.device)

                y_pred = self.model(x1)
                loss = self.loss_func(y_pred, y1)
                self.loss_meter.update(loss.item())
        info = '[Valid] epoch:{:0>3d}, data loss:{:.6f}'.format(epoch, self.loss_meter.avg)
        self.logger.info(info)
        return self.loss_meter.avg

    def test(self):
        self.model.eval()
        self.loss_meter.reset()
        true_label = []
        pred_label = []
        with torch.no_grad():
            for (x1, _, y1, _) in self.test_loader:
                x1 = x1.to(self.device)
                y_pred = self.model(x1)

                true_label.append(y1.cpu().detach().numpy())
                pred_label.append(y_pred.cpu().detach().numpy())
        true_label = np.concatenate(true_label, axis=0)
        pred_label = np.concatenate(pred_label, axis=0)
        if self.save_dir is not None:
            np.save(os.path.join(self.save_dir, 'true_label.npy'), true_label)
            np.save(os.path.join(self.save_dir, 'pred_label.npy'), pred_label)
        return true_label, pred_label

    def train(self):
        min_loss = 100
        early_stop = 0
        for epoch in range(1, self.epochs + 1):
            early_stop += 1
            train_loss = self.train_one_epoch(epoch)
            current_lr = self.scheduler.step()
            valid_loss = self.valid(epoch)
            if valid_loss < min_loss and self.test_loader is not None:
                min_loss = valid_loss
                true_label, pred_label = self.test()
                early_stop = 0
            if early_stop > 10:
                break
        self.clear_logger()


def load_model(args):
    if args.model == 'MLP':
        model = MLP()
    elif args.model == 'CNN':
        model = CNN()
    elif args.model == 'LSTM':
        # 单向LSTM模型
        model = Solution_u_LSTM()
    elif args.model == 'BiLSTM':
        # 双向LSTM模型
        model = Solution_u_BiLSTM()
    elif args.model == 'Bilstm-O':
        model = BiLSTMEncoder_O()
    return model


def load_MIT_data(args, small_sample=None):
    root = 'data/MIT data'
    train_list = []
    test_list = []
    for batch in ['2017-05-12', '2017-06-30', '2018-04-12']:
        batch_root = os.path.join(root, batch)
        files = os.listdir(batch_root)
        for f in files:
            id = int(f.split('-')[-1].split('.')[0])
            if id % 5 == 0:
                test_list.append(os.path.join(batch_root, f))
            else:
                train_list.append(os.path.join(batch_root, f))
    if small_sample is not None:
        train_list = train_list[:small_sample]
    data = MITdata(root=root, args=args)
    trainloader = data.read_all(specific_path_list=train_list)
    testloader = data.read_all(specific_path_list=test_list)
    dataloader = {'train': trainloader['train_2'], 'valid': trainloader['valid_2'], 'test': testloader['test_3']}

    return dataloader


def get_args():
    parser = argparse.ArgumentParser('The parameters of Comparision methods')
    parser.add_argument('--model', type=str, default='CNN', choices=['MLP', 'CNN', 'PINN', 'LSTM', 'BiLSTM', 'SVM'])
    parser.add_argument('--dataset', type=str, default='MIT', choices=['XJTU', 'HUST', 'MIT', 'TJU'])
    parser.add_argument('--normalization_method', type=str, default='min-max', help='min-max,z-score')

    # XJTU data
    parser.add_argument('--xjtu_batch', type=str, default='2C', choices=['2C', '3C', 'R2.5', 'R3', 'RW', 'satellite'])

    # TJU data
    parser.add_argument('--in_same_batch', type=bool, default=True)
    parser.add_argument('--tju_batch', type=int, default=0, choices=[0, 1, 2])
    parser.add_argument('--tju_train_batch', type=int, default=-1, choices=[-1, 0, 1, 2])
    parser.add_argument('--tju_test_batch', type=int, default=-1, choices=[-1, 0, 1, 2])

    # scheduler related
    parser.add_argument('--epochs', type=int, default=200, help='epoch')
    parser.add_argument('--early_stop', type=int, default=20, help='early stop')
    parser.add_argument('--warmup_epochs', type=int, default=30, help='warmup epoch')
    parser.add_argument('--warmup_lr', type=float, default=2e-3, help='warmup lr')
    parser.add_argument('--lr', type=float, default=1e-2, help='learning rate')
    parser.add_argument('--final_lr', type=float, default=2e-4, help='final lr')
    parser.add_argument('--lr_F', type=float, default=1e-3, help='lr of F')

    # PINN model related
    parser.add_argument('--u_layers_num', type=int, default=3, help='the layers num of u')
    parser.add_argument('--u_hidden_dim', type=int, default=60, help='the hidden dim of u')
    parser.add_argument('--F_layers_num', type=int, default=3, help='the layers num of F')
    parser.add_argument('--F_hidden_dim', type=int, default=60, help='the hidden dim of F')

    # LSTM model related
    parser.add_argument('--lstm_hidden_dim', type=int, default=60, help='LSTM hidden dimension')
    parser.add_argument('--bilstm_hidden_dim', type=int, default=60, help='BiLSTM hidden dimension')

    # PINN loss related
    parser.add_argument('--alpha', type=float, default=1, help='loss = l_data + alpha * l_PDE + beta * l_physics')
    parser.add_argument('--beta', type=float, default=0.02, help='loss = l_data + alpha * l_PDE + beta * l_physics')

    parser.add_argument('--save_folder', type=str, default='./results_small3/')
    parser.add_argument('--log_dir', type=str, default='logging.txt')
    parser.add_argument('--batch_size', type=int, default=512)

    args = parser.parse_args()
    if not os.path.exists(args.save_folder):
        os.makedirs(args.save_folder)
    return args


def small_sample(selected_models=None):
    """小样本测试函数 - 支持MLP, CNN, PINN, LSTM, BiLSTM和SVM六种模型，以及不同电池数量"""
    args = get_args()

    # 定义要测试的电池数量和模型
    battery_nums = [13]  # 不同的电池数量
    all_models = ['MLP', 'CNN', 'PINN', 'LSTM', 'BiLSTM', 'SVM','BiLSTM-O']  # 所有可用模型

    # 如果指定了特定模型，则只测试指定的模型
    if selected_models is not None:
        models = selected_models
    else:
        models = all_models

    print("开始小样本测试...")
    print(f"测试模型: {models}")
    print(f"测试电池数量: {battery_nums}")

    for num_battery in battery_nums:
        print(f"\n=== 开始测试 {num_battery} 个电池的情况 ===")

        for model_name in models:
            print(f"\n--- 测试模型: {model_name} ---")
            setattr(args, 'model', model_name)

            for e in range(10):
                # 设置保存路径，按照要求的文件夹结构
                save_path = f'results_small2/MIT results (small sample {num_battery})/{model_name}/battery{num_battery}/Experiment{e + 1}'
                setattr(args, 'save_folder', save_path)
                setattr(args, 'batch_size', 128)

                if not os.path.exists(args.save_folder):
                    os.makedirs(args.save_folder)

                print(f"实验 {e + 1}/10 - 保存路径: {save_path}")

                # 加载数据
                dataloader = load_MIT_data(args, small_sample=num_battery)

                if model_name == 'PINN':
                    # 使用PINN模型
                    pinn = PINN(args)
                    pinn.Train(trainloader=dataloader['train'],
                               validloader=dataloader['valid'],
                               testloader=dataloader['test'])
                elif model_name == 'SVM':
                    # 使用SVM模型
                    svm_trainer = SVMTrainer(dataloader['train'], dataloader['valid'], dataloader['test'], args)
                    svm_trainer.train()
                    svm_trainer.test()
                else:
                    # 使用神经网络模型 (MLP, CNN, LSTM, BiLSTM)
                    model = load_model(args)
                    trainer = Trainer(model, dataloader['train'], dataloader['valid'], dataloader['test'], args)
                    trainer.train()

                print(f"实验 {e + 1} 完成")

        print(f"=== {num_battery} 个电池的所有模型测试完成 ===")

    print("\n所有小样本测试完成！")


def full_comparison(selected_models=None):
    """完整对比测试函数"""
    args = get_args()
    all_models = ['MLP', 'CNN', 'PINN', 'LSTM', 'BiLSTM', 'SVM','BLSTM-O']  # 所有可用模型

    # 如果指定了特定模型，则只测试指定的模型
    if selected_models is not None:
        models = selected_models
    else:
        models = all_models

    print(f"开始完整对比测试，测试模型: {models}")

    for model_name in models:
        print(f"\n--- 完整测试模型: {model_name} ---")
        setattr(args, 'model', model_name)

        for e in range(10):
            setattr(args, 'save_folder',
                    os.path.join('./results of reviewer/',
                                 f'{args.dataset}-{model_name} results/full/Experiment{e + 1}'))
            if not os.path.exists(args.save_folder):
                os.makedirs(args.save_folder)

            print(f"实验 {e + 1}/10 - 保存路径: {args.save_folder}")

            # 加载数据
            data_loader = load_MIT_data(args)  # 不传入small_sample参数，使用全部数据

            if model_name == 'PINN':
                # 使用PINN模型
                pinn = PINN(args)
                pinn.Train(trainloader=data_loader['train'],
                           validloader=data_loader['valid'],
                           testloader=data_loader['test'])
            elif model_name == 'SVM':
                # 使用SVM模型
                svm_trainer = SVMTrainer(data_loader['train'], data_loader['valid'], data_loader['test'], args)
                svm_trainer.train()
                svm_trainer.test()
            else:
                # 使用神经网络模型
                model = load_model(args)
                trainer = Trainer(model, data_loader['train'], data_loader['valid'], data_loader['test'], args)
                trainer.train()

            print(f"实验 {e + 1} 完成")


def single_battery_test():
    """单独测试特定电池数量和模型的函数"""
    args = get_args()

    # 用户可以自定义的参数
    battery_num = int(input("请输入要测试的电池数量 (建议2-5): "))
    print("可用模型: MLP, CNN, PINN, LSTM, BiLSTM, SVM,BiLSTM-O")
    model_name = input("请输入要测试的模型名称: ").upper()

    if model_name not in ['MLP', 'CNN', 'PINN', 'LSTM', 'BILSTM', 'SVM','BiLSTM-O']:
        print("无效的模型名称，使用默认的CNN模型")
        model_name = 'CNN'

    setattr(args, 'model', model_name)

    for e in range(10):
        save_path = f'results_small2/MIT results (small sample {battery_num})/{model_name}/battery{battery_num}/Experiment{e + 1}'
        setattr(args, 'save_folder', save_path)
        setattr(args, 'batch_size', 128)

        if not os.path.exists(args.save_folder):
            os.makedirs(args.save_folder)

        print(f"实验 {e + 1}/10 - 模型: {model_name}, 电池数: {battery_num}")

        dataloader = load_MIT_data(args, small_sample=battery_num)

        if model_name == 'PINN':
            pinn = PINN(args)
            pinn.Train(trainloader=dataloader['train'],
                       validloader=dataloader['valid'],
                       testloader=dataloader['test'])
        elif model_name == 'SVM':
            svm_trainer = SVMTrainer(dataloader['train'], dataloader['valid'], dataloader['test'], args)
            svm_trainer.train()
            svm_trainer.test()
        else:
            model = load_model(args)
            trainer = Trainer(model, dataloader['train'], dataloader['valid'], dataloader['test'], args)
            trainer.train()

        print(f"实验 {e + 1} 完成")

    print(f"\n{model_name} 模型 {battery_num} 个电池的测试完成！")


def select_models():
    """交互式选择要训练的模型"""
    all_models = ['MLP', 'CNN', 'PINN', 'LSTM', 'BiLSTM', 'SVM','BiLSTM-O']

    print("\n可用的模型:")
    for i, model in enumerate(all_models, 1):
        print(f"{i}. {model}")

    print("\n选择训练模型的方式:")
    print("1. 输入模型编号 (例如: 1,3,5 表示选择MLP,PINN,SVM)")
    print("2. 输入模型名称 (例如: MLP,CNN,LSTM)")
    print("3. 输入 'all' 训练所有模型")

    choice = input("\n请输入你的选择: ").strip()

    if choice.lower() == 'all':
        return all_models

    selected_models = []

    # 尝试按编号解析
    if ',' in choice and all(c.strip().isdigit() for c in choice.split(',')):
        try:
            indices = [int(c.strip()) for c in choice.split(',')]
            for idx in indices:
                if 1 <= idx <= len(all_models):
                    selected_models.append(all_models[idx - 1])
                else:
                    print(f"警告: 编号 {idx} 超出范围，已忽略")
        except ValueError:
            print("编号解析错误，尝试按模型名称解析...")

    # 如果按编号解析失败，尝试按模型名称解析
    if not selected_models:
        model_names = [name.strip().upper() for name in choice.split(',')]
        for name in model_names:
            if name in [m.upper() for m in all_models]:
                # 找到对应的原始模型名称
                for original_model in all_models:
                    if original_model.upper() == name:
                        selected_models.append(original_model)
                        break
            else:
                print(f"警告: 模型 '{name}' 不存在，已忽略")

    # 如果还是没有选择到模型，默认选择所有模型
    if not selected_models:
        print("没有有效的模型选择，将训练所有模型")
        selected_models = all_models

    print(f"已选择的模型: {selected_models}")
    return selected_models


if __name__ == '__main__':
    # 可以选择运行不同的测试模式
    print("选择测试模式:")
    print("1. 小样本测试 (所有模型，电池数量2-4)")
    print("2. 完整对比测试 (所有模型，全部数据)")
    print("3. 单独测试 (指定模型和电池数量)")
    print("4. 选择特定模型进行小样本测试")
    print("5. 选择特定模型进行完整对比测试")

    choice = input("请输入选择 (1, 2, 3, 4, 或 5): ")

    if choice == '1':
        small_sample()
    elif choice == '2':
        full_comparison()
    elif choice == '3':
        single_battery_test()
    elif choice == '4':
        selected_models = select_models()
        small_sample(selected_models)
    elif choice == '5':
        selected_models = select_models()
        full_comparison(selected_models)
    else:
        print("无效选择，运行小样本测试...")
        small_sample()