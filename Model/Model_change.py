import torch
import torch.nn as nn
import numpy as np
from torch.autograd import grad
from utils.util import AverageMeter, get_logger, eval_metrix
import os

device = 'cuda' if torch.cuda.is_available() else 'cpu'
# device = 'cpu'
torch.backends.cudnn.enabled = False


class Sin(nn.Module):
    def __init__(self):
        super(Sin, self).__init__()

    def forward(self, x):
        return torch.sin(x)


# 改良后的BiLSTM编码器 - 支持真正的序列处理
class MultiStepBiLSTMEncoder(nn.Module):
    def __init__(self, input_dim=17, output_dim=32, hidden_dim=60,
                 dropout=0.2, sequence_length=10):
        super(MultiStepBiLSTMEncoder, self).__init__()

        self.sequence_length = sequence_length
        self.input_dim = input_dim

        # 特征预处理层
        self.fc_in = nn.Linear(input_dim, hidden_dim)

        # 多层双向LSTM
        self.lstm = nn.LSTM(input_size=hidden_dim,
                            hidden_size=hidden_dim,
                            num_layers=2,
                            batch_first=True,
                            bidirectional=True,
                            dropout=dropout if dropout > 0 else 0)

        # 注意力机制
        self.attention = nn.MultiheadAttention(
            embed_dim=hidden_dim * 2,
            num_heads=4,
            dropout=dropout,
            batch_first=True
        )

        self.dropout = nn.Dropout(p=dropout)
        self.fc_out = nn.Linear(hidden_dim * 2, output_dim)

    def forward(self, x):
        """
        输入: x [batch, sequence_length, input_dim] 或 [batch, input_dim]
        输出: [batch, output_dim]
        """
        # 处理单步输入的向后兼容性
        if len(x.shape) == 2:  # [batch, input_dim]
            x = x.unsqueeze(1)  # [batch, 1, input_dim]

        batch_size, seq_len, _ = x.shape

        # 1. 特征变换: [batch, seq_len, input_dim] -> [batch, seq_len, hidden_dim]
        x = self.fc_in(x)

        # 2. BiLSTM处理: [batch, seq_len, hidden_dim] -> [batch, seq_len, hidden_dim*2]
        lstm_out, (hidden, cell) = self.lstm(x)

        # 3. 注意力机制聚合序列信息
        attn_out, attn_weights = self.attention(lstm_out, lstm_out, lstm_out)

        # 4. 序列聚合策略 - 注意力加权平均
        if seq_len > 1:
            weights = torch.softmax(torch.sum(attn_out, dim=-1), dim=1)  # [batch, seq_len]
            output = torch.sum(attn_out * weights.unsqueeze(-1), dim=1)  # [batch, hidden_dim*2]
        else:
            # 单步情况，直接使用输出
            output = attn_out.squeeze(1)

        # 5. 输出变换
        output = self.dropout(output)
        output = self.fc_out(output)  # [batch, output_dim]

        return output


# 改进的预测器
class AdvancedPredictor(nn.Module):
    def __init__(self, input_dim=32, hidden_dim=64):
        super(AdvancedPredictor, self).__init__()
        self.net = nn.Sequential(
            nn.Dropout(p=0.2),
            nn.Linear(input_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),  # 添加层归一化
            Sin(),
            nn.Dropout(p=0.1),
            nn.Linear(hidden_dim, hidden_dim // 2),
            Sin(),
            nn.Linear(hidden_dim // 2, 1)
        )

    def forward(self, x):
        return self.net(x)


# 改进后的Solution_u模型
class Solution_u_BiLSTM_Improved(nn.Module):
    def __init__(self, sequence_length=1, input_dim=17):
        super(Solution_u_BiLSTM_Improved, self).__init__()

        self.sequence_length = sequence_length
        self.input_dim = input_dim

        self.encoder = MultiStepBiLSTMEncoder(
            input_dim=input_dim,
            output_dim=32,
            hidden_dim=60,
            dropout=0.2,
            sequence_length=sequence_length
        )

        self.predictor = AdvancedPredictor(input_dim=32)
        self._init_()

    def get_embedding(self, x):
        """获取序列嵌入表示"""
        return self.encoder(x)

    def forward(self, x):
        """
        x: [batch, sequence_length, input_dim] 或 [batch, input_dim]
        """
        embedding = self.encoder(x)
        prediction = self.predictor(embedding)
        return prediction

    def _init_(self):
        for name, module in self.named_modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_normal_(module.weight)
                if module.bias is not None:
                    nn.init.constant_(module.bias, 0)
            elif isinstance(module, nn.LSTM):
                for param_name, param in module.named_parameters():
                    if 'weight' in param_name:
                        nn.init.xavier_normal_(param)
                    elif 'bias' in param_name:
                        nn.init.constant_(param, 0)


# 保持原有的Predictor类以兼容性
class Predictor(nn.Module):
    def __init__(self, input_dim=40):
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


def count_parameters(model):
    count = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print('The model has {} trainable parameters'.format(count))


class LR_Scheduler(object):
    def __init__(self, optimizer, warmup_epochs, warmup_lr, num_epochs, base_lr, final_lr, iter_per_epoch=1,
                 constant_predictor_lr=False):
        self.base_lr = base_lr
        self.constant_predictor_lr = constant_predictor_lr
        warmup_iter = iter_per_epoch * warmup_epochs
        warmup_lr_schedule = np.linspace(warmup_lr, base_lr, warmup_iter)
        decay_iter = iter_per_epoch * (num_epochs - warmup_epochs)
        cosine_lr_schedule = final_lr + 0.5 * (base_lr - final_lr) * (
                1 + np.cos(np.pi * np.arange(decay_iter) / decay_iter))

        self.lr_schedule = np.concatenate((warmup_lr_schedule, cosine_lr_schedule))
        self.optimizer = optimizer
        self.iter = 0
        self.current_lr = 0

    def step(self):
        for param_group in self.optimizer.param_groups:

            if self.constant_predictor_lr and param_group['name'] == 'predictor':
                param_group['lr'] = self.base_lr
            else:
                lr = param_group['lr'] = self.lr_schedule[self.iter]

        self.iter += 1
        self.current_lr = lr
        return lr

    def get_lr(self):
        return self.current_lr


class BiLSTM_F(nn.Module):
    def __init__(self, input_dim=35, output_dim=1, hidden_dim=60, dropout=0.2):
        super(BiLSTM_F, self).__init__()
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
        x = self.fc_in(x)  # [batch, hidden_dim]
        x = x.unsqueeze(1)  # [batch, 1, hidden_dim]

        lstm_out, _ = self.lstm(x)
        lstm_out = lstm_out.squeeze(1)  # [batch, hidden_dim*2]

        lstm_out = self.dropout(lstm_out)
        output = self.fc_out(lstm_out)
        return output


class PINN_Improved(nn.Module):
    def __init__(self, args):
        super(PINN_Improved, self).__init__()
        self.args = args
        if args.save_folder is not None and not os.path.exists(args.save_folder):
            os.makedirs(args.save_folder)
        log_dir = args.log_dir if args.save_folder is None else os.path.join(args.save_folder, args.log_dir)
        self.logger = get_logger(log_dir)
        self._save_args()

        # 使用改进的BiLSTM模型
        sequence_length = getattr(args, 'sequence_length', 1)  # 默认为1以保持向后兼容
        self.solution_u = Solution_u_BiLSTM_Improved(
            sequence_length=sequence_length,
            input_dim=17
        ).to(device)

        self.dynamical_F = BiLSTM_F(input_dim=35, output_dim=1,
                                    hidden_dim=args.F_hidden_dim,
                                    dropout=0.2).to(device)

        self.optimizer1 = torch.optim.Adam(self.solution_u.parameters(), lr=args.warmup_lr)
        self.optimizer2 = torch.optim.Adam(self.dynamical_F.parameters(), lr=args.lr_F)

        self.scheduler = LR_Scheduler(optimizer=self.optimizer1,
                                      warmup_epochs=args.warmup_epochs,
                                      warmup_lr=args.warmup_lr,
                                      num_epochs=args.epochs,
                                      base_lr=args.lr,
                                      final_lr=args.final_lr)

        self.loss_func = nn.MSELoss()
        self.relu = nn.ReLU()

        # 模型的最好参数(the best model)
        self.best_model = None

        # loss = loss1 + alpha*loss2 + beta*loss3
        self.alpha = self.args.alpha
        self.beta = self.args.beta

    def _save_args(self):
        if self.args.log_dir is not None:
            # 中文： 把parser中的参数保存在self.logger中
            # English: save the parameters in parser to self.logger
            self.logger.info("Args:")
            for k, v in self.args.__dict__.items():
                self.logger.critical(f"\t{k}:{v}")

    def clear_logger(self):
        self.logger.removeHandler(self.logger.handlers[0])
        self.logger.handlers.clear()

    def load_model(self, model_path):
        checkpoint = torch.load(model_path)
        self.solution_u.load_state_dict(checkpoint['solution_u'])
        self.dynamical_F.load_state_dict(checkpoint['dynamical_F'])
        for param in self.solution_u.parameters():
            param.requires_grad = True

    def predict(self, xt):
        return self.solution_u(xt)

    def Test(self, testloader):
        self.eval()
        true_label = []
        pred_label = []
        with torch.no_grad():
            for iter, (x1, _, y1, _) in enumerate(testloader):
                x1 = x1.to(device)
                u1 = self.predict(x1)
                true_label.append(y1)
                pred_label.append(u1.cpu().detach().numpy())
        pred_label = np.concatenate(pred_label, axis=0)
        true_label = np.concatenate(true_label, axis=0)

        return true_label, pred_label

    def Valid(self, validloader):
        self.eval()
        true_label = []
        pred_label = []
        with torch.no_grad():
            for iter, (x1, _, y1, _) in enumerate(validloader):
                x1 = x1.to(device)
                u1 = self.predict(x1)
                true_label.append(y1)
                pred_label.append(u1.cpu().detach().numpy())
        pred_label = np.concatenate(pred_label, axis=0)
        true_label = np.concatenate(true_label, axis=0)
        mse = self.loss_func(torch.tensor(pred_label), torch.tensor(true_label))
        return mse.item()

    def forward(self, xt):
        xt.requires_grad = True
        x = xt[:, 0:-1]
        t = xt[:, -1:]

        u = self.solution_u(torch.cat((x, t), dim=1))

        u_t = grad(u.sum(), t,
                   create_graph=True,
                   only_inputs=True,
                   allow_unused=True)[0]
        u_x = grad(u.sum(), x,
                   create_graph=True,
                   only_inputs=True,
                   allow_unused=True)[0]

        F = self.dynamical_F(torch.cat([xt, u, u_x, u_t], dim=1))

        f = u_t - F
        return u, f

    def train_one_epoch(self, epoch, dataloader):
        self.train()
        loss1_meter = AverageMeter()
        loss2_meter = AverageMeter()
        loss3_meter = AverageMeter()
        for iter, (x1, x2, y1, y2) in enumerate(dataloader):
            x1, x2, y1, y2 = x1.to(device), x2.to(device), y1.to(device), y2.to(device)
            u1, f1 = self.forward(x1)
            u2, f2 = self.forward(x2)

            # data loss
            loss1 = 0.5 * self.loss_func(u1, y1) + 0.5 * self.loss_func(u2, y2)

            # PDE loss
            f_target = torch.zeros_like(f1)
            loss2 = 0.5 * self.loss_func(f1, f_target) + 0.5 * self.loss_func(f2, f_target)

            # physics loss  u2-u1<0, considering capacity regeneration
            loss3 = self.relu(torch.mul(u2 - u1, y1 - y2)).sum()

            # total loss
            loss = loss1 + self.alpha * loss2 + self.beta * loss3

            self.optimizer1.zero_grad()
            self.optimizer2.zero_grad()
            loss.backward()
            self.optimizer1.step()
            self.optimizer2.step()

            loss1_meter.update(loss1.item())
            loss2_meter.update(loss2.item())
            loss3_meter.update(loss3.item())

            if (iter + 1) % 50 == 0:
                print(
                    "[epoch:{} iter:{}] data loss:{:.6f}, PDE loss:{:.6f}, physics loss:{:.6f}".format(epoch, iter + 1,
                                                                                                       loss1, loss2,
                                                                                                       loss3))
        return loss1_meter.avg, loss2_meter.avg, loss3_meter.avg

    def Train(self, trainloader, testloader=None, validloader=None):
        min_valid_mse = 10
        valid_mse = 10
        early_stop = 0
        mae = 10
        for e in range(1, self.args.epochs + 1):
            early_stop += 1
            loss1, loss2, loss3 = self.train_one_epoch(e, trainloader)
            current_lr = self.scheduler.step()
            info = '[Train] epoch:{}, lr:{:.6f}, ' \
                   'total loss:{:.6f}'.format(e, current_lr, loss1 + self.alpha * loss2 + self.beta * loss3)
            self.logger.info(info)
            if e % 1 == 0 and validloader is not None:
                valid_mse = self.Valid(validloader)
                info = '[Valid] epoch:{}, MSE: {}'.format(e, valid_mse)
                self.logger.info(info)
            if valid_mse < min_valid_mse and testloader is not None:
                min_valid_mse = valid_mse
                true_label, pred_label = self.Test(testloader)
                [MAE, MAPE, MSE, RMSE] = eval_metrix(pred_label, true_label)
                info = '[Test] MSE: {:.8f}, MAE: {:.6f}, MAPE: {:.6f}, RMSE: {:.6f}'.format(MSE, MAE, MAPE, RMSE)
                self.logger.info(info)
                early_stop = 0

                ############################### save ############################################
                self.best_model = {'solution_u': self.solution_u.state_dict(),
                                   'dynamical_F': self.dynamical_F.state_dict()}
                if self.args.save_folder is not None:
                    np.save(os.path.join(self.args.save_folder, 'true_label.npy'), true_label)
                    np.save(os.path.join(self.args.save_folder, 'pred_label.npy'), pred_label)
                ##################################################################################
            if self.args.early_stop is not None and early_stop > self.args.early_stop:
                info = 'early stop at epoch {}'.format(e)
                self.logger.info(info)
                break
        self.clear_logger()
        if self.args.save_folder is not None:
            torch.save(self.best_model, os.path.join(self.args.save_folder, 'model.pth'))


# 数据预处理工具类
class SequenceDataProcessor:
    def __init__(self, sequence_length=10):
        self.sequence_length = sequence_length

    def create_sequences(self, data, targets=None):
        """
        将数据转换为序列格式
        data: [N, feature_dim]
        返回: [N-seq_len+1, seq_len, feature_dim]
        """
        sequences = []
        sequence_targets = []

        for i in range(len(data) - self.sequence_length + 1):
            seq = data[i:i + self.sequence_length]
            sequences.append(seq)

            if targets is not None:
                # 预测序列最后一个时间步的目标
                sequence_targets.append(targets[i + self.sequence_length - 1])

        sequences = np.array(sequences)
        if targets is not None:
            sequence_targets = np.array(sequence_targets)
            return sequences, sequence_targets

        return sequences


if __name__ == "__main__":
    import argparse


    def get_args():
        parser = argparse.ArgumentParser()
        parser.add_argument('--data', type=str, default='XJTU', help='XJTU, HUST, MIT, TJU')
        parser.add_argument('--batch', type=int, default=10, help='1,2,3')
        parser.add_argument('--batch_size', type=int, default=256, help='batch size')
        parser.add_argument('--normalization_method', type=str, default='z-score', help='min-max,z-score')

        # scheduler 相关
        parser.add_argument('--epochs', type=int, default=1, help='epoch')
        parser.add_argument('--lr', type=float, default=1e-3, help='learning rate')
        parser.add_argument('--warmup_epochs', type=int, default=10, help='warmup epoch')
        parser.add_argument('--warmup_lr', type=float, default=5e-4, help='warmup lr')
        parser.add_argument('--final_lr', type=float, default=1e-4, help='final lr')
        parser.add_argument('--lr_F', type=float, default=1e-3, help='learning rate of F')
        parser.add_argument('--iter_per_epoch', type=int, default=1, help='iter per epoch')
        parser.add_argument('--F_layers_num', type=int, default=3, help='the layers num of F')
        parser.add_argument('--F_hidden_dim', type=int, default=60, help='the hidden dim of F')

        parser.add_argument('--alpha', type=float, default=1, help='loss = l_data + alpha * l_PDE + beta * l_physics')
        parser.add_argument('--beta', type=float, default=1, help='loss = l_data + alpha * l_PDE + beta * l_physics')

        # 新增序列长度参数
        parser.add_argument('--sequence_length', type=int, default=1,
                            help='sequence length for BiLSTM, 1 for single-step compatibility')
        parser.add_argument('--early_stop', type=int, default=None, help='early stop patience')

        parser.add_argument('--save_folder', type=str, default=None, help='save folder')
        parser.add_argument('--log_dir', type=str, default=None, help='log dir, if None, do not save')

        return parser.parse_args()


    args = get_args()
    pinn = PINN_Improved(args)
    print("Improved Solution_u Model:")
    print(pinn.solution_u)
    count_parameters(pinn.solution_u)
    print("\nDynamical_F Model:")
    print(pinn.dynamical_F)
    count_parameters(pinn.dynamical_F)

    # 测试模型兼容性
    print("\n=== 测试模型兼容性 ===")
    batch_size = 32

    # 单步输入测试（向后兼容）
    single_step_input = torch.randn(batch_size, 17)
    single_step_output = pinn.solution_u(single_step_input)
    print(f"单步输入形状: {single_step_input.shape}")
    print(f"单步输出形状: {single_step_output.shape}")

    # 多步输入测试（如果设置了sequence_length > 1）
    if args.sequence_length > 1:
        multi_step_input = torch.randn(batch_size, args.sequence_length, 17)
        multi_step_output = pinn.solution_u(multi_step_input)
        print(f"多步输入形状: {multi_step_input.shape}")
        print(f"多步输出形状: {multi_step_output.shape}")