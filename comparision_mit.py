import torch
import torch.nn as nn
import numpy as np
import os
from utils.util import AverageMeter, get_logger
from Model.Compare_Models import MLP, CNN
from Model.Model import LR_Scheduler, PINN
from dataloader.dataloader import XJTUdata, HUSTdata, MITdata, TJUdata
import argparse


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
    parser.add_argument('--model', type=str, default='CNN', choices=['MLP', 'CNN', 'PINN'])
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

    # PINN model related (added from second script)
    parser.add_argument('--u_layers_num', type=int, default=3, help='the layers num of u')
    parser.add_argument('--u_hidden_dim', type=int, default=60, help='the hidden dim of u')
    parser.add_argument('--F_layers_num', type=int, default=3, help='the layers num of F')
    parser.add_argument('--F_hidden_dim', type=int, default=60, help='the hidden dim of F')

    # PINN loss related (added from second script)
    parser.add_argument('--alpha', type=float, default=1, help='loss = l_data + alpha * l_PDE + beta * l_physics')
    parser.add_argument('--beta', type=float, default=0.02, help='loss = l_data + alpha * l_PDE + beta * l_physics')

    parser.add_argument('--save_folder', type=str, default='./results_small2/')
    parser.add_argument('--log_dir', type=str, default='logging.txt')
    parser.add_argument('--batch_size', type=int, default=512)

    args = parser.parse_args()
    if not os.path.exists(args.save_folder):
        os.makedirs(args.save_folder)
    return args


def small_sample():
    """小样本测试函数 - 支持MLP, CNN和PINN三种模型，以及不同电池数量"""
    args = get_args()

    # 定义要测试的电池数量和模型
    battery_nums = [2, 3, 4]  # 不同的电池数量
    models = ['MLP', 'CNN', 'PINN']  # 测试三种模型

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
                else:
                    # 使用传统模型 (MLP, CNN)
                    model = load_model(args)
                    trainer = Trainer(model, dataloader['train'], dataloader['valid'], dataloader['test'], args)
                    trainer.train()

                print(f"实验 {e + 1} 完成")

        print(f"=== {num_battery} 个电池的所有模型测试完成 ===")

    print("\n所有小样本测试完成！")


def full_comparison():
    """完整对比测试函数"""
    args = get_args()
    models = ['MLP', 'CNN', 'PINN']  # 包含PINN模型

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
            else:
                # 使用传统模型
                model = load_model(args)
                trainer = Trainer(model, data_loader['train'], data_loader['valid'], data_loader['test'], args)
                trainer.train()

            print(f"实验 {e + 1} 完成")


def single_battery_test():
    """单独测试特定电池数量和模型的函数"""
    args = get_args()

    # 用户可以自定义的参数
    battery_num = int(input("请输入要测试的电池数量 (建议2-5): "))
    print("可用模型: MLP, CNN, PINN")
    model_name = input("请输入要测试的模型名称: ").upper()

    if model_name not in ['MLP', 'CNN', 'PINN']:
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
        else:
            model = load_model(args)
            trainer = Trainer(model, dataloader['train'], dataloader['valid'], dataloader['test'], args)
            trainer.train()

        print(f"实验 {e + 1} 完成")

    print(f"\n{model_name} 模型 {battery_num} 个电池的测试完成！")


if __name__ == '__main__':
    # 可以选择运行不同的测试模式
    print("选择测试模式:")
    print("1. 小样本测试 (所有模型，电池数量2-4)")
    print("2. 完整对比测试 (所有模型，全部数据)")
    print("3. 单独测试 (指定模型和电池数量)")

    choice = input("请输入选择 (1, 2, 或 3): ")

    if choice == '1':
        small_sample()
    elif choice == '2':
        full_comparison()
    elif choice == '3':
        single_battery_test()
    else:
        print("无效选择，运行小样本测试...")
        small_sample()