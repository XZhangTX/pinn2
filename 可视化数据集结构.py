import h5py
import numpy as np
import networkx as nx
import matplotlib.pyplot as plt
import os


def visualize_mat73_structure(file_path):
    """
    可视化MATLAB v7.3格式的MAT文件结构，该格式使用HDF5存储
    """
    try:
        # 使用h5py打开MAT文件
        f = h5py.File(file_path, 'r')

        # 创建有向图
        G = nx.DiGraph()

        # 添加根节点
        file_name = os.path.basename(file_path)
        G.add_node(file_name, shape='box')

        # 递归遍历HDF5结构
        def explore_group(name, obj, parent_name):
            node_name = name

            # 添加节点和边
            G.add_node(node_name, shape='ellipse')
            G.add_edge(parent_name, node_name)

            # 如果是数据集，添加形状信息
            if isinstance(obj, h5py.Dataset):
                shape_info = f"{node_name} (shape: {obj.shape}, type: {obj.dtype})"
                G.add_node(shape_info, shape='oval')
                G.add_edge(node_name, shape_info)

        # 遍历所有元素
        f.visititems(lambda name, obj: explore_group(name, obj, file_name))

        # 绘制图形
        plt.figure(figsize=(15, 12))
        pos = nx.nx_agraph.graphviz_layout(G, prog='dot')
        nx.draw(G, pos, with_labels=True, node_size=3000, node_color='lightblue',
                font_size=8, font_weight='bold', arrows=True)
        plt.title(f"MAT v7.3文件结构: {file_name}")
        plt.tight_layout()
        plt.savefig(f"{file_name}_structure.png", dpi=300)
        plt.show()

        # 打印结构
        print(f"MAT v7.3文件结构: {file_name}")
        print_hdf5_structure(f)

        f.close()

    except Exception as e:
        print(f"无法加载MAT文件: {e}")
        return


def print_hdf5_structure(obj, indent=0):
    """递归打印HDF5文件的结构"""
    try:
        for key in obj.keys():
            print(" " * indent + str(key) + ":")
            if isinstance(obj[key], h5py.Group):
                print_hdf5_structure(obj[key], indent + 4)
            else:
                # 这是数据集
                dataset = obj[key]
                shape_str = f"(shape: {dataset.shape}, type: {dataset.dtype})"
                print(" " * (indent + 4) + shape_str)
    except Exception as e:
        print(" " * indent + f"错误访问此项: {e}")

# 使用示例
visualize_mat73_structure(r'G:\PINN\PINN4SOH\data\MIT data\2017-05-12.mat')