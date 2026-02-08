import os
import pickle

import numpy as np
import torch
import yaml

# from GDC.models import HeatDataset, PPRDataset
from utils import baseUtils
from sklearn.model_selection import StratifiedKFold, ShuffleSplit
from torch.utils.data import Dataset


def load_file(path='', symbol='MCI'):
    if symbol == 'MCI':
        adj = np.load(path + '/NC_MCI/' + 'NC_MCI_np_dti_as_struct.npy')
        features = np.load(path + '/NC_MCI/' + 'NC_MCI_np_fmri_as_feature.npy')
        labels = np.load(path + '/NC_MCI/' + 'NC_MCI_np_corresponding_graph_tags.npy')
    elif symbol == 'EMCI':
        adj = np.load(path + '/NC_EMCI/' + 'NC_EMCI_np_dti_as_struct.npy')
        features = np.load(path + '/NC_EMCI/' + 'NC_EMCI_np_fmri_as_feature.npy')
        labels = np.load(path + '/NC_EMCI/' + 'NC_EMCI_np_corresponding_graph_tags.npy')
    elif symbol == 'LMCI':
        adj = np.load(path + '/NC_LMCI/' + 'NC_LMCI_np_dti_as_struct.npy')
        features = np.load(path + '/NC_LMCI/' + 'NC_LMCI_np_fmri_as_feature.npy')
        labels = np.load(path + '/NC_LMCI/' + 'NC_LMCI_np_corresponding_graph_tags.npy')
    elif symbol == 'AD':
        adj = np.load(path + '/NC_AD/' + 'NC_AD_np_dti_as_struct.npy')
        features = np.load(path + '/NC_AD/' + 'NC_AD_np_fmri_as_feature.npy')
        labels = np.load(path + '/NC_AD/' + 'NC_AD_np_corresponding_graph_tags.npy')
    elif symbol == 'ELMCI':
        adj = np.load(path + '/NC_AD/' + 'NC_EMCI_np_dti_as_struct.npy')
        features = np.load(path + '/NC_AD/' + 'NC_EMCI_np_fmri_as_feature.npy')
        labels = np.load(path + '/NC_AD/' + 'NC_EMCI_np_corresponding_graph_tags.npy')
    elif symbol == 'PD':
        adj = np.load(path + '/NC_PD/' + 'NC_PD_np_dti_as_struct.npy')
        features = np.load(path + '/NC_PD/' + 'NC_PD_np_fmri_as_feature.npy')
        labels = np.load(path + '/NC_PD/' + 'NC_PD_np_corresponding_graph_tags.npy')
    else:
        adj = np.load(path + '/NC_MCI_EMCI_LMCI/' + 'NC_MCI_EMCI_LMCI_np_dti_as_struct.npy')
        features = np.load(path + '/NC_MCI_EMCI_LMCI/' + 'NC_MCI_EMCI_LMCI_np_fmri_as_feature.npy')
        labels = np.load(path + '/NC_MCI_EMCI_LMCI/' + 'NC_MCI_EMCI_LMCI_np_corresponding_graph_tags.npy')

    return adj, features, labels

# task: dict = {'subtype0': ['NC_A','NC_B'], 'subtype1': ['MCI']}
def load_pickle(path: str = './', task =  None):

    with open(path, 'rb') as file:
        # 加载数据
        data = pickle.load(file)
    dict_task = eval(task)
    sub_0 = dict_task['subtype0']
    fmri_matrix_0 = np.vstack([data[key][0] for key in sub_0])
    dti_matrix_0 = np.vstack([data[key][1] for key in sub_0])
    label_matrix_0 = np.concatenate([data[key][2] for key in sub_0])
    label_matrix_0[:] = 0

    sub_1 = dict_task['subtype1']
    fmri_matrix_1 = np.vstack([data[key][0] for key in sub_1])
    dti_matrix_1 = np.vstack([data[key][1] for key in sub_1])
    label_matrix_1 = np.concatenate([data[key][2] for key in sub_1])
    label_matrix_1[:] = 1

    fmri_matrix = np.vstack((fmri_matrix_0, fmri_matrix_1))
    # fmri_matrix = np.vstack((fmri_matrix_0, fmri_matrix_1[:, 25:118 + 25, :]))
    dti_matrix = np.vstack((dti_matrix_0, dti_matrix_1))
    label_matrix = np.concatenate((label_matrix_0, label_matrix_1))

    assert fmri_matrix.shape[0] == dti_matrix.shape[0] == len(label_matrix)

    return dti_matrix, fmri_matrix, label_matrix

def load_dataset(dataset: str, balence_weights: bool = False, normalized: str = None, diffusion=None, task = None):
    adj, features, labels = load_pickle(dataset, task)
    # 正则化特征
    features = baseUtils.z_sorce_normalize_arrays(features)
    # 矩阵转置，原始的特征值矩阵行代表特征维度，列表示节点数目
    features = np.transpose(features, (0, 2, 1))

    if is_has_nan(labels) or is_has_nan(features) or is_has_nan(adj):
        raise ValueError("Encountered NaN value form labels or features or adj.")

    adj = to_sys_matrix(adj)
    if balence_weights:
        # 设置邻接矩阵权重值全为 1
        adj = balance_weights_to_ones(adj)
    if normalized == None:
        pass
    elif normalized.lower() == 'sys':
        # 对称归一化邻接矩阵
        adj = sys_normalized_adjacency(adj)
    elif normalized.lower() == 'rw':
        # 随机游走归一化邻接矩阵
        adj = rw_normalized_adjacency(adj)
    # if diffusion is not None:
    #     with open(os.getcwd() + '/' + 'config.yaml', 'r') as c:
    #         config = yaml.safe_load(c)
    #
    #     Heat_difussion = HeatDataset(
    #         t=config['heat']['t'],
    #         k=config['heat']['k'],
    #         eps=config['heat']['eps']
    #     )
    #
    #     PPR_difussion = PPRDataset(
    #         alpha=config['ppr']['alpha'],
    #         k=config['ppr']['k'],
    #         eps=config['ppr']['eps']
    #     )
    #     if diffusion == 'PPR':
    #         for idx in range(adj.shape[0]):
    #             adj[idx] = PPR_difussion.process(adj[idx])
    #     elif diffusion == 'Heat':
    #         for idx in range(adj.shape[0]):
    #             adj[idx] = Heat_difussion.process(adj[idx])
    return adj.astype(np.float32), features.astype(np.float32), labels.astype(np.int32)


def load_dataset_LRUcn(dataset: str, balence_weights: bool = False, normalized=None, diffusion=None):
    adj = np.load(dataset + '/' + 'np_dti_as_struct.npy')
    adj = to_sys_matrix(adj)
    if balence_weights:
        # 设置邻接矩阵权重值全为 1
        adj = balance_weights_to_ones(adj)
    if normalized == 'sys':
        # 对称归一化邻接矩阵
        adj = sys_normalized_adjacency(adj)
    elif normalized == 'rw':
        # 随机游走归一化邻接矩阵
        adj = rw_normalized_adjacency(adj)

    # if diffusion is not None:
    #     with open(os.getcwd() + '/' + 'config.yaml', 'r') as c:
    #         config = yaml.safe_load(c)
    #
    #     Heat_difussion = HeatDataset(
    #         t=config['heat']['t'],
    #         k=config['heat']['k'],
    #         eps=config['heat']['eps']
    #     )
    #
    #     PPR_difussion = PPRDataset(
    #         alpha=config['ppr']['alpha'],
    #         k=config['ppr']['k'],
    #         eps=config['ppr']['eps']
    #     )
    #     if diffusion == 'PPR':
    #         for idx in range(adj.shape[0]):
    #             adj[idx] = PPR_difussion.process(adj[idx])
    #     elif diffusion == 'Heat':
    #         for idx in range(adj.shape[0]):
    #             adj[idx] = Heat_difussion.process(adj[idx])

    features = np.load(dataset + '/' + 'np_fmri_as_feature.npy')
    # 正则化特征
    features = baseUtils.z_sorce_normalize_arrays(features)

    # 矩阵转置，原始的特征值矩阵行代表特征维度，列表示节点数目
    features = np.transpose(features, (0, 2, 1))

    labels = np.load(dataset + '/' + 'np_corresponding_graph_tags.npy')

    if is_has_nan(labels) or is_has_nan(features) or is_has_nan(adj):
        raise ValueError("Encountered NaN value form labels or features or adj.")

    L_adj, L_features, R_adj, R_features, ucn_adj, ucn_features, ucn_row_set_list = divide_brain_network(adj, features)
    return L_adj.astype(np.float32), L_features.astype(np.float32), R_adj.astype(np.float32), R_features.astype(
        np.float32), ucn_adj.astype(np.float32), ucn_features.astype(np.float32), ucn_row_set_list, labels.astype(
        np.float32)


def divide_brain_network(adj: np.ndarray, features: np.ndarray):
    """
    adj矩阵偶数行【0,2,4,6，....】代表L脑区，奇数行代表R【1,3,5,7.....】脑区。
    :param adj:
    :param features:
    :return:
    """

    def is_even(num):
        if num % 2 == 0:
            return True
        else:
            return False

    def is_odd(num):
        if num % 2 == 0:
            return False
        else:
            return True

    def compute_ucn_netwrk(matrix: np.ndarray):
        """
        只保留交叉节点
        :param matrix:
        :return:
        """
        ucn_row_set = set()
        # Traverse the upper triangular part of the matrix
        for rol in range(matrix.shape[0]):
            for col in range(matrix.shape[1]):
                if matrix[rol, col] != 0:
                    if is_even(rol) and is_even(col):
                        matrix[rol, col] = 0
                    elif is_odd(rol) and is_odd(col):
                        matrix[rol, col] = 0
                    else:
                        ucn_row_set.add(rol)
        # matrix = matrix[np.ix_(list(ucn_row_set), list(ucn_row_set))]
        # 获取上半三角（不包括对角线），然后转置
        upper_triangle = np.triu(matrix, k=1).T

        # 将转置后的上半三角替换到下半三角
        matrix[np.tril_indices(matrix.shape[0], -1)] = upper_triangle[np.tril_indices(matrix.shape[0], -1)]
        return matrix, ucn_row_set

    def compute_ucn_netwrk_(matrix: np.ndarray):
        """
        保留交叉节点和其同区的相关节点
        :param matrix:
        :return:
        """
        ucn_row_set = set()
        # Traverse the upper triangular part of the matrix
        for rol in range(matrix.shape[0]):
            for col in range(matrix.shape[1]):
                if matrix[rol, col] != 0:
                    if is_even(rol) and is_even(col):
                        continue
                    elif is_odd(rol) and is_odd(col):
                        continue
                    else:
                        ucn_row_set.add(rol)
        matrix = matrix[np.ix_(list(ucn_row_set), list(ucn_row_set))]
        return matrix, ucn_row_set

    def compute_ucn_netwrk__(matrix: np.ndarray):
        """
        保留交叉节点和其同区的相关节点以及同区L-R-L或者R-L-R的二跳节点
        :param matrix:
        :return:
        """

        def is_parity_same(num1, num2):
            if num1 % 2 == num2 % 2:
                return True
            else:
                return False

        # Traverse the upper triangular part of the matrix
        for rol in range(matrix.shape[0]):
            for col in range(matrix.shape[1]):
                if matrix[rol, col] != 0:
                    if is_even(rol) and is_even(col):
                        continue
                    elif is_odd(rol) and is_odd(col):
                        continue
                    else:
                        for k in range(matrix.shape[1]):
                            if is_parity_same(rol, k) and matrix[col, k] != 0:
                                matrix[rol, k] = matrix[k, rol] = matrix[rol, col]
        ucn_row_set = set()
        for rol in range(matrix.shape[0]):
            for col in range(matrix.shape[1]):
                if matrix[rol, col] != 0:
                    if is_even(rol) and is_even(col):
                        continue
                    elif is_odd(rol) and is_odd(col):
                        continue
                    else:
                        ucn_row_set.add(rol)
                        ucn_row_set.add(col)
        matrix = matrix[np.ix_(list(ucn_row_set), list(ucn_row_set))]

        return matrix, ucn_row_set

    def compute_ucn_netwrk___(matrix: np.ndarray):
        """
        保留交叉节点和其同区的相关节点以及同区L-R-L或者R-L-R的二跳节点
        :param matrix:
        :return:
        """

        def is_parity_same(num1, num2):
            if num1 % 2 == num2 % 2:
                return True
            else:
                return False

        # Traverse the upper triangular part of the matrix
        for rol in range(matrix.shape[0]):
            for col in range(matrix.shape[1]):
                if matrix[rol, col] != 0:
                    if is_even(rol) and is_even(col):
                        continue
                    elif is_odd(rol) and is_odd(col):
                        continue
                    else:
                        for k in range(matrix.shape[1]):
                            if is_parity_same(rol, k) and matrix[col, k] != 0:
                                matrix[rol, k] = matrix[k, rol] = matrix[rol, col]
        ucn_row_set = set()
        for rol in range(matrix.shape[0]):
            for col in range(matrix.shape[1]):
                if matrix[rol, col] != 0:
                    if is_even(rol) and is_even(col):
                        continue
                    elif is_odd(rol) and is_odd(col):
                        continue
                    else:
                        ucn_row_set.add(rol)
        matrix = matrix[np.ix_(list(ucn_row_set), list(ucn_row_set))]
        return matrix, ucn_row_set

    # 只保留偶数行和偶数列，相当去去掉了左脑区
    R_adj = adj[:, ::2, ::2]
    R_features = features[:, ::2, :]
    # 只保留奇数行和奇数列，相当于去掉了右脑区
    L_adj = adj[:, 1::2, 1::2]
    L_features = features[:, 1::2, :]
    # ucn_row_set_list = []
    # ucn_adj_list = []
    # features_list = []
    # for idx in range(adj.shape[0]):
    #     ucn_adj, ucn_row_set = compute_ucn_netwrk___(adj[idx])
    #     ucn_row_set_list.append(ucn_row_set)
    #     ucn_adj_list.append(ucn_adj)
    #     print('ucn_adj',ucn_adj.shape)
    #     print(ucn_row_set.__len__())
    #     features_list.append(features[idx][list(ucn_row_set_list[idx]), :])
    # ucn_features = np.stack(features_list, axis=0)
    # ucn_adj = np.stack(ucn_adj_list, axis=0)

    ucn_row_set_list = []
    ucn_adj_list = []
    features_list = []
    for idx in range(adj.shape[0]):
        ucn_adj, ucn_row_set = compute_ucn_netwrk(adj[idx])
        ucn_row_set_list.append(ucn_row_set)
        ucn_adj_list.append(ucn_adj)
        print('ucn_adj', ucn_adj.shape)
        print(ucn_row_set.__len__())
        features_list.append(features[idx][list(ucn_row_set_list[idx]), :])
    ucn_features = np.stack(features_list, axis=0)
    ucn_adj = np.stack(ucn_adj_list, axis=0)
    return L_adj, L_features, R_adj, R_features


def balance_weights_to_ones(matrix: np.array) -> np.ndarray:
    matrix[matrix != 0] = 1
    return matrix


def to_sys_matrix(adj: np.ndarray) -> np.ndarray:
    # 转化为对阵矩阵
    adj = adj + adj.transpose(0, 2, 1) * (adj.transpose(0, 2, 1) > adj) - adj * (adj.transpose(0, 2, 1) > adj)
    return adj


def is_has_nan(matrix: np.ndarray) -> bool:
    # 判断矩阵中是否存在nan值
    if np.isnan(matrix).any():
        return True
    else:
        return False


def add_self_loops(adj: np.ndarray) -> np.ndarray:
    identity_matrix = np.eye(adj.shape[1])
    return adj + identity_matrix


def sys_normalized_adjacency(adj: np.ndarray, is_self_edge: bool = True) -> np.ndarray:
    """
    对称归一化，D^{-1/2} Adj  D^{-1/2}
    :param adj:
    :return:
    """
    if is_self_edge:
        adj = add_self_loops(adj)
    for idx in range(adj.shape[0]):
        row_sum = adj[idx].sum(axis=1)
        D_inv = np.power(row_sum, -0.5).flatten()
        D_inv[np.isinf(D_inv)] = 0.
        D_diag = np.diag(D_inv)
        adj[idx] = D_diag @ adj[idx] @ D_diag
    return adj


def rw_normalized_adjacency(adj, is_self_edge: bool = True):
    """
    随机游走归一化邻接矩阵
    D^{-1} Adj  D^{-1}
    :param adj: 邻接矩阵
    :return: 归一化后邻接矩阵
    """
    if is_self_edge:
        adj = add_self_loops(adj)
    for idx in range(adj.shape[0]):
        row_sum = adj[idx].sum(axis=1)
        D_inv = np.power(row_sum, -1).flatten()
        D_inv[np.isinf(D_inv)] = 0.
        D_diag = np.diag(D_inv)
        adj[idx] = D_diag @ adj[idx]
    return adj


def cross_validation(label, k_fold, seed=1):
    skf = StratifiedKFold(n_splits=k_fold, shuffle=True, random_state=1)
    train_index_list, test_index_list = [], []
    for train_index, test_index in skf.split(np.zeros(len(label)), label):
        train_index_list.append(train_index)
        test_index_list.append(test_index)

    return train_index_list, test_index_list


def shuffleSplit(label, k_fold):
    ss = ShuffleSplit(n_splits=k_fold, test_size=0.2, random_state=1)
    train_index_list, test_index_list = [], []
    # 重复随机划分标签数组
    for train_index, test_index in ss.split(range(len(label))):
        train_index_list.append(train_index)
        test_index_list.append(test_index)
    return train_index_list, test_index_list


class CustomDataset(Dataset):
    def __init__(self, adj, features, labels):
        self.adj = torch.from_numpy(adj)
        self.features = torch.from_numpy(features)
        self.labels = torch.from_numpy(labels)

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, index):
        return self.adj[index], self.features[index], self.labels[index]


if __name__ == '__main__':
    label = [0, 1, 1, 0, 0, 2, 2, 1, 0, 1]
    skf = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)
    train_index_list, test_index_list = []
    for train_index, test_index in skf.split(np.zeros(len(label)), label):
        train_index_list.append(train_index)
        test_index_list.append(test_index)
