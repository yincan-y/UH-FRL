import os
import random
import uuid

import numpy as np
import torch
import chardet
from sklearn.model_selection import StratifiedKFold

from utils.LoggerFactory import get_logger
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix
from pathlib import Path
import warnings
from sklearn.exceptions import UndefinedMetricWarning

# 忽略 UndefinedMetricWarning 警告
warnings.filterwarnings("ignore", category=UndefinedMetricWarning)



logger = get_logger()


def set_env(seed, device='2'):
    # CUDA_VISIBLE_DEVICES=x python  xxx.py
    # Set available CUDA devices
    # This option is crucial for multiple GPUs
    # 这行代码指定了可见的CUDA设备。在这种情况下，'0'表示只使用第一个CUDA设备。如果系统有多个GPU，这行代码将限制程序只在第一个GPU上运行。
    os.environ['PYTORCH_CUDA_ALLOC_CONF'] = 'expandable_segments:True'
    os.environ['CUDA_VISIBLE_DEVICES'] = device
    # 设置Python散列种子，用于使散列操作在不同的运行中产生相同的结果。
    os.environ['PYTHONHASHSEED'] = str(seed)
    # 设置Python标准库中的随机数生成器的种子
    random.seed(seed)
    # 设置NumPy库中随机数生成器的种子
    np.random.seed(seed)
    # 设置PyTorch库中CPU随机数生成器的种子
    torch.manual_seed(seed)
    # 设置PyTorch库中当前CUDA设备的随机数生成器的种子。
    torch.cuda.manual_seed(seed)
    # 设置PyTorch库中所有可用CUDA设备的随机数生成器的种子。
    torch.cuda.manual_seed_all(seed)
    # 禁用了PyTorch中针对卷积操作的自动优化。这样做可以确保每次运行程序时卷积操作的计算结果是确定的，但可能会导致一些性能下降。
    torch.backends.cudnn.benchmark = False
    # 启用了PyTorch中针对卷积操作的确定性计算。这意味着每次运行程序时，相同的输入将产生相同的输出，但可能会导致一些性能下降。
    torch.backends.cudnn.deterministic = True


def set_checkpt_file(path='./pretrained'):
    if not os.path.exists(path):
        os.makedirs(path)

    if not (path.endswith(os.path.sep) or path.endswith('/')):
        path += '/'

    checkpt_file = path + uuid.uuid4().hex + '.pt'
    return checkpt_file


def prefect_seed_list():
    return [42, 66, 123, 3407, 114514]


def create_dir(path):
    if not os.path.exists(path):
        os.makedirs(path)


def is_symmetric(matrix: np.ndarray) -> bool:
    """
    判断是否矩阵为对称矩阵
    :param matrix:
    :return:
    """
    return np.allclose(matrix, matrix.T)


def is_file(path: str):
    if os.path.isfile(path):
        return True


def get_file_name(path: str):
    if not is_file(path):
        raise FileNotFoundError("File not found: {}".format(path))
    return os.path.basename(path)


def create_file(file_path):
    # 检查文件是否存在
    file = Path(file_path)
    file.parent.mkdir(parents=True, exist_ok=True)
    file.touch(exist_ok=True)
    logger.info(print('Blank file created at {}'.format(file)))

def make_symmetric(adj: np.array):
    """
    邻接矩阵对称化
    :param adj:
    :return:
    """
    return adj + adj.T.multiply(adj.T > adj) - adj.multiply(adj.T > adj)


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


def get_max_from_array(matrix: np.array):
    return matrix.max(axis=0)


def mean_list(lst: list):
    return sum(lst) / len(lst)


class EarlyStopping:
    """Early stops the training if validation loss doesn't improve after a given patience."""

    def __init__(self, patience=30, verbose=False, delta=0, path="./model/save/chebynet.pth", trace_func=print):
        """
        Args:
            patience (int): How long to wait after last time validation loss improved.
                            Default: 30
            verbose (bool): If True, prints a message for each validation loss improvement.
                            Default: False
            delta (float): Minimum change in the monitored quantity to qualify as an improvement.
                            Default: 0
            path (str): Path for the checkpoint to be saved to.
                            Default: 'checkpoint.pt'
            trace_func (function): trace print function.
                            Default: print
        """
        self.patience = patience
        self.verbose = verbose
        self.counter = 0
        self.best_score = None
        self.early_stop = False
        self.val_loss_min = np.Inf
        self.delta = delta
        self.path = path
        self.trace_func = trace_func

        print(self.__repr__())

    def __call__(self, val_loss, model):

        score = -val_loss

        if self.best_score is None:
            self.best_score = score
            self.save_checkpoint(val_loss, model)
        elif score < self.best_score + self.delta:
            self.counter += 1
            #self.trace_func(f'Early stopping counter: {self.counter} out of {self.patience}')
            if self.counter >= self.patience:
                self.early_stop = True
        else:
            self.best_score = score
            self.save_checkpoint(val_loss, model)
            self.counter = 0

    def save_checkpoint(self, val_loss, model):
        '''Saves model when validation loss decrease.'''
        if self.verbose:
            self.trace_func(
                f'Validation loss decreased ({self.val_loss_min: .6f} --> {val_loss: .6f}).  Saving model ...')
        torch.save(model.state_dict(), self.path)
        self.val_loss_min = val_loss

    def __repr__(self):
        return f"EarlyStopping(patience={self.patience}, verbose={self.verbose}, delta={self.delta}, path='{self.path}',trace_func = '{self.trace_func}')"


def get_path(type: str = 'root_path'):
    if type == 'root_path':
        return os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    elif type == 'current_directory':
        return os.path.dirname(os.path.abspath(__file__))
    elif type == 'current_file':
        return os.path.abspath(__file__)
    else:
        raise ValueError(f"Invalid parameter: {type}")


def is_endwith_separator(path) -> bool:
    """
    判断路径末尾是否存在分隔符号
    :param path: 路径
    :return: bool
    """
    if path.endswith('\\') or path.endswith('\/') or path.endswith('/'):
        return True
    return False


def get_file_encoding(file: str) -> str:
    '''
    获取文件编码
    :param file: 文件路径
    :return: 返回编码
    '''
    with open(file, 'rb') as f:
        encoding = chardet.detect(file.read())['encodings']
    return encoding


def list_dir(dir_path: str, is_filter: bool = False, suffix_list: list = ['.txt', '.xls', '.xlsx']):
    '''
    获取目录下文件列表
    :param dir_path: 目录路径
    :param is_filter: 是否过滤目录下的文件内容
    :param suffix_list: 过滤后缀
    :return: dir_list包含列表下的所有内容, file_list为具有路径的文件列表内容
    '''

    # 获取目录下的文件列表
    file_list = os.listdir(dir_path)
    # 添加路径分割符
    if not is_endwith_separator(dir_path):
        dir_path += '/'

    abspath_file_list = []
    for file in file_list:
        if is_filter:
            suffix = os.path.splitext(file)[1]
            if suffix in suffix_list:
                abspath_file_list.append(dir_path + file)
        else:
            abspath_file_list.append(dir_path + file)
    return file_list, abspath_file_list


def z_sorce_normalize(arr: np.array) -> np.array:
    """
    Z-得分标准化
    :param arr:
    :return:
    """
    mean = np.mean(arr, axis=0)  # 沿时间点方向计算均值
    std = np.std(arr, axis=0)  # 沿时间点方向计算标准差
    normalized_data = (arr - mean) / std
    return normalized_data


def z_sorce_normalize_arrays(arr_list: np.array) -> np.array:
    mean = np.mean(arr_list, axis=1)  # 沿时间点方向计算均值
    std = np.std(arr_list, axis=1)  # 沿时间点方向计算标准差
    normalized_data = (arr_list - mean[:, np.newaxis]) / std[:, np.newaxis]
    return normalized_data


def percentile_transformation(arr: np.array) -> np.array:
    """
    百分位数变换
    :param arr:
    :return:
    """
    pct_5 = np.percentile(arr, 5, axis=0)  # 沿时间点方向计算5%分位数
    pct_95 = np.percentile(arr, 95, axis=0)  # 沿时间点方向计算95%分位数
    normalized_data = (arr - pct_5) / (pct_95 - pct_5)
    return normalized_data


def percentile_transformation_arrays(arr_list: np.array) -> np.array:
    pct_5 = np.percentile(arr_list, 5, axis=1)  # 沿时间点方向计算5%分位数
    pct_95 = np.percentile(arr_list, 95, axis=1)  # 沿时间点方向计算95%分位数
    normalized_data = (arr_list - pct_5[:, np.newaxis]) / (
            pct_95[:, np.newaxis] - pct_5[:, np.newaxis])
    return normalized_data


def min_max_scaling(arr: np.array) -> np.array:
    """
    极大-极小值缩放
    :param arr:
    :return:
    """
    min_val = np.min(arr, axis=0)  # 沿时间点方向计算最小值
    max_val = np.max(arr, axis=0)  # 沿时间点方向计算最大值
    normalized_data = (arr - min_val) / (max_val - min_val)
    return normalized_data


def min_max_scaling_arrays(arr_list: np.array) -> np.array:
    min_val = np.min(arr_list, axis=1)  # 沿时间点方向计算最小值
    max_val = np.max(arr_list, axis=1)  # 沿时间点方向计算最大值
    normalized_data = (arr_list - min_val[:, np.newaxis]) / (
            max_val[:, np.newaxis] - min_val[:, np.newaxis])
    return normalized_data


def calculate_accuracy(true_labels, predicted_labels):
    accuracy = accuracy_score(true_labels, predicted_labels)
    return round(accuracy * 100, 2)


def calculate_all_metrics(true_labels, predicted_labels, average='weighted'):
    accuracy = accuracy_score(true_labels, predicted_labels)
    f1 = f1_score(true_labels, predicted_labels)
    sensitivity = recall_score(true_labels, predicted_labels)
    precision = precision_score(true_labels, predicted_labels)
    auc = roc_auc_score(true_labels, predicted_labels)
    specificity = specificity_score(true_labels, predicted_labels)

    # logger.info('Test accuracy_score: {}%'.format(percentage(accuracy)))
    # logger.info('Test f1_score: {}%'.format(percentage(f1)))
    # logger.info('Test recall_score: {}%'.format(percentage(sensitivity)))
    # logger.info('Test precision_score: {}%'.format(percentage(precision)))
    # logger.info('Test specificity_score: {}%'.format(percentage(specificity)))
    # logger.info('Test roc_auc_score: {}%'.format(percentage(auc)))
    return accuracy, f1, sensitivity, specificity, auc, precision

def cross_validation(label, k_fold, seed=1):
    skf = StratifiedKFold(n_splits=k_fold, shuffle=True, random_state=1)
    train_index_list, test_index_list = [], []
    for train_index, test_index in skf.split(np.zeros(len(label)), label):
        train_index_list.append(train_index)
        test_index_list.append(test_index)

    return train_index_list, test_index_list

def specificity_score(true_labels, predicted_labels):
    tn, fp, fn, tp = confusion_matrix(true_labels, predicted_labels).ravel()
    specificity = tn / (tn + fp)
    return specificity

class Metrics:
    def __init__(self):
        self.test_accuracy_list = []
        self.train_accuracy_list = []
        self.all_metrics_list = []

    def calculate_accuracy(self, true_labels, predicted_labels):
        # 计算测试集结果精度，并将该精度添加到test_accuracy_list
        accuracy = accuracy_score(true_labels, predicted_labels)
        logger.warning('Current test accuracy is {}'.format(percentage(accuracy)))

    def test_calculate_accuracy(self, true_labels, predicted_labels):
        # 计算测试集结果精度，并将该精度添加到test_accuracy_list
        accuracy = accuracy_score(true_labels, predicted_labels)
        self.test_accuracy_list.append(accuracy)
        return percentage(accuracy)

    def train_calculate_accuracy(self, true_labels, predicted_labels):
        # 计算训练集结果精度，并将结果添加到train_accuracy_list
        accuracy = accuracy_score(true_labels, predicted_labels)
        self.train_accuracy_list.append(accuracy)
        return percentage(accuracy)

    def test_average_accuracy(self):
        if len(self.test_accuracy_list) == 0:
            raise ValueError('test_accuracy_list length is zero.')
        return calculate_mean_list(self.test_accuracy_list)

    def train_average_accuracy(self):
        if len(self.train_accuracy_list) == 0:
            raise ValueError('train_accuracy_list length is zero.')
        return calculate_mean_list(self.train_accuracy_list)
    def calculate_all_metrics(self, true_labels, predicted_labels, average='weighted'):
        """calculate_all_metrics
        accuracy, f1, sensitivity, precision, auc组成元组(accuracy, f1, sensitivity, precision, auc),存储于self.all_metrics_list中
        :param true_labels:
        :param predicted_labels:
        :param average:
        :return:
        """
        accuracy = accuracy_score(true_labels, predicted_labels)
        f1 = f1_score(true_labels, predicted_labels, average=average)
        sensitivity = recall_score(true_labels, predicted_labels, average=average)
        precision = precision_score(true_labels, predicted_labels, average=average)
        auc = roc_auc_score(true_labels, predicted_labels, average=average)
        specificity= specificity_score(true_labels, predicted_labels)
        self.all_metrics_list.append((accuracy, f1, sensitivity, precision,specificity, auc))
        logger.info('Test accuracy_score: {}%'.format(percentage(accuracy)))
        logger.info('Test f1_score: {}%'.format(percentage(f1)))
        logger.info('Test recall_score: {}%'.format(percentage(sensitivity)))
        logger.info('Test precision_score: {}%'.format(percentage(precision)))
        logger.info('Test specificity_score: {}%'.format(percentage(specificity)))
        logger.info('Test roc_auc_score: {}%'.format(percentage(auc)))
        return accuracy, f1, sensitivity, precision, auc

    def average_all_metrics(self):
        """
        self.all_metrics_list按顺序存储(accuracy, f1, sensitivity, precision, auc)元组，将所有元组对应每个元组的位置，分别accuracy相加、f1相加等，最后取平均返回结果
        :return:
        """

        means = [sum(t) / len(t) for t in zip(*self.all_metrics_list)]
        std_devs = [((sum((x - mean) ** 2 for x in t) / len(t)) ** 0.5) for mean, t in zip(means, zip(*self.all_metrics_list))]

        average_list = list(map(lambda x: round(x*100, 2), means))
        average_std = list(map(lambda x: round(x*100, 2), std_devs))

        logger.info(
            f'All average metrics: average-accuracy:{average_list[0]}±{average_std[0]},'
            f' average-f1-score:{average_list[1]}±{average_std[1]},'
            f' average-sensitivity:{average_list[2]}±{average_std[2]},'
            f' average-precision_score:{average_list[3]}±{average_std[3]},'
            f' average-specificity_score:{average_list[4]}±{average_std[4]},'
            f' average-roc_auc_score:{average_list[5]}±{average_std[5]}.')
        return average_list

    def accuracy_in_all_metrics(self):
        average_list = []
        for idx, (accuracy, f1, sensitivity, precision,specificity, auc) in enumerate(self.all_metrics_list):
            average_list.append(accuracy)
        return average_list

    def accuracy_average_in_all_metrics(self):
        return calculate_mean_list(self.accuracy_in_all_metrics())


def percentage(value, decimals=2):
    # 计算value的百分数数，并默认保留两位小数
    return round(100 * value, decimals)


def calculate_mean_list(lst, decimals=2, Percentage: bool = True):
    mean = np.mean(lst)
    if Percentage:
        mean *= 100
    return round(mean, decimals)


if __name__ == '__main__':
    print(get_path())
