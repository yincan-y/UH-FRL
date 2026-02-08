import torch
from .LoggerFactory import get_logger

logger = get_logger()


def all_cuda_infos():
    """
    查看当前所有的cuda设备信息
    :return:
    """
    if not cuda_is_available():
        logger.error(
            'The current device CUDA is not available,The return value of the function torch.cuda.is_available is false')
        return
    # 获取系统中可用的GPU数量
    gpu_num = torch.cuda.device_count()
    logger.info("The number of GPUs available to the device is {}.".format(gpu_num))

    # 遍历所有GPU
    for index in range(gpu_num):
        # 获取GPU的名称
        gpu_name = torch.cuda.get_device_name(index)
        # 获取GPU的可用内存大小（以字节为单位）
        gpu_total_memory = torch.cuda.get_device_properties(index).total_memory
        logger.info(
            "The number of GPUs on the device is {}, and the information in block {} is:device_name={},device_memory={} GB."
            .format(gpu_num, index, gpu_name, round(gpu_total_memory / 1024 ** 3)))


def current_cuda_info():
    """
    查看当前使用cuda设备信息
    :return:
    """
    if not cuda_is_available():
        logger.error(
            'The current device CUDA is not available,The return value of the function torch.cuda.is_available is false')
        return
    # 获取系统中可用的GPU数量
    gpu_num = torch.cuda.device_count()
    # 获取当前使用的GPU索引
    current_cuda_index = torch.cuda.current_device()
    # 获取当前使用的GPU的名称
    current_cuda_name = torch.cuda.get_device_name(current_cuda_index)
    # 获取当前使用的GPU的可用内存大小（以字节为单位）
    current_cuda_memory = torch.cuda.get_device_properties(current_cuda_index).total_memory
    logger.info(
        "The number of GPUs on the device is {}, and the current block is device {}:device_name={},device_memory={} GB."
        .format(gpu_num, current_cuda_index, current_cuda_name, round(current_cuda_memory / 1024 ** 3)))


def cuda_is_available():
    """
    判断当前是否有可用cuda
    :return:
    """
    return torch.cuda.is_available()


if __name__ == '__main__':
    print(cuda_is_available())
    current_cuda_info()
    all_cuda_infos()
