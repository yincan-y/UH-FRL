import os
import numpy as np
from scipy.signal import hilbert



def compute_PLV_matrix(ROISignals):
    N, V = ROISignals.shape
    hilbert_mat = np.empty((N, V))
    for i in range(N):
        analytic_signal = hilbert(ROISignals[i])  # 希尔伯特变换
        amplitude_envelope = np.abs(analytic_signal)  # 获取振幅
        instantaneous_phase = np.angle(analytic_signal)  # 获取相位
        hilbert_mat[i, :] = instantaneous_phase

    N, _ = hilbert_mat.shape
    PLV_matrix = np.empty((N, N))
    for i in range(N):
        for j in range(N):
            phase_diff = hilbert_mat[i] - hilbert_mat[j]
            plv = np.abs(np.mean(np.exp(1j * phase_diff)))
            PLV_matrix[i, j] = plv
    return PLV_matrix

def z_score_standardization(matrix):
    mean = np.mean(matrix)
    std = np.std(matrix)
    return (matrix - mean) / std
def main():
    folder_path = ("D:/workstation/Python Projects/test20240707/dataset/signal")
    # 获取文件夹下的所有文件
    file_list = [f for f in os.listdir(folder_path) if f.endswith('.txt')]
    # 遍历文件列表，逐个读取txt文件内容
    for filename in file_list:
        file_path = os.path.join(folder_path, filename)
        data = np.loadtxt(file_path)
        # 取前 90 个脑区
        data = data[:, :90]
        data = z_score_standardization(data)
        plv_result = compute_PLV_matrix(data.T)
        save_path = "D:/workstation/Python Projects/test20240707/PLV/"
        file_name = f"{'D:/workstation/Python Projects/test20240707/PLV/plv_'}{int(data[0][0]*100000)}{'.txt'}"
        file_path = os.path.join(save_path, file_name)
        with open(file_path, 'w') as file:
            for row in plv_result:
                row_str = '\t'.join(map(str, row))  # 将每一行转换为字符串，用制表符分隔
                file.write(row_str + '\n')

if __name__ == "__main__":
    # 当Python文件直接运行时，执行main()函数
    main()

