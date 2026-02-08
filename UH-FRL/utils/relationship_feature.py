import numpy as np
from scipy.signal import hilbert
from sklearn.metrics.pairwise import cosine_similarity




def relationship_feature_matrix(ROISignals):
    PLV_matrix = compute_PLV_matrix(ROISignals)
    pearson_matrix, cossim_matrix = compute_similarity_matrix(ROISignals)
    relation_feature_matrix = np.stack((PLV_matrix,pearson_matrix,cossim_matrix),axis=0)
    return relation_feature_matrix



def compute_PLV_matrix( ROISignals):
    N, V = ROISignals.shape
    hilbert_mat = np.empty((N, V))
    for i in range(N):
        analytic_signal = hilbert(ROISignals[i])
        amplitude_envelope = np.abs(analytic_signal)
        instantaneous_phase = np.angle(analytic_signal)
        hilbert_mat[i, :] = instantaneous_phase
    N, _ = hilbert_mat.shape
    PLV_matrix = np.empty((N, N))
    for i in range(N):
        for j in range(N):
            phase_diff = hilbert_mat[i] - hilbert_mat[j]
            plv = np.abs(np.mean(np.exp(1j * phase_diff)))
            PLV_matrix[i, j] = plv
    return PLV_matrix


def compute_similarity_matrix(ROISignals):
    N, _ = ROISignals.shape
    pearson_matrix = np.zeros((N,N))
    cossim_matrix = np.zeros((N, N))
    mutinf_matrix = np.zeros((N, N))
    for i in range(N):
        for j in range(N):
            if j <=i:
                pearson_matrix[i,j] = pearson_matrix[j,i] = np.corrcoef(ROISignals[i,:], ROISignals[j,:])[0,1]
                cossim_matrix[i,j] = cossim_matrix[j,i] = cosine_similarity(ROISignals[i,:].reshape(1,-1), ROISignals[j,:].reshape(1,-1))
    return pearson_matrix, cossim_matrix

