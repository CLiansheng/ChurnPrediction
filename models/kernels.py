import numpy as np


def linear_kernel(x, z):
    # 计算两个向量的点积
    return x @ z


def polynomial_kernel(x, z, degree=2, gamma=1.0, r=1.0):
    # 计算多项式核
    return (gamma * (x @ z) + r) ** degree


def rbf_kernel(x, z, gamma=0.1):
    # 计算两个样本的欧氏距离平方
    distance_squared = np.sum((x - z) ** 2)

    # 计算高斯核相似度
    return np.exp(-gamma * distance_squared)

def linear_kernel_matrix(X, Z):
    # 计算两组样本之间的所有点积
    return X @ Z.T

def polynomial_kernel_matrix(
    X, Z, degree=2, gamma=1.0, r=1.0
):
    # 计算所有样本之间的点积
    dot = X @ Z.T

    # 计算多项式核矩阵
    return (gamma * dot + r) ** degree

def rbf_kernel_matrix(X, Z, gamma=0.1):
    # 计算X中每个样本的模长平方
    X_norm = np.sum(X ** 2, axis=1, keepdims=True)

    # 计算Z中每个样本的模长平方
    Z_norm = np.sum(Z ** 2, axis=1, keepdims=True)

    # 利用广播计算两两欧氏距离平方
    dist_squared = X_norm + Z_norm.T - 2 * (X @ Z.T)

    # 消除浮点误差产生的微小负数
    dist_squared = np.maximum(dist_squared, 0)

    # 计算RBF核矩阵
    return np.exp(-gamma * dist_squared)