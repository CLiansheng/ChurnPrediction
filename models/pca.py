import numpy as np


class PCA:

    def __init__(self, n_components=2):
        # 降维后的特征数量
        self.n_components = n_components

        # 保存训练集特征均值
        self.mean = None

        # 保存协方差矩阵
        self.cov = None

        # 保存排序后的全部特征值
        self.eigenvalues = None

        # 保存选中的主成分方向
        self.components = None

        # 保存解释方差比例
        self.explained_variance_ratio = None

        # 保存累计解释方差比例
        self.cumulative_variance_ratio = None

    def fit(self, X):
        # 转换为浮点数组
        X = np.asarray(X, dtype=float)

        # 获取样本数量和特征维度
        n_samples, n_features = X.shape

        # 检查参数是否合法
        if n_samples < 2:
            raise ValueError("至少需要两个样本")

        if not 1 <= self.n_components <= n_features:
            raise ValueError("降维维度不合法")

        # 计算每个特征的均值
        self.mean = np.mean(X, axis=0)

        # 对训练数据进行中心化
        X_centered = X - self.mean

        # 计算协方差矩阵
        self.cov = (
            X_centered.T @ X_centered
            / (n_samples - 1)
        )

        # 计算特征值和特征向量
        eigenvalues, eigenvectors = np.linalg.eigh(
            self.cov
        )

        # 按照特征值从大到小排序
        indices = np.argsort(eigenvalues)[::-1]

        # 对特征值和特征向量进行排序
        eigenvalues = eigenvalues[indices]
        eigenvectors = eigenvectors[:, indices]

        # 消除浮点误差导致的微小负特征值
        self.eigenvalues = np.maximum(
            eigenvalues, 0
        )

        # 选择最大的K个特征值对应的特征向量
        self.components = eigenvectors[
            :, :self.n_components
        ]

        # 计算总方差
        total = np.sum(self.eigenvalues)

        if total <= 0:
            raise ValueError("数据不存在有效方差")

        # 计算各主成分解释方差比例
        self.explained_variance_ratio = (
            self.eigenvalues / total
        )

        # 计算累计解释方差比例
        self.cumulative_variance_ratio = np.cumsum(
            self.explained_variance_ratio
        )

        return self

    def transform(self, X):
        # 使用训练集均值进行中心化
        X_centered = X - self.mean

        # 投影到主成分空间
        return X_centered @ self.components

    def fit_transform(self, X):
        # 学习主成分并进行降维
        self.fit(X)

        return self.transform(X)

    def inverse_transform(self, X_reduced):
        # 将低维数据近似恢复为原始维度
        return (
            X_reduced @ self.components.T
            + self.mean
        )