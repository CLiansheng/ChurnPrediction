import numpy as np


class KNN:

    def __init__(self, k=5, weights="uniform"):
        # 最近邻数量
        self.k = k

        # 投票方式：普通投票或距离加权
        self.weights = weights

        # 保存训练集特征与标签
        self.X_train = None
        self.y_train = None

    def fit(self, X, y):
        # 保存训练集特征
        self.X_train = X

        # 保存训练集标签
        self.y_train = y

        return self     

    def compute_distances(self, x):
        # 利用广播计算特征差值
        diff = self.X_train - x

        # 计算每个训练样本的欧氏距离
        distances = np.sqrt(
            np.sum(diff ** 2, axis=1)
        )

        return distances   

    def find_neighbors(self, x):
        # 计算所有训练样本的距离
        distances = self.compute_distances(x)

        # 获取最近的K个样本索引
        indices = np.argpartition(
            distances, self.k - 1
        )[:self.k]

        # 获取邻居的标签和距离
        labels = self.y_train[indices]
        neighbor_distances = distances[indices]

        return labels, neighbor_distances

    def predict_one(self, x):
        # 获取最近邻的标签与距离
        labels, distances = self.find_neighbors(x)

        # 将标签转换为整数
        labels = labels.astype(int)

        if self.weights == "distance":
            # 根据距离计算投票权重
            weights = 1 / (distances + 1e-8)

            # 计算各类别的加权票数
            counts = np.bincount(
                labels,
                weights=weights,
                minlength=2
            )

        else:
            # 普通多数投票
            counts = np.bincount(
                labels,
                minlength=2
            )

        # 返回得票最多的类别
        return np.argmax(counts)  

    def predict(self, X):
        # 保存所有样本的预测结果
        predictions = []

        # 遍历每个待预测样本
        for x in X:
            # 预测单个样本的类别
            pred = self.predict_one(x)

            # 保存预测结果
            predictions.append(pred)

        # 转换为NumPy数组
        return np.array(predictions)        