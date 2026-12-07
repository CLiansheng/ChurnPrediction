import numpy as np
from models.decision_tree import DecisionTree


def bootstrap_sample(X, y, rng):
    # 获取训练样本数量
    n_samples = len(X)

    # 有放回地随机抽取N个样本索引
    indices = rng.choice(
        n_samples,
        size=n_samples,
        replace=True
    )

    # 根据索引提取特征与标签
    return X[indices], y[indices], indices

class RandomForest:

    def __init__(
        self,
        n_estimators=21,
        max_depth=5,
        min_samples_split=2,
        max_features=None,
        seed=42
    ):
        # 决策树数量
        self.n_estimators = n_estimators

        # 单棵决策树的超参数
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.max_features = max_features

        # 随机种子
        self.seed = seed

        # 保存所有训练好的决策树
        self.trees = []    
        # 保存每棵决策树的袋外样本索引
        self.oob_indices = []

    def fit(self, X, y):
        # 清空之前的袋外样本记录
        self.oob_indices = []   
        # 初始化随机数生成器
        rng = np.random.default_rng(self.seed)

        # 清空之前训练的决策树
        self.trees = []

        # 获取特征维度
        n_features = X.shape[1]

        # 默认选择特征总数的平方根
        m = self.max_features

        if m is None:
            m = max(1, int(np.sqrt(n_features)))

        for i in range(self.n_estimators):

            # 对训练集进行有放回抽样
            X_boot, y_boot, indices = bootstrap_sample(
                X, y, rng
            )
            # 统计每个样本被抽中的次数
            counts = np.bincount(
                indices, minlength=len(X)
            )

            # 找到没有被抽中的样本索引
            oob = np.where(counts == 0)[0]

            # 保存当前决策树的袋外样本
            self.oob_indices.append(oob)
            # 为每棵树生成独立的随机种子
            tree_seed = int(rng.integers(0, 2**32))

            # 创建一棵随机决策树
            tree = DecisionTree(
                max_depth=self.max_depth,
                min_samples_split=self.min_samples_split,
                max_features=m,
                seed=tree_seed
            )

            # 使用采样数据训练决策树
            tree.fit(X_boot, y_boot)

            # 保存训练好的决策树
            self.trees.append(tree)

            print(f"Tree {i + 1}/{self.n_estimators} finished")

        return self        

    def predict(self, X):
        # 获取所有决策树的预测结果
        predictions = np.array([
            tree.predict(X)
            for tree in self.trees
        ])

        # 计算每个样本被预测为1的投票比例
        votes = np.mean(predictions, axis=0)

        # 多数投票，平票时返回类别0
        return (votes > 0.5).astype(int)        

    def oob_score(self, X, y):
        # 获取训练样本数量
        n = len(X)

        # 记录每个样本获得的正类别票数
        votes = np.zeros(n)

        # 记录每个样本参与投票的树数量
        counts = np.zeros(n)

        for tree, indices in zip(
            self.trees, self.oob_indices
        ):
            # 跳过没有袋外样本的树
            if len(indices) == 0:
                continue

            # 仅预测当前树的袋外样本
            pred = tree.predict(X[indices])

            # 累加预测票数和投票次数
            votes[indices] += pred
            counts[indices] += 1

        # 筛选至少获得一次投票的样本
        valid = counts > 0

        # 防止没有有效袋外样本
        if not np.any(valid):
            return np.nan

        # 计算正类别投票比例
        probs = votes[valid] / counts[valid]

        # 多数投票得到最终类别
        predictions = (probs > 0.5).astype(int)

        # 计算袋外准确率
        return np.mean(predictions == y[valid])        