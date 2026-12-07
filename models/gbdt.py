import numpy as np
from models.regression_tree import RegressionTree


class GBDTClassifier:

    def __init__(
        self,
        n_estimators=100,
        lr=0.1,
        max_depth=3,
        min_samples_split=2,
        min_samples_leaf=10
    ):
        # 回归树数量
        self.n_estimators = n_estimators

        # 学习率
        self.lr = lr

        # 回归树复杂度参数
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.min_samples_leaf = min_samples_leaf

        # 保存所有回归树
        self.trees = []

        # 保存初始Logit
        self.F0 = None

        # 保存训练损失
        self.loss_history = []

    def sigmoid(self, z):
        # 使用数值稳定的Sigmoid计算方式
        exp_z = np.exp(-np.abs(z))

        return np.where(
            z >= 0,
            1 / (1 + exp_z),
            exp_z / (1 + exp_z)
        )

    def compute_loss(self, F, y):
        # 直接通过Logits计算数值稳定的BCE
        return np.mean(
            np.logaddexp(0, F) - y * F
        )

    def fit(self, X, y):
        # 清空历史模型与损失
        self.trees = []
        self.loss_history = []

        # 计算正类别的先验概率
        p0 = np.clip(np.mean(y), 1e-8, 1 - 1e-8)

        # 计算初始Logit
        self.F0 = np.log(p0 / (1 - p0))

        # 初始化所有样本的预测得分
        F = np.full(len(y), self.F0, dtype=float)

        # 保存初始损失
        self.loss_history.append(
            self.compute_loss(F, y)
        )

        for t in range(self.n_estimators):

            # 计算当前预测概率
            p = self.sigmoid(F)

            # 计算BCE损失的负梯度
            residuals = y - p

            # 计算二阶导数
            hessians = p * (1 - p)

            # 创建新的回归树
            tree = RegressionTree(
                max_depth=self.max_depth,
                min_samples_split=self.min_samples_split,
                min_samples_leaf=self.min_samples_leaf
            )

            # 使用负梯度训练回归树
            tree.fit(X, residuals)

            # 重新计算叶子节点输出
            tree.update_leaf_values(
                X, residuals, hessians
            )

            # 获取新树的预测结果
            update = tree.predict(X)

            # 更新当前模型的Logits
            F += self.lr * update

            # 保存本轮训练好的回归树
            self.trees.append(tree)

            # 计算并记录训练损失
            loss = self.compute_loss(F, y)
            self.loss_history.append(loss)

            # 每10棵树输出一次训练结果
            if (t + 1) % 10 == 0:
                print(
                    f"Tree {t + 1}/{self.n_estimators}, "
                    f"Loss: {loss:.6f}"
                )

        return self

    def forward(self, X):
        # 初始化所有样本的Logits
        F = np.full(len(X), self.F0, dtype=float)

        # 累加所有回归树的预测结果
        for tree in self.trees:
            F += self.lr * tree.predict(X)

        return F

    def predict_proba(self, X):
        # 获取最终Logits
        F = self.forward(X)

        # 转换为正类别预测概率
        return self.sigmoid(F)

    def predict(self, X, threshold=0.5):
        # 获取预测概率
        probs = self.predict_proba(X)

        # 根据阈值输出分类标签
        return (probs >= threshold).astype(int)