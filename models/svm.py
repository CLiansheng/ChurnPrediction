import numpy as np


class SVM:

    def __init__(self, lr=0.01, epochs=1000, C=1.0):
        # 学习率
        self.lr = lr

        # 训练迭代次数
        self.epochs = epochs

        # 控制间隔与分类错误之间的权衡
        self.C = C

        # 模型权重与偏置
        self.w = None
        self.b = None

        # 保存训练损失
        self.loss_history = []

    def forward(self, X):
        # 计算样本的线性决策得分
        return X @ self.w + self.b

    def convert_labels(self, y):
        # 将标签0转换为-1，标签1保持不变
        return np.where(y == 0, -1, 1)    

    def compute_loss(self, X, y):
        # 计算线性决策得分
        scores = self.forward(X)

        # 计算每个样本的函数间隔
        margins = y * scores

        # 计算平均Hinge Loss
        hinge_loss = np.mean(
            np.maximum(0, 1 - margins)
        )

        # 计算L2正则化项
        reg_loss = 0.5 * np.sum(self.w ** 2)

        # 计算总损失
        return reg_loss + self.C * hinge_loss    

    def backward(self, X, y):
        # 获取训练样本总数
        n = X.shape[0]

        # 计算函数间隔
        margins = y * self.forward(X)

        # 筛选不满足间隔要求的样本
        mask = margins < 1

        # 提取对应的特征和标签
        X_violate = X[mask]
        y_violate = y[mask]

        # 计算权重梯度
        dw = self.w - (
            self.C / n
        ) * (X_violate.T @ y_violate)

        # 计算偏置梯度
        db = -(self.C / n) * np.sum(y_violate)

        return dw, db    

    def fit(self, X, y):
        # 将标签转换为-1和1
        y = self.convert_labels(y)

        # 初始化权重和偏置
        self.w = np.zeros(X.shape[1])
        self.b = 0.0

        # 清空历史损失
        self.loss_history = []

        for epoch in range(self.epochs):
            # 计算并记录损失
            loss = self.compute_loss(X, y)
            self.loss_history.append(loss)

            # 计算权重和偏置的梯度
            dw, db = self.backward(X, y)

            # 梯度下降更新参数
            self.w -= self.lr * dw
            self.b -= self.lr * db

            # 每100轮输出一次损失
            if (epoch + 1) % 100 == 0:
                print(f"Epoch {epoch + 1}, Loss: {loss:.6f}")

        return self    

    def predict(self, X):
        # 计算线性决策得分
        scores = self.forward(X)

        # 将决策得分转换为0和1标签
        return (scores >= 0).astype(int)