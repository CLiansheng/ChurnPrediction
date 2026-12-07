import numpy as np


class LinearRegression:

    def __init__(self, lr=0.01, epochs=1000):
        # 学习率
        self.lr = lr

        # 梯度下降迭代次数
        self.epochs = epochs

        # 模型权重与偏置
        self.w = None
        self.b = None

        # 记录每次迭代的损失
        self.loss_history = []

    def forward(self, X):
        # 计算线性预测结果
        return X @ self.w + self.b

    def compute_loss(self, y_pred, y):
        # 计算预测误差的平方均值
        loss = np.mean((y_pred - y) ** 2)

        return loss

    def backward(self, X, y_pred, y):
        # 获取样本数量
        n = X.shape[0]

        # 计算预测误差
        error = y_pred - y

        # 计算权重梯度
        dw = (2 / n) * (X.T @ error)

        # 计算偏置梯度
        db = (2 / n) * np.sum(error)

        return dw, db    

    def fit(self, X, y):
        # 根据特征数量初始化权重
        self.w = np.zeros(X.shape[1])

        # 初始化偏置
        self.b = 0.0

        # 清空历史损失
        self.loss_history = []

        for epoch in range(self.epochs):

            # 前向传播
            y_pred = self.forward(X)

            # 计算并记录损失
            loss = self.compute_loss(y_pred, y)
            self.loss_history.append(loss)

            # 反向传播，计算梯度
            dw, db = self.backward(X, y_pred, y)

            # 梯度下降，更新模型参数
            self.w -= self.lr * dw
            self.b -= self.lr * db

            # 每100轮输出一次训练损失
            if (epoch + 1) % 100 == 0:
                print(f"Epoch {epoch + 1}, Loss: {loss:.6f}")

        return self

    def predict(self, X):
        # 使用训练后的参数进行预测
        return self.forward(X)

    def predict_class(self, X, threshold=0.5):
        # 获取线性回归预测值
        y_pred = self.forward(X)

        # 根据阈值转换为二分类标签
        return (y_pred >= threshold).astype(int)

class LogisticRegression:

    def __init__(self, lr=0.01, epochs=1000):
        # 学习率
        self.lr = lr

        # 训练迭代次数
        self.epochs = epochs

        # 模型权重与偏置
        self.w = None
        self.b = None

        # 保存训练损失
        self.loss_history = []

    def sigmoid(self, z):
        # 限制输入范围，防止指数运算溢出
        z = np.clip(z, -500, 500)

        # 将输入映射到0和1之间
        return 1 / (1 + np.exp(-z))

    def forward(self, X):
        # 计算线性输出Logits
        z = X @ self.w + self.b

        # 通过Sigmoid得到预测概率
        y_pred = self.sigmoid(z)

        return y_pred

    def compute_loss(self, y_pred, y):
        # 设置极小值，防止log(0)
        eps = 1e-15

        # 限制预测概率范围
        y_pred = np.clip(y_pred, eps, 1 - eps)

        # 计算二元交叉熵损失
        loss = -np.mean(
            y * np.log(y_pred)
            + (1 - y) * np.log(1 - y_pred)
        )

        return loss

    def backward(self, X, y_pred, y):
        # 获取样本数量
        n = X.shape[0]

        # 计算损失对Logits的梯度
        error = y_pred - y

        # 计算权重梯度
        dw = (X.T @ error) / n

        # 计算偏置梯度
        db = np.mean(error)

        return dw, db

    def fit(self, X, y):
        # 初始化权重与偏置
        self.w = np.zeros(X.shape[1])
        self.b = 0.0

        # 清空历史损失
        self.loss_history = []

        for epoch in range(self.epochs):

            # 前向传播，计算预测概率
            y_pred = self.forward(X)

            # 计算并记录BCE损失
            loss = self.compute_loss(y_pred, y)
            self.loss_history.append(loss)

            # 反向传播，计算参数梯度
            dw, db = self.backward(X, y_pred, y)

            # 梯度下降，更新参数
            self.w -= self.lr * dw
            self.b -= self.lr * db

            # 每100轮输出一次损失
            if (epoch + 1) % 100 == 0:
                print(f"Epoch {epoch + 1}, Loss: {loss:.6f}")

        return self

    def predict_proba(self, X):
        # 返回用户流失的预测概率
        return self.forward(X)        

    def predict(self, X, threshold=0.5):
        # 获取预测概率
        y_proba = self.predict_proba(X)

        # 根据阈值转换为分类标签
        return (y_proba >= threshold).astype(int)        