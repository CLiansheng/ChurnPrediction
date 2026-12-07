import numpy as np


class GaussianNB:

    def __init__(self):
        # 保存所有类别
        self.classes = None

        # 保存各类别的先验概率
        self.priors = {}

        # 保存各类别的特征均值
        self.means = {}

        # 保存各类别的特征方差
        self.vars = {}

        # 防止除零的极小值
        self.eps = 1e-9

    def fit(self, X, y):
        # 获取所有类别
        self.classes = np.unique(y)

        # 获取训练样本总数
        n = len(y)

        for c in self.classes:
            # 筛选当前类别的样本
            X_c = X[y == c]

            # 计算类别先验概率
            self.priors[c] = len(X_c) / n

            # 计算每个特征的均值
            self.means[c] = np.mean(X_c, axis=0)

            # 计算每个特征的方差，防止方差为0
            self.vars[c] = np.var(X_c, axis=0) + self.eps

        return self

    def gaussian_pdf(self, x, mean, var):
        # 计算高斯分布的系数
        coefficient = 1 / np.sqrt(2 * np.pi * var)

        # 计算指数部分
        exponent = np.exp(
            -((x - mean) ** 2) / (2 * var)
        )

        # 返回高斯概率密度
        return coefficient * exponent    

    def gaussian_log_pdf(self, x, mean, var):
        # 计算高斯分布系数的对数
        coefficient = -0.5 * np.log(2 * np.pi * var)

        # 计算指数部分的对数
        exponent = -((x - mean) ** 2) / (2 * var)

        # 返回对数概率密度
        return coefficient + exponent    

    def predict_one(self, x):
        # 保存每个类别的对数得分
        scores = []

        for c in self.classes:
            # 计算当前类别的对数先验概率
            prior = np.log(self.priors[c])

            # 计算45个特征的对数概率密度
            log_pdf = self.gaussian_log_pdf(
                x, self.means[c], self.vars[c]
            )

            # 计算当前类别的总得分
            score = prior + np.sum(log_pdf)

            # 保存类别得分
            scores.append(score)

        # 返回得分最高的类别
        return self.classes[np.argmax(scores)]    

    def predict(self, X):
        # 保存所有样本的预测结果
        predictions = []

        # 遍历每个待预测样本
        for x in X:
            # 预测单个样本并保存结果
            predictions.append(self.predict_one(x))

        # 转换为NumPy数组
        return np.array(predictions)    

class BernoulliNB:

    def __init__(self, alpha=1.0):
        # 拉普拉斯平滑系数
        self.alpha = alpha

        # 保存所有类别
        self.classes = None

        # 保存各类别的先验概率
        self.priors = {}

        # 保存各类别中特征取1的概率
        self.probs = {}    

    def fit(self, X, y):
        # 获取所有类别和样本总数
        self.classes = np.unique(y)
        n = len(y)

        for c in self.classes:
            # 筛选当前类别的样本
            X_c = X[y == c]

            # 计算类别先验概率
            self.priors[c] = len(X_c) / n

            # 统计每个特征取1的次数
            counts = np.sum(X_c, axis=0)

            # 使用拉普拉斯平滑计算概率
            self.probs[c] = (
                (counts + self.alpha)
                / (len(X_c) + 2 * self.alpha)
            )

        return self

    def bernoulli_log_prob(self, x, p):
        # 计算每个二值特征的对数条件概率
        return (
            x * np.log(p)
            + (1 - x) * np.log(1 - p)
        )    

    def predict_one(self, x):
        # 保存各类别的得分
        scores = []

        for c in self.classes:
            # 计算对数先验概率
            prior = np.log(self.priors[c])

            # 计算各特征的对数条件概率
            log_prob = self.bernoulli_log_prob(
                x, self.probs[c]
            )

            # 计算类别总得分
            score = prior + np.sum(log_prob)

            scores.append(score)

        # 返回得分最高的类别
        return self.classes[np.argmax(scores)]    

    def predict(self, X):
        # 遍历所有样本并进行预测
        return np.array([
            self.predict_one(x) for x in X
        ])        

class MixedNB:

    def __init__(self, continuous_idx, binary_idx):
        # 保存两种特征的列索引
        self.continuous_idx = continuous_idx
        self.binary_idx = binary_idx

        # 创建两个子模型
        self.gaussian = GaussianNB()
        self.bernoulli = BernoulliNB(alpha=1.0)

        # 保存类别信息
        self.classes = None

    def fit(self, X, y):
        # 获取所有类别
        self.classes = np.unique(y)

        # 提取连续特征和二值特征
        X_g = X[:, self.continuous_idx]
        X_b = X[:, self.binary_idx]

        # 分别学习两种分布的参数
        self.gaussian.fit(X_g, y)
        self.bernoulli.fit(X_b, y)

        return self        

    def predict_one(self, x):
        # 分离连续特征和二值特征
        x_g = x[self.continuous_idx]
        x_b = x[self.binary_idx]

        # 保存各类别得分
        scores = []

        for c in self.classes:
            # 计算对数先验概率
            prior = np.log(self.gaussian.priors[c])

            # 计算高斯对数概率密度
            log_g = self.gaussian.gaussian_log_pdf(
                x_g,
                self.gaussian.means[c],
                self.gaussian.vars[c]
            )

            # 计算伯努利对数条件概率
            log_b = self.bernoulli.bernoulli_log_prob(
                x_b,
                self.bernoulli.probs[c]
            )

            # 融合两种分布的得分
            score = (
                prior
                + np.sum(log_g)
                + np.sum(log_b)
            )

            scores.append(score)

        # 返回得分最高的类别
        return self.classes[np.argmax(scores)]

    def predict(self, X):
        # 批量预测所有样本
        return np.array([
            self.predict_one(x) for x in X
        ])    