import numpy as np


class KMeans:

    def __init__(
        self,
        k=3,
        max_iter=300,
        tol=1e-4,
        n_init=5,
        seed=42
    ):
        # 聚类数量
        self.k = k

        # 最大迭代次数与收敛容差
        self.max_iter = max_iter
        self.tol = tol

        # 独立初始化次数
        self.n_init = n_init

        # 随机种子
        self.seed = seed

        # 保存最佳聚类结果
        self.centers = None
        self.labels = None
        self.inertia = None

        # 保存损失变化
        self.loss_history = []

    def compute_distances(self, X, centers):
        # 计算样本模长平方
        X_norm = np.sum(
            X ** 2, axis=1, keepdims=True
        )

        # 计算中心模长平方
        C_norm = np.sum(
            centers ** 2, axis=1
        )

        # 向量化计算欧氏距离平方
        distances = (
            X_norm + C_norm
            - 2 * (X @ centers.T)
        )

        # 消除浮点误差产生的负数
        return np.maximum(distances, 0)

    def initialize_centers(self, X, rng):
        # 获取样本数量和特征数量
        n_samples, n_features = X.shape

        # 创建聚类中心矩阵
        centers = np.zeros(
            (self.k, n_features)
        )

        # 随机选择第一个中心
        idx = rng.integers(n_samples)
        centers[0] = X[idx]

        # 使用K-means++选择剩余中心
        for j in range(1, self.k):

            # 计算样本与已有中心的距离平方
            distances = self.compute_distances(
                X, centers[:j]
            )

            # 获取与最近中心的距离平方
            min_distances = np.min(
                distances, axis=1
            )

            total = np.sum(min_distances)

            # 防止所有距离均为0
            if total <= 1e-12:
                idx = rng.integers(n_samples)
            else:
                # 将距离转换为抽样概率
                probs = min_distances / total

                # 根据概率选择下一个中心
                idx = rng.choice(
                    n_samples, p=probs
                )

            centers[j] = X[idx]

        return centers

    def assign_clusters(self, X, centers):
        # 计算样本与所有中心的距离平方
        distances = self.compute_distances(
            X, centers
        )

        # 选择距离最近的聚类中心
        labels = np.argmin(
            distances, axis=1
        )

        return labels

    def update_centers(self, X, labels, rng):
        # 创建新的聚类中心矩阵
        centers = np.zeros(
            (self.k, X.shape[1])
        )

        for j in range(self.k):

            # 提取属于当前群体的样本
            X_cluster = X[labels == j]

            if len(X_cluster) > 0:
                # 计算群体均值
                centers[j] = np.mean(
                    X_cluster, axis=0
                )
            else:
                # 空簇时随机重新选择中心
                centers[j] = X[
                    rng.integers(len(X))
                ]

        return centers

    def compute_loss(self, X, centers, labels):
        # 获取每个样本所属的中心
        assigned_centers = centers[labels]

        # 计算簇内距离平方和
        return np.sum(
            (X - assigned_centers) ** 2
        )

    def fit(self, X):
        # 转换为浮点数组，避免整数运算溢出
        X = np.asarray(X, dtype=float)

        # 检查聚类数量是否合法
        if not 1 <= self.k <= len(X):
            raise ValueError("聚类数量不合法")

        if self.n_init < 1 or self.max_iter < 1:
            raise ValueError("迭代次数和初始化次数必须为正")

        # 初始化随机数生成器
        rng = np.random.default_rng(self.seed)

        # 记录最佳损失
        best_loss = np.inf

        # 进行多次独立初始化
        for trial in range(self.n_init):

            # 初始化聚类中心
            centers = self.initialize_centers(
                X, rng
            )

            history = []

            for iteration in range(self.max_iter):

                # 根据距离分配样本
                labels = self.assign_clusters(
                    X, centers
                )

                # 重新计算聚类中心
                new_centers = self.update_centers(
                    X, labels, rng
                )

                # 计算聚类中心的变化幅度
                shift = np.linalg.norm(
                    new_centers - centers
                )

                # 更新聚类中心
                centers = new_centers

                # 使用新中心重新分配样本
                labels = self.assign_clusters(
                    X, centers
                )

                # 计算当前聚类损失
                loss = self.compute_loss(
                    X, centers, labels
                )

                history.append(loss)

                # 中心变化足够小时停止
                if shift < self.tol:
                    break

            # 保存损失最低的聚类结果
            if loss < best_loss:
                best_loss = loss
                self.centers = centers.copy()
                self.labels = labels.copy()
                self.inertia = loss
                self.loss_history = history.copy()

        return self

    def predict(self, X):
        # 根据训练好的中心分配新样本
        return self.assign_clusters(
            X, self.centers
        )