import numpy as np


def gini(y):
    # 空节点的不纯度设为0
    if len(y) == 0:
        return 0.0

    # 统计各类别的样本数量
    _, counts = np.unique(
        y, return_counts=True
    )

    # 计算各类别所占比例
    probs = counts / len(y)

    # 计算基尼不纯度
    return 1 - np.sum(probs ** 2)

def gini_gain(y, y_left, y_right):
    # 获取父节点和子节点的样本数量
    n = len(y)
    n_left = len(y_left)
    n_right = len(y_right)

    # 计算划分前的不纯度
    parent_gini = gini(y)

    # 计算划分后的加权不纯度
    child_gini = (
        n_left / n * gini(y_left)
        + n_right / n * gini(y_right)
    )

    # 返回基尼增益
    return parent_gini - child_gini    

def best_split(X, y):
    # 获取样本数量和特征维度
    n_samples, n_features = X.shape

    # 初始化最优划分信息
    best_gain = 0.0
    best_feature = None
    best_threshold = None

    # 遍历所有特征
    for feature in range(n_features):

        # 获取当前特征的不重复取值
        values = np.unique(X[:, feature])

        # 计算相邻特征值的中点
        thresholds = (
            values[:-1] + values[1:]
        ) / 2

        # 遍历所有候选阈值
        for threshold in thresholds:

            # 根据阈值划分左右节点
            left_mask = X[:, feature] <= threshold
            right_mask = ~left_mask

            # 获取左右节点的标签
            y_left = y[left_mask]
            y_right = y[right_mask]

            # 跳过空节点
            if len(y_left) == 0 or len(y_right) == 0:
                continue

            # 计算本次划分的基尼增益
            gain = gini_gain(y, y_left, y_right)

            # 保存更好的划分方案
            if gain > best_gain:
                best_gain = gain
                best_feature = feature
                best_threshold = threshold

    # 返回最优特征、阈值及增益
    return best_feature, best_threshold, best_gain


class TreeNode:

    def __init__(
        self,
        feature=None,
        threshold=None,
        left=None,
        right=None,
        value=None
    ):
        # 划分特征与阈值
        self.feature = feature
        self.threshold = threshold

        # 左右子节点
        self.left = left
        self.right = right

        # 叶子节点的预测类别
        self.value = value

    def is_leaf(self):
        # 判断当前节点是否为叶子节点
        return self.value is not None

class DecisionTree:

    def __init__(
        self,
        max_depth=5,
        min_samples_split=2,
        max_features=None,
        seed=42
    ):
        # 最大深度与最少划分样本数
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split

        # 每个节点参与搜索的特征数量
        self.max_features = max_features

        # 保存随机种子和随机数生成器
        self.seed = seed
        self.rng = np.random.default_rng(seed)

        # 保存根节点
        self.root = None

    def majority_vote(self, y):
        # 统计每个类别的样本数量
        counts = np.bincount(
            y.astype(int), minlength=2
        )

        # 返回数量最多的类别
        return np.argmax(counts)        

    def build_tree(self, X, y, depth=0):
        # 获取当前节点的样本数量
        n_samples = len(y)

        # 获取当前节点的类别数量
        n_classes = len(np.unique(y))

        # 判断是否满足停止条件
        if (
            depth >= self.max_depth
            or n_samples < self.min_samples_split
            or n_classes == 1
        ):
            # 创建叶子节点
            return TreeNode(
                value=self.majority_vote(y)
            )

        # 随机选择当前节点的候选特征
        features = self.sample_features(X.shape[1])

        # 仅在候选特征中搜索最优划分
        feature, threshold, gain = best_split_fast(
            X, y, features
        )

        # 无有效划分时创建叶子节点
        if feature is None or gain <= 0:
            return TreeNode(
                value=self.majority_vote(y)
            )

        # 根据最优阈值划分样本
        left_mask = X[:, feature] <= threshold
        right_mask = ~left_mask

        # 递归构建左子树
        left = self.build_tree(
            X[left_mask],
            y[left_mask],
            depth + 1
        )

        # 递归构建右子树
        right = self.build_tree(
            X[right_mask],
            y[right_mask],
            depth + 1
        )

        # 创建并返回当前内部节点
        return TreeNode(
            feature=feature,
            threshold=threshold,
            left=left,
            right=right
        )

    def fit(self, X, y):
        # 重置随机数生成器，保证实验可复现
        self.rng = np.random.default_rng(self.seed)

        # 递归构建决策树
        self.root = self.build_tree(X, y)

        return self

    def predict_one(self, x, node):
        # 如果是叶子节点，直接返回预测类别
        if node.is_leaf():
            return node.value

        # 根据特征值与阈值选择左子树
        if x[node.feature] <= node.threshold:
            return self.predict_one(x, node.left)

        # 否则进入右子树
        return self.predict_one(x, node.right)        

    def predict(self, X):
        # 从根节点开始预测每个样本
        return np.array([
            self.predict_one(x, self.root)
            for x in X
        ])        

    def sample_features(self, n_features):
        # 未限制特征数量时，使用全部特征
        if self.max_features is None:
            return np.arange(n_features)

        # 随机选择部分特征
        return self.rng.choice(
            n_features,
            size=self.max_features,
            replace=False
        )
    
def best_split_fast(X, y, feature_indices=None):
    # 获取样本数量和特征维度
    n_samples, n_features = X.shape

    # 计算父节点的基尼不纯度
    parent_gini = gini(y)

    # 初始化最优划分信息
    best_gain = 0.0
    best_feature = None
    best_threshold = None

    # 如果没有指定特征索引，则使用所有特征
    if feature_indices is None:
        feature_indices = range(n_features)

    for feature in feature_indices:

        # 根据当前特征进行排序
        indices = np.argsort(X[:, feature])
        x_sorted = X[indices, feature]
        y_sorted = y[indices]

        # 找到相邻特征值不同的位置
        valid = x_sorted[:-1] < x_sorted[1:]

        # 如果特征值全部相同，则跳过
        if not np.any(valid):
            continue

        # 计算左右节点的样本数量
        n_left = np.arange(1, n_samples)
        n_right = n_samples - n_left

        # 计算左右节点中类别1的数量
        left_ones = np.cumsum(y_sorted)[:-1]
        right_ones = np.sum(y_sorted) - left_ones

        # 计算左右节点中类别1的比例
        p_left = left_ones / n_left
        p_right = right_ones / n_right

        # 批量计算左右节点的基尼不纯度
        gini_left = 2 * p_left * (1 - p_left)
        gini_right = 2 * p_right * (1 - p_right)

        # 计算所有候选位置的加权不纯度
        child_gini = (
            n_left / n_samples * gini_left
            + n_right / n_samples * gini_right
        )

        # 计算所有候选位置的基尼增益
        gains = parent_gini - child_gini

        # 排除无法有效划分的位置
        gains[~valid] = -np.inf

        # 找到当前特征的最佳划分位置
        idx = np.argmax(gains)

        # 更新全局最优划分
        if gains[idx] > best_gain:
            best_gain = gains[idx]
            best_feature = feature

            # 取相邻特征值的中点
            best_threshold = (
                x_sorted[idx] + x_sorted[idx + 1]
            ) / 2

    return best_feature, best_threshold, best_gain    