import numpy as np
from models.decision_tree import TreeNode


def sse(y):
    # 计算平方误差和
    if len(y) == 0:
        return 0.0

    return np.sum((y - np.mean(y)) ** 2)


def sse_gain(y, y_left, y_right):
    # 计算划分带来的误差下降量
    return sse(y) - sse(y_left) - sse(y_right)


def best_split_regression(X, y, min_samples_leaf=1):
    # 获取样本数量与特征数量
    n_samples, n_features = X.shape

    # 计算父节点SSE
    parent_sse = sse(y)

    # 初始化最优划分结果
    best_feature = None
    best_threshold = None
    best_gain = 0.0

    if n_samples < 2 * min_samples_leaf:
        return best_feature, best_threshold, best_gain

    for feature in range(n_features):

        # 按当前特征排序
        indices = np.argsort(X[:, feature])
        x_sorted = X[indices, feature]
        y_sorted = y[indices]

        # 计算左右节点的样本数量
        n_left = np.arange(1, n_samples)
        n_right = n_samples - n_left

        # 排除相同特征值及样本过少的划分
        valid = (
            (x_sorted[:-1] < x_sorted[1:])
            & (n_left >= min_samples_leaf)
            & (n_right >= min_samples_leaf)
        )

        if not np.any(valid):
            continue

        # 计算目标值累计和
        left_sum = np.cumsum(y_sorted)[:-1]
        right_sum = np.sum(y_sorted) - left_sum

        # 计算目标值累计平方和
        left_sq_sum = np.cumsum(y_sorted ** 2)[:-1]
        right_sq_sum = np.sum(y_sorted ** 2) - left_sq_sum

        # 批量计算左右节点的SSE
        left_sse = left_sq_sum - left_sum ** 2 / n_left
        right_sse = right_sq_sum - right_sum ** 2 / n_right

        # 消除浮点误差导致的负数
        left_sse = np.maximum(left_sse, 0)
        right_sse = np.maximum(right_sse, 0)

        # 计算所有候选位置的划分增益
        gains = parent_sse - left_sse - right_sse

        # 排除无效划分
        gains[~valid] = -np.inf

        # 寻找当前特征的最佳划分
        idx = np.argmax(gains)

        # 更新全局最优划分
        if gains[idx] > best_gain:
            best_gain = gains[idx]
            best_feature = feature

            best_threshold = (
                x_sorted[idx] + x_sorted[idx + 1]
            ) / 2

    return best_feature, best_threshold, best_gain


class RegressionTree:

    def __init__(
        self,
        max_depth=3,
        min_samples_split=2,
        min_samples_leaf=1
    ):
        # 控制回归树复杂度
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.min_samples_leaf = min_samples_leaf

        # 保存根节点
        self.root = None

    def build_tree(self, X, y, depth=0):
        # 判断是否满足停止条件
        if (
            depth >= self.max_depth
            or len(y) < self.min_samples_split
            or sse(y) <= 1e-12
        ):
            # 叶子节点输出目标值均值
            return TreeNode(value=np.mean(y))

        # 寻找最优划分
        feature, threshold, gain = best_split_regression(
            X, y, self.min_samples_leaf
        )

        # 无有效划分时生成叶子节点
        if feature is None or gain <= 1e-12:
            return TreeNode(value=np.mean(y))

        # 划分左右节点
        left_mask = X[:, feature] <= threshold
        right_mask = ~left_mask

        # 递归构建左右子树
        left = self.build_tree(
            X[left_mask], y[left_mask], depth + 1
        )

        right = self.build_tree(
            X[right_mask], y[right_mask], depth + 1
        )

        # 返回内部节点
        return TreeNode(
            feature=feature,
            threshold=threshold,
            left=left,
            right=right
        )

    def fit(self, X, y):
        # 从根节点开始建树
        self.root = self.build_tree(X, y)

        return self

    def predict_one(self, x, node):
        # 到达叶子节点时返回连续数值
        if node.is_leaf():
            return node.value

        # 根据阈值选择预测路径
        if x[node.feature] <= node.threshold:
            return self.predict_one(x, node.left)

        return self.predict_one(x, node.right)

    def predict(self, X):
        # 批量预测
        return np.array([
            self.predict_one(x, self.root)
            for x in X
        ])

    def update_leaf_values(self, X, residuals, hessians):
        # 根据二分类损失重新计算叶子节点输出
        def update(node, X_sub, r_sub, h_sub):

            if node.is_leaf():
                # 使用牛顿近似计算叶子节点最优输出
                node.value = (
                    np.sum(r_sub)
                    / max(np.sum(h_sub), 1e-12)
                )
                return

            # 按照已建立的树结构划分数据
            mask = X_sub[:, node.feature] <= node.threshold

            # 递归更新左侧叶子节点
            update(
                node.left,
                X_sub[mask],
                r_sub[mask],
                h_sub[mask]
            )

            # 递归更新右侧叶子节点
            update(
                node.right,
                X_sub[~mask],
                r_sub[~mask],
                h_sub[~mask]
            )

        update(self.root, X, residuals, hessians)