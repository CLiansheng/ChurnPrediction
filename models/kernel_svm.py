import numpy as np
from models.kernels import rbf_kernel_matrix


class KernelSVM:

    def __init__(self, C=1.0, gamma=0.1, tol=1e-3):
        # 软间隔惩罚系数
        self.C = C

        # RBF核参数
        self.gamma = gamma

        # KKT条件判断的容差
        self.tol = tol

        # 保存训练数据
        self.X = None
        self.y = None

        # 拉格朗日乘子与偏置
        self.alpha = None
        self.b = 0.0

        # 保存核矩阵与预测误差
        self.K = None
        self.errors = None

    def initialize(self, X, y):
        # 保存训练特征
        self.X = X

        # 将标签转换为-1和1
        self.y = np.where(y == 0, -1, 1)

        # 初始化所有拉格朗日乘子
        self.alpha = np.zeros(len(X))

        # 初始化偏置
        self.b = 0.0

        # 提前计算训练集核矩阵
        self.K = rbf_kernel_matrix(
            X, X, gamma=self.gamma
        )

        # 初始化预测误差
        self.errors = -self.y.astype(float)        

    def violates_kkt(self, i):
        # 获取当前样本的alpha
        a = self.alpha[i]

        # 计算函数间隔减1
        r = self.y[i] * self.errors[i]

        # 判断是否违反KKT条件
        return (
            (r < -self.tol and a < self.C)
            or
            (r > self.tol and a > 0)
        )

    def select_j(self, i):
        # 计算样本i与其他样本的误差差值
        differences = np.abs(
            self.errors[i] - self.errors
        )

        # 排除样本自身
        differences[i] = -np.inf

        # 选择误差差异最大的样本
        return np.argmax(differences)        

    def compute_bounds(self, i, j):
        # 获取两个样本的alpha
        ai = self.alpha[i]
        aj = self.alpha[j]

        if self.y[i] != self.y[j]:
            # 标签不同，计算上下界
            L = max(0, aj - ai)
            H = min(self.C, self.C + aj - ai)
        else:
            # 标签相同，计算上下界
            L = max(0, ai + aj - self.C)
            H = min(self.C, ai + aj)

        return L, H        

    def compute_new_alphas(self, i, j):
        # 保存原来的alpha
        ai = self.alpha[i]
        aj = self.alpha[j]

        # 获取更新范围
        L, H = self.compute_bounds(i, j)

        # 判断是否存在更新空间
        if H - L < 1e-12:
            return None

        # 计算高维特征空间中的距离平方
        eta = (
            self.K[i, i]
            + self.K[j, j]
            - 2 * self.K[i, j]
        )

        # 避免除零或数值异常
        if eta <= 1e-12:
            return None

        # 计算新的alpha_j
        aj_new = aj + (
            self.y[j]
            * (self.errors[i] - self.errors[j])
            / eta
        )

        # 将alpha_j限制在合法范围内
        aj_new = np.clip(aj_new, L, H)

        # 更新幅度过小时跳过
        if abs(aj_new - aj) < 1e-8:
            return None

        # 根据等式约束计算新的alpha_i
        ai_new = ai + (
            self.y[i] * self.y[j] * (aj - aj_new)
        )

        return ai_new, aj_new        

    def compute_new_b(self, i, j, ai_new, aj_new):
        # 计算两个alpha的变化量
        delta_ai = ai_new - self.alpha[i]
        delta_aj = aj_new - self.alpha[j]

        # 根据样本i计算候选偏置
        b1 = (
            self.b - self.errors[i]
            - self.y[i] * delta_ai * self.K[i, i]
            - self.y[j] * delta_aj * self.K[i, j]
        )

        # 根据样本j计算候选偏置
        b2 = (
            self.b - self.errors[j]
            - self.y[i] * delta_ai * self.K[i, j]
            - self.y[j] * delta_aj * self.K[j, j]
        )

        # 根据KKT条件选择偏置
        if 0 < ai_new < self.C:
            return b1

        if 0 < aj_new < self.C:
            return b2

        # 两个参数均处于边界时取平均值
        return (b1 + b2) / 2    

    def take_step(self, i, j):
        # 不允许选择同一个样本
        if i == j:
            return False

        # 计算两个新的alpha
        result = self.compute_new_alphas(i, j)

        # 无法有效更新时直接退出
        if result is None:
            return False

        ai_new, aj_new = result

        # 计算新的偏置
        b_new = self.compute_new_b(
            i, j, ai_new, aj_new
        )

        # 计算参数变化量
        delta_ai = ai_new - self.alpha[i]
        delta_aj = aj_new - self.alpha[j]
        delta_b = b_new - self.b

        # 增量更新所有样本的预测误差
        self.errors += (
            self.y[i] * delta_ai * self.K[i]
            + self.y[j] * delta_aj * self.K[j]
            + delta_b
        )

        # 正式更新模型参数
        self.alpha[i] = ai_new
        self.alpha[j] = aj_new
        self.b = b_new

        # 表示本次优化成功
        return True

    def fit(self, X, y, max_sweeps=50):
        # 初始化训练状态
        self.initialize(X, y)

        # 获取训练样本数量
        n = len(X)

        # 创建随机数生成器
        rng = np.random.default_rng(42)

        for sweep in range(max_sweeps):

            # 记录本轮成功更新的次数
            changed = 0

            for i in range(n):

                # 跳过满足KKT条件的样本
                if not self.violates_kkt(i):
                    continue

                # 优先选择误差差异最大的样本
                j = self.select_j(i)

                # 尝试双变量优化
                if self.take_step(i, j):
                    changed += 1
                    continue

                # 如果更新失败，随机尝试其他样本
                for j_other in rng.permutation(n):
                    if j_other == i or j_other == j:
                        continue

                    if self.take_step(i, j_other):
                        changed += 1
                        break

            # 统计仍然违反KKT条件的样本数
            violations = sum(
                self.violates_kkt(i) for i in range(n)
            )

            print(
                f"Sweep {sweep + 1}, "
                f"Updates: {changed}, "
                f"KKT violations: {violations}"
            )

            # 所有样本满足KKT条件时结束
            if violations == 0:
                break

            # 无法继续更新时停止
            if changed == 0:
                print("无法继续有效更新")
                break

        return self

    def forward(self, X):
        # 筛选支持向量
        mask = self.alpha > 1e-8

        # 提取支持向量及其参数
        support_X = self.X[mask]
        support_y = self.y[mask]
        support_alpha = self.alpha[mask]

        # 计算待预测样本与支持向量的核矩阵
        K = rbf_kernel_matrix(
            X, support_X, gamma=self.gamma
        )

        # 计算支持向量的加权系数
        coefficients = support_alpha * support_y

        # 计算最终决策得分
        return K @ coefficients + self.b    

    def predict(self, X):
        # 计算核SVM决策得分
        scores = self.forward(X)

        # 转换为0和1分类标签
        return (scores >= 0).astype(int)        