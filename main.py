import pandas as pd
import matplotlib.pyplot as plt
# 导入NumPy数值计算库
import numpy as np
# 导入手搓逻辑回归模型
from models.linear import LogisticRegression
# 导入准确率评价函数
from metrics import accuracy_score
from data_utils import (
    clean_data,
    split_features_labels,
    split_dataset
)
# 导入独热编码函数
from data_utils import fit_onehot, transform_onehot
# 导入标准化函数
from data_utils import fit_scaler, transform_scaler
# 导入手搓线性回归模型
from models.linear import LinearRegression
# 导入手搓KNN模型
from models.knn import KNN
# 导入高斯朴素贝叶斯模型
from models.naive_bayes import GaussianNB
# 导入伯努利朴素贝叶斯
from models.naive_bayes import BernoulliNB
# 导入混合朴素贝叶斯模型
from models.naive_bayes import MixedNB
# 导入手搓SVM模型
from models.svm import SVM
# 导入三种核函数
from models.kernels import (
    linear_kernel,
    polynomial_kernel,
    rbf_kernel
)
# 导入核矩阵函数
from models.kernels import (
    linear_kernel_matrix,
    polynomial_kernel_matrix,
    rbf_kernel_matrix
)
from models.kernel_svm import KernelSVM
from models.decision_tree import gini
# 导入最优划分函数
from models.decision_tree import best_split
# 导入手搓决策树
from models.decision_tree import DecisionTree
# 导入计时模块
import time
# 导入两个划分函数
from models.decision_tree import (
    best_split, best_split_fast
)
# 导入Bootstrap采样函数
from models.random_forest import bootstrap_sample
# 导入手搓随机森林模型
from models.random_forest import RandomForest
# 导入回归树划分函数
from models.regression_tree import sse, sse_gain
import numpy as np
import matplotlib.pyplot as plt

# 导入手搓GBDT模型
from models.gbdt import GBDTClassifier

# 导入准确率评价函数
from metrics import accuracy_score
# 导入手搓K-means
from models.kmeans import KMeans
# 导入手搓PCA模型
from models.pca import PCA
df = pd.read_csv("data/churn.csv")
df = clean_data(df)

X, y = split_features_labels(df)

X_train, X_val, X_test, y_train, y_val, y_test = \
    split_dataset(X, y)
# 仅使用训练集学习编码规则
categories = fit_onehot(X_train)

# 使用统一规则转换三个数据集
X_train = transform_onehot(X_train, categories)
X_val = transform_onehot(X_val, categories)
X_test = transform_onehot(X_test, categories)


# 仅使用训练集计算标准化参数
stats = fit_scaler(X_train)

# 对三个数据集使用相同的参数
X_train = transform_scaler(X_train, stats)
X_val = transform_scaler(X_val, stats)
X_test = transform_scaler(X_test, stats)

# 保存特征名称，方便后续分析
feature_names = X_train.columns.tolist()

# 将特征转换为浮点型NumPy矩阵
X_train = X_train.to_numpy(dtype=float)
X_val = X_val.to_numpy(dtype=float)
X_test = X_test.to_numpy(dtype=float)

# 将标签转换为浮点型数组
y_train = y_train.astype(float)
y_val = y_val.astype(float)
y_test = y_test.astype(float)

# # 创建线性回归模型
# model = LinearRegression(lr=0.01, epochs=1000)

# # 使用训练集训练模型
# model.fit(X_train, y_train)

# # 使用验证集进行预测
# y_pred = model.predict(X_val)

# # 计算验证集MSE损失
# val_loss = model.compute_loss(y_pred, y_val)

# # 获取训练集分类结果
# train_pred = model.predict_class(X_train)

# # 获取验证集分类结果
# val_pred = model.predict_class(X_val)

# # 计算分类准确率
# train_acc = accuracy_score(y_train, train_pred)
# val_acc = accuracy_score(y_val, val_pred)

# # 输出评价结果
# print("===== 线性回归实验结果 =====")
# print(f"训练集准确率: {train_acc:.4f}")
# print(f"验证集准确率: {val_acc:.4f}")

# # 计算验证集全部预测为不流失的准确率
# baseline_acc = (y_val == 0).mean()
# print(f"Baseline准确率: {baseline_acc:.4f}")

# # 创建画布
# plt.figure(figsize=(8, 5))

# # 绘制训练损失曲线
# plt.plot(model.loss_history, label="Train Loss")

# # 设置坐标轴名称
# plt.xlabel("Epoch")
# plt.ylabel("MSE Loss")

# # 设置标题
# plt.title("Linear Regression Training Loss")

# # 显示图例和网格
# plt.legend()
# plt.grid(True)

# # 保存损失曲线
# plt.savefig("linear_loss.png", dpi=150)
# # 创建逻辑回归模型
# logistic_model = LogisticRegression(
#     lr=0.01,
#     epochs=1000
# )

# # 使用训练集训练模型
# logistic_model.fit(X_train, y_train)

# # 获取验证集预测概率
# val_proba = logistic_model.predict_proba(X_val)

# # 计算验证集BCE损失
# val_bce = logistic_model.compute_loss(val_proba, y_val)

# # 获取训练集与验证集分类结果
# train_pred = logistic_model.predict(X_train)
# val_pred = logistic_model.predict(X_val)

# # 计算准确率
# train_acc = accuracy_score(y_train, train_pred)
# val_acc = accuracy_score(y_val, val_pred)

# # 输出实验结果
# print("\n===== 逻辑回归实验结果 =====")
# print(f"训练集准确率: {train_acc:.4f}")
# print(f"验证集准确率: {val_acc:.4f}")
# print(f"验证集BCE: {val_bce:.6f}")

# # 查看前10个样本的预测概率与标签
# print("预测概率:", val_proba[:10])
# print("预测类别:", val_pred[:10])
# print("真实标签:", y_val[:10])
# # 创建逻辑回归损失曲线画布
# plt.figure(figsize=(8, 5))

# # 绘制训练损失
# plt.plot(
#     logistic_model.loss_history,
#     label="Train Loss"
# )

# # 设置坐标轴与标题
# plt.xlabel("Epoch")
# plt.ylabel("BCE Loss")
# plt.title("Logistic Regression Training Loss")

# # 显示图例与网格
# plt.legend()
# plt.grid(True)

# # 保存损失曲线
# plt.savefig("logistic_loss.png", dpi=150)

# # 设置候选K值
# k_values = [1, 3, 5, 7, 9, 11, 15, 21]

# # 保存最优K值和准确率
# best_k = None
# best_acc = -1.0

# for k in k_values:
#     # 创建并训练模型
#     knn = KNN(k=k)
#     knn.fit(X_train, y_train)

#     # 预测验证集并计算准确率
#     pred = knn.predict(X_val)
#     acc = accuracy_score(y_val, pred)

#     # 更新最优实验结果
#     if acc > best_acc:
#         best_acc = acc
#         best_k = k

#     print(f"K={k}, Accuracy={acc:.4f}")

# # 输出最优超参数
# print("\n===== KNN实验结果 =====")
# print(f"最佳K值: {best_k}")
# print(f"最佳准确率: {best_acc:.4f}")

# # 对比两种投票方式
# for weights in ["uniform", "distance"]:

#     # 使用目前最佳K值
#     knn = KNN(k=21, weights=weights)

#     # 保存训练集数据
#     knn.fit(X_train, y_train)

#     # 预测验证集
#     pred = knn.predict(X_val)

#     # 计算验证集准确率
#     acc = accuracy_score(y_val, pred)

#     # 输出实验结果
#     print("\n===== KNN投票方式对比 =====")
#     print(f"投票方式: {weights}")
#     print(f"验证集准确率: {acc:.4f}")
#     print(f"weights={weights}, Accuracy={acc:.4f}")

# # 创建朴素贝叶斯模型
# nb_model = GaussianNB()

# # 学习类别先验概率
# nb_model.fit(X_train, y_train)

# # 预测验证集的类别
# nb_pred = nb_model.predict(X_val)

# # 计算验证集准确率
# nb_acc = accuracy_score(y_val, nb_pred)

# # 输出实验结果
# print("\n===== 朴素贝叶斯实验结果 =====")
# print(f"验证集准确率: {nb_acc:.4f}")
# print("预测类别:", nb_pred[:10])
# print("真实标签:", y_val[:10])

# # 指定连续数值特征
# continuous_cols = [
#     "tenure", "MonthlyCharges", "TotalCharges"
# ]

# # 获取连续特征的列索引
# continuous_idx = [
#     i for i, name in enumerate(feature_names)
#     if name in continuous_cols
# ]

# # 获取二值特征的列索引
# binary_idx = [
#     i for i, name in enumerate(feature_names)
#     if name not in continuous_cols
# ]

# # 提取训练集和验证集的二值特征
# X_train_binary = X_train[:, binary_idx]
# X_val_binary = X_val[:, binary_idx]

# # 创建并训练伯努利贝叶斯模型
# bnb_model = BernoulliNB(alpha=1.0)
# bnb_model.fit(X_train_binary, y_train)

# # 查看特征维度与条件概率
# print("二值特征维度:", X_train_binary.shape)
# print("类别0条件概率:", bnb_model.probs[0][:10])
# print("类别1条件概率:", bnb_model.probs[1][:10])
# # 预测验证集的类别
# bnb_pred = bnb_model.predict(X_val_binary)

# # 计算验证集准确率
# bnb_acc = accuracy_score(y_val, bnb_pred)

# # 输出实验结果
# print("\n===== 伯努利贝叶斯实验结果 =====")
# print(f"验证集准确率: {bnb_acc:.4f}")
# # 创建混合朴素贝叶斯模型
# mixed_model = MixedNB(
#     continuous_idx,
#     binary_idx
# )

# # 使用完整的45维特征训练
# mixed_model.fit(X_train, y_train)

# # 预测验证集
# mixed_pred = mixed_model.predict(X_val)

# # 计算验证集准确率
# mixed_acc = accuracy_score(y_val, mixed_pred)

# # 输出实验结果
# print("\n===== 混合贝叶斯实验结果 =====")
# print(f"验证集准确率: {mixed_acc:.4f}")

# 创建线性SVM模型
# svm_model = SVM(
#     lr=0.01,
#     epochs=1000,
#     C=1.0
# )

# # 设置候选正则化参数
# C_values = [1, 5, 10, 20, 50]

# for C in C_values:
#     # 随C增大适当降低学习率
#     svm = SVM(
#         lr=0.01 / C,
#         epochs=2000,
#         C=C
#     )

#     # 训练模型
#     svm.fit(X_train, y_train)

#     # 预测验证集
#     pred = svm.predict(X_val)

#     # 计算验证集准确率
#     acc = accuracy_score(y_val, pred)

#     # 统计预测为流失的用户数量
#     positive_count = np.sum(pred == 1)

#     # 输出实验结果
#     print(
#         f"\n===== SVM实验结果 =====\n"
#         f"C={C}, Accuracy={acc:.4f}, "
#         f"预测流失人数={positive_count}"
#     )

# # 创建RBF核SVM模型
# ksvm = KernelSVM(
#     C=1.0,
#     gamma=0.1,
#     tol=1e-3
# )

# # 使用训练集进行训练
# ksvm.fit(X_train, y_train, max_sweeps=50)

# # 获取训练集与验证集预测结果
# ksvm_train_pred = ksvm.predict(X_train)
# ksvm_val_pred = ksvm.predict(X_val)

# # 计算分类准确率
# ksvm_train_acc = accuracy_score(
#     y_train, ksvm_train_pred
# )

# ksvm_val_acc = accuracy_score(
#     y_val, ksvm_val_pred
# )

# # 统计支持向量数量
# support_count = np.sum(ksvm.alpha > 1e-8)

# # 输出实验结果
# print("\n===== 核SVM实验结果 =====")
# print(f"训练集准确率: {ksvm_train_acc:.4f}")
# print(f"验证集准确率: {ksvm_val_acc:.4f}")
# print("支持向量数量:", support_count)

# # 检查等式约束
# print("等式约束:", np.sum(ksvm.alpha * ksvm.y))
# # 显示图像
# plt.show()
# 创建最大深度为3的决策树
# tree_model = DecisionTree(max_depth=3)

# # 训练决策树
# tree_model.fit(X_train, y_train)

# # 获取根节点
# root = tree_model.root

# # 查看根节点划分条件
# print("根节点特征:", feature_names[root.feature])
# print("根节点阈值:", root.threshold)

# # 查看左右子节点是否为叶子节点
# print("左节点是否为叶子:", root.left.is_leaf())
# print("右节点是否为叶子:", root.right.is_leaf())
# # 设置候选最大深度
# depth_values = [1, 2, 3, 4, 5]

# for depth in depth_values:
#     # 创建不同深度的决策树
#     tree = DecisionTree(max_depth=depth)

#     # 训练模型
#     tree.fit(X_train, y_train)

#     # 计算训练集准确率
#     train_acc = accuracy_score(
#         y_train, tree.predict(X_train)
#     )

#     # 计算验证集准确率
#     val_acc = accuracy_score(
#         y_val, tree.predict(X_val)
#     )

#     # 输出不同深度的实验结果
#     print(
#         f"Depth={depth}, "
#         f"Train Acc={train_acc:.4f}, "
#         f"Val Acc={val_acc:.4f}"
#     )

# # 测试原始版本
# start = time.perf_counter()
# result1 = best_split(X_train, y_train)
# time1 = time.perf_counter() - start

# # 测试优化版本
# start = time.perf_counter()
# result2 = best_split_fast(X_train, y_train)
# time2 = time.perf_counter() - start

# # 输出两个版本的计算结果
# print("原始版本:", result1)
# print("优化版本:", result2)

# # 输出运行耗时
# print(f"原始耗时: {time1:.6f}秒")
# print(f"优化耗时: {time2:.6f}秒")

# # 计算加速倍数
# print(f"加速倍数: {time1 / time2:.2f}倍")

# # 创建随机森林
# rf_model = RandomForest(
#     n_estimators=21,
#     max_depth=5,
#     min_samples_split=2
# )

# # 训练随机森林
# rf_model.fit(X_train, y_train)

# # 获取训练集与验证集预测结果
# rf_train_pred = rf_model.predict(X_train)
# rf_val_pred = rf_model.predict(X_val)

# # 计算分类准确率
# rf_train_acc = accuracy_score(y_train, rf_train_pred)
# rf_val_acc = accuracy_score(y_val, rf_val_pred)

# # 输出实验结果
# print("\n===== 随机森林实验结果 =====")
# print(f"训练集准确率: {rf_train_acc:.4f}")
# print(f"验证集准确率: {rf_val_acc:.4f}")
# # 计算随机森林袋外准确率
# oob_acc = rf_model.oob_score(X_train, y_train)

# print(f"OOB准确率: {oob_acc:.4f}")

# # 设置候选超参数
# n_values = [21, 51, 101]
# depth_values = [5, 8, 10]

# # 记录最优实验结果
# best_acc = -1.0
# best_params = None

# for n in n_values:
#     for depth in depth_values:

#         # 创建随机森林模型
#         rf = RandomForest(
#             n_estimators=n,
#             max_depth=depth
#         )

#         # 训练模型
#         rf.fit(X_train, y_train)

#         # 计算验证集准确率
#         pred = rf.predict(X_val)
#         acc = accuracy_score(y_val, pred)

#         # 计算袋外准确率
#         oob_acc = rf.oob_score(X_train, y_train)

#         # 保存最优超参数
#         if acc > best_acc:
#             best_acc = acc
#             best_params = (n, depth)

#         # 输出实验结果
#         print(
#             f"Trees={n}, Depth={depth}, "
#             f"Val={acc:.4f}, OOB={oob_acc:.4f}"
#         )

# # 输出最佳实验结果
# print("最佳参数:", best_params)
# print("最佳准确率:", best_acc)

# # 构造测试数据
# y_demo = np.array([-0.4, -0.2, 0.2, 0.4])

# # 划分左右节点
# y_left = y_demo[:2]
# y_right = y_demo[2:]

# # 输出平方误差和与划分增益
# print("父节点SSE:", sse(y_demo))
# print("左节点SSE:", sse(y_left))
# print("右节点SSE:", sse(y_right))
# print("划分增益:", sse_gain(y_demo, y_left, y_right))
# # 创建GBDT分类模型
# gbdt_model = GBDTClassifier(
#     n_estimators=100,
#     lr=0.1,
#     max_depth=3,
#     min_samples_leaf=10
# )

# # 使用训练集训练模型
# gbdt_model.fit(X_train, y_train)

# # 获取训练集与验证集预测结果
# gbdt_train_pred = gbdt_model.predict(X_train)
# gbdt_val_pred = gbdt_model.predict(X_val)

# # 获取验证集预测概率
# gbdt_val_proba = gbdt_model.predict_proba(X_val)

# # 计算分类准确率
# gbdt_train_acc = accuracy_score(
#     y_train, gbdt_train_pred
# )

# gbdt_val_acc = accuracy_score(
#     y_val, gbdt_val_pred
# )

# # 计算验证集BCE损失
# gbdt_val_loss = gbdt_model.compute_loss(
#     gbdt_model.forward(X_val), y_val
# )

# # 输出实验结果
# print("\n===== GBDT实验结果 =====")
# print(f"初始Logit: {gbdt_model.F0:.6f}")
# print(f"训练集准确率: {gbdt_train_acc:.4f}")
# print(f"验证集准确率: {gbdt_val_acc:.4f}")
# print(f"验证集BCE: {gbdt_val_loss:.6f}")
# print("预测概率:", gbdt_val_proba[:10])
# print("预测类别:", gbdt_val_pred[:10])
# print("真实标签:", y_val[:10])

# # 设置候选超参数
# depth_values = [2, 3, 5]
# n_values = [50, 100, 200]

# # 保存最优实验结果
# best_acc = -1.0
# best_params = None

# for depth in depth_values:
#     for n in n_values:

#         # 创建不同参数的GBDT模型
#         model = GBDTClassifier(
#             n_estimators=n,
#             lr=0.1,
#             max_depth=depth,
#             min_samples_leaf=10
#         )

#         # 训练模型
#         model.fit(X_train, y_train)

#         # 计算验证集准确率
#         pred = model.predict(X_val)
#         acc = accuracy_score(y_val, pred)

#         # 更新最优参数
#         if acc > best_acc:
#             best_acc = acc
#             best_params = (n, depth)

#         # 输出当前实验结果
#         print(
#             f"Trees={n}, Depth={depth}, "
#             f"Accuracy={acc:.4f}"
#         )

# # 输出最佳实验结果
# print("最佳参数:", best_params)
# print("最佳准确率:", best_acc)
# 创建K-means模型
# kmeans_model = KMeans(
#     k=3,
#     max_iter=300,
#     n_init=5,
#     seed=42
# )

# # 仅使用训练集特征进行聚类
# kmeans_model.fit(X_train)

# # 获取训练集聚类结果
# cluster_labels = kmeans_model.labels

# # 对验证集进行聚类分配
# val_clusters = kmeans_model.predict(X_val)

# # 输出实验结果
# print("\n===== K-means实验结果 =====")
# print("聚类中心维度:", kmeans_model.centers.shape)
# print("聚类损失:", kmeans_model.inertia)
# print("迭代次数:", len(kmeans_model.loss_history))
# print("训练集聚类数量:", np.bincount(
#     cluster_labels, minlength=3
# ))

# # 分析不同群体的真实流失率
# for j in range(3):

#     # 筛选属于当前群体的样本
#     mask = cluster_labels == j

#     # 获取群体样本数量
#     count = np.sum(mask)

#     # 跳过空群体
#     if count == 0:
#         continue

#     # 计算群体真实流失比例
#     churn_rate = np.mean(y_train[mask])

#     print(
#         f"群体{j}: "
#         f"样本数量={count}, "
#         f"流失率={churn_rate:.4f}"
#     )

# # 绘制聚类损失曲线
# plt.figure(figsize=(8, 5))

# plt.plot(
#     kmeans_model.loss_history,
#     label="WCSS"
# )

# plt.xlabel("Iteration")
# plt.ylabel("Inertia")
# plt.title("K-means Training Loss")
# plt.legend()
# plt.grid(True)

# plt.savefig("kmeans_loss.png", dpi=150)
# # 设置候选聚类数量
# k_values = range(1, 11)

# # 保存不同K值对应的损失
# inertias = []

# for k in k_values:

#     # 创建聚类模型
#     model = KMeans(
#         k=k,
#         n_init=5,
#         seed=42
#     )

#     # 使用训练集进行聚类
#     model.fit(X_train)

#     # 保存聚类损失
#     inertias.append(model.inertia)

#     print(
#         f"K={k}, "
#         f"Inertia={model.inertia:.4f}"
#     )

# # 绘制肘部法曲线
# plt.figure(figsize=(8, 5))

# plt.plot(
#     list(k_values),
#     inertias,
#     marker="o"
# )

# plt.xlabel("Number of Clusters")
# plt.ylabel("Inertia")
# plt.title("K-means Elbow Method")
# plt.grid(True)

# plt.savefig("kmeans_elbow.png", dpi=150)

# # 统一显示所有图像
# plt.show()
# 创建PCA模型，将45维降为10维
pca_model = PCA(n_components=10)

# 学习训练集主成分并降维
X_train_pca = pca_model.fit_transform(X_train)

# 使用相同的主成分转换验证集
X_val_pca = pca_model.transform(X_val)

# 获取累计解释方差
ratios = pca_model.cumulative_variance_ratio

# 输出实验结果
print("\n===== PCA实验结果 =====")
print("原始训练集:", X_train.shape)
print("降维训练集:", X_train_pca.shape)
print("降维验证集:", X_val_pca.shape)
print("协方差矩阵:", pca_model.cov.shape)
print("投影矩阵:", pca_model.components.shape)

# 输出前10个主成分的解释方差
print(
    "前10个主成分解释方差:",
    pca_model.explained_variance_ratio[:10]
)

# 输出10维特征的累计解释方差
print("累计解释方差:", ratios[9])

# 计算保留90%和95%方差所需维度
k90 = min(len(ratios), np.searchsorted(ratios, 0.90) + 1)
k95 = min(len(ratios), np.searchsorted(ratios, 0.95) + 1)

print("保留90%方差所需维度:", k90)
print("保留95%方差所需维度:", k95)

# 将低维数据恢复到原始空间
X_reconstructed = pca_model.inverse_transform(
    X_train_pca
)

# 计算重建误差
mse = np.mean(
    (X_train - X_reconstructed) ** 2
)

print("重建MSE:", mse)
# 创建解释方差曲线
plt.figure(figsize=(8, 5))

# 绘制累计解释方差
plt.plot(
    np.arange(1, len(ratios) + 1),
    ratios,
    marker="o"
)

# 标记90%与95%的方差阈值
plt.axhline(
    y=0.90, linestyle="--", label="90%"
)

plt.axhline(
    y=0.95, linestyle="--", label="95%"
)

plt.xlabel("Number of Components")
plt.ylabel("Cumulative Explained Variance")
plt.title("PCA Explained Variance")
plt.legend()
plt.grid(True)

# 保存实验图像
plt.savefig("pca_variance.png", dpi=150)