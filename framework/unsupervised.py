import argparse
import numpy as np
import matplotlib.pyplot as plt

from pathlib import Path
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score

from framework.common import load_data, build_preprocessor


# 解析命令行参数
parser = argparse.ArgumentParser()
parser.add_argument("--data", required=True)
args = parser.parse_args()

# 创建实验结果目录
Path("results").mkdir(exist_ok=True)

# 加载数据集
X_train, X_val, X_test, y_train, y_val, y_test = load_data(
    args.data
)

# 创建数据预处理器
preprocessor = build_preprocessor(X_train)

# 仅使用训练集学习预处理参数
X_train = preprocessor.fit_transform(X_train)
X_val = preprocessor.transform(X_val)


# ==================== K-means ====================

# 创建聚类模型
kmeans = KMeans(
    n_clusters=3,
    n_init=5,
    random_state=42
)

# 训练并获取聚类标签
labels = kmeans.fit_predict(X_train)

# 对验证集进行聚类分配
val_labels = kmeans.predict(X_val)

# 输出聚类结果
print("\n===== 框架版 K-means =====")
print("聚类中心维度:", kmeans.cluster_centers_.shape)
print("聚类损失:", kmeans.inertia_)
print("迭代次数:", kmeans.n_iter_)

# 分析各个群体的流失率
for j in range(3):
    mask = labels == j

    if np.any(mask):
        print(
            f"群体{j}: "
            f"样本数量={np.sum(mask)}, "
            f"流失率={np.mean(y_train.to_numpy()[mask]):.4f}"
        )

# 搜索不同聚类数量
k_values = range(2, 11)
inertias = []
silhouettes = []

for k in k_values:

    # 创建并训练聚类模型
    model = KMeans(
        n_clusters=k,
        n_init=5,
        random_state=42
    )

    labels_k = model.fit_predict(X_train)

    # 保存簇内平方和
    inertias.append(model.inertia_)

    # 使用部分训练样本计算轮廓系数
    score = silhouette_score(
        X_train,
        labels_k,
        sample_size=2000,
        random_state=42
    )

    silhouettes.append(score)

    print(
        f"K={k}, "
        f"Inertia={model.inertia_:.4f}, "
        f"Silhouette={score:.4f}"
    )

# 绘制肘部法曲线
plt.figure(figsize=(8, 5))
plt.plot(list(k_values), inertias, marker="o")
plt.xlabel("Number of Clusters")
plt.ylabel("Inertia")
plt.title("K-means Elbow Method")
plt.grid(True)
plt.savefig("results/sklearn_kmeans_elbow.png", dpi=150)

# 绘制轮廓系数曲线
plt.figure(figsize=(8, 5))
plt.plot(list(k_values), silhouettes, marker="o")
plt.xlabel("Number of Clusters")
plt.ylabel("Silhouette Score")
plt.title("K-means Silhouette Score")
plt.grid(True)
plt.savefig("results/sklearn_silhouette.png", dpi=150)


# ==================== PCA ====================

# 创建保留全部主成分的PCA模型
pca = PCA()

# 学习主成分并转换训练数据
X_train_pca = pca.fit_transform(X_train)

# 使用相同投影矩阵转换验证集
X_val_pca = pca.transform(X_val)

# 计算累计解释方差
ratios = np.cumsum(pca.explained_variance_ratio_)

# 计算保留90%和95%方差所需维度
k90 = np.searchsorted(ratios, 0.90) + 1
k95 = np.searchsorted(ratios, 0.95) + 1

print("\n===== 框架版 PCA =====")
print("原始数据维度:", X_train.shape)
print("前10维解释方差:", ratios[9])
print("保留90%方差所需维度:", k90)
print("保留95%方差所需维度:", k95)

# 绘制累计解释方差曲线
plt.figure(figsize=(8, 5))
plt.plot(np.arange(1, len(ratios) + 1), ratios)
plt.axhline(0.90, linestyle="--", label="90%")
plt.axhline(0.95, linestyle="--", label="95%")
plt.xlabel("Number of Components")
plt.ylabel("Explained Variance")
plt.title("PCA Explained Variance")
plt.legend()
plt.grid(True)
plt.savefig("results/sklearn_pca_variance.png", dpi=150)

# 使用前两个主成分进行可视化
plt.figure(figsize=(8, 6))

for c in [0, 1]:
    mask = y_train.to_numpy() == c

    plt.scatter(
        X_train_pca[mask, 0],
        X_train_pca[mask, 1],
        s=8,
        alpha=0.4,
        label=f"Class {c}"
    )

plt.xlabel("PC1")
plt.ylabel("PC2")
plt.title("PCA Visualization")
plt.legend()
plt.savefig("results/sklearn_pca_2d.png", dpi=150)

# 显示所有实验图像
plt.show()