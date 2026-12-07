import numpy as np
import pandas as pd
import argparse
import time

# 数据划分与预处理
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.base import clone

# 机器学习模型
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.ensemble import GradientBoostingClassifier
from xgboost import XGBClassifier

# 模型评价
from sklearn.metrics import accuracy_score, f1_score

# 通过命令行接收数据集路径
parser = argparse.ArgumentParser()
parser.add_argument("--data", required=True)
args = parser.parse_args()

# 读取原始数据
df = pd.read_csv(args.data)

# 删除无意义的用户ID
df = df.drop(columns=["customerID"])

# 将累计消费转换为数值类型
df["TotalCharges"] = pd.to_numeric(
    df["TotalCharges"], errors="coerce"
)

# 新入网且累计消费缺失的用户填充为0
mask = (
    df["TotalCharges"].isna()
    & (df["tenure"] == 0)
)

df.loc[mask, "TotalCharges"] = 0

# 转换真实标签
y = df["Churn"].map({"No": 0, "Yes": 1})

# 提取输入特征
X = df.drop(columns=["Churn"])

# 导入公共数据处理模块
from framework.common import load_data, build_preprocessor

# 加载并划分数据集
X_train, X_val, X_test, y_train, y_val, y_test = load_data(
    args.data
)

# 创建预处理器
preprocessor = build_preprocessor(X_train)

# 指定连续数值特征
numeric_cols = [
    "tenure",
    "MonthlyCharges",
    "TotalCharges"
]

# 指定已经是二值编码的特征
binary_cols = ["SeniorCitizen"]

# 获取类别特征
categorical_cols = [
    col for col in X.columns
    if col not in numeric_cols + binary_cols
]

# 连续特征处理流水线
numeric_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])

# 类别特征处理流水线
categorical_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore"))
])

# 合并不同类型特征的处理方式
preprocessor = ColumnTransformer(
    transformers=[
        ("numeric", numeric_pipeline, numeric_cols),
        ("categorical", categorical_pipeline, categorical_cols),
        ("binary", "passthrough", binary_cols)
    ],
    sparse_threshold=0
)

# 保存所有需要进行实验的模型
models = {
    "Logistic Regression": LogisticRegression(
        max_iter=1000
    ),

    "KNN": KNeighborsClassifier(
        n_neighbors=21
    ),

    "Gaussian NB": GaussianNB(),

    "Linear SVM": SVC(
        kernel="linear",
        C=1.0
    ),

    "RBF SVM": SVC(
        kernel="rbf",
        C=1.0,
        gamma=0.1
    ),

    "Decision Tree": DecisionTreeClassifier(
        max_depth=4,
        random_state=42
    ),

    "Random Forest": RandomForestClassifier(
        n_estimators=51,
        max_depth=10,
        random_state=42,
        n_jobs=-1
    ),

    "GBDT": GradientBoostingClassifier(
        n_estimators=50,
        max_depth=2,
        learning_rate=0.1,
        random_state=42
    ),

    "XGBoost": XGBClassifier(
        n_estimators=100,
        max_depth=3,
        learning_rate=0.1,
        reg_lambda=1.0,
        eval_metric="logloss",
        random_state=42
    )
}
# 保存实验结果
results = []

# 保存训练完成的模型
trained_models = {}

for name, model in models.items():

    # 将预处理与分类模型封装在一起
    pipeline = Pipeline([
        ("preprocessor", clone(preprocessor)),
        ("model", model)
    ])

    # 记录训练开始时间
    start = time.perf_counter()

    # 自动完成数据预处理与模型训练
    pipeline.fit(X_train, y_train)

    # 计算训练耗时
    elapsed = time.perf_counter() - start

    # 预测训练集和验证集
    train_pred = pipeline.predict(X_train)
    val_pred = pipeline.predict(X_val)

    # 计算评价指标
    train_acc = accuracy_score(y_train, train_pred)
    val_acc = accuracy_score(y_val, val_pred)
    f1 = f1_score(y_val, val_pred, zero_division=0)

    # 保存模型
    trained_models[name] = pipeline

    # 保存实验指标
    results.append({
        "Model": name,
        "Train Accuracy": train_acc,
        "Val Accuracy": val_acc,
        "F1": f1,
        "Time": elapsed
    })

    print(
        f"{name}: "
        f"Accuracy={val_acc:.4f}, "
        f"F1={f1:.4f}, "
        f"Time={elapsed:.4f}s"
    )

# 转换为DataFrame并按照准确率排序
results_df = pd.DataFrame(results)

results_df = results_df.sort_values(
    by="Val Accuracy",
    ascending=False
)

# 输出完整实验结果
print("\n===== 框架版模型对比 =====")
print(results_df.to_string(index=False))