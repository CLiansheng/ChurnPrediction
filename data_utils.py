import numpy as np
import pandas as pd


def clean_data(df):
    df = df.copy()

    # 删除无关特征
    df = df.drop(columns=["customerID"])

    # 转换数据类型
    df["TotalCharges"] = pd.to_numeric(
        df["TotalCharges"], errors="coerce"
    )

    # 填充缺失值
    df["TotalCharges"] = df["TotalCharges"].fillna(0)

    # 标签编码
    df["Churn"] = df["Churn"].map({
        "Yes": 1,
        "No": 0
    })

    return df

def split_features_labels(df):
    X = df.drop(columns=["Churn"])
    y = df["Churn"].to_numpy()

    return X, y

def split_dataset(X, y, seed=42):
    n = len(X)

    rng = np.random.default_rng(seed)
    indices = rng.permutation(n)

    train_end = int(n * 0.7)
    val_end = int(n * 0.85)

    train_idx = indices[:train_end]
    val_idx = indices[train_end:val_end]
    test_idx = indices[val_end:]

    X_train = X.iloc[train_idx]
    X_val = X.iloc[val_idx]
    X_test = X.iloc[test_idx]

    y_train = y[train_idx]
    y_val = y[val_idx]
    y_test = y[test_idx]

    return X_train, X_val, X_test, y_train, y_val, y_test

def fit_onehot(X):
    # 筛选非数值类型的特征
    categorical_cols = X.select_dtypes(
        exclude=[np.number]
    ).columns

    # 保存每个特征的类别集合
    categories = {}

    for col in categorical_cols:
        # 获取不重复的类别并排序
        categories[col] = sorted(X[col].unique())

    return categories

def transform_onehot(X, categories):
    # 保留原来的数值特征
    result = X.drop(
        columns=list(categories.keys())
    ).copy()

    # 遍历每个类别特征
    for col, values in categories.items():

        # 遍历该特征的所有类别
        for value in values:

            # 生成新的特征名称
            new_col = f"{col}_{value}"

            # 比较类别并转换为0和1
            result[new_col] = (
                X[col] == value
            ).astype(int)

    return result

def fit_scaler(X):
    # 指定需要标准化的连续数值特征
    cols = ["tenure", "MonthlyCharges", "TotalCharges"]

    # 保存各个特征的标准化参数
    stats = {}

    for col in cols:
        # 计算均值和标准差
        mean = X[col].mean()
        std = X[col].std(ddof=0)

        # 防止标准差为0导致除零错误
        if std == 0:
            std = 1.0

        # 保存当前特征的参数
        stats[col] = (mean, std)

    return stats

def transform_scaler(X, stats):
    # 复制数据，避免修改原始数据
    result = X.copy()

    # 遍历需要标准化的特征
    for col, (mean, std) in stats.items():

        # 根据标准化公式转换数据
        result[col] = (result[col] - mean) / std

    return result