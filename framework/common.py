import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer


def load_data(path):
    # 读取数据并删除用户ID
    df = pd.read_csv(path)
    df = df.drop(columns=["customerID"])

    # 转换累计消费金额的数据类型
    df["TotalCharges"] = pd.to_numeric(
        df["TotalCharges"], errors="coerce"
    )

    # 处理新入网用户的累计消费缺失值
    mask = (
        df["TotalCharges"].isna()
        & (df["tenure"] == 0)
    )
    df.loc[mask, "TotalCharges"] = 0

    # 分离特征与标签
    y = df["Churn"].map({"No": 0, "Yes": 1})
    X = df.drop(columns=["Churn"])

    # 划分训练集
    X_train, X_temp, y_train, y_temp = train_test_split(
        X, y,
        test_size=0.3,
        random_state=42,
        stratify=y
    )

    # 划分验证集和测试集
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp,
        test_size=0.5,
        random_state=42,
        stratify=y_temp
    )

    return X_train, X_val, X_test, y_train, y_val, y_test


def build_preprocessor(X):
    # 指定不同类型的特征
    numeric_cols = [
        "tenure", "MonthlyCharges", "TotalCharges"
    ]

    binary_cols = ["SeniorCitizen"]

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

    # 合并不同特征处理流程
    return ColumnTransformer(
        transformers=[
            ("numeric", numeric_pipeline, numeric_cols),
            ("categorical", categorical_pipeline, categorical_cols),
            ("binary", "passthrough", binary_cols)
        ],
        sparse_threshold=0
    )