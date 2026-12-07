import numpy as np


def accuracy_score(y_true, y_pred):
    # 比较预测标签与真实标签
    correct = (y_true == y_pred)

    # 计算正确分类的样本比例
    return np.mean(correct)