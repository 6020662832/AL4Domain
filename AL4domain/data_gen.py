import numpy as np
import pandas as pd

def generate_regression_test_data(n=100, m=10, q=20, seed=42):
    """
    生成回归任务测试集数据
    
    参数:
        n: 样本个数（行数）
        m: 特征维度（列数）
        q: 标注样本的数量
        seed: 随机种子，保证可复现
    """
    np.random.seed(seed)
    
    # ========== 生成 initial_input.csv ==========
    # 生成 n*m 的随机 float 矩阵
    X = np.random.randn(n, m)  # 标准正态分布
    # 也可以使用均匀分布: X = np.random.uniform(-10, 10, size=(n, m))
    
    # 保存为CSV，无表头
    pd.DataFrame(X).to_csv('initial_input.csv', index=False, header=False)
    print(f"已生成 initial_input.csv: {n} 行 × {m} 列")
    
    # ========== 生成 initial_label.csv ==========
    # 从 n 个样本中随机选择 q 个索引（不重复）
    selected_idx = np.sort(np.random.choice(n, size=q, replace=False))
    
    # 生成对应的标签值（这里用简单的线性关系 + 噪声模拟真实标签）
    # 你也可以根据需要修改标签生成方式
    true_weights = np.random.randn(m)
    y_all = X @ true_weights + np.random.randn(n) * 0.5  # 线性回归 + 噪声
    
    # 获取选中样本的标签
    selected_labels = y_all[selected_idx]
    
    # 组合成 2*q 的数组
    label_data = np.vstack([selected_idx, selected_labels])
    
    # 保存为CSV，无表头
    pd.DataFrame(label_data).to_csv('initial_label.csv', index=False, header=False)
    print(f"已生成 initial_label.csv: 2 行 × {q} 列")
    print(f"  - 第1行: 选中的样本索引 (从0到{n-1}中选{q}个)")
    print(f"  - 第2行: 对应的标签值 (float)")
    
    # 打印预览
    print("\n===== 数据预览 =====")
    print(f"initial_input.csv 前3行:\n{X[:3, :]}")
    print(f"\ninitial_label.csv:\n  索引: {selected_idx[:10]}...")  
    print(f"  标签: {selected_labels[:10].round(4)}...")
    
    return X, selected_idx, selected_labels


if __name__ == "__main__":
    # 可以修改这些参数
    n = 1000   # 样本个数
    m = 30    # 特征维度
    q = 20    # 标注样本数量
    
    X, idx, labels = generate_regression_test_data(n=n, m=m, q=q, seed=42)
