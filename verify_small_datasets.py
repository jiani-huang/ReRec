import pandas as pd

# 读取小型数据集
print("=== 小型测试集 (movie_test_small.parquet) ===")
test_small = pd.read_parquet('data/movie_test_small.parquet')
print("Shape:", test_small.shape)
print("\n前5行数据示例：")
print(test_small.head())

print("\n\n=== 小型训练集 (movie_train_small.parquet) ===")
train_small = pd.read_parquet('data/movie_train_small.parquet')
print("Shape:", train_small.shape)
print("\n前5行数据示例：")
print(train_small.head()) 
print(train_small['reward_model'])