import pandas as pd

# 读取原始数据集
print("正在读取原始数据集...")
movie_test = pd.read_parquet('data/movie_test_w_and_wo_history.parquet')
movie_train = pd.read_parquet('data/movie_train_w_and_wo_history.parquet')

# 创建小型数据集（每个512条数据）
print("正在创建小型数据集...")
movie_test_small = movie_test.head(16)
movie_train_small = movie_train.head(512)

# shuffle
movie_test_small = movie_test_small.sample(frac=1).reset_index(drop=True)
movie_train_small = movie_train_small.sample(frac=1).reset_index(drop=True)

# 保存小型数据集
print("正在保存小型数据集...")
movie_test_small.to_parquet('data/movie_test_w_and_wo_history_small.parquet')
movie_train_small.to_parquet('data/movie_train_w_and_wo_history_small.parquet')

# 打印数据集信息
print("\n=== 小型测试集信息 ===")
print("Shape:", movie_test_small.shape)
print("\n=== 小型训练集信息 ===")
print("Shape:", movie_train_small.shape)

print("\n数据集已保存完成！") 