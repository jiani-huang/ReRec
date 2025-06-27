import pandas as pd

# 读取 parquet 文件
print("=== Movie Test Dataset Sample ===")
movie_test = pd.read_parquet('data/movie_test_w_and_wo_history.parquet')
print("\nShape:", movie_test.shape)
print("\nColumns:", movie_test.columns.tolist())
print("\nFirst 5 rows:")
print(movie_test.head())
print(movie_test.iloc[0]['prompt'][0]['content'])

# print("=== Movie Test Dataset Sample ===")
# movie_test = pd.read_parquet('data/movie_test_candidates_difficult_w_history.parquet')
# print("\nShape:", movie_test.shape)
# print("\nColumns:", movie_test.columns.tolist())
# print("\nFirst 5 rows:")
# print(movie_test.head())
# print(movie_test.iloc[0]['prompt'][0]['content'])

print("\n\n=== Movie Train Dataset Sample ===")
movie_train = pd.read_parquet('data/movie_train_w_and_wo_history.parquet')
print("\nShape:", movie_train.shape)
print("\nColumns:", movie_train.columns.tolist())
print("\nFirst 5 rows:")
print(movie_train.head())
print(movie_train.iloc[0]['prompt'][0]['content'])

# print("\n\n=== Planning RL Dataset Sample ===")
# planning_rl = pd.read_csv('data/planning_rl_dataset.csv')
# print("\nShape:", planning_rl.shape)
# print("\nColumns:", planning_rl.columns.tolist())
# print("\nFirst 5 rows:")
# print(planning_rl.head()) 