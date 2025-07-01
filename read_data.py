import pandas as pd
import random
# 读取 parquet 文件
print("=== Movie Test Dataset Sample ===")
movie_test = pd.read_parquet('/home/hjn/verl/data/movie-sequential-recommendation.parquet')
print("\nShape:", movie_test.shape)
print("\nColumns:", movie_test.columns.tolist())
print("\nFirst 5 rows:")
print(movie_test.head())
print(movie_test.iloc[0]['prompt'][0]['content'])
print(movie_test.iloc[0]['reward_model'])

# # 统计with_history的分布
# with_history_distribution = {}
# for index, row in movie_test.iterrows():
#     with_history = row['extra_info']['with_history']
#     if with_history not in with_history_distribution:
#         with_history_distribution[with_history] = 0
#     with_history_distribution[with_history] += 1
# print(with_history_distribution)


# # 将with_history为false的样本按照category比例采样1000条，保存到新的parquet文件中
# category_distribution = {}
# category_data = {}
# for index, row in movie_test.iterrows():
#     if row['extra_info']['with_history'] == True:
#         continue
#     category = row['extra_info']['category']
#     if category not in category_distribution:
#         category_distribution[category] = 0
#     category_distribution[category] += 1
#     category_data[category] = category_data.get(category, []) + [row]
# print(category_distribution)

# # 按照category_distribution的比例采样3000条
# sampled_movie_test = []
# for category in category_distribution.keys():
#     sample_num = int(category_distribution[category]/sum(category_distribution.values())*3000)
#     sampled_category_data = random.sample(category_data[category], sample_num)
#     sampled_movie_test.extend(sampled_category_data)
# print(len(sampled_movie_test))

# # 再次统计category_distribution
# category_distribution = {}
# for row in sampled_movie_test:
#     category = row['extra_info']['category']
#     if category not in category_distribution:
#         category_distribution[category] = 0
#     category_distribution[category] += 1
# sampled_movie_test = pd.DataFrame(sampled_movie_test)
# sampled_movie_test.to_parquet('data/book_test_sampled.parquet')
# print(category_distribution)





# print("=== Movie Test Dataset Sample ===")
# movie_test = pd.read_parquet('data/movie_test_candidates_difficult_w_history.parquet')
# print("\nShape:", movie_test.shape)
# print("\nColumns:", movie_test.columns.tolist())
# print("\nFirst 5 rows:")
# print(movie_test.head())
# print(movie_test.iloc[0]['prompt'][0]['content'])

# print("\n\n=== Movie Train Dataset Sample ===")
# movie_train = pd.read_parquet('data/book_train_w_and_wo_history.parquet')
# print("\nShape:", movie_train.shape)
# print("\nColumns:", movie_train.columns.tolist())
# print("\nFirst 5 rows:")
# print(movie_train.head())
# print(movie_train.iloc[0]['prompt'][0]['content'])

# print("\n\n=== Planning RL Dataset Sample ===")
# planning_rl = pd.read_csv('data/planning_rl_dataset.csv')
# print("\nShape:", planning_rl.shape)
# print("\nColumns:", planning_rl.columns.tolist())
# print("\nFirst 5 rows:")
# print(planning_rl.head()) 