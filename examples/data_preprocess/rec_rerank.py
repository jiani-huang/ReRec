"""
Preprocess the nq dataset to parquet format
"""

import pandas as pd
import re
import os
import datasets
import numpy as np
import random
import argparse


def load_movie_pool(movie_file='data/movies.dat'):
    """从movies.dat文件加载电影池"""
    movie_pool = []
    with open(movie_file, 'r', encoding='utf-8') as f:
        for line in f:
            parts = line.strip().split('::')
            if len(parts) >= 2:
                movie_title = parts[1].strip()
                movie_pool.append(movie_title)
    return movie_pool

def generate_candidates(ground_truth, qualified_items, movie_pool, k=19):
    """生成候选集
    
    Args:
        ground_truth: 包含ground truth items的列表
        qualified_items: 符合条件的items列表
        movie_pool: 所有可用的电影列表
        k: 候选集的总大小
        
    Returns:
        list: 包含一个字典，包含所有ground truth items和k-len(ground_truth)个negative items
    """
    # 从movie_pool中移除符合条件的items
    qualified_items_set = list(set(qualified_items)) + list(set(ground_truth))
    available_items = [item for item in movie_pool if item not in qualified_items_set]
    
    # 计算需要采样的negative items数量
    num_negative = k - len(ground_truth)
    if num_negative < 0:
        ground_truth = ground_truth[:5]
        num_negative = k - len(ground_truth)
    assert num_negative >= 0, f"k ({k}) must be greater than or equal to the number of ground truth items ({len(ground_truth)})"
    
    # 随机采样negative items
    negative_items = np.random.choice(available_items, size=min(num_negative, len(available_items)), replace=False)
    
    # 构建完整的候选集
    candidates = {
        'positive': ground_truth,
        'negative': negative_items.tolist()
    }
    
    return [candidates]  # 返回列表以保持与原代码接口一致


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--local_dir', default='./data')
    parser.add_argument('--domain', default='movie')
    parser.add_argument('--src_file_path', default='./data/planning_rl_dataset.csv')
    parser.add_argument('--movie_pool_path', default='./data/movies.dat')
    parser.add_argument('--k', type=int, default=20)
    parser.add_argument('--seed', type=int, default=42)

    args = parser.parse_args()
    
    # 设置随机种子
    random.seed(args.seed)
    np.random.seed(args.seed)

    df = pd.read_csv(args.src_file_path)
    movie_pool = load_movie_pool(args.movie_pool_path)
    
    # instruction = r'''Given the user's query, select one movie that best matches the query from candidates. You should think step-by-step and explain why you choose or not choose the candidate movies. The final answer should be in \boxed{}.'''
    # instruction = r'''Given the user's query, rerank the candidate movies from the most relevant to the least relevant. You should think step-by-step and explain the rationale behind the ranking of each candidate movie. The final ranking should be in \boxed{}.'''
    instruction = r'''Given the user's query, select 5 movies from the most relevant to the least relevant. You should think step-by-step and provide the final answer (separated by ';') in \boxed{}.'''
    def make_map_fn():
        def process_fn(example, idx):
            # 获取ground truth items
            ground_truth = eval(example['target items'])
            qualified_items = eval(example['qualified items'])
            
            # 生成候选集
            candidates_list = generate_candidates(ground_truth, qualified_items, movie_pool, args.k)
            candidate = candidates_list[0]  # 现在只有一个候选集
            
            # 构建candidates字符串,随机打乱顺序
            candidates = candidate['negative'] + candidate['positive']
            random.shuffle(candidates)
            assert len(candidates) == args.k
            candidates_str = ';'.join(candidates)
            
            data = {
                "data_source": "movie_recommendation",
                "prompt":[
                    {
                        "role": "user",
                        "content": instruction + "\nQuery: {}\nCandidates: {}".format(example["query"], candidates_str)
                    }
                ],
                "reward_model":{
                    "style": "rule",
                    "ground_truth": candidate['positive'],
                },
                "ability": "recommendation",
                "extra_info": {
                    "query": example["query"],
                    "category": example["category"],
                    "idx_in_category": example["idx in category"],
                    "sharedRelationships": example["sharedRelationships"],
                    "keywords": example["keywords"],
                    "target_items": example["target items"],
                    "qualified_items": example["qualified items"],
                    "source_user": example["source user"],
                    "user_history": example["user_history"],
                    "candidates": candidates_str
                }
            }
            return [data]  # 返回列表以保持与原代码接口一致
        return process_fn

    dataset = datasets.Dataset.from_pandas(df)
    original_columns = dataset.column_names

    split_datasets = dataset.train_test_split(test_size=0.3, seed=args.seed)
    train_dataset = split_datasets['train']
    test_dataset = split_datasets['test']
    
    # 处理数据集并展平结果
    train_data = []
    test_data = []
    
    for example, idx in zip(train_dataset, range(len(train_dataset))):
        train_data.extend(make_map_fn()(example, idx))
    
    for example, idx in zip(test_dataset, range(len(test_dataset))):
        test_data.extend(make_map_fn()(example, idx))
    # 打乱数据
    random.shuffle(train_data)
    random.shuffle(test_data)
    # 创建新的数据集
    train_dataset = datasets.Dataset.from_list(train_data)
    test_dataset = datasets.Dataset.from_list(test_data)

    train_dataset.to_parquet(os.path.join(args.local_dir, '{}_train_candidates.parquet'.format(args.domain)))
    test_dataset.to_parquet(os.path.join(args.local_dir, '{}_test_candidates.parquet'.format(args.domain)))
    print('Done!')
