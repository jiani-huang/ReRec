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

def generate_candidates(ground_truth, qualified_items, movie_pool, k=19, mode='easy'):
    """生成候选集
    
    Args:
        ground_truth: 包含ground truth items的列表
        qualified_items: 符合条件的items列表
        movie_pool: 所有可用的电影列表
        k: 每个positive item对应的negative items数量
        mode: 'easy' 或 'difficult' 模式
        
    Returns:
        list: 包含多个字典的列表，每个字典包含一个positive item和k个negative items
    """
    candidates = []
    
    if mode == 'easy':
        # Easy模式：从不在ground_truth和qualified_items的items中选择
        qualified_items_set = list(set(qualified_items)) + list(set(ground_truth))
        available_items = [item for item in movie_pool if item not in qualified_items_set]
    elif mode == 'difficult':
        # Difficult模式：先从qualified_items中选择，不够再从pool中补充
        qualified_items_set = list(set(qualified_items))
        ground_truth_set = list(set(ground_truth))
        
        # 从qualified_items中移除ground_truth items
        available_qualified = [item for item in qualified_items_set if item not in ground_truth_set]
        
        if len(available_qualified) >= k:
            # 如果qualified_items足够，直接从中选择
            available_items = available_qualified
        else:
            # 如果不够，从pool中补充
            pool_items = [item for item in movie_pool if item not in qualified_items_set and item not in ground_truth_set]
            available_items = available_qualified + pool_items
    else:
        raise ValueError(f"Unknown mode: {mode}. Must be 'easy' or 'difficult'")
    
    # 对每个ground truth item生成一条数据
    for positive_item in ground_truth:
        if len(available_items) < k:
            print(f"Warning: Only {len(available_items)} items available, but need {k}. Using all available items.")
            negative_items = available_items
        else:
            # 随机采样k个negative items
            negative_items = np.random.choice(available_items, size=k, replace=False)
        
        candidates.append({
            'positive': positive_item,
            'negative': negative_items.tolist() if isinstance(negative_items, np.ndarray) else negative_items
        })
    
    return candidates


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--local_dir', default='./data')
    parser.add_argument('--domain', default='movie')
    parser.add_argument('--src_file_path', default='./data/planning_rl_dataset.csv')
    parser.add_argument('--movie_pool_path', default='./data/movies.dat')
    parser.add_argument('--k', type=int, default=19)
    parser.add_argument('--seed', type=int, default=42)


    args = parser.parse_args()
    
    # 设置随机种子
    random.seed(args.seed)
    np.random.seed(args.seed)

    df = pd.read_csv(args.src_file_path)
    movie_pool = load_movie_pool(args.movie_pool_path)
    
    instruction = r'''Given the user's query and the user's watching history, select one movie that best matches the query and the user's preference from candidates. You should think step-by-step and explain why you choose this movie and concisely why you didn't choose the others. The final answer should be in \boxed{}.'''
    # instruction = r'''Given the user's query, select 1 movies from the most relevant to the least relevant. You should think step-by-step, explain why you choose these movies and concisely why you didn't choose the others. The final answer (separated by ';') should be in \boxed{}.'''
    
    def make_map_fn(mode='easy'):
        def process_fn(example, idx):
            # 获取ground truth items
            ground_truth = eval(example['target items'])
            qualified_items = eval(example['qualified items'])
            
            # 为每个ground truth item生成一条数据
            all_data = []
            candidates_list = generate_candidates(ground_truth, qualified_items, movie_pool, args.k, mode)
            
            for candidate in candidates_list:
                # 构建candidates字符串,随机打乱顺序
                candidates = candidate['negative']+[candidate['positive']]
                random.shuffle(candidates)
                assert len(candidates) == args.k+1
                candidates_str = ';'.join(candidates)
                if example['user_history'] is not None:
                    user_history_str = ';'.join(example['user_history'].split(';')[:10])
                else:
                    continue
                data = {
                    "data_source": "movie_recommendation",
                    "prompt":[
                        {
                            "role": "user",
                            "content": instruction + "\nQuery: {}\nUser's watching history: {}\nCandidates: {}".format(example["query"], user_history_str, candidates_str)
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
                all_data.append(data)
            return all_data
        return process_fn

    dataset = datasets.Dataset.from_pandas(df)
    original_columns = dataset.column_names

    split_datasets = dataset.train_test_split(test_size=0.3, seed=args.seed)
    train_dataset = split_datasets['train']
    test_dataset = split_datasets['test']
    
    # 对测试数据集进行shuffle，确保随机性
    test_dataset = test_dataset.shuffle(seed=args.seed)
    
    # 统计qualified_items数量
    def count_qualified_items(dataset, dataset_name):
        qualified_counts = []
        for example in dataset:
            qualified_items = eval(example['qualified items'])
            qualified_counts.append(len(qualified_items))
        
        print(f"\n{dataset_name} qualified_items统计:")
        print(f"  总样本数: {len(qualified_counts)}")
        print(f"  平均qualified_items数量: {np.mean(qualified_counts):.2f}")
        print(f"  最小qualified_items数量: {np.min(qualified_counts)}")
        print(f"  最大qualified_items数量: {np.max(qualified_counts)}")
        print(f"  中位数qualified_items数量: {np.median(qualified_counts):.2f}")
        print(f"  标准差: {np.std(qualified_counts):.2f}")
        
        # 统计分布
        unique_counts, counts = np.unique(qualified_counts, return_counts=True)
        print(f"  qualified_items数量分布:")
        for count, freq in zip(unique_counts, counts):
            print(f"    {count}个: {freq}个样本 ({freq/len(qualified_counts)*100:.1f}%)")
        
        return qualified_counts
    
    # 统计训练集和测试集的qualified_items
    train_qualified_counts = count_qualified_items(train_dataset, "训练集")
    test_qualified_counts = count_qualified_items(test_dataset, "测试集")
    
    # 处理训练集（使用difficult模式）
    print("\nProcessing training dataset with difficult mode...")
    train_data = []
    for example, idx in zip(train_dataset, range(len(train_dataset))):
        train_data.extend(make_map_fn('difficult')(example, idx))
    
    # 处理测试集（确保easy和difficult模式数据一一对应）
    print("Processing test dataset with both easy and difficult modes...")
    test_data_easy = []
    test_data_difficult = []
    
    
    for example, idx in zip(test_dataset, range(len(test_dataset))):
        # 获取ground truth items
        ground_truth = eval(example['target items'])
        qualified_items = eval(example['qualified items'])
        
        # 为每个ground truth item生成一条数据
        candidates_list_easy = generate_candidates(ground_truth, qualified_items, movie_pool, args.k, 'easy')
        candidates_list_difficult = generate_candidates(ground_truth, qualified_items, movie_pool, args.k, 'difficult')
        
        # 确保两个模式的candidate数量相同
        assert len(candidates_list_easy) == len(candidates_list_difficult)
        
        for i, (candidate_easy, candidate_difficult) in enumerate(zip(candidates_list_easy, candidates_list_difficult)):
            # 构建candidates字符串,随机打乱顺序
            candidates_easy = candidate_easy['negative'] + [candidate_easy['positive']]
            candidates_difficult = candidate_difficult['negative'] + [candidate_difficult['positive']]
            random.shuffle(candidates_easy)
            random.shuffle(candidates_difficult)
            
            assert len(candidates_easy) == args.k + 1
            assert len(candidates_difficult) == args.k + 1
            
            candidates_str_easy = ';'.join(candidates_easy)
            candidates_str_difficult = ';'.join(candidates_difficult)
            
            if example['user_history'] is not None:
                user_history_str = ';'.join(example['user_history'].split(';')[:10])
            else:
                continue
            
            # 创建easy模式数据
            data_easy = {
                "data_source": "movie_recommendation",
                "prompt": [
                    {
                        "role": "user",
                        "content": instruction + "\nQuery: {}\nUser's watching history: {}\nCandidates: {}".format(
                            example["query"], user_history_str, candidates_str_easy)
                    }
                ],
                "reward_model": {
                    "style": "rule",
                    "ground_truth": candidate_easy['positive'],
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
                    "candidates": candidates_str_easy
                }
            }
            
            # 创建difficult模式数据
            data_difficult = {
                "data_source": "movie_recommendation",
                "prompt": [
                    {
                        "role": "user",
                        "content": instruction + "\nQuery: {}\nUser's watching history: {}\nCandidates: {}".format(
                            example["query"], user_history_str, candidates_str_difficult)
                    }
                ],
                "reward_model": {
                    "style": "rule",
                    "ground_truth": candidate_difficult['positive'],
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
                    "candidates": candidates_str_difficult
                }
            }
            
            test_data_easy.append(data_easy)
            test_data_difficult.append(data_difficult)
    
    # 打乱数据
    random.shuffle(train_data)
    # 测试数据已经在前面进行了shuffle，这里不需要再次打乱
    
    # 创建新的数据集
    test_size = 6000
    train_size = 8000
    test_data_easy = test_data_easy[:test_size]
    test_data_difficult = test_data_difficult[:test_size]
    train_data = train_data[:train_size]
    
    train_dataset = datasets.Dataset.from_list(train_data)
    test_dataset_easy = datasets.Dataset.from_list(test_data_easy)
    test_dataset_difficult = datasets.Dataset.from_list(test_data_difficult)

    # 统计最终生成数据中的qualified_items数量
    def count_final_qualified_items(dataset, dataset_name):
        qualified_counts = []
        for example in dataset:
            qualified_items = eval(example['extra_info']['qualified_items'])
            qualified_counts.append(len(qualified_items))
        
        print(f"\n{dataset_name} 最终数据 qualified_items统计:")
        print(f"  总样本数: {len(qualified_counts)}")
        print(f"  平均qualified_items数量: {np.mean(qualified_counts):.2f}")
        print(f"  最小qualified_items数量: {np.min(qualified_counts)}")
        print(f"  最大qualified_items数量: {np.max(qualified_counts)}")
        print(f"  中位数qualified_items数量: {np.median(qualified_counts):.2f}")
        print(f"  标准差: {np.std(qualified_counts):.2f}")
        
        # 统计分布
        unique_counts, counts = np.unique(qualified_counts, return_counts=True)
        print(f"  qualified_items数量分布:")
        for count, freq in zip(unique_counts, counts):
            print(f"    {count}个: {freq}个样本 ({freq/len(qualified_counts)*100:.1f}%)")
        
        return qualified_counts
    
    # 统计最终生成的数据
    print("\n=== 最终生成数据统计 ===")
    train_final_counts = count_final_qualified_items(train_dataset, "训练集")
    test_easy_final_counts = count_final_qualified_items(test_dataset_easy, "测试集(Easy模式)")
    test_difficult_final_counts = count_final_qualified_items(test_dataset_difficult, "测试集(Difficult模式)")

    # 保存文件
    train_dataset.to_parquet(os.path.join(args.local_dir, '{}_train_candidates_w_history.parquet'.format(args.domain)))
    test_dataset_easy.to_parquet(os.path.join(args.local_dir, '{}_test_candidates_easy_w_history.parquet'.format(args.domain)))
    test_dataset_difficult.to_parquet(os.path.join(args.local_dir, '{}_test_candidates_difficult_w_history.parquet'.format(args.domain)))
    print('\nDone! Generated files:')
    print(f'  - {args.domain}_train_candidates_w_history.parquet (difficult mode)')
    print(f'  - {args.domain}_test_candidates_easy_w_history.parquet (easy mode)')
    print(f'  - {args.domain}_test_candidates_difficult_w_history.parquet (difficult mode)')
    print('Note: Test files have corresponding data with same queries but different candidates.')
  