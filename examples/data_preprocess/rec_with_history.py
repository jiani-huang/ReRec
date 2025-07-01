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
from tqdm import tqdm


def load_item_pool(item_file='data/movies.dat'):
    """从movies.dat文件加载电影池"""
    item_pool = []
    with open(item_file, 'r', encoding='utf-8') as f:
        for line in f:
            parts = line.strip().split('::')
            if len(parts) >= 2:
                item_title = parts[1].strip()
                item_pool.append(item_title)
    return item_pool

def generate_candidates(ground_truth, qualified_items, item_pool, k=19, hard_neg_num=3, mode='easy', seed=42):
    """生成候选集
    
    Args:
        ground_truth: 包含ground truth items的列表
        qualified_items: 符合条件的items列表
        movie_pool: 所有可用的电影列表
        k: 每个positive item对应的negative items数量
        mode: 'easy' 或 'difficult' 模式
        seed: 随机种子
    Returns:
        list: 包含多个字典的列表，每个字典包含一个positive item和k个negative items
    """
    candidates = []
    
    if mode == 'easy':
        # Easy模式：从不在ground_truth和qualified_items的items中选择
        qualified_items_set = list(set(qualified_items)) + list(set(ground_truth))
        available_items = [item for item in item_pool if item not in qualified_items_set]
        random.shuffle(available_items)
        negative_items = available_items[:k]
    elif mode == 'difficult':
        # Difficult模式：先从qualified_items中选择，不够再从pool中补充
        qualified_items_set = list(set(qualified_items))
        ground_truth_set = list(set(ground_truth))
        
        # 从qualified_items中移除ground_truth items
        available_qualified = [item for item in qualified_items_set if item not in ground_truth_set]
        random.shuffle(available_qualified)
        # assert len(available_qualified) > 1
        pool_items = [item for item in item_pool if item not in qualified_items_set and item not in ground_truth_set]
        available_items = available_qualified[:hard_neg_num] + random.sample(pool_items, k-len(available_qualified[:hard_neg_num]))
        negative_items = available_items

    else:
        raise ValueError(f"Unknown mode: {mode}. Must be 'easy' or 'difficult'")
    
    # 对每个ground truth item生成一条数据
    for positive_item in ground_truth:
        
        candidates.append({
            'positive': positive_item,
            'negative': negative_items.tolist() if isinstance(negative_items, np.ndarray) else negative_items
        })
    
    return candidates


def make_map_fn(mode='easy', instruction=None):
        def process_fn(example, idx, item_pool, args):
            # 获取ground truth items
            ground_truth = eval(example['target_items'])
            qualified_items = eval(example['qualified_items'])
            
            # 为每个ground truth item生成一条数据
            all_data = []
            candidates_list = generate_candidates(ground_truth, qualified_items, item_pool, args.k, args.hard_neg_num, mode, args.seed)
            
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
                            "content": instruction + "\nQuery: {}\nUser history: {}\nCandidates: {}".format(example["query"], user_history_str, candidates_str)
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
                        "idx_in_category": example["idx_in_category"],
                        "sharedRelationships": example["sharedRelationships"],
                        "keywords": example["keywords"],
                        "target_items": example["target_items"],
                        "qualified_items": example["qualified_items"],
                        "source_user": example["source_user"],
                        "user_history": example["user_history"],
                        "candidates": candidates_str,
                        "difficulty_mode": mode,
                        "with_history": True
                    }
                }
                all_data.append(data)
                break
            return all_data
        return process_fn

def main(args):
    # 设置随机种子
    random.seed(args.seed)
    np.random.seed(args.seed)

    df = pd.read_csv(args.src_file_path)
    item_pool = load_item_pool(args.item_pool_path)
    if args.domain == 'movie':
        instruction = r'''Given the user's query and the user's watching history, select one movie that best matches the query and the user's preference from candidates. You should think step-by-step and explain why you choose this movie and concisely why you didn't choose the others. The final answer should be in \boxed{}.'''
    elif args.domain == 'book':
        instruction = r'''Given the user's query and the user's reading history, select one book that best matches the query and the user's preference from candidates. You should think step-by-step and explain why you choose this book and concisely why you didn't choose the others. The final answer should be in \boxed{}.'''
    # instruction = r'''Given the user's query, select 1 movies from the most relevant to the least relevant. You should think step-by-step, explain why you choose these movies and concisely why you didn't choose the others. The final answer (separated by ';') should be in \boxed{}.'''
    

    dataset = datasets.Dataset.from_pandas(df)
    original_columns = dataset.column_names

    split_datasets = dataset.train_test_split(test_size=0.3, seed=args.seed)
    train_dataset = split_datasets['train']
    test_dataset = split_datasets['test']
    
    # 对测试数据集进行shuffle，确保随机性
    test_dataset = test_dataset.shuffle(seed=args.seed)
    
    # 处理训练集（一半easy模式，一半difficult模式）
    print("\nProcessing training dataset with both easy and difficult modes...")
    train_data = []
    
    # 计算每种模式需要的样本数
    train_easy_size = args.train_size // 2
    train_difficult_size = args.train_size - train_easy_size  # 处理奇数情况
    
    # 处理easy模式数据
    print("Processing training data (easy mode)...")
    train_easy_data = []
    with tqdm(total=train_easy_size, desc="Train Easy", unit="samples") as pbar:
        for example, idx in zip(train_dataset, range(len(train_dataset))):
            train_easy_data.extend(make_map_fn('easy', instruction)(example, idx, item_pool, args))
            pbar.update(len(train_easy_data) - pbar.n)
            if len(train_easy_data) >= train_easy_size:
                break
    
    # 处理difficult模式数据
    print("Processing training data (difficult mode)...")
    train_difficult_data = []
    with tqdm(total=train_difficult_size, desc="Train Difficult", unit="samples") as pbar:
        for example, idx in zip(train_dataset, range(len(train_dataset))):
            train_difficult_data.extend(make_map_fn('difficult', instruction)(example, idx, item_pool, args))
            pbar.update(len(train_difficult_data) - pbar.n)
            if len(train_difficult_data) >= train_difficult_size:
                break
    
    # 合并训练数据
    train_data = train_easy_data[:train_easy_size] + train_difficult_data[:train_difficult_size]
    
    # 处理测试集（easy和difficult模式各test_size个）
    print("Processing test dataset with both easy and difficult modes...")
    test_data_easy = []
    test_data_difficult = []

    # 从test_dataset中随机选择test_size个样本
    test_dataset = test_dataset.shuffle(seed=args.seed)
    test_dataset = test_dataset.select(range(args.test_size+500))
    # print(f"test_dataset: {len(test_dataset)}")

    with tqdm(total=len(test_dataset), desc="Processing Test Data", unit="examples") as pbar:
        for example, idx in zip(test_dataset, range(len(test_dataset))):
            # 获取ground truth items
            ground_truth = eval(example['target_items'])
            qualified_items = eval(example['qualified_items'])
            
            # 为每个ground truth item生成一条数据
            candidates_list_easy = generate_candidates(ground_truth, qualified_items, item_pool, args.k, args.hard_neg_num, 'easy', args.seed)[:1]
            candidates_list_difficult = generate_candidates(ground_truth, qualified_items, item_pool, args.k, args.hard_neg_num, 'difficult', args.seed)[:1]
            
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
                            "content": instruction + "\nQuery: {}\nUser history: {}\nCandidates: {}".format(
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
                        "idx_in_category": example["idx_in_category"],
                        "sharedRelationships": example["sharedRelationships"],
                        "keywords": example["keywords"],
                        "target_items": example["target_items"],
                        "qualified_items": example["qualified_items"],
                        "source_user": example["source_user"],
                        "user_history": example["user_history"],
                        "candidates": candidates_str_easy,
                        "difficulty_mode": "easy",
                        "with_history": True
                    }
                }
                
                # 创建difficult模式数据
                data_difficult = {
                    "data_source": "movie_recommendation",
                    "prompt": [
                        {
                            "role": "user",
                            "content": instruction + "\nQuery: {}\nUser history: {}\nCandidates: {}".format(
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
                        "idx_in_category": example["idx_in_category"],
                        "sharedRelationships": example["sharedRelationships"],
                        "keywords": example["keywords"],
                        "target_items": example["target_items"],
                        "qualified_items": example["qualified_items"],
                        "source_user": example["source_user"],
                        "user_history": example["user_history"],
                        "with_history": True,
                        "candidates": candidates_str_difficult,
                        "difficulty_mode": "difficult",
                        "with_history": True
                    }
                }
                
                test_data_easy.append(data_easy)
                test_data_difficult.append(data_difficult)
                
                # # 检查是否达到目标数量
                if len(test_data_easy) >= (args.test_size+500) and len(test_data_difficult) >= (args.test_size+500):
                    break
            
            pbar.update(1)
            # # 如果已经达到目标数量，停止处理
            if len(test_data_easy) >= (args.test_size+500) and len(test_data_difficult) >= (args.test_size+500):
                break
    
    # 先过滤掉difficult模式中len(candidates_from_qualified)=0的数据
    print("Filtering out difficult mode samples with no qualified items...")
    filtered_test_data_easy = []
    filtered_test_data_difficult = []
    
    for easy_data, difficult_data in zip(test_data_easy, test_data_difficult):
        # 验证difficult模式的candidates包含来自qualified_items但不是ground_truth的items
        difficult_candidates = difficult_data['extra_info']['candidates'].split(';')
        qualified_items = eval(difficult_data['extra_info']['qualified_items'])
        ground_truth = eval(difficult_data['extra_info']['target_items'])
        
        # 找出qualified_items中但不是ground_truth的items
        qualified_not_ground_truth = [item for item in qualified_items if item not in ground_truth]
        
        # 检查difficult的candidates中是否包含这些items
        candidates_from_qualified = [item for item in difficult_candidates if item in qualified_not_ground_truth]
        
        # 只保留difficult模式中有qualified items的样本
        if len(candidates_from_qualified) > 0:
            filtered_test_data_easy.append(easy_data)
            filtered_test_data_difficult.append(difficult_data)
    
    print(f"过滤后剩余样本数: {len(filtered_test_data_easy)} (原始: {len(test_data_easy)})")
    
    # 截取到目标数量
    test_data_easy = filtered_test_data_easy[:args.test_size]
    test_data_difficult = filtered_test_data_difficult[:args.test_size]
    
    # 确保easy和difficult模式的query一一对应
    assert len(test_data_easy) == len(test_data_difficult), f"Easy和difficult模式数据数量不匹配: easy={len(test_data_easy)}, difficult={len(test_data_difficult)}"
    has_qualified_not_ground_truth = 0
    for i, (easy_data, difficult_data) in enumerate(zip(test_data_easy, test_data_difficult)):
        assert easy_data['extra_info']['query'] == difficult_data['extra_info']['query'], f"第{i}个样本的query不匹配: easy='{easy_data['extra_info']['query']}', difficult='{difficult_data['extra_info']['query']}'"
        assert easy_data['extra_info']['source_user'] == difficult_data['extra_info']['source_user'], f"第{i}个样本的source_user不匹配"
        assert easy_data['extra_info']['target_items'] == difficult_data['extra_info']['target_items'], f"第{i}个样本的target_items不匹配"
        assert easy_data['extra_info']['qualified_items'] == difficult_data['extra_info']['qualified_items'], f"第{i}个样本的qualified_items不匹配"
        assert easy_data['extra_info']['user_history'] == difficult_data['extra_info']['user_history'], f"第{i}个样本的user_history不匹配"
        assert easy_data['reward_model']['ground_truth'] == difficult_data['reward_model']['ground_truth'], f"第{i}个样本的ground_truth不匹配"
        
        # 验证difficult模式的candidates包含来自qualified_items但不是ground_truth的items
        difficult_candidates = difficult_data['extra_info']['candidates'].split(';')
        qualified_items = eval(difficult_data['extra_info']['qualified_items'])
        ground_truth = eval(difficult_data['extra_info']['target_items'])
        
        # 找出qualified_items中但不是ground_truth的items
        qualified_not_ground_truth = [item for item in qualified_items if item not in ground_truth]
        
        # 检查difficult的candidates中是否包含这些items
        candidates_from_qualified = [item for item in difficult_candidates if item in qualified_not_ground_truth]
        
        assert len(candidates_from_qualified) > 0, f"第{i}个样本的difficult模式candidates中没有来自qualified_items但不是ground_truth的items"
        # assert len(candidates_from_qualified) <= args.hard_neg_num, f"第{i}个样本的difficult模式candidates中来自qualified_items的items数量({len(candidates_from_qualified)})超过了hard_neg_num({args.hard_neg_num})"
        
        # 输出统计
        if len(candidates_from_qualified) > 0:
            has_qualified_not_ground_truth += 1

    print(f"✓ 验证通过: test_easy和test_difficult的{len(test_data_easy)}个样本query一一对应")
    print(f"✓ 验证通过: 所有difficult模式candidates都包含来自qualified_items但不是ground_truth的items")
    
    # 打乱数据
    random.shuffle(train_data)
    
    # 合并测试数据
    test_data = test_data_easy + test_data_difficult
    
    # 创建新的数据集
    train_dataset = datasets.Dataset.from_list(train_data)
    test_dataset = datasets.Dataset.from_list(test_data)

    # 统计不同mode的数据数量
    def count_mode_distribution(dataset, dataset_name):
        mode_counts = {}
        for example in dataset:
            mode = example['extra_info']['difficulty_mode']
            mode_counts[mode] = mode_counts.get(mode, 0) + 1
        
        print(f"\n{dataset_name} 难度模式分布:")
        print(f"  总样本数: {sum(mode_counts.values())}")
        for mode, count in mode_counts.items():
            percentage = count / sum(mode_counts.values()) * 100
            print(f"  {mode}模式: {count}个样本 ({percentage:.1f}%)")
        
        return mode_counts
    
    # 统计最终生成的数据
    print("\n=== 最终生成数据统计 ===")
    train_mode_counts = count_mode_distribution(train_dataset, "训练集")
    test_mode_counts = count_mode_distribution(test_dataset, "测试集")

    assert len(train_dataset) == args.train_size
    # assert len(test_dataset) == 2*args.test_size

    # 保存文件
    train_dataset.to_parquet(os.path.join(args.local_dir, '{}_train_candidates_w_history.parquet'.format(args.domain)))
    test_dataset.to_parquet(os.path.join(args.local_dir, '{}_test_candidates_w_history.parquet'.format(args.domain)))
    print('\nDone! Generated files:')
    print(f'  - {args.domain}_train_candidates_w_history.parquet (train_size={args.train_size}, half easy + half difficult)')
    print(f'  - {args.domain}_test_candidates_w_history.parquet (test_size={2*args.test_size}, {args.test_size} easy + {args.test_size} difficult)')
    print('Note: difficulty_mode is stored in extra_info for each sample.')
    return train_dataset, test_dataset
if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--local_dir', default='./data')
    parser.add_argument('--domain', default='movie')
    parser.add_argument('--src_file_path', default='./data/planning_rl_dataset.csv')
    parser.add_argument('--item_pool_path', default='./data/movies.dat')
    parser.add_argument('--k', type=int, default=19)
    parser.add_argument('--hard_neg_num', type=int, default=3)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--train_size', type=int, default=5000)
    parser.add_argument('--test_size', type=int, default=5000)


    args = parser.parse_args()

    train_dataset, test_dataset = main(args)
    