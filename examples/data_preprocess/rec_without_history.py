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
from collections import defaultdict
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

def generate_candidates(ground_truth, qualified_items,  item_pool, k=19):
    """生成候选集
    
    Args:
        ground_truth: 包含ground truth items的列表
        item_pool: 所有可用的电影列表
        k: 每个positive item对应的negative items数量
        
    Returns:
        list: 包含多个字典的列表，每个字典包含一个positive item和k个negative items
    """
    candidates = []
    
    # 从item_pool中移除符合条件的items
    qualified_items_set = list(set(qualified_items)) + list(set(ground_truth))
    available_items = [item for item in item_pool if item not in qualified_items_set]
    
    # 对每个ground truth item生成一条数据
    for positive_item in ground_truth:
        # 随机采样k个negative items
        negative_items = np.random.choice(available_items, size=min(k, len(available_items)), replace=False)
        assert len(negative_items) == k
        candidates.append({
            'positive': positive_item,
            'negative': negative_items.tolist()
        })
    
    return candidates

    

def make_map_fn(instruction, item_pool, args):
        def process_fn(example, idx):
            # 获取ground truth items
            ground_truth = eval(example['target_items'])
            qualified_items = eval(example['qualified_items'])
            
            # 为每个ground truth item生成一条数据
            all_data = []
            candidates_list = generate_candidates(ground_truth, qualified_items, item_pool, args.k)
            
            for candidate in candidates_list:
                # 构建candidates字符串,随机打乱顺序
                candidates = candidate['negative']+[candidate['positive']]
                random.shuffle(candidates)
                assert len(candidates) == args.k+1
                candidates_str = ';'.join(candidates)
                
                data = {
                    "data_source": f"{args.domain}_recommendation",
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
                        "idx_in_category": example["idx_in_category"],
                        "sharedRelationships": example["sharedRelationships"],
                        "keywords": example["keywords"],
                        "target_items": example["target_items"],
                        "qualified_items": example["qualified_items"],
                        "source_user": example["source_user"],
                        "user_history": example["user_history"],
                        "candidates": candidates_str,
                        "with_history": False
                    }
                }
                all_data.append(data)
            return all_data
        return process_fn

def main(args):
    # 设置随机种子
    random.seed(args.seed)
    np.random.seed(args.seed)

    df = pd.read_csv(args.src_file_path)
    item_pool = load_item_pool(args.item_pool_path)
    
    instruction = f'''Given the user's query, select one {args.domain} that best matches the query from candidates. You should think step-by-step and explain why you choose this {args.domain} and concisely why you didn't choose the others.''' + r""" The final answer should be in \boxed{}."""
    
    dataset = datasets.Dataset.from_pandas(df)
    
    split_datasets = dataset.train_test_split(test_size=0.3, seed=args.seed)
    train_dataset = split_datasets['train']
    test_dataset = split_datasets['test']
    
    # 先按category分组原始数据
    print("Grouping training data by category...")
    train_category_map = defaultdict(list)
    with tqdm(total=len(train_dataset), desc="Grouping Train Data", unit="examples") as pbar:
        for example in train_dataset:
            cat = example["category"]
            train_category_map[cat].append(example)
            pbar.update(1)
    
    print("Grouping test data by category...")
    test_category_map = defaultdict(list)
    with tqdm(total=len(test_dataset), desc="Grouping Test Data", unit="examples") as pbar:
        for example in test_dataset:
            cat = example["category"]
            test_category_map[cat].append(example)
            pbar.update(1)
    
    # 统计每个类别的数量
    total_train = sum(len(v) for v in train_category_map.values())
    total_test = sum(len(v) for v in test_category_map.values())

    print(f"总训练样本数: {total_train}")
    print(f"总测试样本数: {total_test}")
    
    # 按照category比例选择需要的原始样本
    print("Selecting training examples by category...")
    selected_train_examples = []
    with tqdm(total=len(train_category_map), desc="Selecting Train Categories", unit="categories") as pbar:
        for cat, items in train_category_map.items():
            n = int(len(items) / total_train * args.train_size)
            if n > len(items):
                n = len(items)
            selected_train_examples.extend(random.sample(items, n))
            pbar.update(1)
    
    print("Selecting test examples by category...")
    selected_test_examples = []
    with tqdm(total=len(test_category_map), desc="Selecting Test Categories", unit="categories") as pbar:
        for cat, items in test_category_map.items():
            n = int(len(items) / total_test * args.test_size)
            if n > len(items):
                n = len(items)
            selected_test_examples.extend(random.sample(items, n))
            pbar.update(1)
    
    # 如果因为四舍五入导致数量不够，可以再补齐
    if len(selected_train_examples) < args.train_size:
        all_train_examples = []
        for items in train_category_map.values():
            all_train_examples.extend(items)
        remaining_examples = [ex for ex in all_train_examples if ex not in selected_train_examples]
        if remaining_examples:
            selected_train_examples.extend(random.sample(remaining_examples, 
                                                        min(args.train_size - len(selected_train_examples), 
                                                            len(remaining_examples))))
    
    if len(selected_test_examples) < args.test_size:
        all_test_examples = []
        for items in test_category_map.values():
            all_test_examples.extend(items)
        remaining_examples = [ex for ex in all_test_examples if ex not in selected_test_examples]
        if remaining_examples:
            selected_test_examples.extend(random.sample(remaining_examples,
                                                       min(args.test_size - len(selected_test_examples),
                                                           len(remaining_examples))))
    
    # 截取到目标大小并打乱
    selected_train_examples = selected_train_examples[:args.train_size]
    selected_test_examples = selected_test_examples[:args.test_size]
    random.shuffle(selected_train_examples)
    random.shuffle(selected_test_examples)
    
    print(f"最终选择的训练样本数: {len(selected_train_examples)}")
    print(f"最终选择的测试样本数: {len(selected_test_examples)}")
    
    # 现在处理选中的样本
    print("Processing selected training examples...")
    train_data = []
    with tqdm(total=len(selected_train_examples), desc="Processing Train Examples", unit="examples") as pbar:
        for idx, example in enumerate(selected_train_examples):
            train_data.extend(make_map_fn(instruction, item_pool, args)(example, idx))
            pbar.update(1)
    
    print("Processing selected test examples...")
    test_data = []
    with tqdm(total=len(selected_test_examples), desc="Processing Test Examples", unit="examples") as pbar:
        for idx, example in enumerate(selected_test_examples):
            test_data.extend(make_map_fn(instruction, item_pool, args)(example, idx))
            pbar.update(1)
    
    from collections import Counter

    def print_category_stats(data, name):
        cat_counter = Counter([d["extra_info"]["category"] for d in data])
        print(f"{name} 各类别数量统计：")
        for cat, count in cat_counter.items():
            print(f"  {cat}: {count}")
        print(f"  总计: {sum(cat_counter.values())}")

    print_category_stats(train_data, "训练集")
    print_category_stats(test_data, "测试集")
    
    print("Creating final datasets...")
    train_dataset = datasets.Dataset.from_list(train_data)
    test_dataset = datasets.Dataset.from_list(test_data)

    train_dataset.to_parquet(os.path.join(args.local_dir, '{}_train_candidates_wo_history.parquet'.format(args.domain)))
    test_dataset.to_parquet(os.path.join(args.local_dir, '{}_test_candidates_wo_history.parquet'.format(args.domain)))
    print('Done!')
    return train_dataset, test_dataset
if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--local_dir', default='./data')
    parser.add_argument('--domain', default='book')
    parser.add_argument('--src_file_path', default='./data/RecBench+_book_rl_dataset.csv')
    parser.add_argument('--item_pool_path', default='./data/books.dat')
    parser.add_argument('--k', type=int, default=19)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--train_size', type=int, default=5000)
    parser.add_argument('--test_size', type=int, default=3000)


    args = parser.parse_args()

    main(args)
    
