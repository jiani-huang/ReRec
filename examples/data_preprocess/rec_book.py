from argparse import ArgumentParser
from rec_with_history import main as rec_with_history_main
from rec_without_history import main as rec_without_history_main
from datasets import Dataset, concatenate_datasets
import os
import pandas as pd

def main(args_with_history, args_without_history):
    train_history_dataset, test_history_dataset = rec_with_history_main(args_with_history)
    # 输出前5条数据
    # print(train_history_dataset[:5])
    # print(test_history_dataset[:5])
    # print("*"*50)
    train_without_history_dataset, test_without_history_dataset = rec_without_history_main(args_without_history)
    # test_without_history_df = pd.read_parquet('/home/hjn/verl/data/movie_test_candidates.parquet')
    # test_without_history_dataset = Dataset.from_pandas(test_without_history_df)
    # 输出前5条数据
    # print(train_without_history_dataset[:5])
    # print(test_without_history_dataset[:5])
    # print("*"*50)
    # 合并train数据集
    train_dataset = concatenate_datasets([train_history_dataset, train_without_history_dataset])
    test_dataset = concatenate_datasets([test_history_dataset, test_without_history_dataset])

    # 打乱数据集
    train_dataset = train_dataset.shuffle(seed=args_with_history.seed)
   
    # 保存数据集
    train_dataset.to_parquet(os.path.join(args_with_history.local_dir, f'{args_with_history.domain}_train_w_and_wo_history.parquet'))
    test_dataset.to_parquet(os.path.join(args_with_history.local_dir, f'{args_with_history.domain}_test_w_and_wo_history.parquet'))
    # test_history_dataset.to_parquet(os.path.join(args_with_history.local_dir, f'{args_with_history.domain}_test_history.parquet'))
    # test_without_history_dataset.to_parquet(os.path.join(args_with_history.local_dir, f'{args_with_history.domain}_test_without_history.parquet'))

if __name__ == '__main__':
    parser = ArgumentParser()
    parser.add_argument('--local_dir', default='./data')
    parser.add_argument('--domain', default='book')
    parser.add_argument('--src_file_path', default='./data/RecBench+_book_rl_dataset.csv')
    parser.add_argument('--item_pool_path', default='./data/books.dat')
    parser.add_argument('--k', type=int, default=19)
    parser.add_argument('--hard_neg_num', type=int, default=3)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--train_size', type=int, default=5000)
    parser.add_argument('--test_size', type=int, default=3000)


    args = parser.parse_args()
    args_with_history = args
    args_without_history = args
    main(args_with_history, args_without_history)