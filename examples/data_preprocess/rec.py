"""
Preprocess the nq dataset to parquet format
"""

import pandas as pd
import re
import os
import datasets

import argparse


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--local_dir', default='./data')
    parser.add_argument('--domain', default='movie')
    parser.add_argument('--src_file_path', default='./data/planning_rl_dataset.csv')


    args = parser.parse_args()

    df = pd.read_csv(args.src_file_path)
    
    instruction = r'''Recommend 5 movies based on the user's query. You FIRST think about the step-by-step reasoning process as an internal monologue and then provide recommendations. The reasoning process should include detailed explanations for each item you recommend. The final recommendation MUST BE put in \boxed{}, for example \boxed{Do the Right Thing (1989); Bamboozled (2000); Clockers (1995)}.'''
    def make_map_fn():
        def process_fn(example, idx):

            data = {
                "data_source": "movie_recommendation",
                "prompt":[
                    {
                        "role": "user",
                        "content": instruction + "\nQuery: {}".format(example["query"])
                    }
                ],
                "reward_model":{
                    "style": "rule",
                    "ground_truth": ';'.join(eval(example['target items'])),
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
                    "user_history": example["user_history"]
                }
            }
            return data
        return process_fn

    dataset = datasets.Dataset.from_pandas(df)
    original_columns = dataset.column_names

    split_datasets = dataset.train_test_split(test_size=0.3, seed=42)
    train_dataset = split_datasets['train']
    test_dataset = split_datasets['test']
    
    train_dataset = train_dataset.map(function=make_map_fn(), with_indices=True)
    test_dataset = test_dataset.map(function=make_map_fn(), with_indices=True)
    # remove original columns
    train_dataset = train_dataset.remove_columns(original_columns)
    test_dataset = test_dataset.remove_columns(original_columns)


    train_dataset.to_parquet(os.path.join(args.local_dir, '{}_train.parquet'.format(args.domain)))
    test_dataset.to_parquet(os.path.join(args.local_dir, '{}_test.parquet'.format(args.domain)))
    print('Done!')
