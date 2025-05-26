# Copyright 2024 Bytedance Ltd. and/or its affiliates
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""
Preprocess the recommendation dataset to parquet format
"""

import argparse
import os
import pandas as pd

from verl.utils.hdfs_io import copy, makedirs

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--local_dir", default="data/rec")
    parser.add_argument("--hdfs_dir", default=None)
    parser.add_argument("--data_dir", default="data", help="Directory containing input parquet files")

    args = parser.parse_args()

    data_source = "recommendation"

    # 读取parquet文件
    train_data = pd.read_parquet(os.path.join(args.data_dir, "movie_train.parquet"))
    test_data = pd.read_parquet(os.path.join(args.data_dir, "movie_test.parquet"))

    # 定义处理函数
    def process_data(df, split):
        processed_data = []
        for idx, row in df.iterrows():
            data = {
                "data_source": data_source,
                "prompt": [
                    {
                        "role": "user",
                        "content": row['problem'],  # 假设输入数据中有query字段
                    }
                ],
                "ability": "recommendation",
                "reward_model": {"style": "rule", "ground_truth": row['answer']},  # 假设输入数据中有label字段
                "extra_info": row['extra_info']
            }
            processed_data.append(data)
        return pd.DataFrame(processed_data)

    # 处理训练集和测试集
    processed_train = process_data(train_data, "train")
    processed_test = process_data(test_data, "test")

    # 创建输出目录
    os.makedirs(args.local_dir, exist_ok=True)

    # 保存处理后的数据
    processed_train.to_parquet(os.path.join(args.local_dir, "movie_train.parquet"))
    processed_test.to_parquet(os.path.join(args.local_dir, "movie_test.parquet"))

    # 如果指定了HDFS目录，则复制到HDFS
    if args.hdfs_dir is not None:
        makedirs(args.hdfs_dir)
        copy(src=args.local_dir, dst=args.hdfs_dir)
