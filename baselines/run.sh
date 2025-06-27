#!/bin/bash

# 简化的模型回复生成和评估脚本

# 生成回复
# python3 baselines/generate.py \
#     --model_name deepseek-reasoner \
#     --api_key sk-67036ea6269245f8885686dd3d261260 \
#     --base_url https://api.deepseek.com \
#     --data_path data/movie_test_candidates.parquet \
#     --num_samples 10 \
#     --output_file responses.json \
#     --max_workers 10

python3 baselines/generate.py \
    --model_name gpt-4o \
    --api_key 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 \
    --base_url https://api.openai.com/v1/responses \
    --data_path data/movie_test_candidates.parquet \
    --num_samples 10 \
    --output_file gpt-4o.json \
    --max_workers 10

# # 评估回复
# python3 evaluate_simple.py \
#     --responses_file responses.json \
#     --output_file evaluation_results.json 