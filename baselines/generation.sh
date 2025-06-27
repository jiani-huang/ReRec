#!/bin/bash

python3 baselines/generate_responses.py \
    --model_name deepseek-reasoner \
    --api_key sk-67036ea6269245f8885686dd3d261260 \
    --data_path data/movie_test_candidates.parquet \
    --num_samples 10 \
    --max_workers 10 \
    --output_file baselines/deepseek_r1_responses.json