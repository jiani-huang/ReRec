#!/usr/bin/env python3
"""
评估预测结果的脚本
"""

import argparse
import json
import os
import sys
from pathlib import Path
from typing import List, Dict, Any
import numpy as np
import pandas as pd
import ast
import re

# 导入评估函数
sys.path.append('/home/hjn/verl')
from verl.utils.reward_score.rec import recommendation_reward

def eval(prediction,ground_truth,k=1):
    """评估预测结果"""
    reward_dict = {}
    reward_dict['recommendation'], all_recommendation_metrics = recommendation_reward(prediction,ground_truth,k=k)
    return all_recommendation_metrics["ndcg@k"]


def load_predictions(pred_path: str) -> pd.DataFrame:
    """加载预测结果文件"""
    print(f"正在加载预测结果: {pred_path}")
    try:
        if pred_path.endswith('.parquet'):
            df = pd.read_parquet(pred_path)
        elif pred_path.endswith('.json'):
            df = pd.read_json(pred_path)
        elif pred_path.endswith('.csv'):
            df = pd.read_csv(pred_path)
        else:
            raise ValueError(f"不支持的文件格式: {pred_path}")
        
        print(f"预测结果加载成功，共 {len(df)} 条记录")
        print(f"列名: {list(df.columns)}")
        return df
    except Exception as e:
        print(f"加载预测结果失败: {e}")
        sys.exit(1)


def evaluate_predictions(df: pd.DataFrame, k=1) -> Dict[str, float]:
    """评估预测结果"""
    print("开始评估预测结果...")
    
    total_samples = len(df)
    all_metrics = []
    
    for idx, row in df.iterrows():
        if idx % 100 == 0:
            print(f"处理进度: {idx}/{total_samples}")
        
        # 提取预测的推荐
        prediction = row.get('prediction', '')
        metrics = eval(prediction,row['reward_model']['ground_truth'],k=k)
        all_metrics.append(metrics)
    
    avg_metrics = sum(all_metrics) / len(all_metrics)
    print(f"平均指标: {avg_metrics}")
    return all_metrics




def main():
    parser = argparse.ArgumentParser(description="评估预测结果")
    parser.add_argument("--pred_path", type=str, default="predictions/ReQRec-book_movie_predictions.json", help="预测结果文件路径")
    
    args = parser.parse_args()
    
    # 检查文件路径
    if not os.path.exists(args.pred_path):
        print(f"错误: 预测结果文件不存在: {args.pred_path}")
        sys.exit(1)

    
    print("=" * 50)
    print("开始评估流程")
    print("=" * 50)
    
    # 1. 加载预测结果
    df = load_predictions(args.pred_path)
    
    # 2. 评估预测结果
    metrics = evaluate_predictions(df, k=1)
    
    print("=" * 50)
    print("评估完成!")
    print("=" * 50)


if __name__ == "__main__":
    main() 