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


def evaluate_predictions(df: pd.DataFrame, pred_path: str, k=1) -> Dict[str, float]:
    """评估预测结果"""
    print("开始评估预测结果...")
    
    total_samples = len(df)
    all_metrics = []
    correct_predictions = []
    # 新增：用于分组统计
    group_metrics = {}

    for idx, row in df.iterrows():
        if idx % 100 == 0:
            print(f"处理进度: {idx}/{total_samples}")
        
        # 提取预测的推荐
        prediction = row.get('prediction', '')
        ground_truth = row['reward_model']['ground_truth']
        if "\\boxed{" in ground_truth:
            ground_truth = ground_truth.replace("\\boxed{", "").replace("}", "")
        
        
        metrics = eval(prediction, ground_truth, k=k)
        all_metrics.append(metrics)

        if metrics >= 1.0:
            correct_predictions.append(json.loads(row.to_json()))

        # 提取extra_info
        extra_info = row.get('extra_info', {})
        use_history = extra_info.get('with_history', False)
        difficulty_mode = extra_info.get('difficulty_mode', 'unknown')
        category = extra_info.get('category', 'unknown')

        # 分组统计
        if use_history not in group_metrics:
            group_metrics[use_history] = {}
        if use_history:
            if difficulty_mode not in group_metrics[use_history]:
                group_metrics[use_history][difficulty_mode] = {}
            if category not in group_metrics[use_history][difficulty_mode]:
                group_metrics[use_history][difficulty_mode][category] = []
            group_metrics[use_history][difficulty_mode][category].append(metrics)
        else:
            if category not in group_metrics[use_history]:
                group_metrics[use_history][category] = []
            group_metrics[use_history][category].append(metrics)
    
    avg_metrics = sum(all_metrics) / len(all_metrics)
    print(f"总体平均指标: {avg_metrics}")

    # 新增：分组平均指标输出
    for use_history, data in group_metrics.items():
        if use_history:
            for difficulty_mode, cat_dict in data.items():
                for category, metrics_list in cat_dict.items():
                    avg = sum(metrics_list) / len(metrics_list)
                    print(f"use_history={use_history}, difficulty_mode={difficulty_mode}, category={category} 样本数量: {len(metrics_list)} 平均指标: {avg}")
                # difficulty_mode下的平均
                all_difficult = [m for ml in cat_dict.values() for m in ml]
                if all_difficult:
                    avg = sum(all_difficult) / len(all_difficult)
                    print(f"use_history={use_history}, difficulty_mode={difficulty_mode} 样本数量: {len(all_difficult)} 总平均指标: {avg}")
            # use_history=True下的总平均
            all_with_history = [m for d in data.values() for ml in d.values() for m in ml]
            if all_with_history:
                avg = sum(all_with_history) / len(all_with_history)
                print(f"use_history={use_history} 样本数量: {len(all_with_history)} 总平均指标: {avg}")
        else:
            for category, metrics_list in data.items():
                avg = sum(metrics_list) / len(metrics_list)
                print(f"use_history={use_history}, category={category} 样本数量: {len(metrics_list)} 平均指标: {avg}")
            all_no_history = [m for ml in data.values() for m in ml]
            if all_no_history:
                avg = sum(all_no_history) / len(all_no_history)
                print(f"use_history={use_history} 样本数量: {len(all_no_history)} 总平均指标: {avg}")

    if correct_predictions:
        base, _ = os.path.splitext(pred_path)
        correct_path = f"{base}_correct.json"
        print(f"将 {len(correct_predictions)} 条正确预测保存到: {correct_path}")
        with open(correct_path, 'w', encoding='utf-8') as f:
            json.dump(correct_predictions, f, ensure_ascii=False, indent=2)

    return all_metrics


def main():
    parser = argparse.ArgumentParser(description="评估预测结果")
    parser.add_argument("--pred_path", type=str, default="/home/hjn/predictions/DeepSeek-R1-Distill-Qwen-7B_movie_predictions.json", help="预测结果文件路径")
    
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
    metrics = evaluate_predictions(df, args.pred_path, k=1)
    
    print("=" * 50)
    print("评估完成!")
    print("=" * 50)


if __name__ == "__main__":
    main() 