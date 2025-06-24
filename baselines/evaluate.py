#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
简化的模型回复评估脚本
"""

import json
import numpy as np
import argparse
from tqdm import tqdm

# 导入评估函数
import sys
sys.path.append('/home/hjn/verl')
from verl.utils.reward_score.rec import compute_score

def load_responses(responses_file: str):
    """
    加载响应结果
    
    Args:
        responses_file: 响应结果文件路径
        
    Returns:
        响应结果列表
    """
    print(f"正在加载响应结果: {responses_file}")
    
    with open(responses_file, 'r', encoding='utf-8') as f:
        responses = json.load(f)
    
    print(f"加载了 {len(responses)} 个响应结果")
    return responses

def evaluate_single_response(response_data):
    """
    评估单个响应
    
    Args:
        response_data: 响应数据
        
    Returns:
        评估结果
    """
    if response_data['status'] == 'error':
        return {
            'id': response_data['id'],
            'score': 0.0,
            'status': 'error'
        }
    
    try:
        # 使用标准评估函数
        score_type = ['format', 'recommendation', 'diversity', 'qas', 'ias']
        metrics = compute_score(response_data['response'], response_data['ground_truth'], 
                              score_type=score_type)
        
        return {
            'id': response_data['id'],
            'score': metrics.get('score', 0.0),
            'metrics': metrics,
            'status': 'success'
        }
        
    except Exception as e:
        print(f"评估样本 {response_data['id']} 时出错: {e}")
        return {
            'id': response_data['id'],
            'score': 0.0,
            'status': 'evaluation_error',
            'error': str(e)
        }

def evaluate_responses(responses_file: str, output_file: str = None):
    """
    评估响应结果
    
    Args:
        responses_file: 响应结果文件路径
        output_file: 评估结果输出文件路径
        
    Returns:
        评估结果列表
    """
    # 加载响应结果
    responses = load_responses(responses_file)
    
    # 存储评估结果
    evaluation_results = []
    
    # 逐个评估
    for response_data in tqdm(responses, desc="评估进度"):
        result = evaluate_single_response(response_data)
        evaluation_results.append(result)
    
    # 计算统计信息
    calculate_statistics(evaluation_results)
    
    # 保存评估结果
    if output_file:
        save_evaluation_results(evaluation_results, output_file)
        print(f"评估结果已保存到: {output_file}")
    
    return evaluation_results

def save_evaluation_results(results, file_path):
    """保存评估结果到文件"""
    with open(file_path, 'w', encoding='utf-8') as f:
        json.dump(results, f, ensure_ascii=False, indent=2)

def calculate_statistics(results):
    """
    计算统计信息
    
    Args:
        results: 评估结果列表
    """
    successful_results = [r for r in results if r['status'] == 'success']
    
    if not successful_results:
        print("没有成功的评估结果")
        return
    
    # 计算分数统计
    scores = [r['score'] for r in successful_results]
    avg_score = np.mean(scores)
    std_score = np.std(scores)
    
    # 打印结果
    print("\n" + "="*50)
    print("模型回复评估结果")
    print("="*50)
    print(f"总样本数: {len(results)}")
    print(f"成功评估数: {len(successful_results)}")
    print(f"平均分数: {avg_score:.3f} ± {std_score:.3f}")
    print(f"最高分数: {max(scores):.3f}")
    print(f"最低分数: {min(scores):.3f}")

def main():
    parser = argparse.ArgumentParser(description='简化的模型回复评估')
    parser.add_argument('--responses_file', type=str, required=True, help='响应结果文件路径')
    parser.add_argument('--output_file', type=str, default=None, help='评估结果输出文件路径')
    
    args = parser.parse_args()
    
    # 评估响应
    evaluate_responses(args.responses_file, args.output_file)

if __name__ == "__main__":
    main() 