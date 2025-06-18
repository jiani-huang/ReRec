import json
import numpy as np
from typing import List, Dict, Tuple
import re

def load_jsonl(file_path: str) -> List[Dict]:
    """加载JSONL文件并返回数据列表"""
    data = []
    with open(file_path, 'r', encoding='utf-8') as f:
        for line in f:
            data.append(json.loads(line.strip()))
    return data
def get_movie_titles(movies):

    predicted_movie_titles = [movie.strip().strip('\'').strip('"') for movie in movies]

    predicted_movie_titles = [re.sub(r'\s\(\d{4}\)$', '', movie.strip()).strip() for movie in predicted_movie_titles]
    return predicted_movie_titles

def extract_recommendation(output: str) -> str:
    """从输出中提取推荐项目"""
    # 使用正则表达式匹配 \boxed{...} 中的内容
    match = re.search(r'\\boxed{(.*?)}', output)
    if match:
        return list(set(match.group(1).split(';')))
    return "未找到推荐项目"

def calculate_average_metrics(data: List[Dict]) -> Dict[str, float]:
    """计算所有指标的平均值"""
    metrics = ['precision@k', 'recall@k', 'f1@k', 'ndcg@k', 'diversity', 'score', 'format']
    averages = {}
    
    for metric in metrics:
        values = [item.get(metric, 0) for item in data]
        averages[metric] = np.mean(values)
    
    return averages

def find_special_cases(file1_data: List[Dict], file2_data: List[Dict]) -> Tuple[List[Dict], float]:
    """找出在file2中precision低但ndcg更高的样本"""
    special_cases = []
    
    for i, (item1, item2) in enumerate(zip(file1_data, file2_data)):
        if (item2.get('precision@k', 0) < item1.get('precision@k', 0) and 
            item2.get('ndcg@k', 0) > item1.get('ndcg@k', 0)):
            special_cases.append({
                'index': i,
                'file1_precision': item1.get('precision@k', 0),
                'file2_precision': item2.get('precision@k', 0),
                'file1_ndcg': item1.get('ndcg@k', 0),
                'file2_ndcg': item2.get('ndcg@k', 0),
                'input': item1.get('input', ''),
                'file1_recommendation': get_movie_titles(extract_recommendation(item1.get('output', ''))),
                'file2_recommendation': get_movie_titles(extract_recommendation(item2.get('output', '')))
            })
    
    percentage = (len(special_cases) / len(file1_data)) * 100 if file1_data else 0
    return special_cases, percentage

def main():
    # 文件路径
    file1_path = "logs/qwen2.5-3b-instruct-tapo-rule-lengthpenalty/155.jsonl"
    file2_path = "logs/qwen2.5-3b-instruct-grpo/155.jsonl"
    
    # 加载数据
    file1_data = load_jsonl(file1_path)
    file2_data = load_jsonl(file2_path)
    
    # 计算平均指标
    file1_avg = calculate_average_metrics(file1_data)
    file2_avg = calculate_average_metrics(file2_data)
    
    print("文件1的平均指标：")
    for metric, value in file1_avg.items():
        print(f"{metric}: {value:.4f}")
    
    print("\n文件2的平均指标：")
    for metric, value in file2_avg.items():
        print(f"{metric}: {value:.4f}")
    
    # 找出特殊情况
    special_cases, percentage = find_special_cases(file1_data, file2_data)
    
    print(f"\n特殊情况统计：")
    print(f"总数：{len(special_cases)}")
    print(f"占比：{percentage:.2f}%")
    
    # 打印前3个示例
    print("\n前20个示例：")
    for i, case in enumerate(special_cases[:20]):
        print(f"\n示例 {i+1}:")
        print(f"索引: {case['index']}")
        print(f"文件1 precision: {case['file1_precision']:.4f}")
        print(f"文件2 precision: {case['file2_precision']:.4f}")
        print(f"文件1 ndcg: {case['file1_ndcg']:.4f}")
        print(f"文件2 ndcg: {case['file2_ndcg']:.4f}")
        print(f"输入: {case['input'][:200]}...")
        print(f"文件1推荐: {case['file1_recommendation']}")
        print(f"文件2推荐: {case['file2_recommendation']}")

if __name__ == "__main__":
    main() 