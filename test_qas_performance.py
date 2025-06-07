import json
import time
import pandas as pd
import numpy as np
from verl.utils.reward_score.rec import compute_score
from tqdm import tqdm
def load_test_data():
    # 加载solution数据
    with open('/home/hjn/verl/logs/qwen2.5-3b-tapo-0602-lengthpenalty/227.jsonl', 'r') as f:
        solutions = [json.loads(line)['output'] for line in f]
    
    # 加载ground truth数据
    df = pd.read_parquet('/home/hjn/verl/data/movie_train.parquet')
    ground_truths = df['reward_model'].tolist()
    ground_truths = [gt['ground_truth'] for gt in ground_truths]

    print("Example solution: ", solutions[0])
    print("Example ground truth: ", ground_truths[0])
    
    return solutions, ground_truths

def test_performance(solutions, ground_truths, num_samples=10000):
    # 测试不使用QAS的情况
    start_time = time.time()

    for i in tqdm(range(min(num_samples, len(solutions)))):
        solution_str = solutions[i]
        ground_truth = ground_truths[i]
        _ = compute_score(solution_str, ground_truth, score_type=['format', 'recommendation', 'diversity'])
    time_without_qas = time.time() - start_time
    
    # 测试使用QAS的情况
    start_time = time.time()
    qas_scores = []

    for i in tqdm(range(min(num_samples, len(solutions)))):
        solution_str = solutions[i]
        ground_truth = ground_truths[i]
        result = compute_score(solution_str, ground_truth, score_type=['format', 'recommendation', 'diversity', 'qas'])
        qas_scores.append(result.get('qas', 0))
    time_with_qas = time.time() - start_time
    
    return {
        'time_without_qas': time_without_qas,
        'time_with_qas': time_with_qas,
        'samples_tested': min(num_samples, len(solutions)),
        'qas_stats': {
            'mean': np.mean(qas_scores),
            'max': np.max(qas_scores),
            'min': np.min(qas_scores)
        }
    }

def main():
    print("加载测试数据...")
    solutions, ground_truths = load_test_data()
    
    print("\n运行性能测试...")
    results = test_performance(solutions, ground_truths, num_samples=100)
    
    print("\n测试结果:")
    print(f"测试样本数: {results['samples_tested']}")
    print(f"不使用QAS的总耗时: {results['time_without_qas']:.2f}秒")
    print(f"使用QAS的总耗时: {results['time_with_qas']:.2f}秒")
    print(f"每个样本平均增加耗时: {(results['time_with_qas'] - results['time_without_qas'])/results['samples_tested']:.3f}秒")
    print("\nQAS分数统计:")
    print(f"平均值: {results['qas_stats']['mean']:.3f}")
    print(f"最大值: {results['qas_stats']['max']:.3f}")
    print(f"最小值: {results['qas_stats']['min']:.3f}")

if __name__ == "__main__":
    main() 