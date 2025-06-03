import json
import os
from collections import defaultdict
import numpy as np
import glob

def process_jsonl_files(directory_path):
    # 获取目录下所有的 jsonl 文件
    jsonl_files = glob.glob(os.path.join(directory_path, "*.jsonl"))
    
    # 用于存储每个文件的统计结果
    file_stats = {}
    
    for file_path in sorted(jsonl_files):
        file_name = os.path.basename(file_path)
        metrics = defaultdict(list)
        
        # 读取每个 JSONL 文件
        with open(file_path, 'r') as f:
            for line in f:
                try:
                    data = json.loads(line.strip())
                    # 收集所有数值类型的字段
                    for key, value in data.items():
                        if isinstance(value, (int, float)):
                            metrics[key].append(value)
                except json.JSONDecodeError:
                    print(f"警告：在文件 {file_name} 中发现无效的 JSON 行")
                    continue
        
        # 计算每个指标的均值
        file_stats[file_name] = {
            key: np.mean(values) for key, values in metrics.items()
        }
    
    return file_stats

def print_results(stats):
    # 获取所有指标名称
    all_metrics = set()
    for file_stats in stats.values():
        all_metrics.update(file_stats.keys())
    
    # 打印表头
    print("\n文件统计结果：")
    print("-" * 100)
    header = "文件名".ljust(20) + " | " + " | ".join(metric.ljust(15) for metric in sorted(all_metrics))
    print(header)
    print("-" * len(header))
    
    # 按照文件名中的数字排序
    sorted_files = sorted(stats.items(), key=lambda x: int(x[0].split('.')[0]))
    
    # 打印每个文件的统计结果
    for file_name, file_stats in sorted_files:
        row = file_name.ljust(20) + " | "
        row += " | ".join(
            f"{file_stats.get(metric, 'N/A'):15.4f}" if file_stats.get(metric) is not None 
            else "N/A".ljust(15) 
            for metric in sorted(all_metrics)
        )
        print(row)

if __name__ == "__main__":
    # 替换为你的目录路径
    directory_path = "/home/hjn/verl/logs/qwen2.5-3b-tapo-0529-diversity"
    
    # 处理文件并打印结果
    stats = process_jsonl_files(directory_path)
    print_results(stats)