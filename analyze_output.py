import json
import re
from collections import Counter
from typing import List, Tuple

def extract_boxed_items(output: str) -> List[str]:
    """提取boxed中的items"""
    boxed_pattern = r"\\boxed{([^}]+)}"
    match = re.search(boxed_pattern, output)
    if match:
        items = [item.strip() for item in match.group(1).split(';')]
        return items
    return []

def count_items_in_reasoning(output: str, items: List[str]) -> Counter:
    """计算每个item在推理部分出现的次数"""
    # 移除boxed部分
    reasoning = re.sub(r"\\boxed{([^}]+)}", '', output)
    # 计算每个item出现的次数
    counts = Counter()
    for item in items:
        counts[item] = reasoning.count(item)
        if counts[item] > 50:
            print(f"output: {output}, item: {item}, count: {counts[item]}")
    return counts

def analyze_outputs(file_path: str) -> Tuple[float, dict]:
    """分析所有outputs"""
    item_counts = Counter()
    sample_count = 0
    from collections import defaultdict
    sample_count_dict = defaultdict(int)

    
    
    with open(file_path, 'r') as f:
        for line in f:
            data = json.loads(line)
            output = data['output']
            items = extract_boxed_items(output)
            sample_count += 1
            # print(items)
            
            if items:
                counts = count_items_in_reasoning(output, items)
                item_counts.update(counts)
                sample_count_dict[sum(counts.values())] += 1
    
    # 计算平均值
    avg_count = sum(item_counts.values()) / sample_count if sample_count > 0 else 0
    
    
    
    
    
    return avg_count, sample_count_dict

def main():
    file_path = 'logs/qwen2.5-3b-instruct-tapo-rule-fix-repeat/1.jsonl'
    avg_count, sample_count_dict = analyze_outputs(file_path)
    
    print(f"推理部分出现items的平均次数: {avg_count:.2f}")
    # 对sample_count_dict进行排序
    sorted_sample_count_dict = sorted(sample_count_dict.items(), key=lambda x: x[0])
    for item, count in sorted_sample_count_dict:
        print(f"推理过程中出现{item}次item的样本数: {count}")

if __name__ == "__main__":
    main() 