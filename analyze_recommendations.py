import json
import re
from collections import Counter
from typing import List, Dict

def extract_recommendation(solution_str: str) -> List[str]:
    """Extract the recommendation items from the solution string."""
    answer_pattern = r'\\boxed{([^}]+)}'
    match = re.finditer(answer_pattern, solution_str, re.DOTALL)
    matches = list(match)
    
    if not matches:
        return []
    
    # Get the first match and split by semicolon
    items = matches[0].group(1).strip().split(';')
    # Clean up each item
    items = [item.strip() for item in items if item.strip()]
    items = list(set(items))
    return items

def analyze_recommendations(file_path: str) -> Dict:
    """Analyze the distribution of recommendation items."""
    item_counts = []
    
    with open(file_path, 'r', encoding='utf-8') as f:
        for line in f:
            data = json.loads(line)
            items = extract_recommendation(data['output'])
            item_counts.append(len(items))
    
    # Count the frequency of each item count
    count_distribution = Counter(item_counts)
    total_samples = len(item_counts)
    
    # Calculate percentages
    percentages = {
        count: (freq / total_samples) * 100 
        for count, freq in count_distribution.items()
    }
    
    # Calculate average number of items
    avg_items = sum(item_counts) / total_samples if total_samples > 0 else 0
    
    return {
        'total_samples': total_samples,
        'distribution': dict(count_distribution),
        'percentages': percentages,
        'average_items': avg_items
    }

def main():
    file_path = '/home/hjn/verl/logs/qwen2.5-3b-instruct-grpo-candidates-rerank-3/56.jsonl'
    results = analyze_recommendations(file_path)
    
    print(f"总样本数: {results['total_samples']}")
    print(f"平均items数量: {results['average_items']:.2f}")
    print("\n推荐items数量分布:")
    for count, freq in sorted(results['distribution'].items()):
        percentage = results['percentages'][count]
        print(f"{count}个items: {freq}个样本 ({percentage:.2f}%)")

if __name__ == "__main__":
    main() 