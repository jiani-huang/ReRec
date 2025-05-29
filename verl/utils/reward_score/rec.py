# Copyright 2024 Bytedance Ltd. and/or its affiliates
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import re
from sklearn.metrics import precision_score, recall_score
from typing import Dict, List
import numpy as np


def format_reward(solution_str):
    """Format the reward for the solution string.
       
       Check if the solution follows the required format:
       1. Must contain at least one <think>...</think> section
       2. Must contain exactly one <recommendation>...</recommendation> section
       3. All tags must be properly closed and in valid_tags list
       
       Returns:
       - 1.0: if format is correct
       - -1.0: if format is incorrect
    """
    valid_tags = ['<think>', '</think>','<search>', '</search>', '<item retrieval>', '</item retrieval>','<search result>','</search result>','<item retrieval result>', '</item retrieval result>']
    
    # Check for required patterns
    # think_pattern = r"<think>([^<>]+)</think>"
    recommendation_pattern = r"\\boxed{([^}]+)}"
    if not re.search(recommendation_pattern, solution_str, re.DOTALL):  # Missing recommendation
        return -0.5
    else:
        return 0.5
    
    # Check if the solution ends with think+recommendation pattern, allowing whitespace
    # end_pattern = rf"{think_pattern}\s*{recommendation_pattern}\s*$"
    # end_match = re.search(end_pattern, solution_str, re.DOTALL)

    # reward = 1.0
    # # Check basic format requirements
    # if not end_match:  # Must end with think followed by recommendation
    #     if not re.search(think_pattern, solution_str, re.DOTALL):  # Missing think
    #         reward -= 0.5
    #     if not re.search(recommendation_pattern, solution_str, re.DOTALL):  # Missing recommendation
    #         reward -= 0.5
    #     if reward==1.0: # Has redundant content
    #         reward -= 0.3
                
    # return reward
    

def calculate_recommendation_metrics(recommendation, ground_truth):
    """Calculate precision, recall, and f1 score for recommendations.
    
    Args:
        recommendation: list of recommended items
        ground_truth: list of ground truth items
        
    Returns:
        dict: Dictionary containing precision, recall, and f1 scores
    """
    # Convert recommendation and ground_truth to binary arrays
    all_items = set(recommendation) | set(ground_truth)
    y_true = [1 if item in ground_truth else 0 for item in all_items]
    y_pred = [1 if item in recommendation else 0 for item in all_items]

    prec = precision_score(y_true, y_pred)
    rec = recall_score(y_true, y_pred)
    f1 = 2 * (prec * rec) / (prec + rec) if (prec + rec) > 0 else 0.0

    return {
        'precision': prec,
        'recall': rec,
        'f1': f1
    }


def recommendation_reward(solution_str, ground_truth, metrics='f1'):
    """Recommendation reward for the solution string.
       ground_truth: ground truth recommended items
       metrics: precision, recall, f1
    """

    def get_movie_titles(movies):

        predicted_movie_titles = [movie.strip().strip('\'').strip('"') for movie in movies]

        predicted_movie_titles = [re.sub(r'\s\(\d{4}\)$', '', movie.strip()).strip() for movie in predicted_movie_titles]
        return predicted_movie_titles


    def extract_recommendation(solution_str):
        """Extract the recommendation from the solution string."""
        answer_pattern = r'\\boxed{([^}]+)}'
        match = re.finditer(answer_pattern, solution_str, re.DOTALL)
        matches = list(match)
        
        # If there are 0 or exactly 1 matches, return None
        if not matches:
            return None
        
        # If there are 2 or more matches, return the last one
        return matches[-1].group(1).strip()
    
    recommendation = extract_recommendation(solution_str=solution_str)
    if recommendation is None:
        return -0.5, {'precision': 0.0, 'recall': 0.0, 'f1': 0.0}

    recommendation = get_movie_titles(recommendation.split(';'))
    ground_truth = get_movie_titles(ground_truth.split(';'))

    metric_scores = calculate_recommendation_metrics(recommendation, ground_truth)
    # metric_scores['recommendation'] = metric_scores[metrics] * 10 # NOTE: scale up the reward
    metric_scores['recommendation'] = metric_scores[metrics]

    # # hit
    # hit_score = 0.0
    # for item in ground_truth:
    #     if item in solution_str:
    #         hit_score += 1.0
    # hit_score = hit_score / len(ground_truth)
    # metric_scores['hit'] = hit_score
    # metric_scores['recommendation'] = max(hit_score, metric_scores[metrics])

    
    if metrics not in metric_scores:
        raise NotImplementedError(f"Metric '{metrics}' not implemented")
        
    return metric_scores['recommendation'], metric_scores


def think_length_reward(solution_str: str) -> float:
    rewards = 0.0
    # Check for required patterns
    # think_pattern = r"<think>([^<>]+)</think>"
    # # Find all occurrences
    max_len = 2048
    # think_matches = re.findall(think_pattern, solution_str, re.DOTALL)
    # if not think_matches:
    #     return rewards
    # match = think_matches[-1]
    
    think_content = solution_str
    length = len(think_content) 
    # rewards = a * np.tanh(b * length)
    rewards = length / max_len 

    return rewards

def think_expression_reward(solution_str: str) -> float:
    think_expressions = ['let me think', 'I need to check', 'wait', 'I should figure out', 'aha', 'I think', 'I am thinking']
    rewards = 0.0

    # Check for required patterns
    # think_pattern = r"<think>([^<>]+)</think>"
    # # Find all occurrences
    # think_matches = re.findall(think_pattern, solution_str, re.DOTALL)
    # if not think_matches:
    #     return rewards
    # match = think_matches[-1]
    think_content = solution_str
    for expression in think_expressions:
        if expression.lower() in think_content.lower():
            rewards += 0.1
    rewards = min(rewards, 1.0)
    return rewards

def diversity_reward(solution_str: str, ground_truth: str) -> float:
    rewards = 1.0  # 从1.0开始，根据多样性问题进行惩罚
    
    # 1. 计算与ground truth的重叠惩罚
    gt_items = set(ground_truth.split(';'))
    gt_items = {re.sub(r'\s\(\d{4}\)$', '', item.strip().strip('\'').strip('"')).strip() for item in gt_items}
    
    # 计算ground truth items在solution中的占比
    solution_lower = solution_str.lower()
    total_chars = len(solution_str)
    gt_chars_count = sum(len(item) * solution_lower.count(item_lower) for item, item_lower in zip(gt_items, [i.lower() for i in gt_items]))
    gt_ratio = gt_chars_count / total_chars if total_chars > 0 else 0
    rewards -= gt_ratio  # 线性惩罚：ground truth内容占比越高，惩罚越大
    # print(f"gt_ratio: {gt_ratio}")
    # 2. 计算答案内部token重复度惩罚
    tokens = solution_str.split()
    if tokens:
        # 计算token的重复率
        token_freq = {}
        for token in tokens:
            token = token.lower()
            token_freq[token] = token_freq.get(token, 0) + 1
        
        # 计算重复率
        repeat_ratio = 1 - (len(set(token.lower() for token in tokens)) / len(tokens)) 
        
        rewards -= 0.5 * (repeat_ratio)  # 线性惩罚
        # print(f"repeat_ratio: {repeat_ratio}")
    return rewards



def compute_score(solution_str: str, ground_truth: str, score_type=['format','recommendation','diversity']) -> Dict[str, float]:
    reward_weight = {
        'format': 0.1,
        'tool': 0.0,
        'recommendation': 0.7,
        'think_expression':0.0,
        'think_length': 0.1,
        'diversity': 0.2
    }
        
    solution_str = re.sub(r"\s*(<|>|/)\s*", r"\1", solution_str)  # handle qwen2.5vl-32b format
    
    reward_dict = {}
    reward_dict['format'] = format_reward(solution_str)
    # reward_dict['tool'] = tool_reward(solution_str)
    reward_dict['think_length'] = think_length_reward(solution_str)
    reward_dict['think_expression'] = think_expression_reward(solution_str)

    reward_dict['recommendation'], all_recommendation_metrics = recommendation_reward(solution_str, ground_truth)
    reward_dict['diversity'] = diversity_reward(solution_str, ground_truth)
    reward_dict.update(all_recommendation_metrics)

    overall = 0.0
    for k,v in reward_weight.items():
        if k in score_type:
            overall += v * reward_dict[k]

    return {
        "score": overall,
        "format": reward_dict['format'],
        "precision": reward_dict['precision'],
        "recall": reward_dict['recall'],
        "f1": reward_dict['f1'],
        "diversity": reward_dict['diversity']
    }

def reward_func(data_source, solution_str, ground_truth, extra_info=None):
    return compute_score(solution_str, ground_truth)