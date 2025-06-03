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
import networkx as nx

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
    rewards -= gt_ratio * 3 # 线性惩罚：ground truth内容占比越高，惩罚越大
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
    
    # 3. 对于过短的solution，给予惩罚
    min_expected_length = 512
    if len(solution_str) < min_expected_length:
        rewards -= 0.5 * (min_expected_length - len(solution_str)) / min_expected_length
    
    return rewards



def compute_qas(G, recommended_item, target_items, epsilon=0.01):
    """
    Compute Query Alignment Score (QAS) for a recommended item against target items.
    
    Args:
        G (nx.Graph): Bipartite item-attribute graph.
        recommended_item (str): The recommended item.
        target_items (set/list): Set of target items.
        epsilon (float): Small constant for inverse degree centrality.
        
    Returns:
        float: QAS value.
    """
    def get_attribute_neighborhood(G, items, mode='recommendation'):
        """
        获取与items相连的属性集合
        
        Args:
            G (nx.Graph): Bipartite item-attribute graph.
            items: Single item (str) or set of items (set/list).
            mode (str): 'recommendation' 或 'target'，用于区分不同的处理模式
                - 'recommendation': 返回推荐item的所有属性
                - 'target': 返回target items的共享属性
            
        Returns:
            set: 根据mode返回相应的属性集合
        """
        if isinstance(items, str):
            items = {items}
        
        if mode == 'recommendation':
            # 推荐模式：返回所有属性
            attributes = set()
            for item in items:
                attributes.update(G.neighbors(item))
            return attributes
        else:  # mode == 'target'
            # 目标模式：返回共享属性
            shared_attributes = None
            for item in items:
                if item not in G.nodes:
                    # print(f"item not in G.nodes: {item}")
                    continue
                item_attributes = set(G.neighbors(item))
                if shared_attributes is None:
                    shared_attributes = item_attributes
                else:
                    shared_attributes = shared_attributes.intersection(item_attributes)
            return shared_attributes if shared_attributes is not None else set()
        
    
    if recommended_item not in G.nodes:
        # print(f"recommended_item not in G.nodes: {recommended_item}")
        return -1
    # Get attribute neighborhoods
    A_rec = get_attribute_neighborhood(G, recommended_item)
    # print(f"A_rec: {A_rec}")
    A_target = get_attribute_neighborhood(G, target_items, mode='target')
    # print(f"A_target: {A_target}")
    # Get shared attributes
    shared_attributes = A_rec.intersection(A_target)
    # print(f"shared_attributes: {shared_attributes}")
    # Compute weights for all attributes in A_target
    # weights = compute_attribute_weights(G, A_target, epsilon)
    
    # # Compute numerator and denominator
    # numerator = sum(weights[attr] for attr in shared_attributes)
    # denominator = sum(weights[attr] for attr in A_target)

    numerator = len(shared_attributes)
    denominator = len(A_target)
    
    # Avoid division by zero
    if denominator == 0:
        return 0.0
    return numerator / denominator

def compute_qas_score(solution_str: str, ground_truth: str) -> float:
    """
    计算推荐答案与目标答案之间的 Query Alignment Score (QAS)
    
    Args:
        solution_str (str): 包含推荐电影的答案字符串
        ground_truth (str): 包含目标电影的字符串，以分号分隔
        
    Returns:
        float: 平均 QAS 值
    """
    
    # 提取推荐电影和目标电影
    recommendation = extract_recommendation(solution_str)
    if recommendation is None:
        return 0
        
    recommended_items = get_movie_titles(recommendation.split(';'))
    target_items = get_movie_titles(ground_truth.split(';'))   
    
    # 加载图
    G = nx.read_gexf('data/item_attribute_graph.gexf')
    
    # 计算每个推荐电影的QAS并取平均值
    qas_scores = []
    for rec_item in recommended_items:
        qas = compute_qas(G, rec_item, target_items)
        qas_scores.append(qas)

    
    # 如果没有有效的QAS分数，返回0
    if not qas_scores or all(qas==-1 for qas in qas_scores):
        return 0
        
    # 对于QAS为-1的，将其设为非-1的平均值
    non_negative_qas_scores = [qas for qas in qas_scores if qas>=0]
    avg_qas = sum(non_negative_qas_scores) / len(non_negative_qas_scores)
    for qas in qas_scores:
        if qas==-1:
            qas_scores[qas_scores.index(qas)] = avg_qas
            
    assert all(qas>=0 for qas in qas_scores)
    return sum(qas_scores) / len(qas_scores)

def compute_score(solution_str: str, ground_truth: str, score_type=['format','recommendation','diversity']) -> Dict[str, float]:
    reward_weight = {
        'format': 0.1,
        'tool': 0.0,
        'recommendation': 0.7,
        'think_expression':0.0,
        'think_length': 0.1,
        'diversity': 0.2,
        'qas': 0.7
    }
        
    solution_str = re.sub(r"\s*(<|>|/)\s*", r"\1", solution_str)  # handle qwen2.5vl-32b format
    
    reward_dict = {}
    reward_dict['format'] = format_reward(solution_str)
    # reward_dict['tool'] = tool_reward(solution_str)
    reward_dict['think_length'] = think_length_reward(solution_str)
    reward_dict['think_expression'] = think_expression_reward(solution_str)

    reward_dict['recommendation'], all_recommendation_metrics = recommendation_reward(solution_str, ground_truth)
    reward_dict['diversity'] = diversity_reward(solution_str, ground_truth)
    reward_dict['qas'] = compute_qas_score(solution_str, ground_truth)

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
        "diversity": reward_dict['diversity'],
        "qas": reward_dict['qas']
    }


def reward_func(data_source, solution_str, ground_truth, extra_info=None):
    if 'dual_graph_enhanced' in extra_info and extra_info['dual_graph_enhanced']:
        return compute_score(solution_str, ground_truth, score_type=['format','recommendation','diversity','qas'])
    else:
        return compute_score(solution_str, ground_truth, score_type=['format','recommendation','diversity'])

