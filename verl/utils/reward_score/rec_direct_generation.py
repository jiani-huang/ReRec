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
import numpy as np
from sklearn.metrics import precision_score, recall_score
from typing import Dict, List
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry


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
    
    # If there are 2 or more matches, return the first one
    return matches[0].group(1).strip()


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
    

def calculate_recommendation_metrics(recommendation, ground_truth, k=5):
    """Calculate precision@k, recall@k, f1@k, ndcg@k and hit@k for recommendations.
    
    Args:
        recommendation: list of recommended items
        ground_truth: list of ground truth items
        k: number of top items to consider
        
    Returns:
        dict: Dictionary containing precision@k, recall@k, f1@k, ndcg@k and hit@k scores
    """
    # 只取前k个推荐
    recommendation = list(set(recommendation))[:k]
    ground_truth = list(set(ground_truth))
    
    # 计算precision@k
    hits = sum(1 for item in recommendation if item in ground_truth)
    precision_at_k = hits / min(len(recommendation), k) if k > 0 else 0.0
    
    # 计算recall@k
    recall_at_k = hits / len(ground_truth) if len(ground_truth) > 0 else 0.0
    
    # 计算f1@k
    f1_at_k = 2 * (precision_at_k * recall_at_k) / (precision_at_k + recall_at_k) if (precision_at_k + recall_at_k) > 0 else 0.0
    
    # 计算hit@k
    hit_at_k = 1.0 if hits > 0 else 0.0
    
    # 计算ndcg@k
    dcg = 0.0
    idcg = 0.0
    
    # 计算DCG
    for i, item in enumerate(recommendation):
        if item in ground_truth:
            dcg += 1.0 / np.log2(i + 2)  # i+2 because log2(1) = 0
            
    # 计算IDCG (理想情况下的DCG)
    for i in range(min(len(ground_truth), k)):
        idcg += 1.0 / np.log2(i + 2)
        
    ndcg_at_k = dcg / idcg if idcg > 0 else 0.0

    return {
        'precision@k': precision_at_k,
        'recall@k': recall_at_k,
        'f1@k': f1_at_k,
        'ndcg@k': ndcg_at_k,
        'hit@k': hit_at_k
    }


def recommendation_reward(solution_str, ground_truth, metrics='ndcg@k', k=5):
    """Recommendation reward for the solution string.
       ground_truth: ground truth recommended items
       metrics: precision@k, recall@k, f1@k, ndcg@k
       k: number of top items to consider
    """
    
    recommendation = extract_recommendation(solution_str=solution_str)
    if recommendation is None:
        return -0.5, {'precision@k': 0.0, 'recall@k': 0.0, 'f1@k': 0.0, 'ndcg@k': 0.0}
    # recommendation = get_movie_titles(recommendation.split(';'))
    # ground_truth = get_movie_titles(ground_truth.split(';'))
    recommendation = [i.strip().strip('\'').strip('"') for i in recommendation.split(';')]
    recommendation = list(set(recommendation))
    ground_truth = [i.strip().strip('\'').strip('"') for i in ground_truth.split(';')]
    ground_truth = list(set(ground_truth))
    metric_scores = calculate_recommendation_metrics(recommendation, ground_truth, k=k)
    metric_scores['recommendation'] = metric_scores[metrics]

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
    gt_penalty = 1 / (1 + np.exp(-5 * (gt_ratio - 0.5)))  # 使用sigmoid函数，中心点在0.5
    rewards -= gt_penalty

    # # 2.计算\boxed{}内容的占比
    # box_pattern = r"\\boxed{([^}]+)}"
    # box_matches = re.findall(box_pattern, solution_str, re.DOTALL)
    # box_length = sum(len(match) + len("\\boxed{\}") for match in box_matches)
    # box_ratio = box_length / total_chars if total_chars > 0 else 0
    # box_penalty = 1 / (1 + np.exp(-5 * (box_ratio - 0.5)))  # 使用sigmoid函数，中心点在0.5
    # rewards -= box_penalty
    # # print(f"box_penalty: {box_penalty}")

    # rewards -= max(gt_penalty, box_penalty)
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
        
        repeat_penalty = 1 / (1 + np.exp(-5 * (repeat_ratio - 0.5)))  # 使用sigmoid函数，中心点在0.5
        rewards -= repeat_penalty
        # print(f"repeat_penalty: {repeat_penalty}")
        # print(f"repeat_ratio: {repeat_ratio}")
    
    # 3. 对于过短的solution，给予惩罚
    min_expected_length = 512
    if len(solution_str) < min_expected_length:
        rewards -= (min_expected_length - len(solution_str)) / min_expected_length
    # rewards = max(rewards, 0.0)
    return rewards

def compute_qas_score(solution_str: str, ground_truth: str) -> float:
    # 配置重试策略
    retry_strategy = Retry(
        total=5,  # 最大重试次数
        backoff_factor=0.5,  # 重试间隔
        status_forcelist=[500, 502, 503, 504]  # 需要重试的HTTP状态码
    )
    
    # 创建session并配置重试策略
    session = requests.Session()
    adapter = HTTPAdapter(max_retries=retry_strategy)
    session.mount("http://", adapter)
    session.mount("https://", adapter)
    
    try:
        response = session.post(
            "http://localhost:8000/compute_qas",
            json={
                "solution_str": solution_str,
                "ground_truth": ground_truth
            },
            timeout=(5, 10)  # (连接超时, 读取超时)
        )
        
        if response.status_code == 200:
            return response.json()["qas_score"]
        else:
            print(f"Failed to compute QAS: {response.text}")
            return 0
    except requests.exceptions.RequestException as e:
        print(f"Request failed: {str(e)}")
        return 0
    finally:
        session.close()
    

def compute_ias_score(solution_str: str, ground_truth: str) -> float:
    # 配置重试策略
    retry_strategy = Retry(
        total=5,  # 最大重试次数
        backoff_factor=0.5,  # 重试间隔
        status_forcelist=[500, 502, 503, 504]  # 需要重试的HTTP状态码
    )
    
    # 创建session并配置重试策略
    session = requests.Session()
    adapter = HTTPAdapter(max_retries=retry_strategy)
    session.mount("http://", adapter)
    session.mount("https://", adapter)
    
    try:
        response = session.post(
            "http://localhost:9001/compute_ias",
            json={
                "solution_str": solution_str,
                "ground_truth": ground_truth
            },
            timeout=(5, 10)  # (连接超时, 读取超时)
        )
        
        if response.status_code == 200:
            return response.json()["ias_score"]
        else:
            print(f"Failed to compute IAS: {response.text}")
            return 0
    except requests.exceptions.RequestException as e:
        print(f"Request failed: {str(e)}")
        return 0
    finally:
        session.close()

def compute_score(solution_str: str, ground_truth: str, score_type=['format','recommendation'], k=5) -> Dict[str, float]:
    reward_weight = {
        'format': 0.1,
        'tool': 0.0,
        'recommendation': 1.0,
        'think_length': 0.1,
        'diversity': 0.1,
        'qas': 0.05,
        'ias': 0.05
    }
        
    solution_str = re.sub(r"\s*(<|>|/)\s*", r"\1", solution_str)  # handle qwen2.5vl-32b format
    
    reward_dict = {}
    reward_dict['format'] = format_reward(solution_str)
    reward_dict['think_length'] = think_length_reward(solution_str)

    reward_dict['recommendation'], all_recommendation_metrics = recommendation_reward(solution_str, ground_truth, k=k)
    reward_dict['diversity'] = diversity_reward(solution_str, ground_truth)
    if 'qas' in score_type:
        reward_dict['qas'] = compute_qas_score(solution_str, ground_truth)
    if 'ias' in score_type:
        reward_dict['ias'] = compute_ias_score(solution_str, ground_truth)

    reward_dict.update(all_recommendation_metrics)

    overall = 0.0
    for k,v in reward_weight.items():
        if k in score_type:
            overall += v * reward_dict[k]
    
    return_dict = {
        "score": overall,
        "format": reward_dict['format'],
        "precision@k": reward_dict['precision@k'],
        "recall@k": reward_dict['recall@k'],
        "f1@k": reward_dict['f1@k'],
        "ndcg@k": reward_dict['ndcg@k'],
        "hit@k": reward_dict['hit@k'],
        "diversity": reward_dict['diversity'],
    }
    if 'qas' in score_type:
        return_dict['qas'] = reward_dict['qas']
    if 'ias' in score_type:
        return_dict['ias'] = reward_dict['ias']
    return return_dict



def reward_func(data_source, solution_str, ground_truth, extra_info=None, k=5):
    if 'dual_graph_enhanced' in extra_info and extra_info['dual_graph_enhanced']:
        return compute_score(solution_str, ground_truth, score_type=['recommendation','ias'], k=k)
    else:
        return compute_score(solution_str, ground_truth, score_type=['recommendation'], k=k)

