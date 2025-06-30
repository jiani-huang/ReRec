import torch
from typing import List
from transformers import PreTrainedTokenizer
import re
import warnings
import math
from verl.utils.reward_score.rec import extract_recommendation

def _create_flexible_pattern(item: str) -> str:
    '''删除末尾的括号和年份'''
    return re.sub(r'\s*\([0-9]{4}\)\s*$', '', item)

def compute_token_score(
    valid_response_ids: torch.Tensor,
    ground_truth: str,
    response_reward: float,
    tokenizer: PreTrainedTokenizer,
    min_token_reward_ratio: float = 0.5,
    max_token_reward_ratio: float = 1.0,
    mode: str = "rule",
) -> tuple[torch.Tensor, list]:
    """
    计算每个token的reward分数。
    
    Args:
        valid_response_ids: response的token ids
        ground_truth: 分号分隔的ground truth items
        response_reward: 整体response的reward分数
        tokenizer: 用于token解码的tokenizer
        min_token_reward_ratio: token reward的最小比例
        max_token_reward_ratio: token reward的最大比例
        mode: 评分模式，可选 "decrease" 或 "rule"
        
    Returns:
        tuple[torch.Tensor, list]: 每个token的reward分数和token位置
    """
    if mode == "decrease":
        return compute_token_score_decrease(
            valid_response_ids, ground_truth, response_reward, 
            tokenizer, min_token_reward_ratio, max_token_reward_ratio
        )
    elif mode == "rule":
        return compute_token_score_rule(
            valid_response_ids, ground_truth, response_reward,
            tokenizer, min_token_reward_ratio, max_token_reward_ratio
        )
    else:
        raise ValueError(f"Unknown mode: {mode}")

def compute_token_score_decrease(
    valid_response_ids: torch.Tensor,
    ground_truth: str,
    response_reward: float,
    tokenizer: PreTrainedTokenizer,
    min_token_reward_ratio: float = 0.5,
    max_token_reward_ratio: float = 1.0,
    mode = "linear"
) -> tuple[torch.Tensor, list]:
    """
    使用decrease模式计算每个token的reward分数。
    奖励会随着与ground truth items的距离平滑下降，直到达到最小值。
    """
    # 将ground truth转换为items列表
    gt_items = [item.strip() for item in ground_truth.split(";") if item.strip()]
    
    # 初始化token scores
    token_scores = torch.ones_like(valid_response_ids, dtype=torch.float32) * response_reward
    
    # 如果没有ground truth items，直接返回reward,即所有token的reward都为response_reward
    if not gt_items:
        return token_scores, []
        
    # 将response token ids转换为字符串
    response_str = tokenizer.decode(valid_response_ids, skip_special_tokens=True)
    
    # 对每个ground truth item，找到其在response中的位置
    gt_positions = []
    for item in gt_items:
        matches = list(re.finditer(item, response_str, re.IGNORECASE))
        for match in matches:
            start_idx = match.start()
            end_idx = match.end()
            gt_positions.append((start_idx, end_idx))
    
    # 如果没找到任何匹配，直接返回所有token的reward都为response_reward
    if not gt_positions:
        return token_scores, []
    
    # 重写字符到token的映射逻辑
    char_to_token_map = []
    current_pos = 0
    
    # 解码所有token
    tokens = [tokenizer.decode([id_]) for id_ in valid_response_ids]
    
    # 为每个token创建字符映射
    for token_idx, token in enumerate(tokens):
        token_len = len(token)
        for _ in range(token_len):
            char_to_token_map.append(token_idx)
            current_pos += 1
    
    # 将字符位置转换为token位置
    token_positions = []
    for start_char, end_char in gt_positions:
        if start_char < len(char_to_token_map) and end_char <= len(char_to_token_map):
            start_token = char_to_token_map[start_char]
            end_token = char_to_token_map[end_char - 1] + 1
            token_positions.append((start_token, end_token))
        else:
            if start_char >= len(char_to_token_map):
                start_char = len(char_to_token_map) - 1
            if end_char > len(char_to_token_map):
                end_char = len(char_to_token_map)
            if start_char < end_char:  # 确保位置有效
                start_token = char_to_token_map[start_char]
                end_token = char_to_token_map[end_char - 1] + 1
                token_positions.append((start_token, end_token))
    
    # 计算每个token到最近ground truth item的距离
    all_min_distances = []
    for token_idx in range(len(valid_response_ids)):
        min_distance = float('inf')
        for start_token, end_token in token_positions:
            if start_token <= token_idx < end_token:
                min_distance = 0
                break
            if token_idx < start_token:
                distance = abs(token_idx - start_token)
            else:
                distance = abs(token_idx - (end_token - 1))
            min_distance = min(min_distance, distance)
        all_min_distances.append(min_distance)
    
    # 计算每个token的reward
    for token_idx in range(len(valid_response_ids)):
        min_distance = all_min_distances[token_idx]
        
        # 根据距离计算reward ratio
        if min_distance == 0:
            ratio = max_token_reward_ratio
        else:
            # 使用指数衰减函数实现平滑下降
            # 当距离为0时，ratio = max_ratio
            # 当距离趋近于无穷大时，ratio趋近于min_ratio
            if mode=="exp":
                decay_rate = 0.03  # 控制下降速度的参数
                ratio = min_token_reward_ratio + (max_token_reward_ratio - min_token_reward_ratio) * math.exp(-decay_rate * min_distance)
            elif mode=="linear":
                max_distance = max(all_min_distances)
                normalized_distance = min_distance / max_distance
                # 线性插值计算ratio
                ratio = max_token_reward_ratio - normalized_distance * (max_token_reward_ratio - min_token_reward_ratio)
            else:
                raise ValueError(f"Unknown mode: {mode}")
        
        token_scores[token_idx] = ratio * response_reward

    return token_scores, token_positions

def compute_token_score_rule(
    valid_response_ids: torch.Tensor,
    ground_truth: str,
    response_reward: float,
    tokenizer: PreTrainedTokenizer,
    min_token_reward_ratio: float = 0.5,
    max_token_reward_ratio: float = 1.0,
) -> tuple[torch.Tensor, list]:
    """
    使用rule模式计算每个token的reward分数。
    将回答分为推荐部分和推理部分：
    - 推荐部分：只有第一个box中ground truth items对应的token给max_token_reward_ratio，其他给min
    - 推理部分：按换行符分段，含有ground truth items的段落给max，其他段落给min
    """
    
    # 初始化token scores
    token_scores = torch.ones_like(valid_response_ids, dtype=torch.float32) * response_reward

    # 将response token ids转换为字符串
    response_str = tokenizer.decode(valid_response_ids, skip_special_tokens=True)
    recommendation = extract_recommendation(solution_str=response_str)
    
    # 如果没有ground truth items，直接返回reward
    if not recommendation or not ground_truth:
        return token_scores, []
    
    # 解码所有token
    tokens = [tokenizer.decode([id_]) for id_ in valid_response_ids]
    
    # 创建字符到token的映射
    char_to_token_map = []
    for token_idx, token in enumerate(tokens):
        token_len = len(token)
        for _ in range(token_len):
            char_to_token_map.append(token_idx)
    
    # 初始化所有token的分数为max
    token_scores = torch.ones_like(valid_response_ids, dtype=torch.float32) * max_token_reward_ratio * response_reward
    fuzzy_recommendation = _create_flexible_pattern(recommendation)
    # 判断recommendation和ground_truth是否一致
    rec_match_gt = (recommendation.strip().lower() == ground_truth.strip().lower() or fuzzy_recommendation in ground_truth.strip().lower()) if recommendation and ground_truth else False

    # 处理推理部分
    # 按换行符分段
    paragraphs = response_str.split('\n')
   
    current_char_pos = 0
    
    # print("recommendation: ", recommendation)
    # print("fuzzy_recommendation: ", fuzzy_recommendation)
    # print("recommendation in paragraphs: ", rec_match_gt)
    if not rec_match_gt:
        for paragraph in paragraphs:
            paragraph_len = len(paragraph)
            if paragraph_len == 0:
                current_char_pos += 1  # 跳过换行符
                continue
            if '\\boxed' in paragraph:
                current_char_pos += paragraph_len + 1
                continue
            # print("paragraph: ", paragraph)
            if fuzzy_recommendation in paragraph or recommendation in paragraph:
                # 将段落字符位置转换为token位置
                if current_char_pos < len(char_to_token_map):
                    start_token = char_to_token_map[current_char_pos]
                    end_char_pos = current_char_pos + paragraph_len
                    if end_char_pos <= len(char_to_token_map):
                        end_token = char_to_token_map[end_char_pos - 1] + 1
                    for token_idx in range(start_token, end_token):
                        token_scores[token_idx] = min_token_reward_ratio * response_reward
            current_char_pos += paragraph_len + 1
    return token_scores, []

