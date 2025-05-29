import torch
from typing import List
from transformers import PreTrainedTokenizer
import re
import warnings

def _create_flexible_pattern(item: str) -> str:
    """
    创建灵活的匹配模式，处理以下情况：
    1. 年份可选：xxx (1998) -> xxx( \(\d{4}\))?
    2. 括号内容可选：xxx (yyy) -> xxx( \([^)]*\))?
    3. 空格灵活匹配：处理多个空格的情况
    """
    # 转义特殊字符
    item = re.escape(item)
    # 处理年份和括号
    item = re.sub(r'\\ \\\([0-9]{4}\\\)', r'(?:\ ?\([0-9]{4}\))?', item)
    item = re.sub(r'\\ \\\([^)]*\\\)', r'(?:\ ?\([^)]*\))?', item)
    # 处理空格
    item = re.sub(r'\\ ', r'\\s+', item)
    return item


def compute_token_score(
    valid_response_ids: torch.Tensor,
    ground_truth: str,
    response_reward: float,
    tokenizer: PreTrainedTokenizer,
    min_token_reward_ratio: float = 0.5,
    max_token_reward_ratio: float = 1.0,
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
        
    Returns:
        tuple[torch.Tensor, list]: 每个token的reward分数和token位置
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
        pattern = _create_flexible_pattern(item)
        matches = list(re.finditer(pattern, response_str, re.IGNORECASE))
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
            # print(f"Warning: Position {start_char}:{end_char} out of range (map length: {len(char_to_token_map)})")
            # 如果位置超出范围，可以选择使用最近的有效位置
            if start_char >= len(char_to_token_map):
                start_char = len(char_to_token_map) - 1
            if end_char > len(char_to_token_map):
                end_char = len(char_to_token_map)
            if start_char < end_char:  # 确保位置有效
                start_token = char_to_token_map[start_char]
                end_token = char_to_token_map[end_char - 1] + 1
                token_positions.append((start_token, end_token))
    
    
    # 计算每个token的reward
    # 首先计算所有token到最近gt token的距离
    all_min_distances = []
    
    for token_idx in range(len(valid_response_ids)):
        min_distance = float('inf') # NOTE:if token_positions is empty, min_distance is inf, which will lead to nan values in token_scores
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
    
    # 使用实际的最大距离作为max_distance
    # print("all_min_distances: ", all_min_distances)
    max_distance = max(all_min_distances)
    
    # 计算每个token的reward
    for token_idx in range(len(valid_response_ids)):
        min_distance = all_min_distances[token_idx]
        
        # 根据距离计算reward ratio
        if min_distance == 0:
            ratio = max_token_reward_ratio
        else:
            # 将距离归一化到 [0, 1] 区间
            normalized_distance = min_distance / max_distance
            # 线性插值计算ratio
            ratio = max_token_reward_ratio - normalized_distance * (max_token_reward_ratio - min_token_reward_ratio)
        
        token_scores[token_idx] = ratio * response_reward


    # if torch.isnan(token_scores).any():
    #     print("\n=== NaN Detection Debug Info ===")
    #     print(f"Response string: {response_str}")
    #     print(f"Ground truth: {ground_truth}")
    #     print(f"Response reward: {response_reward}")
    #     print("\nNaN tokens details:")
        
        # # 获取所有token及其解码结果
        # tokens = [tokenizer.decode([id_]) for id_ in valid_response_ids]
        
        # # 找出所有NaN的位置
        # nan_indices = torch.where(torch.isnan(token_scores))[0]
        
        # for idx in nan_indices:
        #     token = tokens[idx]
        #     # 找出这个token在原始字符串中的位置
        #     token_start_char = 0
        #     current_token_idx = 0
            
        #     # 重建token在原始字符串中的位置
        #     for char_idx, _ in enumerate(response_str):
        #         if current_token_idx == idx:
        #             token_start_char = char_idx
        #             break
        #         if char_idx < len(char_to_token_map) and char_to_token_map[char_idx] > current_token_idx:
        #             current_token_idx += 1
            
        #     print(f"\nToken index {idx}:")
        #     print(f"Token: '{token}'")
        #     print(f"Token score: {token_scores[idx]}")
        #     print(f"Position in response string: ~{token_start_char}")
        #     print(f"Context: '...{response_str[max(0, token_start_char-20):token_start_char]}[{token}]{response_str[token_start_char+len(token):token_start_char+len(token)+20]}...'")
            
        # print("\nDebug values:")
        # print(f"all_min_distances: {all_min_distances}")
        # print(f"max_distance: {max_distance}")
        # print(f"token_positions: {token_positions}")
        # print(f"min_token_reward_ratio: {min_token_reward_ratio}")
        # print(f"max_token_reward_ratio: {max_token_reward_ratio}")
        # print("="*30)
        


    return token_scores, token_positions

