import torch
from typing import List
from transformers import PreTrainedTokenizer
import re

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
) -> torch.Tensor:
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
        torch.Tensor: 每个token的reward分数
    """
    # 将ground truth转换为items列表
    gt_items = [item.strip() for item in ground_truth.split(";") if item.strip()]
    
    # 初始化token scores
    token_scores = torch.ones_like(valid_response_ids, dtype=torch.float32) * min_token_reward_ratio * response_reward
    
    # 如果没有ground truth items，直接返回最小reward
    if not gt_items:
        return token_scores
        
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
    
    # 如果没找到任何匹配，返回最小reward
    if not gt_positions:
        return token_scores
    
    # 将字符级别的位置转换为token级别的位置
    token_positions = []
    response_chars = list(response_str)
    char_to_token_map = []
    current_token_idx = 0
    current_token = ""
    
    for char_idx, char in enumerate(response_chars):
        current_token += char
        decoded_token = tokenizer.decode(valid_response_ids[current_token_idx])
        if current_token == decoded_token:
            for _ in range(len(current_token)):
                char_to_token_map.append(current_token_idx)
            current_token = ""
            current_token_idx += 1
    
    # 将字符位置转换为token位置
    for start_char, end_char in gt_positions:
        if start_char < len(char_to_token_map) and end_char <= len(char_to_token_map):
            start_token = char_to_token_map[start_char]
            end_token = char_to_token_map[end_char - 1] + 1
            token_positions.append((start_token, end_token))
    
    # 计算每个token的reward
    for token_idx in range(len(valid_response_ids)):
        # 找到最近的ground truth token的距离
        min_distance = float('inf')
        for start_token, end_token in token_positions:
            if start_token <= token_idx < end_token:
                # token在ground truth范围内
                min_distance = 0
                break
            # 计算到最近的ground truth token的距离
            distance = min(abs(token_idx - start_token), abs(token_idx - (end_token - 1)))
            min_distance = min(min_distance, distance)
        
        # 根据距离计算reward ratio
        if min_distance == 0:
            ratio = max_token_reward_ratio
        else:
            # 线性衰减
            max_distance = len(valid_response_ids)
            ratio = max(
                min_token_reward_ratio,
                max_token_reward_ratio - (max_token_reward_ratio - min_token_reward_ratio) * (min_distance / max_distance)
            )
        
        token_scores[token_idx] = ratio * response_reward
    
    return token_scores
