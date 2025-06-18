import torch
from typing import List
from transformers import PreTrainedTokenizer
import re
import warnings
import math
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
    mode: str = "decrease",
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
    # 将ground truth转换为items列表
    gt_items = [item.strip() for item in ground_truth.split(";") if item.strip()]
    
    # 初始化token scores
    token_scores = torch.ones_like(valid_response_ids, dtype=torch.float32) * response_reward

    # 将response token ids转换为字符串
    response_str = tokenizer.decode(valid_response_ids, skip_special_tokens=True)
    
    # 如果没有ground truth items，直接返回reward
    if not gt_items or not [item for item in gt_items if item in response_str]:
        return token_scores, []
    
    # 解码所有token
    tokens = [tokenizer.decode([id_]) for id_ in valid_response_ids]
    
    # 创建字符到token的映射
    char_to_token_map = []
    for token_idx, token in enumerate(tokens):
        token_len = len(token)
        for _ in range(token_len):
            char_to_token_map.append(token_idx)
    
    # 初始化所有token的分数为min
    token_scores = torch.ones_like(valid_response_ids, dtype=torch.float32) * min_token_reward_ratio * response_reward
    
    # 记录推荐部分的token位置
    box_token_positions = set()
    
    # 处理推荐部分
    box_pattern = r'\\boxed{([^}]+)}'
    box_matches = list(re.finditer(box_pattern, response_str))
    
    for i, match in enumerate(box_matches):
        box_content = match.group(1)
        start_char = match.start()
        end_char = match.end() 
        
        # 记录第一个box之后所有的token位置，都不会再给max分数
        if start_char < len(char_to_token_map) and end_char <= len(char_to_token_map):
            start_token = char_to_token_map[start_char]
            end_token = char_to_token_map[end_char - 1] + 1
            for token_idx in range(start_token, max(end_token, len(char_to_token_map))):
                box_token_positions.add(token_idx)
        
        # 只处理第一个box
        if i == 0:
            # 将\boxed{和}的token位置设置max分数
            box_left_token = char_to_token_map[start_char+len("\\boxed{")]
            for token_idx in range(start_token, box_left_token):
                if token_idx < len(token_scores):  # 添加边界检查
                    token_scores[token_idx] = max_token_reward_ratio * response_reward
            if end_token < len(token_scores):  # 添加边界检查
                token_scores[end_token] = max_token_reward_ratio * response_reward
            
            # 在box内容中查找ground truth items
            for item in gt_items:
                pattern = _create_flexible_pattern(item)
                item_matches = list(re.finditer(pattern, box_content, re.IGNORECASE))
                for item_match in item_matches:
                    # 计算item在box内容中的相对位置
                    item_start = item_match.start()
                    item_end = item_match.end()
                    
                    # 转换为在整个response中的绝对位置
                    abs_start = start_char + item_start + len("\\boxed{")
                    abs_end = start_char + item_end + len("\\boxed{")
                    
                    # 将字符位置转换为token位置
                    if abs_start < len(char_to_token_map) and abs_end <= len(char_to_token_map):
                        start_token = char_to_token_map[abs_start]
                        end_token = char_to_token_map[abs_end - 1] + 1
                        
                        # 只给ground truth item对应的token设置max分数
                        for token_idx in range(start_token, end_token):
                            token_scores[token_idx] = max_token_reward_ratio * response_reward
        break
    # 处理推理部分
    # 按换行符分段
    paragraphs = response_str.split('\n')
    current_char_pos = 0
    
    for paragraph in paragraphs:
        paragraph_len = len(paragraph)
        if paragraph_len == 0:
            current_char_pos += 1  # 跳过换行符
            continue
            
        # 检查段落是否包含ground truth items
        has_gt = False
        for item in gt_items:
            pattern = _create_flexible_pattern(item)
            if re.search(pattern, paragraph, re.IGNORECASE):
                has_gt = True
                break
        
        # 将段落字符位置转换为token位置
        if current_char_pos < len(char_to_token_map):
            start_token = char_to_token_map[current_char_pos]
            end_char_pos = current_char_pos + paragraph_len
            if end_char_pos <= len(char_to_token_map):
                end_token = char_to_token_map[end_char_pos - 1] + 1
                
                # 如果段落包含ground truth items，给该段落所有token设置max分数
                # 但排除掉推荐部分的token
                if has_gt:
                    for token_idx in range(start_token, end_token):
                        if token_idx not in box_token_positions:
                            token_scores[token_idx] = max_token_reward_ratio * response_reward
        
        current_char_pos += paragraph_len + 1  # +1 for the newline character
    
    return token_scores, []

