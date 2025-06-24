#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
简化的模型回复生成脚本 - 支持多线程和断点续传
"""

import json
import pandas as pd
import argparse
from tqdm import tqdm
from models import create_model
import threading
import time
import os
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import List, Dict, Any
import logging

# 设置日志
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

class ResponseManager:
    """响应管理器，负责实时保存和断点续传"""
    
    def __init__(self, output_file: str):
        self.output_file = output_file
        self.responses: List[Dict[str, Any]] = []
        self.lock = threading.Lock()
        self.load_existing_responses()
    
    def load_existing_responses(self):
        """加载已存在的响应结果"""
        if os.path.exists(self.output_file):
            try:
                with open(self.output_file, 'r', encoding='utf-8') as f:
                    self.responses = json.load(f)
                logger.info(f"加载了 {len(self.responses)} 个已存在的响应结果")
            except Exception as e:
                logger.warning(f"加载现有响应文件失败: {e}")
                self.responses = []
    
    def add_response(self, response_data: Dict[str, Any]):
        """添加响应结果并实时保存"""
        with self.lock:
            # 检查是否已存在相同ID的响应
            existing_ids = {r['id'] for r in self.responses}
            if response_data['id'] not in existing_ids:
                self.responses.append(response_data)
                self.save_responses()
            else:
                # 更新已存在的响应
                for i, r in enumerate(self.responses):
                    if r['id'] == response_data['id']:
                        self.responses[i] = response_data
                        break
                self.save_responses()
    
    def save_responses(self):
        """保存响应结果到文件"""
        try:
            # 先保存到临时文件，然后重命名，避免写入过程中文件损坏
            temp_file = self.output_file + '.tmp'
            with open(temp_file, 'w', encoding='utf-8') as f:
                json.dump(self.responses, f, ensure_ascii=False, indent=2)
            os.replace(temp_file, self.output_file)
        except Exception as e:
            logger.error(f"保存响应结果失败: {e}")
    
    def get_completed_ids(self) -> set:
        """获取已完成的响应ID集合"""
        with self.lock:
            return {r['id'] for r in self.responses if r['status'] == 'success'}
    
    def get_total_count(self) -> int:
        """获取总响应数量"""
        with self.lock:
            return len(self.responses)

def load_data(data_path: str, num_samples: int = None):
    """
    加载测试数据
    
    Args:
        data_path: 数据文件路径
        num_samples: 测试样本数量
        
    Returns:
        prompts: 提示列表
        ground_truths: 真实答案列表
    """
    logger.info(f"正在加载数据: {data_path}")
    
    # 读取parquet文件
    df = pd.read_parquet(data_path)
    
    if num_samples:
        df = df.head(num_samples)
    
    logger.info(f"数据形状: {df.shape}")
    
    # 提取提示和真实答案
    prompts = []
    ground_truths = []
    
    for _, row in df.iterrows():
        # 提取提示内容
        if 'prompt' in row:
            prompt_content = row['prompt']
            if isinstance(prompt_content, list) and len(prompt_content) > 0:
                prompt_text = prompt_content[0].get('content', '')
            else:
                prompt_text = str(prompt_content)
        else:
            prompt_text = str(row.get('input', ''))
        
        # 提取真实答案
        if 'reward_model' in row:
            reward_data = row['reward_model']
            if isinstance(reward_data, dict) and 'ground_truth' in reward_data:
                ground_truth = reward_data['ground_truth']
            else:
                ground_truth = str(reward_data)
        else:
            ground_truth = str(row.get('target', ''))
        
        prompts.append(prompt_text)
        ground_truths.append(ground_truth)
    
    logger.info(f"成功加载 {len(prompts)} 个测试样本")
    return prompts, ground_truths

def process_single_request(args):
    """处理单个请求的函数"""
    model, prompt, ground_truth, sample_id, max_retries = args
    
    for attempt in range(max_retries):
        try:
            response = model.call(prompt)
            
            response_data = {
                'id': sample_id,
                'prompt': prompt,
                'response': response,
                'ground_truth': ground_truth,
                'status': 'success' if response else 'error',
                'attempt': attempt + 1
            }
            
            return response_data
            
        except Exception as e:
            logger.warning(f"样本 {sample_id} 第 {attempt + 1} 次尝试失败: {e}")
            if attempt == max_retries - 1:
                # 最后一次尝试失败
                response_data = {
                    'id': sample_id,
                    'prompt': prompt,
                    'response': "",
                    'ground_truth': ground_truth,
                    'status': 'error',
                    'error': str(e),
                    'attempt': attempt + 1
                }
                return response_data
            else:
                # 等待一段时间后重试
                time.sleep(2 ** attempt)  # 指数退避
    
    return None

def generate_responses_parallel(model, prompts, ground_truths, response_manager, 
                              max_workers=4, max_retries=3):
    """
    多线程生成模型回复
    
    Args:
        model: 模型实例
        prompts: 提示列表
        ground_truths: 真实答案列表
        response_manager: 响应管理器
        max_workers: 最大线程数
        max_retries: 最大重试次数
        
    Returns:
        响应结果列表
    """
    # 获取已完成的ID
    completed_ids = response_manager.get_completed_ids()
    logger.info(f"已完成的样本数量: {len(completed_ids)}")
    
    # 准备需要处理的样本
    tasks = []
    for i, (prompt, ground_truth) in enumerate(zip(prompts, ground_truths)):
        if i not in completed_ids:
            tasks.append((model, prompt, ground_truth, i, max_retries))
    
    logger.info(f"需要处理的样本数量: {len(tasks)}")
    
    if not tasks:
        logger.info("所有样本都已处理完成")
        return
    
    # 使用线程池处理请求
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        # 提交所有任务
        future_to_id = {executor.submit(process_single_request, task): task[3] for task in tasks}
        
        # 使用tqdm显示进度
        with tqdm(total=len(tasks), desc="生成回复") as pbar:
            for future in as_completed(future_to_id):
                sample_id = future_to_id[future]
                try:
                    response_data = future.result()
                    if response_data:
                        response_manager.add_response(response_data)
                        pbar.update(1)
                        
                        # 更新进度条描述
                        success_count = len(response_manager.get_completed_ids())
                        total_count = response_manager.get_total_count()
                        pbar.set_description(f"生成回复 (成功: {success_count}/{total_count})")
                        
                except Exception as e:
                    logger.error(f"处理样本 {sample_id} 时发生异常: {e}")
                    pbar.update(1)

def main():
    parser = argparse.ArgumentParser(description='简化的模型回复生成 - 支持多线程和断点续传')
    parser.add_argument('--model_name', type=str, required=True, help='模型名称')
    parser.add_argument('--api_key', type=str, required=True, help='API密钥')
    parser.add_argument('--base_url', type=str, required=True, help='API基础URL')
    parser.add_argument('--data_path', type=str, required=True, help='数据文件路径')
    parser.add_argument('--num_samples', type=int, default=None, help='测试样本数量')
    parser.add_argument('--output_file', type=str, required=True, help='输出文件路径')
    parser.add_argument('--max_workers', type=int, default=4, help='最大线程数')
    parser.add_argument('--max_retries', type=int, default=3, help='最大重试次数')
    
    args = parser.parse_args()
    
    # 创建响应管理器
    response_manager = ResponseManager(args.output_file)
    
    # 创建模型
    model = create_model(args.model_name, args.api_key, args.base_url)
    
    # 加载数据
    prompts, ground_truths = load_data(args.data_path, args.num_samples)
    
    # 生成回复
    generate_responses_parallel(
        model, prompts, ground_truths, response_manager,
        max_workers=args.max_workers, max_retries=args.max_retries
    )
    
    # 最终统计信息
    success_count = len(response_manager.get_completed_ids())
    total_count = response_manager.get_total_count()
    logger.info(f"\n生成完成: {success_count}/{total_count} 成功")

if __name__ == "__main__":
    main() 