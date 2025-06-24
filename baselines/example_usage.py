#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
使用示例：展示如何使用多线程和断点续传功能
"""

import subprocess
import sys
import os

def run_generation_example():
    """运行生成示例"""
    
    # 示例参数
    model_name = "deepseek-chat"
    api_key = "your_api_key_here"  # 请替换为实际的API密钥
    data_path = "path/to/your/data.parquet"  # 请替换为实际的数据文件路径
    output_file = "responses.json"
    num_samples = 100  # 测试样本数量
    max_workers = 4  # 线程数
    max_retries = 3  # 重试次数
    
    # 构建命令
    cmd = [
        sys.executable, "generate_simple.py",
        "--model_name", model_name,
        "--api_key", api_key,
        "--data_path", data_path,
        "--output_file", output_file,
        "--num_samples", str(num_samples),
        "--max_workers", str(max_workers),
        "--max_retries", str(max_retries)
    ]
    
    print("运行命令:")
    print(" ".join(cmd))
    print("\n功能说明:")
    print("1. 多线程处理: 使用 --max_workers 参数控制线程数")
    print("2. 断点续传: 如果程序中断，重新运行会跳过已完成的样本")
    print("3. 实时保存: 每个响应完成后立即保存，避免数据丢失")
    print("4. 自动重试: 失败的请求会自动重试，使用指数退避策略")
    print("5. 进度显示: 实时显示处理进度和成功率")
    
    # 检查文件是否存在
    if not os.path.exists("generate_simple.py"):
        print("\n错误: generate_simple.py 文件不存在")
        return
    
    # 运行命令
    try:
        result = subprocess.run(cmd, check=True)
        print(f"\n命令执行成功，退出码: {result.returncode}")
    except subprocess.CalledProcessError as e:
        print(f"\n命令执行失败，退出码: {e.returncode}")
    except FileNotFoundError:
        print("\n错误: 找不到 generate_simple.py 文件")

def show_usage_tips():
    """显示使用提示"""
    print("\n=== 使用提示 ===")
    print("1. 首次运行:")
    print("   python generate_simple.py --model_name deepseek-chat --api_key YOUR_KEY --data_path data.parquet --output_file responses.json")
    
    print("\n2. 如果程序中断，重新运行相同命令即可继续:")
    print("   python generate_simple.py --model_name deepseek-chat --api_key YOUR_KEY --data_path data.parquet --output_file responses.json")
    
    print("\n3. 调整线程数（根据API限制）:")
    print("   --max_workers 2  # 减少线程数，避免API限流")
    print("   --max_workers 8  # 增加线程数，提高处理速度")
    
    print("\n4. 调整重试次数:")
    print("   --max_retries 5  # 增加重试次数，提高成功率")
    
    print("\n5. 限制测试样本数量:")
    print("   --num_samples 50  # 只处理前50个样本")
    
    print("\n=== 输出文件格式 ===")
    print("响应结果保存为JSON格式，包含以下字段:")
    print("- id: 样本ID")
    print("- prompt: 输入提示")
    print("- response: 模型响应")
    print("- ground_truth: 真实答案")
    print("- status: 状态 (success/error)")
    print("- attempt: 尝试次数")
    print("- error: 错误信息（如果失败）")

if __name__ == "__main__":
    print("=== 多线程模型回复生成示例 ===")
    show_usage_tips()
    
    # 询问是否运行示例
    response = input("\n是否运行示例？(y/n): ").lower().strip()
    if response == 'y':
        run_generation_example()
    else:
        print("示例未运行。请根据上述提示手动运行命令。") 