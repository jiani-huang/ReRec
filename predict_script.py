#!/usr/bin/env python3
"""
使用vllm加载模型并在指定数据集上进行预测的脚本
"""

import argparse
import json
import os
import sys
import glob
from pathlib import Path
from typing import List, Dict, Any

import pandas as pd
from vllm import LLM, SamplingParams
import requests
from openai import OpenAI
from tqdm import tqdm


def load_dataset(data_path: str) -> pd.DataFrame:
    """加载数据集"""
    print(f"正在加载数据集: {data_path}")
    try:
        df = pd.read_parquet(data_path)
        print(f"数据集加载成功，共 {len(df)} 条记录")
        print(f"数据集列名: {list(df.columns)}")
        return df
    except Exception as e:
        print(f"加载数据集失败: {e}")
        sys.exit(1)


def create_prompts(df: pd.DataFrame) -> List[str]:
    prompts = []
    for _, row in df.iterrows():
        try:
            prompt = row['prompt'][0]['content']
            prompts.append(prompt)
        except KeyError as e:
            print(f"警告: 模板中的变量 {e} 在数据中不存在，跳过该行")
            continue
    
    return prompts


def predict_and_save_batch(
    llm: LLM,
    sampling_params: SamplingParams,
    batch_prompts: List[str],
    batch_df: pd.DataFrame,
    output_dir: str,
    batch_idx: int,
    total_batches: int,
    include_prompts: bool = False,
    api_url: str = None,
    api_key: str = None,
    max_tokens: int = 2048
):
    """预测一个batch并保存为单独的JSON文件"""
    print(f"处理批次 {batch_idx + 1}/{total_batches}")
    predictions = []
    if api_url:
        # 使用openai库的OpenAI client
        client = OpenAI(base_url=api_url, api_key=api_key or 'EMPTY')
        for prompt in tqdm(batch_prompts):
            try:
                completion = client.chat.completions.create(
                    model=args.model_path.split('/')[-1],
                    messages=[{"role": "user", "content": prompt}],
                    max_tokens=max_tokens
                )
                text = completion.choices[0].message.content.strip()
                predictions.append(text)
            except Exception as e:
                print(f"API推理失败: {e}")
                predictions.append("")
    else:
        # 本地推理
        batch_outputs = llm.generate(batch_prompts, sampling_params)
        for output in batch_outputs:
            generated_text = output.outputs[0].text.strip()
            predictions.append(generated_text)
    # 创建结果DataFrame
    result_df = batch_df.copy()
    result_df['prediction'] = predictions[:len(batch_df)]
    if include_prompts:
        result_df['prompt'] = batch_prompts[:len(batch_df)]
    # 保存这个batch的结果为单独的JSON文件
    try:
        batch_filename = f"batch_{batch_idx:04d}.json"
        batch_path = os.path.join(output_dir, batch_filename)
        result_df.to_json(batch_path, orient='records', indent=2, force_ascii=False)
        print(f"批次 {batch_idx + 1} 结果已保存到: {batch_path}，包含 {len(result_df)} 条记录")
    except Exception as e:
        print(f"保存批次 {batch_idx + 1} 结果失败: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)


def merge_batch_files(output_dir: str, final_output_path: str):
    """合并所有batch文件为最终结果"""
    print("开始合并所有batch文件...")
    
    # 获取所有batch文件
    batch_files = glob.glob(os.path.join(output_dir, "batch_*.json"))
    batch_files.sort()  # 确保按顺序合并
    
    if not batch_files:
        print("错误: 没有找到batch文件")
        sys.exit(1)
    
    print(f"找到 {len(batch_files)} 个batch文件")
    
    all_records = []
    
    for batch_file in batch_files:
        print(f"正在合并: {os.path.basename(batch_file)}")
        try:
            with open(batch_file, 'r', encoding='utf-8') as f:
                batch_records = json.load(f)
                all_records.extend(batch_records)
        except Exception as e:
            print(f"读取batch文件失败 {batch_file}: {e}")
            continue
    
    # 保存合并后的结果
    try:
        if final_output_path.endswith('.json'):
            with open(final_output_path, 'w', encoding='utf-8') as f:
                json.dump(all_records, f, indent=2, ensure_ascii=False)
        elif final_output_path.endswith('.parquet'):
            final_df = pd.DataFrame(all_records)
            final_df.to_parquet(final_output_path, index=False)
        elif final_output_path.endswith('.csv'):
            final_df = pd.DataFrame(all_records)
            final_df.to_csv(final_output_path, index=False, encoding='utf-8')
        else:
            # 默认保存为JSON
            with open(final_output_path, 'w', encoding='utf-8') as f:
                json.dump(all_records, f, indent=2, ensure_ascii=False)
        
        print(f"合并完成，最终文件包含 {len(all_records)} 条记录")
        print(f"最终结果已保存到: {final_output_path}")
        
        # 清理batch文件（可选）
        if args.clean_batch_files:
            for batch_file in batch_files:
                os.remove(batch_file)
            print("已清理batch文件")
        
    except Exception as e:
        print(f"保存最终结果失败: {e}")
        sys.exit(1)


def predict_with_vllm(
    model_path: str,
    df: pd.DataFrame,
    prompts: List[str],
    output_dir: str,
    final_output_path: str,
    max_tokens: int = 2048,
    batch_size: int = 128,
    include_prompts: bool = False,
    api_url: str = None,
    api_key: str = None
):
    """使用vllm进行预测并逐batch保存"""
    if api_url:
        model_path = model_path.split('/')[-1]
        print(f"使用API方式推理: {api_url}, model={model_path}")
        llm = None
        sampling_params = None
    else:
        print(f"正在加载模型: {model_path}")
        # try:
        llm = LLM(
            model=model_path,
            trust_remote_code=True,
            tensor_parallel_size=1,
            gpu_memory_utilization=0.8
        )
        sampling_params = SamplingParams(
            max_tokens=max_tokens
        )
        # except Exception as e:
        #     print(f"模型加载或预测失败: {e}")
        #     sys.exit(1)
    print(f"开始预测，共 {len(prompts)} 个样本，批处理大小: {batch_size}")
    os.makedirs(output_dir, exist_ok=True)
    total_batches = (len(prompts) + batch_size - 1) // batch_size
    for i in range(0, len(prompts), batch_size):
        batch_prompts = prompts[i:i + batch_size]
        batch_df = df.iloc[i:i + batch_size].reset_index(drop=True)
        predict_and_save_batch(
            llm=llm,
            sampling_params=sampling_params,
            batch_prompts=batch_prompts,
            batch_df=batch_df,
            output_dir=output_dir,
            batch_idx=i // batch_size,
            total_batches=total_batches,
            include_prompts=include_prompts,
            api_url=api_url,
            api_key=api_key,
            max_tokens=max_tokens
        )
    print(f"所有批次预测完成!")
    merge_batch_files(output_dir, final_output_path)


def main():
    parser = argparse.ArgumentParser(description="使用vllm进行预测")
    parser.add_argument("--model_path", type=str, default="/home/hjn/models/DeepSeek-R1-Distill-Qwen-7B", help="模型路径")
    parser.add_argument("--data_path", type=str, default="/home/hjn/verl/data/movie_test_w_and_wo_history.parquet", help="数据集路径")
    parser.add_argument("--output_path", type=str, default="/home/hjn/predictions/DeepSeek-R1-Distill-Qwen-7B_movie_predictions.json", help="最终输出文件路径")
    parser.add_argument("--batch_dir", type=str, default="/home/hjn/predictions/DeepSeek-R1-Distill-Qwen-7B_movie_predictions/batches", help="batch文件保存目录")
    parser.add_argument("--max_tokens", type=int, default=2048, help="最大生成长度")
    parser.add_argument("--batch_size", type=int, default=20000, help="批处理大小")
    parser.add_argument("--include_prompts", action="store_true", help="是否在输出中包含提示词")
    parser.add_argument("--clean_batch_files", default=True, help="合并后是否清理batch文件")
    parser.add_argument("--api-url", type=str, default="", help="vllm openai兼容api地址，如 http://127.0.0.1:8801/v1")
    parser.add_argument("--api-key", type=str, default=None, help="api key，默认EMPTY")
    global args
    args = parser.parse_args()
    if not os.path.exists(args.data_path):
        print(f"错误: 数据集文件不存在: {args.data_path}")
        sys.exit(1)
    if not args.api_url and not os.path.exists(args.model_path):
        print(f"错误: 模型路径不存在: {args.model_path}")
        sys.exit(1)
    output_dir = os.path.dirname(args.output_path)
    if output_dir and not os.path.exists(output_dir):
        os.makedirs(output_dir, exist_ok=True)
    print("=" * 50)
    print("开始预测流程")
    print("=" * 50)
    df = load_dataset(args.data_path)
    df = df[df['prompt'].apply(lambda x: len(x[0]['content'])) <= 32768]
    prompts = create_prompts(df)
    predict_with_vllm(
        model_path=args.model_path,
        df=df,
        prompts=prompts,
        output_dir=args.batch_dir,
        final_output_path=args.output_path,
        max_tokens=args.max_tokens,
        batch_size=args.batch_size,
        include_prompts=args.include_prompts,
        api_url=args.api_url,
        api_key=args.api_key
    )
    print("=" * 50)
    print("预测完成!")
    print("=" * 50)


if __name__ == "__main__":
    main() 