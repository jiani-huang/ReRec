#!/usr/bin/env python3
"""
将parquet文件转换为CSV或JSON格式的脚本
"""

import argparse
import os
import sys
from pathlib import Path

try:
    import pandas as pd
except ImportError:
    print("错误: 需要安装pandas库。请运行: pip install pandas")
    sys.exit(1)

try:
    import pyarrow.parquet as pq
except ImportError:
    print("警告: 未安装pyarrow库，将使用pandas引擎读取parquet文件")
    print("建议安装pyarrow以获得更好的性能: pip install pyarrow")


def convert_parquet_to_csv(parquet_file, output_file, **kwargs):
    """将parquet文件转换为CSV格式"""
    try:
        # 读取parquet文件
        df = pd.read_parquet(parquet_file)
        
        # 保存为CSV
        df.to_csv(output_file, index=kwargs.get('index', False), 
                 encoding=kwargs.get('encoding', 'utf-8'))
        
        print(f"✅ 成功转换: {parquet_file} -> {output_file}")
        print(f"   数据形状: {df.shape[0]} 行, {df.shape[1]} 列")
        
    except Exception as e:
        print(f"❌ 转换失败: {e}")
        return False
    
    return True


def convert_parquet_to_json(parquet_file, output_file, **kwargs):
    """将parquet文件转换为JSON格式"""
    try:
        # 读取parquet文件
        df = pd.read_parquet(parquet_file)
        
        # 保存为JSON
        orient = kwargs.get('orient', 'records')
        df.to_json(output_file, orient=orient, force_ascii=False, 
                  indent=kwargs.get('indent', 2))
        
        print(f"✅ 成功转换: {parquet_file} -> {output_file}")
        print(f"   数据形状: {df.shape[0]} 行, {df.shape[1]} 列")
        print(f"   JSON格式: {orient}")
        
    except Exception as e:
        print(f"❌ 转换失败: {e}")
        return False
    
    return True


def preview_parquet(parquet_file, num_rows=5):
    """预览parquet文件的内容"""
    try:
        df = pd.read_parquet(parquet_file)
        
        print(f"\n📋 文件信息: {parquet_file}")
        print(f"   数据形状: {df.shape[0]} 行, {df.shape[1]} 列")
        print(f"   列名: {list(df.columns)}")
        print(f"   数据类型:\n{df.dtypes.to_string()}")
        
        print(f"\n👀 前 {num_rows} 行数据:")
        print(df.head(num_rows).to_string())
        
        # 显示文件大小
        file_size = os.path.getsize(parquet_file) / (1024 * 1024)
        print(f"\n📁 文件大小: {file_size:.2f} MB")
        
    except Exception as e:
        print(f"❌ 预览失败: {e}")


def main():
    parser = argparse.ArgumentParser(
        description="将parquet文件转换为CSV或JSON格式",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例用法:
  # 转换为CSV
  python convert_parquet.py data.parquet --output data.csv --format csv
  
  # 转换为JSON
  python convert_parquet.py data.parquet --output data.json --format json
  
  # 预览文件内容
  python convert_parquet.py data.parquet --preview
  
  # 批量转换目录下的所有parquet文件
  python convert_parquet.py /path/to/parquet_files/ --format csv --batch
        """
    )
    
    parser.add_argument('input', help='输入的parquet文件或目录路径')
    parser.add_argument('--output', '-o', help='输出文件路径 (可选，默认为输入文件名+新扩展名)')
    parser.add_argument('--format', '-f', choices=['csv', 'json'], default='csv',
                       help='输出格式 (默认: csv)')
    parser.add_argument('--preview', '-p', action='store_true',
                       help='仅预览文件内容，不进行转换')
    parser.add_argument('--batch', '-b', action='store_true',
                       help='批量处理目录下的所有parquet文件')
    
    # CSV特定选项
    parser.add_argument('--no-index', action='store_true',
                       help='CSV输出时不包含行索引')
    parser.add_argument('--encoding', default='utf-8',
                       help='CSV文件编码 (默认: utf-8)')
    
    # JSON特定选项
    parser.add_argument('--json-orient', choices=['records', 'index', 'values', 'table'],
                       default='records', help='JSON输出格式 (默认: records)')
    parser.add_argument('--json-indent', type=int, default=2,
                       help='JSON缩进空格数 (默认: 2)')
    
    # 预览选项
    parser.add_argument('--preview-rows', type=int, default=5,
                       help='预览时显示的行数 (默认: 5)')
    
    args = parser.parse_args()
    
    input_path = Path(args.input)
    
    # 检查输入路径是否存在
    if not input_path.exists():
        print(f"❌ 错误: 输入路径不存在: {input_path}")
        sys.exit(1)
    
    # 如果只是预览
    if args.preview:
        if input_path.is_file():
            preview_parquet(input_path, args.preview_rows)
        else:
            print("❌ 错误: 预览模式只支持单个文件")
        return
    
    # 准备转换参数
    convert_kwargs = {
        'index': not args.no_index,
        'encoding': args.encoding,
        'orient': args.json_orient,
        'indent': args.json_indent
    }
    
    # 选择转换函数
    convert_func = convert_parquet_to_csv if args.format == 'csv' else convert_parquet_to_json
    file_ext = '.csv' if args.format == 'csv' else '.json'
    
    success_count = 0
    total_count = 0
    
    # 处理文件
    if input_path.is_file():
        # 单个文件处理
        output_path = args.output
        if not output_path:
            output_path = input_path.with_suffix(file_ext)
        
        total_count = 1
        if convert_func(input_path, output_path, **convert_kwargs):
            success_count = 1
            
    elif input_path.is_dir() and args.batch:
        # 批量处理目录
        parquet_files = list(input_path.glob('*.parquet'))
        
        if not parquet_files:
            print(f"❌ 错误: 目录 {input_path} 中未找到parquet文件")
            sys.exit(1)
        
        print(f"🔍 找到 {len(parquet_files)} 个parquet文件")
        
        for parquet_file in parquet_files:
            total_count += 1
            output_file = parquet_file.with_suffix(file_ext)
            
            if args.output:
                # 如果指定了输出目录
                output_dir = Path(args.output)
                output_dir.mkdir(parents=True, exist_ok=True)
                output_file = output_dir / (parquet_file.stem + file_ext)
            
            if convert_func(parquet_file, output_file, **convert_kwargs):
                success_count += 1
    else:
        print("❌ 错误: 输入是目录但未指定 --batch 参数")
        sys.exit(1)
    
    # 显示总结
    print(f"\n📊 转换完成: {success_count}/{total_count} 个文件成功转换")
    if success_count < total_count:
        print("⚠️  部分文件转换失败，请检查错误信息")


if __name__ == '__main__':
    main() 