import json

def extract_long_outputs(file_path, min_length=1000):
    long_samples = []
    
    with open(file_path, 'r', encoding='utf-8') as f:
        for line in f:
            try:
                data = json.loads(line.strip())
                output = data.get('output', '')
                if len(output) > min_length:
                    long_samples.append(data)
            except json.JSONDecodeError:
                continue
    
    return long_samples

def main():
    input_file = 'logs/qwen2.5-3b-instruct-tapo-rule-fix-repeat/127.jsonl'
    long_samples = extract_long_outputs(input_file)
    
    print(f"找到 {len(long_samples)} 个输出长度超过1000的样本：\n")
    
    for i, sample in enumerate(long_samples, 1):
        print(f"样本 {i}:")
        print(f"输入: {sample['input']}")
        print(f"输出: {sample['output']}")
        print(f"输出长度: {len(sample['output'])}")
        print("-" * 80 + "\n")
        if i>3:
            break

if __name__ == "__main__":
    main() 