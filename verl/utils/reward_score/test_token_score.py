import torch
from transformers import AutoTokenizer
import matplotlib
# 在导入 plt 之前设置后端
matplotlib.use('Agg')  # 使用非交互式后端
import matplotlib.pyplot as plt
import numpy as np
from rec_token import compute_token_score
import re

def visualize_token_scores(response_text, ground_truth, response_reward=1.0, min_ratio=0.5, max_ratio=1.0):
    """
    可视化展示token rewards
    """
    # 初始化tokenizer
    tokenizer = AutoTokenizer.from_pretrained('gpt2')
    
    # 编码response文本
    response_ids = tokenizer.encode(response_text, add_special_tokens=False)
    response_tensor = torch.tensor(response_ids)
    
    # 计算token scores
    token_scores = compute_token_score(
        valid_response_ids=response_tensor,
        ground_truth=ground_truth,
        response_reward=response_reward,
        tokenizer=tokenizer,
        min_token_reward_ratio=min_ratio,
        max_token_reward_ratio=max_ratio
    )
    
    # 解码每个token
    tokens = [tokenizer.decode([id_]) for id_ in response_ids]
    
    # 创建图形
    plt.figure(figsize=(20, 4))
    
    # 绘制热力图
    scores_array = token_scores.numpy().reshape(1, -1)
    plt.imshow(scores_array, cmap='YlOrRd', aspect='auto')
    
    # 添加token文本标签
    plt.xticks(range(len(tokens)), tokens, rotation=45, ha='right')
    plt.yticks([])
    
    # 添加颜色条
    plt.colorbar(label='Token Reward')
    
    # 设置标题
    plt.title(f"Token Rewards\nGround Truth: {ground_truth}")
    
    # 调整布局
    plt.tight_layout()
    
    # 打印详细信息
    print(f"\n{'='*20} 测试用例 {'='*20}")
    print(f"Response text: {response_text}")
    print(f"Ground truth: {ground_truth}")
    print("\nToken-level results:")
    for i, (token, score) in enumerate(zip(tokens, token_scores)):
        print(f"Token {i:2d}: '{token:10s}' -> Score: {score:.3f}")
    print("="*50)
    
    # 显示图形
    plt.savefig('token_rewards.png')  # 保存图片到文件
    plt.close()  # 关闭图形，释放内存

def run_tests():
    """
    运行所有测试用例
    """
    # 测试用例1：电影评论
    visualize_token_scores(
        response_text="""The Lord of the Rings (2001) is a masterpiece of cinema. The story follows Frodo Baggins on an epic journey. 
        Another great film is Star Wars (1977), which revolutionized special effects. The Matrix (1999) also changed cinema forever 
        with its innovative action sequences. Spider-Man brought superhero movies to a new level.""",
        ground_truth="The Lord of the Rings (The Fellowship of the Ring); Star Wars (1977); The Matrix; Spider-Man"
    )
    
    # 测试用例2：混合大小写和变体
    visualize_token_scores(
        response_text="""Let's talk about some great sci-fi movies. STAR WARS changed everything when it came out, 
        and later The Matrix showed us a whole new world of special effects. Some people prefer the original 
        Star Wars trilogy, while others love The Matrix Reloaded. Even today, star wars remains influential.""",
        ground_truth="Star Wars; The Matrix"
    )
    
    # 测试用例3：带有噪声和无关文本
    visualize_token_scores(
        response_text="""While Spider-Man is a great superhero movie, there are many other films to discuss. 
        The weather was nice yesterday, and I went for a walk. Speaking of movies, Batman Begins was revolutionary, 
        and Spider-man: Homecoming brought fresh energy to the genre. SPIDER-MAN remains popular.""",
        ground_truth="Spider-Man; Batman Begins",
        response_reward=2.0,
        min_ratio=0.3,
        max_ratio=0.9
    )

if __name__ == "__main__":
    # 使用更通用的字体设置
    try:
        # 尝试使用系统默认字体
        plt.rcParams['font.family'] = 'DejaVu Sans'
    except:
        # 如果失败，使用默认配置
        plt.rcParams['font.family'] = 'sans-serif'
    
    # 确保可以显示负号
    plt.rcParams['axes.unicode_minus'] = False
    run_tests() 