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
    
    # 计算token scores，同时获取token_positions
    token_scores, token_positions = compute_token_score(
        valid_response_ids=response_tensor,
        ground_truth=ground_truth,
        response_reward=response_reward,
        tokenizer=tokenizer,
        min_token_reward_ratio=min_ratio,
        max_token_reward_ratio=max_ratio
    )
    
    # 解码每个token
    tokens = [tokenizer.decode([id_]) for id_ in response_ids]
    
    # 创建两个子图
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(20, 6), height_ratios=[1, 0.3])
    
    # 在第一个子图中绘制reward热力图
    scores_array = token_scores.numpy().reshape(1, -1)
    im1 = ax1.imshow(scores_array, cmap='YlOrRd', aspect='auto')
    
    # 添加token文本标签到第一个子图
    ax1.set_xticks(range(len(tokens)))
    ax1.set_xticklabels(tokens, rotation=45, ha='right')
    ax1.set_yticks([])
    
    # 添加颜色条
    plt.colorbar(im1, ax=ax1, label='Token Reward')
    
    # 设置第一个子图的标题
    ax1.set_title(f"Token Rewards\nGround Truth: {ground_truth}")
    
    # 在第二个子图中显示是否为ground truth token
    gt_mask = torch.zeros_like(response_tensor, dtype=torch.float32)
    for start_token, end_token in token_positions:
        gt_mask[start_token:end_token] = 1.0
    
    gt_array = gt_mask.numpy().reshape(1, -1)
    im2 = ax2.imshow(gt_array, cmap='binary', aspect='auto')
    
    # 添加token文本标签到第二个子图
    ax2.set_xticks(range(len(tokens)))
    ax2.set_xticklabels(tokens, rotation=45, ha='right')
    ax2.set_yticks([])
    
    # 设置第二个子图的标题
    ax2.set_title("Ground Truth Tokens (Black = GT Token)")
    
    # 调整布局
    plt.tight_layout()
    
    # 打印详细信息
    print(f"\n{'='*20} 测试用例 {'='*20}")
    print(f"Response text: {response_text}")
    print(f"Ground truth: {ground_truth}")
    print(f"Response reward: {response_reward}")
    print("\nToken-level results:")
    for i, (token, score, is_gt) in enumerate(zip(tokens, token_scores, gt_mask)):
        gt_mark = "[GT]" if is_gt else "   "
        print(f"Token {i:2d}: '{token:10s}' -> Score: {score:.3f} {gt_mark}")
    print("="*50)
    
    # 保存图形
    plt.savefig('token_rewards.png')
    plt.close()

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
        # response_reward=2.0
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