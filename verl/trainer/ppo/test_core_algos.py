import torch
import numpy as np
from core_algos import compute_tapo_outcome_advantage, compute_grpo_outcome_advantage

def test_compute_tapo_outcome_advantage():
    # 测试用例1：简单场景 - 两个组，每组两个样本
    def test_simple_case():
        # 构造输入数据
        token_level_rewards = torch.tensor([
            [0.05, 0.05, 0.05, 0.5,0.5,0,0,0],  # 组1样本1
            [0.05, 0.05, 0.05, 0.0,0.0,0,0,0],  # 组1样本2
            [0.05, 0.05, 0.05, 0.0,0.0,0,0,0],  # 组2样本1
            [0.05, 0.05, 0.05, 0.0,0.0,0,0,0],  # 组2样本2
        ])
        
        response_mask = torch.tensor([
            [1, 1, 1, 1,1,1,0,0],  # 前3个token有效
            [1, 1, 1, 0,0,0,0,0],
            [1, 1, 1, 0,0,0,0,0],
            [1, 1, 1, 0,0,0,0,0],
        ])
        
        index = np.array([0, 0, 1, 1])  # 两个组
        
        advantages, returns = compute_grpo_outcome_advantage(
            token_level_rewards=token_level_rewards,
            response_mask=response_mask,
            index=index,
            epsilon=1e-6,
            # norm_adv_by_std=True
        )
        
        print("\n=== Test Case 1 ===")
        print("Input token_level_rewards:\n", token_level_rewards)
        print("Computed advantages:\n", advantages)
        print("Computed returns:\n", returns)
        
        # 验证输出形状
        assert advantages.shape == token_level_rewards.shape
        assert returns.shape == token_level_rewards.shape
        
        # 验证mask为0的位置advantage也为0
        assert torch.all(advantages[:, 3] == 0)
        
        # print(advantages[0:2])  # 打印组0的所有advantage值
        
    # 测试用例2：不同长度的response
    def test_variable_length():
        token_level_rewards = torch.tensor([
            [1.0, 2.0, 0.0, 0.0],  # 长度2
            [2.0, 3.0, 4.0, 0.0],  # 长度3
            [5.0, 0.0, 0.0, 0.0],  # 长度1
            [6.0, 7.0, 8.0, 9.0],  # 长度4
        ])
        
        response_mask = torch.tensor([
            [1, 1, 0, 0],
            [1, 1, 1, 0],
            [1, 0, 0, 0],
            [1, 1, 1, 1],
        ])
        
        index = np.array([0, 0, 1, 1])
        
        advantages, returns = compute_tapo_outcome_advantage(
            token_level_rewards=token_level_rewards,
            response_mask=response_mask,
            index=index,
            epsilon=1e-6,
            norm_adv_by_std=True
        )
        
        print("\n=== Test Case 2 ===")
        print("Input token_level_rewards:\n", token_level_rewards)
        print("Response mask:\n", response_mask)
        print("Computed advantages:\n", advantages)
        
        # 验证masked位置的advantage为0
        assert torch.all(advantages * (1 - response_mask) == 0)
        
    # 测试用例3：极端值测试
    def test_extreme_values():
        token_level_rewards = torch.tensor([
            [100.0, -100.0, 0.0],   # 大的正负值
            [0.0, 0.0, 0.0],        # 全0
            [1e-7, 1e-7, 1e-7],     # 很小的值
            [1e7, 1e7, 1e7],        # 很大的值
        ])
        
        response_mask = torch.tensor([
            [1, 1, 1],
            [1, 1, 1],
            [1, 1, 1],
            [1, 1, 1],
        ])
        
        index = np.array([0, 0, 1, 1])
        
        advantages, returns = compute_tapo_outcome_advantage(
            token_level_rewards=token_level_rewards,
            response_mask=response_mask,
            index=index,
            epsilon=1e-6,
            norm_adv_by_std=True
        )
        
        print("\n=== Test Case 3 ===")
        print("Input token_level_rewards:\n", token_level_rewards)
        print("Computed advantages:\n", advantages)
        
        # 验证没有NaN值
        assert not torch.isnan(advantages).any()
        
    # 运行所有测试用例
    test_simple_case()
    # test_variable_length()
    # test_extreme_values()

if __name__ == "__main__":
    test_compute_tapo_outcome_advantage() 