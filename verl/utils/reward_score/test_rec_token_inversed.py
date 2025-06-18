import unittest
import torch
from transformers import AutoTokenizer
from rec_token_inversed import compute_token_score, compute_token_score_rule, compute_token_score_decrease

class TestRecTokenInversed(unittest.TestCase):
    def setUp(self):
        """测试前的准备工作"""
        self.tokenizer = AutoTokenizer.from_pretrained("gpt2")
        self.response_reward = 1.0
        self.min_token_reward_ratio = 0.5
        self.max_token_reward_ratio = 1.0

    def print_token_rewards(self, response_text, ground_truth, mode="rule"):
        """打印每个token的reward信息"""
        # 将response转换为token ids
        response_ids = torch.tensor(self.tokenizer.encode(response_text))
        
        # 计算token scores
        token_scores, token_positions = compute_token_score(
            response_ids,
            ground_truth,
            self.response_reward,
            self.tokenizer,
            self.min_token_reward_ratio,
            self.max_token_reward_ratio,
            mode=mode
        )
        
        # 解码每个token
        tokens = [self.tokenizer.decode([id_]) for id_ in response_ids]
        
        # 打印详细信息
        print(f"\n{'='*20} Token Rewards Analysis {'='*20}")
        print(f"Mode: {mode}")
        print(f"Response text: {response_text}")
        print(f"Ground truth: {ground_truth}")
        print(f"Response reward: {self.response_reward}")
        print("\nToken-level results:")
        for i, (token, score) in enumerate(zip(tokens, token_scores)):
            print(f"Token {i:2d}: '{token:10s}' -> Score: {score:.3f}")
        print("="*50)
        print(f"Response length: {len(response_text)} characters")
        print(f"Average token reward: {token_scores.mean().item():.4f}")
        
        return token_scores, tokens

    def test_rule_mode_correct_recommendation(self):
        """测试rule模式下正确的推荐"""
        # 准备测试数据
        ground_truth = "The Shawshank Redemption (1994);The Godfather (1972)"
        response = "I recommend \\boxed{The Shawshank Redemption (1994)} and \\boxed{The Godfather (1972)}. These are classic movies."
        
        # 打印token rewards
        token_scores, _ = self.print_token_rewards(response, ground_truth, mode="rule")
        
        # 验证所有token都得到max reward
        # self.assertTrue(torch.all(token_scores == self.max_token_reward_ratio * self.response_reward))

    def test_rule_mode_wrong_recommendation(self):
        """测试rule模式下错误的推荐"""
        # 准备测试数据
        ground_truth = "The Shawshank Redemption (1994);The Godfather (1972)"
        response = "I recommend \\boxed{The Matrix (1999)} and \\boxed{Inception (2010)}. These are great sci-fi movies."
        
        # 打印token rewards
        token_scores, tokens = self.print_token_rewards(response, ground_truth, mode="rule")
        
        # 验证错误推荐对应的token得到min reward
        # response_str = self.tokenizer.decode(tokens)
        # wrong_items = ["\\boxed{The Matrix (1999)}", "\\boxed{Inception (2010)}"]
        
        # for wrong_item in wrong_items:
        #     start_idx = response_str.find(wrong_item)
        #     end_idx = start_idx + len(wrong_item)
        #     start_token = len(self.tokenizer.encode(response_str[:start_idx]))
        #     end_token = len(self.tokenizer.encode(response_str[:end_idx]))
            
            # 验证错误推荐对应的token得到min reward
            # self.assertTrue(torch.all(token_scores[start_token:end_token] == 
            #                         self.min_token_reward_ratio * self.response_reward))

    def test_rule_mode_mixed_recommendation(self):
        """测试rule模式下混合的推荐（部分正确，部分错误）"""
        # 准备测试数据
        ground_truth = "The Shawshank Redemption (1994);The Godfather (1972)"
        response = '''
        The Shawshank Redemption (1994) is a great movie. many people like it.
        Inception (2010) is also a great movie. many people like it.
        
        I recommend \\boxed{The Shawshank Redemption (1994)} and \\boxed{Inception (2010)}.'''
        
        # 打印token rewards
        token_scores, tokens = self.print_token_rewards(response, ground_truth, mode="rule")
        
    #     # 验证正确推荐对应的token得到max reward
    #     response_str = self.tokenizer.decode(tokens)
    #     correct_item = "\\boxed{The Shawshank Redemption (1994)}"
    #     start_idx = response_str.find(correct_item)
    #     end_idx = start_idx + len(correct_item)
    #     start_token = len(self.tokenizer.encode(response_str[:start_idx]))
    #     end_token = len(self.tokenizer.encode(response_str[:end_idx]))
        
    #     self.assertTrue(torch.all(token_scores[start_token:end_token] == 
    #                             self.max_token_reward_ratio * self.response_reward))

    # def test_empty_ground_truth(self):
    #     """测试空ground truth的情况"""
    #     # 准备测试数据
    #     ground_truth = ""
    #     response = "I recommend \\boxed{The Matrix (1999)}."
        
    #     # 打印token rewards
    #     token_scores, _ = self.print_token_rewards(response, ground_truth, mode="rule")
        
    #     # 验证所有token都得到max reward
    #     self.assertTrue(torch.all(token_scores == self.max_token_reward_ratio * self.response_reward))

    # def test_special_characters(self):
    #     """测试包含特殊字符的情况"""
    #     # 准备测试数据
    #     ground_truth = "The Matrix (1999);Inception (2010)"
    #     response = "I recommend \\boxed{The Matrix (1999)} and \\boxed{Inception (2010)}. These are great sci-fi movies!"
        
    #     # 打印token rewards
    #     token_scores, _ = self.print_token_rewards(response, ground_truth, mode="rule")
        
    #     # 验证所有token都得到max reward（因为推荐都是正确的）
    #     self.assertTrue(torch.all(token_scores == self.max_token_reward_ratio * self.response_reward))

if __name__ == '__main__':
    unittest.main() 