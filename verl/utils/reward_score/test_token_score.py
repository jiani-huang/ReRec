import torch
from transformers import AutoTokenizer
import matplotlib
# Set backend before importing plt
matplotlib.use('Agg')  # Use non-interactive backend
import matplotlib.pyplot as plt
import numpy as np
from verl.utils.reward_score.rec_token import compute_token_score
import re

def visualize_token_scores(response_text, ground_truth, response_reward=1.0, min_ratio=0.7, max_ratio=1.0, mode="decrease"):
    """
    Visualize token rewards
    
    Args:
        response_text: Response text
        ground_truth: Ground truth items, separated by semicolons
        response_reward: Overall response reward score
        min_ratio: Minimum ratio for token reward
        max_ratio: Maximum ratio for token reward
        mode: Scoring mode, can be "decrease" or "rule"
    """
    # Initialize tokenizer
    tokenizer = AutoTokenizer.from_pretrained('gpt2')
    
    # Encode response text
    response_ids = tokenizer.encode(response_text, add_special_tokens=False)
    response_tensor = torch.tensor(response_ids)
    
    # Calculate token scores, also get token_positions
    token_scores, token_positions = compute_token_score(
        valid_response_ids=response_tensor,
        ground_truth=ground_truth,
        response_reward=response_reward,
        tokenizer=tokenizer,
        min_token_reward_ratio=min_ratio,
        max_token_reward_ratio=max_ratio,
        mode=mode
    )
    
    # Decode each token
    tokens = [tokenizer.decode([id_]) for id_ in response_ids]
    
    # Create two subplots
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(20, 6), height_ratios=[1, 0.3])
    
    # Draw reward heatmap in first subplot
    scores_array = token_scores.numpy().reshape(1, -1)
    im1 = ax1.imshow(scores_array, cmap='YlOrRd', aspect='auto')
    
    # Add token text labels to first subplot
    ax1.set_xticks(range(len(tokens)))
    ax1.set_xticklabels(tokens, rotation=45, ha='right')
    ax1.set_yticks([])
    
    # Add colorbar
    plt.colorbar(im1, ax=ax1, label='Token Reward')
    
    # Set title for first subplot
    ax1.set_title(f"Token Rewards (Mode: {mode})\nGround Truth: {ground_truth}")
    
    # Show whether it's ground truth token in second subplot
    gt_mask = torch.zeros_like(response_tensor, dtype=torch.float32)
    for start_token, end_token in token_positions:
        gt_mask[start_token:end_token] = 1.0
    
    gt_array = gt_mask.numpy().reshape(1, -1)
    im2 = ax2.imshow(gt_array, cmap='binary', aspect='auto')
    
    # Add token text labels to second subplot
    ax2.set_xticks(range(len(tokens)))
    ax2.set_xticklabels(tokens, rotation=45, ha='right')
    ax2.set_yticks([])
    
    # Set title for second subplot
    ax2.set_title("Ground Truth Tokens (Black = GT Token)")
    
    # Adjust layout
    plt.tight_layout()
    
    # Print detailed information
    print(f"\n{'='*20} Test Case {'='*20}")
    print(f"Mode: {mode}")
    print(f"Response text: {response_text}")
    print(f"Ground truth: {ground_truth}")
    print(f"Response reward: {response_reward}")
    print("\nToken-level results:")
    for i, (token, score, is_gt) in enumerate(zip(tokens, token_scores, gt_mask)):
        gt_mark = "[GT]" if is_gt else "   "
        print(f"Token {i:2d}: '{token:10s}' -> Score: {score:.3f} {gt_mark}")
    print("="*50)
    print(f"Response length: {len(response_text)} characters")
    print(f"Average token reward: {token_scores.mean().item():.4f}")
    
    # Save figure
    plt.savefig(f'token_rewards_{mode}.png')
    plt.close()

def run_tests():
    """
    Run all test cases
    """
    # Test decrease mode
#     print("\n=== Testing Decrease Mode ===")
#     visualize_token_scores(
#        response_text="""Let's talk about Star Wars. It's a great movie. 
#        The special effects in Star Wars were amazing. 
#        That's all I have to say.""",
#        ground_truth="Star Wars",
#        response_reward=1.0
#    )
#     visualize_token_scores(
#        response_text="""Let's talk about Star Wars. It's a great movie with amazing special effects. 
#        The story is captivating and the characters are memorable. 
#        Star Wars revolutionized the film industry with its groundbreaking visuals. 
#        Many other movies have tried to replicate its success.""",
#        ground_truth="Star Wars",
#        response_reward=1.0
#    )
    
#     # Test rule mode
#     print("\n=== Testing Rule Mode ===")
#     # Test case 1: Simple recommendation part test
#     visualize_token_scores(
#         response_text="""\\boxed{Star Wars; The Matrix}""",
#         ground_truth="Star Wars",
#         response_reward=1.0,
#         mode="rule",
#         min_ratio=0.5,
#         max_ratio=1.0
#     )
    
#     # Test case 2: Recommendation part test with year
#     visualize_token_scores(
#         response_text="""\\boxed{Star Wars (1977); The Matrix (1999)}""",
#         ground_truth="Star Wars",
#         response_reward=1.0,
#         mode="rule",
#         min_ratio=0.5,
#         max_ratio=1.0
#     )
    
#     # Test case 3: Complete recommendation part test
#     visualize_token_scores(
#         response_text="""Here are my recommendations:
#         \\boxed{The Godfather (1972); The Shawshank Redemption (1994); Star Wars (1977); The Matrix (1999)}
        
#         I hope you enjoy these movies.""",
#         ground_truth="Star Wars; The Godfather",
#         response_reward=1.0,
#         mode="rule",
#         min_ratio=0.5,
#         max_ratio=1.0
#     )
    
#     # Test case 4: Reasoning part test
#     visualize_token_scores(
#         response_text="""Let's analyze the movie recommendations:
#         \\boxed{The Matrix (1999); Inception (2010); Interstellar (2014)}
        
#         Star Wars revolutionized the film industry with its groundbreaking visuals.
#         The Godfather is considered one of the greatest films ever made.
        
#         These recommendations are based on your preferences.""",
#         ground_truth="Star Wars; The Godfather",
#         response_reward=1.0,
#         mode="rule",
#         min_ratio=0.5,
#         max_ratio=1.0
#     )
    
    # Test case 5: Mixed situation test
    # visualize_token_scores(
    #     response_text="""Let's analyze the movie recommendations:
    #     \\boxed{The Godfather (1972); The Shawshank Redemption (1994); Star Wars (1977)}
        
    #     Star Wars revolutionized the film industry with its groundbreaking visuals.
    #     The Godfather is considered one of the greatest films ever made.
        
    #     These recommendations are based on your preferences.""",
    #     ground_truth="Star Wars (1977); The Godfather (1972)",
    #     response_reward=1.0,
    #     mode="decrease",
    #     min_ratio=0.7,
    #     max_ratio=1.0
    # )

    visualize_token_scores(
        response_text="""To find a suitable movie for the user given their queries, I'll follow these steps:\n\n1. **Identify Movies Featuring Anna Friel**:\n   - Temptress Moon is confirmed to have featured Anna Friel based on the user's query.\n   - Looking through the list of movies, I find two that feature Anna Friel:\n     - Roula (1995)\n     - Raise the Red Lantern (1991)\n\n2. **Choose a Candidate That Matches the User's Prefereces**:\n   - Given the user's interest in movies featuring Anna Friel, both Roula and Raise the Red Lantern would be appropriate. However, because it's mentioned that the user is particularly interested in Mandarin films, Raise the Red Lantern fits this criteria better as it was made in Mandarin. It tells the tale of a concubine in Imperial China during the 19th century.\n   - Roula, on the other hand, appears not to be in Mandarin.\n\n3. **Conclusion**:\n   - Since Raise the Red Lantern is in Mandarin and features Anna Friel as Nadja Zhang, it is the best match for the user's query.\n\nTherefore, I choose \\boxed{Raise the Red Lantern (1991)}.
       """,
        ground_truth="...And Justice for All (1979)",
        response_reward=1.0,
        mode="rule",
        min_ratio=0.7,
        max_ratio=1.0
    )

if __name__ == "__main__":
    # Use more general font settings
    try:
        # Try to use system default font
        plt.rcParams['font.family'] = 'DejaVu Sans'
    except:
        # If failed, use default configuration
        plt.rcParams['font.family'] = 'sans-serif'
    
    # Ensure negative signs can be displayed
    plt.rcParams['axes.unicode_minus'] = False
    run_tests() 