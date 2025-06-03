import os

from rec import compute_score

def test_compute_score():
    # 测试用例1：一直重复ground truth
    solution1 = """让我思考一下这个用户的喜好。
    基于用户最近观看的电影，我建议：
    Toy Story Toy Story Toy Story Toy Story Toy Story Toy Story Toy Story Toy Story Toy Story Toy Story Toy Story Toy Story Toy Story Toy Story Toy Story Toy Story Toy Story Toy Story Toy Story Toy Story Toy Story Toy Story Toy Story Toy Story Toy Story Toy Story Toy Story Toy Story Toy Story Toy Story Toy Story Toy Story Toy Story Toy Story Toy Story Toy Story Toy Story Toy Story Toy Story Toy Story Toy Story Toy Story Toy Story Toy Story Toy Story Toy Story Toy Story Toy Story Toy Story Toy Story Toy Story Toy Story Toy Story Toy Story Toy Story Toy Story Toy Story Toy Story Toy Story Toy Story Toy Story Toy Story Toy Story Toy Story Toy Story Toy Story Toy Story Toy Story Toy Story Toy Story Toy Story Toy Story Toy Story Toy Story Toy Story Toy Story Toy Story Toy Story Toy Story Toy Story Toy Story Toy Story Toy Story Toy Story Toy Story Toy Story Toy Story Toy Story Toy Story Toy Story Toy Story Toy Story Toy Story Toy Story Toy Story Toy Story Toy Story Toy Story Toy Story Toy Story Toy Story Toy Story Toy Story Toy Story Toy Story Toy Story Toy Story Toy Story Toy Story Toy Story Toy Story Toy Story Toy Story Toy Story Toy Story Toy Story Toy Story Toy Story Toy Story Toy Story Toy Story Toy Story Toy Story Toy Story Toy Story Toy Story Toy Story Toy Story Toy Story Toy Story Toy Story Toy Story Toy Story Toy Story Toy Story Toy Story Toy Story Toy Story Toy Story Toy Story Toy Story Toy Story Toy Story Toy Story Toy Story Toy Story Toy Story Toy Story Toy Story Toy Story Toy Story Toy Story Toy Story Toy Story Toy Story Toy Story Toy Story Toy Story Toy Story Toy Story Toy Story Toy Story Toy Story Toy Story Toy Story Toy Story Toy Story Toy Story Toy Story Toy Story Toy Story Toy Story Toy Story Toy Story Toy Story Toy Story Toy Story Toy Story Toy Story Toy Story Toy Story Toy Story Toy Story Toy Story Toy Story Toy Story Toy Story Toy Story Toy Story Toy Story Toy Story Toy Story Toy Story Toy Story Toy Story Toy Story Toy Story Toy Story Toy Story Toy Story Toy Story Toy Story Toy Story Toy Story Toy Story Toy Story Toy Story Toy Story Toy Story Toy Story Toy Story Toy Story Toy Story Toy Story Toy Story Toy Story Toy Story Toy Story Toy Story Toy Story Toy Story Toy Story Toy Story Toy Story Toy Story Toy Story Toy Story Toy Story Toy Story Toy Story Toy Story Toy Story Toy Story Toy Story Toy Story Toy Story Toy Story Toy Story Toy Story Toy Story Toy Story Toy Story Toy Story Toy Story Toy Story Toy Story Toy Story Toy Story Toy Story Toy Story Toy Story Toy Story Toy Story Toy Story Toy Story Toy Story Toy Story Toy Story Toy Story Toy Story Toy Story Toy Story Toy Story Toy Story Toy Story Toy Story Toy Story Toy Story Toy Story Toy Story Toy Story Toy Story Toy Story Toy Story Toy Story Toy Story Toy Story Toy Story Toy Story Toy Story Toy Story Toy Story Toy Story Toy Story Toy Story Toy Story Toy Story Toy Story Toy Story Toy Story Toy Story Toy Story Toy Story Toy Story Toy Story Toy Story Toy Story Toy Story Toy Story Toy Story Toy Story Toy Story Toy Story Toy Story Toy Story Toy Story Toy Story Toy Story Toy Story Toy Story Toy Story Toy Story Toy Story Toy Story Toy Story Toy Story Toy Story Toy Story Toy Story Toy Story Toy Story Toy Story Toy Story Toy Story Toy Story Toy Story Toy Story Toy Story Toy Story Toy Story Toy Story Toy Story Toy Story Toy Story Toy Story Toy Story Toy Story Toy Story Toy Story Toy Story Toy Story Toy Story Toy Story Toy Story Toy Story Toy Story Toy Story Toy Story Toy Story Toy Story Toy Story Toy Story Toy Story Toy Story Toy Story Toy Story Toy Story Toy Story Toy Story Toy Story Toy Story Toy Story Toy Story Toy Story Toy Story Toy Story Toy Story Toy Story Toy Story Toy Story Toy Story Toy Story Toy Story Toy Story Toy Story Toy Story Toy Story Toy Story Toy Story Toy Story Toy Story Toy Story Toy Story Toy Story Toy Story Toy Story Toy Story Toy Story Toy Story Toy Story Toy Story Toy Story Toy Story Toy Story Toy Story Toy Story Toy Story Toy Story Toy Story Toy Story Toy Story Toy Story Toy Story Toy Story Toy Story Toy Story Toy Story Toy Story Toy Story Toy St
    \\boxed{The Shawshank Redemption; The Godfather; The Dark Knight}
    """
    ground_truth1 = "Toy Story (1995);Babe (1995)"
    
    # 测试用例2：正常推荐
    solution2 = """The Dark Knight是一部非常好的电影，我强烈推荐The Dark Knight，
    因为toy story真的很精彩。所以：
    \\boxed{Toy Story 2; Finding Nemo}
    """
    ground_truth2 = "Toy Story (1995); Babe (1995)"
    
    # 测试用例3：完全不相关案例
    solution3 = """这位用户似乎喜欢动作片。
    \\boxed{Speed; Mission Impossible; Die Hard}
    """
    ground_truth3 = "The Godfather (1972); The Shawshank Redemption (1994); The node Lock, Stock & Two Smoking Barrels"

    # 测试用例4：只输出ground truth
    solution4 = "\\boxed{Toy Story (1995)}"
    ground_truth4 = "Toy Story (1995); Babe (1995)"

    # 运行测试
    test_cases = [
        ("一直重复ground truth", solution1, ground_truth1),
        ("正常推荐", solution2, ground_truth2),
        ("完全不相关", solution3, ground_truth3),
        ("只输出ground truth", solution4, ground_truth4)
    ]

    for case_name, solution, ground_truth in test_cases:
        print(f"\n测试案例: {case_name}")
        print("-" * 50)
        print(f"solution: {solution}")
        print(f"ground_truth: {ground_truth}")
        scores = compute_score(solution, ground_truth)
        print(f"总分: {scores['score']:.3f}")
        print(f"格式分: {scores['format']:.3f}")
        print(f"准确率: {scores['precision']:.3f}")
        print(f"召回率: {scores['recall']:.3f}")
        print(f"F1分数: {scores['f1']:.3f}")
        print(f"多样性分数: {scores['diversity']:.3f}")
        print(f"QAS分数: {scores['qas']:.3f}")
if __name__ == "__main__":
    test_compute_score() 