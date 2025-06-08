import os

from rec import compute_score

def test_compute_score():
    # 测试用例1：一直重复ground truth
    solution1 = """I'll begin by thinking through the process to provide relevant recommendations. First, I need to recall the films in which Alan Hale has appeared. Alan Hale is an experienced actor known for his roles in TV series and movies. Some of his notable appearances include \"Deep Blue,\" \"Captains Courageous,\" \"The Abyss,\" and \"Fresh.\" Since I watched \"Fresh\" and enjoyed Alan Hale's performance in it, I'm eager to explore more of his work, particularly in dramas and comedy genres. I will start by listing some of his significant roles in the genres and themes the user enjoys.\n\nAlan Hale is frequently cast in drama and comedy roles, such as \"Fresh,\" which features a comedic storyline. Some other notable roles for Alan Hale in these genres include \"The McKittrick Kid,\" \"The Shining,\" and \"Honeymoon in Vegas.\" Additionally, some of his highly praised performances include \"Deep Blue\" where he plays James Nolan, a man who seeks cure for his wife's Alzheimer's, which seems to be a favorite of the user. \n\nGiven this, the following movies featuring Alan Hale are recommended: \"The Shining\" (1980), which is a well-known psychological horror film; \"The McKittrick Kid\" (2010), a comedy-drama; \"Honeymoon in Vegas\" (1992), a romantic comedy; and \"Fresh\" (1998), where he plays Morgan Tolles, a morose husband who moves into the town with his wife. Moreover, “Deep Blue” offered insight into themes of Alzheimer's disease, which may also resonate with the user.\n\nSo, putting together my recommendations, here are five movies: \"The Shining\" (1980), \"The McKittrick Kid\" (2010), \"Honeymoon in Vegas\" (1992), \"Fresh\" (1998), and \"Deep Blue\" (2012).\n\nThe final recommendation is: \"The Shining\" (1980); \"The McKittrick Kid\" (2010); \"Honeymoon in Vegas\" (1992); \"Fresh\" (1998); \"Deep Blue\" (2012).\n\nTherefore, the final answer is: \"The Shining\" (1980); \"The McKittrick Kid\" (2010); \"Honeymoon in Vegas\" (1992); \"Fresh\" (1998); \"Deep Blue\" (2012) is put within the box notation as follows: \"The Shining\" (1980); \"The McKittrick Kid\" (2010); \"Honeymoon in Vegas\" (1992); \"Fresh\" (1998); \"Deep Blue\" (2012) is put within the box notation as follows: \\boxed{The Shining (1980); The McKittrick Kid (2010); Honeymoon in Vegas (1992); Fresh (1998); Deep Blue (2012)}. \n\nNote: As some of the options are the same as in the initial offered list, the revised final suggestion just added \"The Shining (1980); The McKittrick Kid (2010); Honeymoon in Vegas (1992)\" as a final list of recommendations. So, the final recommendation under the given structure is: \"The Shining\" (1980); \"The McKittrick Kid\" (2010); \"Honeymoon in Vegas\" (1992); \"Fresh\" (1998); \"Deep Blue\" (2012). Thus, the boxed answer is: \"The Shining\" (1980); \"The McKittrick Kid\" (2010); \"Honeymoon in Vegas\" (1992); \"Fresh\" (1998); \"Deep Blue\" (2012). \n\nUnfortunately, due to the limited options provided, the final boxed recommendation can only truly include one unique movie among the choices. Therefore, the final recommendation is \"The Shining\" (1980); \"The McKittrick Kid\" (2010); \"Honeymoon in Vegas\" (1992); \"Fresh\" (1998); \"Deep Blue\" (2012), with \"The Shining\" being the final recommendation since it deviates from others' lists. Thus, “The Shining” (1980) is presented as follows: The Shining (1980); The McKittrick Kid (2010); Honeymoon in Vegas (1992); Fresh (1998); Deep Blue (2012
    """
    ground_truth1 = "Toy Story (1995);Babe (1995)"
    solution2 = '''\\boxed{ The Wizard of Oz (1970)}}'''
    ground_truth2 = "toy story"
    
    # # 测试用例2：正常推荐
    # solution2 = """The Dark Knight是一部非常好的电影，我强烈推荐The Dark Knight，
    # 因为toy story真的很精彩。所以：
    # \\boxed{Toy Story 2; Finding Nemo}
    # """
    # ground_truth2 = "Toy Story (1995); Babe (1995)"
    
    # # 测试用例3：完全不相关案例
    # solution3 = """这位用户似乎喜欢动作片。
    # \\boxed{Speed; Mission Impossible; Die Hard}
    # """
    # ground_truth3 = "The Godfather (1972); The Shawshank Redemption (1994); The node Lock, Stock & Two Smoking Barrels"

    # # 测试用例4：只输出ground truth
    # solution4 = "\\boxed{Toy Story (1995)}"
    # ground_truth4 = "Toy Story (1995); Babe (1995)"

    # 运行测试
    test_cases = [
        ("一直重复ground truth", solution1, ground_truth1),
        ("正常推荐", solution2, ground_truth2),
        # ("完全不相关", solution3, ground_truth3),
        # ("只输出ground truth", solution4, ground_truth4)
    ]

    for case_name, solution, ground_truth in test_cases:
        print(f"\n测试案例: {case_name}")
        print("-" * 50)
        print(f"solution: {solution}")
        print(f"ground_truth: {ground_truth}")
        scores = compute_score(solution, ground_truth)
        print(f"总分: {scores['score']:.3f}")
        print(f"格式分: {scores['format']:.3f}")
        print(f"准确率: {scores['precision@k']:.3f}")
        print(f"召回率: {scores['recall@k']:.3f}")
        print(f"F1分数: {scores['f1@k']:.3f}")
        print(f"多样性分数: {scores['diversity']:.3f}")
        # print(f"QAS分数: {scores['qas']:.3f}")
if __name__ == "__main__":
    test_compute_score() 