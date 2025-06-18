import unittest
from verl.utils.reward_score.rec import (
    calculate_recommendation_metrics,
    extract_recommendation,
    format_reward,
    diversity_reward,
    recommendation_reward
)

grpo_sample = {"input": "Query: I've been watching fantasy and adventure films such as 'Raiders of the Lost Ark' and 'The Dark Crystal'. Can you recommend something with similar epic storytelling and fantastical elements?\nassistant\n", "output": "Let's break down this recommendation query to find movies with epic storytelling and fantastical elements, somewhat similar to \"Raiders of the Lost Ark\" and \"The Dark Crystal\".\n\n1. **Understanding the Query:**\n   - \"Raiders of the Lost Ark\" has action-filled adventure, mixes history, and also includes a bit of fantasy with a treasure hunt set in an ancient setting.\n   - \"The Dark Crystal\" is a fantasy epic, set in a magical world combining realistic artistry and fantastical creatures and props.\n\n2. **Identifying Key Elements (similar to the above movies):**\n   - **Epic storytelling:** Many stories that attract the fantasy and adventure genre are rich in narrative and imaginative elements.\n   - **Fantastical elements:** It involves magical beings, mythical creatures, magical adventures, or other extraordinary events.\n\n3. **Finding Fantasy and Adventure Films:**\n   - **1. \"Legend\" (1981):** This film is an adventure as well as a fantasy that borrows elements from \"Raiders of the Lost Ark.\" It's a magical adventure set in the kingdom of Cornwall.\n   - **2. \"Legend\" (1981):** This one will have a similar intrigue as \"Raiders\", with elements of a treasure hunt, magical beings, and an exciting adventure.\n   - **3. \"Beauty and the Beast\" (1991):** Combining a fairytale with the epic setup of fairy stories, this film is otherworldly yet includes a fairy heroine and a charming prince who takes the form of a beast.\n   - **4. \"Legend\" (1981):** Another Legend has a three-part series with a complex mythology behind it, blending adventurism involving magical beings and society changes.\n   - **5. \"Legend\" (1981):** Interestingly, although this time as another adaptation, it retains the malleable character and enchanted morality that \"Legend\" is known for.\n\n4. **Formulating the Final Recommendations:**\n   - Sifting through these options, the most fitting companions based on the specified qualities are: \\boxed{Legend (1981); Legend (1991); Legend (1981); Legend (1981); Beauty and the Beast (1991)}.\n\nThese films engage the imagination and storytelling, much like the originals the user enjoyed, each with their unique appeal within the broader fantasy and adventure genre.", "score": 0.75, "step": 155, "format": 0.5, "precision@k": 0.2, "recall@k": 1.0, "f1@k": 0.33333333333333337, "ndcg@k": 1.0, "diversity": 0.7117851264816121}

output = "\\boxed{Ordinary People (1988); Jurassic Park (1993); The Client (1984)}"
ground_truth = ';'.join(['Legend (1985)', 'Jurassic Park (1993) '])
metrics = recommendation_reward(output,ground_truth,metrics='ndcg@k',k=5)
# \\boxed{Legend (1981); Legend (1991); Legend (1981); Legend (1981); Beauty and the Beast (1991)}
# "precision@k": 0.2, "recall@k": 1.0, "f1@k": 0.33333333333333337, "ndcg@k": 1.0,
print(metrics)
