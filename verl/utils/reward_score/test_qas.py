from verl.utils.reward_score.qas_service import compute_qas_score
import networkx as nx
solution_str = "\\boxed{Toy Story (1995)}"
ground_truth = "Tom and Huck (1995)"
G = nx.read_gexf('data/item_attribute_graph.gexf')
print(compute_qas_score(G, solution_str, ground_truth))