from fastapi import FastAPI, HTTPException
import uvicorn
from pydantic import BaseModel
import networkx as nx
from typing import Optional
from verl.utils.reward_score.rec import extract_recommendation, get_movie_titles
import time
from contextlib import asynccontextmanager

# 全局变量存储图
_G = None

@asynccontextmanager
async def lifespan(app: FastAPI):
    """服务生命周期管理"""
    # 启动时加载图
    global _G
    try:
        start_time = time.time()
        _G = nx.read_gexf('data/item_attribute_graph.gexf')
        print(f"Graph loaded successfully, take {time.time() - start_time} seconds")
    except Exception as e:
        raise Exception(f"Failed to load graph: {str(e)}")
    yield
    # 关闭时清理资源
    _G = None

# 创建 FastAPI 应用实例
app = FastAPI(lifespan=lifespan)

def compute_qas(G, recommended_item, target_items, epsilon=0.01):
    """
    Compute Query Alignment Score (QAS) for a recommended item against target items.
    
    Args:
        G (nx.Graph): Bipartite item-attribute graph.
        recommended_item (str): The recommended item.
        target_items (set/list): Set of target items.
        epsilon (float): Small constant for inverse degree centrality.
        
    Returns:
        float: QAS value.
    """
    def get_attribute_neighborhood(G, items, mode='recommendation'):
        """
        获取与items相连的属性集合
        
        Args:
            G (nx.Graph): Bipartite item-attribute graph.
            items: Single item (str) or set of items (set/list).
            mode (str): 'recommendation' 或 'target'，用于区分不同的处理模式
                - 'recommendation': 返回推荐item的所有属性
                - 'target': 返回target items的共享属性
            
        Returns:
            set: 根据mode返回相应的属性集合
        """
        if isinstance(items, str):
            items = {items}
        
        if mode == 'recommendation':
            # 推荐模式：返回所有属性
            attributes = set()
            for item in items:
                attributes.update(G.neighbors(item))
            return attributes
        else:  # mode == 'target'
            # 目标模式：返回共享属性
            shared_attributes = None
            for item in items:
                if item not in G.nodes:
                    # print(f"item not in G.nodes: {item}")
                    continue
                item_attributes = set(G.neighbors(item))
                if shared_attributes is None:
                    shared_attributes = item_attributes
                else:
                    shared_attributes = shared_attributes.intersection(item_attributes)
            return shared_attributes if shared_attributes is not None else set()
        
    
    if recommended_item not in G.nodes:
        # print(f"recommended_item not in G.nodes: {recommended_item}")
        return -1
    # Get attribute neighborhoods
    A_rec = get_attribute_neighborhood(G, recommended_item)
    # print(f"A_rec: {A_rec}")
    A_target = get_attribute_neighborhood(G, target_items, mode='target')
    # print(f"A_target: {A_target}")
    # Get shared attributes
    shared_attributes = A_rec.intersection(A_target)
    # print(f"shared_attributes: {shared_attributes}")
    # Compute weights for all attributes in A_target
    # weights = compute_attribute_weights(G, A_target, epsilon)
    
    # # Compute numerator and denominator
    # numerator = sum(weights[attr] for attr in shared_attributes)
    # denominator = sum(weights[attr] for attr in A_target)

    numerator = len(shared_attributes)
    denominator = len(A_target)
    
    # Avoid division by zero
    if denominator == 0:
        return 0.0
    return numerator / denominator

def compute_qas_score(G, solution_str: str, ground_truth: str) -> float:
    """
    计算推荐答案与目标答案之间的 Query Alignment Score (QAS)
    
    Args:
        solution_str (str): 包含推荐电影的答案字符串
        ground_truth (str): 包含目标电影的字符串，以分号分隔
        
    Returns:
        float: 平均 QAS 值
    """
    
    # 提取推荐电影和目标电影
    recommendation = extract_recommendation(solution_str)

    if recommendation is None:
        return 0
        
    recommended_items = get_movie_titles(recommendation.split(';'))
    target_items = get_movie_titles(ground_truth.split(';'))   
    
    # 计算每个推荐电影的QAS并取平均值
    qas_scores = []
    for rec_item in recommended_items:
        qas = compute_qas(G, rec_item, target_items)
        qas_scores.append(qas)

    
    # 如果没有有效的QAS分数，返回0
    if not qas_scores or all(qas==-1 for qas in qas_scores):
        return 0
        
    # 对于QAS为-1的，将其设为非-1的平均值
    non_negative_qas_scores = [qas for qas in qas_scores if qas>=0]
    avg_qas = sum(non_negative_qas_scores) / len(non_negative_qas_scores)
    for qas in qas_scores:
        if qas==-1:
            qas_scores[qas_scores.index(qas)] = avg_qas
            
    assert all(qas>=0 for qas in qas_scores)
    return sum(qas_scores) / len(qas_scores)


class QASRequest(BaseModel):
    solution_str: str
    ground_truth: str

class QASResponse(BaseModel):
    qas_score: float

@app.on_event("startup")
async def startup_event():
    """服务启动时加载图"""
    global _G
    try:
        start_time = time.time()
        _G = nx.read_gexf('data/item_attribute_graph.gexf')
        print(f"Graph loaded successfully, take {time.time() - start_time} seconds")
    except Exception as e:
        raise Exception(f"Failed to load graph: {str(e)}")

@app.post("/compute_qas", response_model=QASResponse)
async def compute_qas_api(request: QASRequest):
    """计算QAS分数的API端点"""
    if _G is None:
        raise HTTPException(status_code=500, detail="Graph not loaded")
    
    try:
        qas_score = compute_qas_score(_G, request.solution_str, request.ground_truth)
        return QASResponse(qas_score=qas_score)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

if __name__ == "__main__":
    uvicorn.run("verl.utils.reward_score.qas_service:app", host="0.0.0.0", port=8001, reload=True)