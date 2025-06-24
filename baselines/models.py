#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
简化的模型调用框架
"""

import json
import time
from openai import OpenAI
import requests

class SimpleModel:
    """简化的模型类"""
    
    def __init__(self, model_name: str, api_key: str, base_url: str):
        """
        初始化模型
        
        Args:
            model_name: 模型名称
            api_key: API密钥
            base_url: API基础URL
        """
        self.model_name = model_name
        self.api_key = api_key
        self.base_url = base_url
        self.client = OpenAI(api_key=api_key, base_url=base_url)
    
    def call(self, prompt: str) -> str:
        """
        调用模型
        
        Args:
            prompt: 输入提示
            
        Returns:
            模型响应
        """
        try:
            response = self.client.chat.completions.create(
                model=self.model_name,
                messages=[
                    {"role": "system", "content": "You are a helpful assistant."},
                    {"role": "user", "content": prompt},
                ],
                stream=False,
                temperature=1.0,
                max_tokens=768
            )
            return response.choices[0].message.content
        except Exception as e:
            print(f"API调用失败: {e}")
            return ""

def create_model(model_name: str, api_key: str, base_url):
    """创建模型实例"""
    return SimpleModel(model_name, api_key, base_url) 