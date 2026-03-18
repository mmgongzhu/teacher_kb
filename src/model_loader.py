"""
LLM 模型加载器 - 支持 Ollama 本地模型和远程 API
提供统一的对话接口
"""
from typing import Optional, List, Dict
import requests
import json


class ModelLoader:
    """LLM 模型加载器和调用封装"""
    
    def __init__(self, mode: str = "ollama", **kwargs):
        """
        初始化模型加载器
        
        Args:
            mode: 运行模式 ('ollama' | 'api')
            **kwargs: 其他配置参数
        """
        self.mode = mode
        self.config = kwargs
        
        if mode == "ollama":
            self.base_url = kwargs.get('base_url', 'http://localhost:11434')
            self.model_name = kwargs.get('model_name', 'qwen2.5:0.5b')
        elif mode == "api":
            self.base_url = kwargs.get('base_url', '')
            self.api_key = kwargs.get('api_key', '')
            self.model_name = kwargs.get('model_name', 'qwen-plus')
        else:
            raise ValueError(f"不支持的模式: {mode}")
        
        print(f"🤖 模型加载器初始化完成 (模式：{mode}, 模型：{self.model_name})")
    
    def chat(self, prompt: str, system_prompt: str = None, temperature: float = 0.7) -> str:
        """
        发送聊天请求
        
        Args:
            prompt: 用户问题
            system_prompt: 系统提示词 (可选)
            temperature: 生成温度 (0-2)
            
        Returns:
            模型回复文本
        """
        if self.mode == "ollama":
            return self._chat_ollama(prompt, system_prompt, temperature)
        elif self.mode == "api":
            return self._chat_api(prompt, system_prompt, temperature)
    
    def _chat_ollama(self, prompt: str, system_prompt: str = None, temperature: float = 0.7) -> str:
        """调用 Ollama 本地模型"""
        url = f"{self.base_url}/api/chat"
        
        messages = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": prompt})
        
        payload = {
            "model": self.model_name,
            "messages": messages,
            "stream": False,
            "options": {
                "temperature": temperature
            }
        }
        
        try:
            response = requests.post(url, json=payload, timeout=60)
            response.raise_for_status()
            result = response.json()
            return result.get('message', {}).get('content', '')
        except Exception as e:
            return f"[错误] Ollama 调用失败: {str(e)}"
    
    def _chat_api(self, prompt: str, system_prompt: str = None, temperature: float = 0.7) -> str:
        """调用远程 API 模型 (通义千问兼容格式)"""
        # 使用 DashScope/阿里云百炼兼容接口
        url = f"{self.base_url}/chat/completions"
        
        messages = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": prompt})
        
        payload = {
            "model": self.model_name,
            "messages": messages,
            "temperature": temperature
        }
        
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json"
        }
        
        try:
            response = requests.post(url, json=payload, headers=headers, timeout=60)
            response.raise_for_status()
            result = response.json()
            
            # 提取回复内容
            content = result.get('choices', [{}])[0].get('message', {}).get('content', '')
            return content if content else "[错误] API 返回空结果"
        except requests.exceptions.HTTPError as e:
            error_msg = e.response.text if hasattr(e, 'response') else str(e)
            return f"[错误] API 调用失败 ({e.response.status_code if hasattr(e, 'response') else 'unknown'}): {error_msg}"
        except Exception as e:
            return f"[错误] API 调用失败: {str(e)}"
    
    def is_available(self) -> bool:
        """检查模型是否可用"""
        if self.mode == "ollama":
            try:
                url = f"{self.base_url}/api/tags"
                response = requests.get(url, timeout=5)
                return response.status_code == 200
            except:
                return False
        elif self.mode == "api":
            return bool(self.api_key and self.base_url)
        return False


def demo():
    """演示模型调用"""
    # Ollama 模式
    print("=== Ollama 模式测试 ===")
    loader = ModelLoader(mode="ollama", base_url="http://localhost:11434", model_name="qwen2.5:0.5b")
    
    if loader.is_available():
        print("✅ Ollama 服务可用")
        response = loader.chat("请简要介绍一下师德的重要性。")
        print(f"回复: {response[:100]}...")
    else:
        print("⚠️ Ollama 服务不可用，请先启动 Ollama")
    
    # API 模式示例 (注释掉，避免实际调用)
    # print("\n=== API 模式测试 ===")
    # loader_api = ModelLoader(
    #     mode="api",
    #     base_url="https://dashscope.aliyuncs.com/compatible-mode/v1",
    #     api_key="your-api-key",
    #     model_name="qwen-plus"
    # )


if __name__ == "__main__":
    demo()
