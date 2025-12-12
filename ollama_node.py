import requests
import json
import torch
from typing import Dict, Any, Tuple
from .image_utils import tensor_to_base64, validate_base64_image


class OllamaGenerateNode:
    """
    ComfyUI节点：调用本地Ollama服务生成文本
    支持纯文本和图像输入（多模态模型）
    """

    def __init__(self):
        self.ollama_base_url = "http://localhost:11434"

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "prompt": ("STRING", {
                    "multiline": True,
                    "default": "Describe a beautiful landscape",
                    "placeholder": "输入你的提示词..."
                }),
                "model": (["llama2", "mistral", "codellama", "llava", "custom"], {
                    "default": "llama2"
                }),
                "custom_model": ("STRING", {
                    "default": "",
                    "placeholder": "自定义模型名称 (如果上面选择custom)"
                }),
                "temperature": ("FLOAT", {
                    "default": 0.7,
                    "min": 0.0,
                    "max": 2.0,
                    "step": 0.1,
                    "display": "slider"
                }),
                "max_tokens": ("INT", {
                    "default": 512,
                    "min": 1,
                    "max": 4096,
                    "step": 1,
                    "display": "number"
                }),
                "seed": ("INT", {
                    "default": 0,
                    "min": 0,
                    "max": 0xffffffffffffffff
                }),
            },
            "optional": {
                "system_prompt": ("STRING", {
                    "multiline": True,
                    "default": "You are a helpful assistant.",
                    "placeholder": "系统提示词..."
                }),
                "images": ("IMAGE",),  # 可选的图片输入（用于多模态模型如llava）
            }
        }

    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("generated_text",)
    FUNCTION = "generate_text"
    CATEGORY = "🦙 Ollama/Basic"

    def generate_text(self, prompt, model, custom_model, temperature, max_tokens, seed,
                      system_prompt="", images=None) -> tuple:
        """
        调用Ollama API生成文本
        """
        # 确保Ollama服务正在运行
        try:
            response = requests.get(f"{self.ollama_base_url}/api/tags", timeout=5)
            if response.status_code != 200:
                return (
                    f"错误：无法连接Ollama服务 (状态码: {response.status_code})。请确保Ollama正在运行 (ollama serve)。",)
        except requests.exceptions.ConnectionError:
            return (f"错误：无法连接Ollama服务。请确保Ollama正在运行 (ollama serve)。",)
        except Exception as e:
            return (f"错误：连接Ollama时发生异常: {str(e)}",)

        # 确定使用的模型
        model_name = custom_model if model == "custom" and custom_model else model

        # 构建请求体
        request_body = {
            "model": model_name,
            "prompt": prompt,
            "system": system_prompt,
            "stream": False,
            "options": {
                "temperature": temperature,
                "num_predict": max_tokens,
                "seed": seed
            }
        }

        # 如果提供了图片（用于多模态模型）
        if images is not None:
            try:
                # 转换为base64编码
                base64_image = tensor_to_base64(images)

                # 验证转换是否成功
                if not validate_base64_image(base64_image):
                    return ("错误：图像转换为base64失败或图像数据无效",)

                request_body["images"] = [base64_image]  # Ollama要求数组格式

                # 调试信息
                print(f"[Ollama] 成功转换图像为base64，长度: {len(base64_image)} 字符")

            except Exception as e:
                return (f"图像处理错误: {str(e)}",)

        try:
            # 调用Ollama generate API
            response = requests.post(
                f"{self.ollama_base_url}/api/generate",
                json=request_body,
                timeout=120  # 设置较长的超时时间
            )

            if response.status_code == 200:
                result = response.json()
                generated_text = result.get("response", "")
                return (generated_text,)
            else:
                error_msg = f"Ollama API错误 (状态码: {response.status_code}): {response.text}"
                return (error_msg,)

        except requests.exceptions.Timeout:
            return ("错误：Ollama请求超时。请尝试减少max_tokens或检查服务状态。",)
        except Exception as e:
            return (f"错误：调用Ollama API时发生异常: {str(e)}",)

    @classmethod
    def IS_CHANGED(cls, **kwargs):
        """
        确保每次生成都有不同的结果
        """
        return float("NaN") if kwargs.get("seed", 0) == -1 else kwargs.get("seed", 0)


class OllamaListModelsNode:
    """
    辅助节点：列出本地可用的Ollama模型
    """

    def __init__(self):
        self.ollama_base_url = "http://localhost:11434"

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {}
        }

    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("models_list",)
    FUNCTION = "list_models"
    CATEGORY = "🦙 Ollama/Utils"

    def list_models(self) -> tuple:
        """
        获取本地可用的模型列表
        """
        try:
            response = requests.get(f"{self.ollama_base_url}/api/tags", timeout=5)
            if response.status_code == 200:
                models_data = response.json()
                models = models_data.get("models", [])

                if not models:
                    return ("未找到任何Ollama模型。请运行 'ollama pull <model-name>' 下载模型。",)

                # 格式化模型列表
                model_list_str = "可用模型:\n" + "\n".join([
                    f"- {m.get('name', 'unknown')} (大小: {m.get('size', 0) / 1024 ** 3:.2f} GB)"
                    for m in models
                ])
                return (model_list_str,)
            else:
                return (f"无法获取模型列表 (状态码: {response.status_code})",)
        except Exception as e:
            return (f"连接Ollama服务失败: {str(e)}",)


# 注册节点
NODE_CLASS_MAPPINGS = {
    "OllamaGenerate": OllamaGenerateNode,
    "OllamaListModels": OllamaListModelsNode,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "OllamaGenerate": "🦙 Ollama 文本生成",
    "OllamaListModels": "🦙 列出Ollama模型",
}