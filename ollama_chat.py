import requests
import json
from typing import List, Dict, Any, Tuple, Optional


class OllamaChatNode:
    """
    支持多轮对话的Ollama节点
    自动管理对话历史上下文
    """

    def __init__(self):
        self.ollama_base_url = "http://localhost:11434"

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "prompt": ("STRING", {
                    "multiline": True,
                    "default": "Hello!",
                    "placeholder": "输入你的消息..."
                }),
                "model": (["llama2", "mistral", "codellama", "custom"], {
                    "default": "llama2"
                }),
                "custom_model": ("STRING", {
                    "default": "",
                    "placeholder": "自定义模型名称"
                }),
                "mode": (["chat", "chat_with_history"], {
                    "default": "chat_with_history"
                }),
                "max_history_length": ("INT", {
                    "default": 10,
                    "min": 1,
                    "max": 100,
                    "step": 1,
                    "display": "number"
                }),
                "temperature": ("FLOAT", {
                    "default": 0.7,
                    "min": 0.0,
                    "max": 2.0,
                    "step": 0.1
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
                "history": ("CHAT_HISTORY",),  # 自定义类型，接收历史记录
                "clear_history": ("BOOLEAN", {
                    "default": False,
                    "label_on": "清空历史",
                    "label_off": "保留历史"
                }),
            }
        }

    RETURN_TYPES = ("STRING", "CHAT_HISTORY", "STRING")
    RETURN_NAMES = ("response", "updated_history", "full_conversation")
    FUNCTION = "chat"
    CATEGORY = "Ollama/Chat"

    def chat(self, prompt, model, custom_model, mode, max_history_length,
             temperature, seed, system_prompt="", history=None, clear_history=False, images=None) -> tuple:
        """
        带历史记录的对话生成
        """
        # 检查服务
        try:
            requests.get(f"{self.ollama_base_url}/api/tags", timeout=5)
        except:
            return ("错误：Ollama服务未运行", None, "")

        model_name = custom_model if model == "custom" and custom_model else model

        # 初始化或清理历史
        if history is None or clear_history:
            history = []

        # 确保历史记录是列表格式
        if not isinstance(history, list):
            history = []

        # 构建消息列表
        messages = []

        # 添加系统消息（如果存在）
        if system_prompt.strip():
            messages.append({
                "role": "system",
                "content": system_prompt
            })

        # 添加历史消息，限制长度
        if mode == "chat_with_history":
            # 只保留最近的N轮对话（每轮包含user和assistant）
            history_to_keep = history[-(max_history_length * 2):]
            messages.extend(history_to_keep)

        # 添加当前用户消息
        messages.append({
            "role": "user",
            "content": prompt
        })

        # 准备API请求
        request_body = {
            "model": model_name,
            "messages": messages,
            "stream": False,
            "options": {
                "temperature": temperature,
                "seed": seed
            }
        }

        try:
            response = requests.post(
                f"{self.ollama_base_url}/api/chat",
                json=request_body,
                timeout=120
            )

            if response.status_code == 200:
                result = response.json()
                assistant_message = result.get("message", {}).get("content", "")

                # 构建更新后的历史
                updated_history = history.copy()
                updated_history.append({
                    "role": "user",
                    "content": prompt
                })
                updated_history.append({
                    "role": "assistant",
                    "content": assistant_message
                })

                # 生成完整对话文本用于显示
                full_conversation = self._format_conversation(updated_history, system_prompt)

                return (assistant_message, updated_history, full_conversation)
            else:
                error_msg = f"API错误 ({response.status_code}): {response.text}"
                return (error_msg, history, "")

        except Exception as e:
            return (f"异常: {str(e)}", history, "")

    def _format_conversation(self, history: List[Dict], system_prompt: str) -> str:
        """格式化对话历史为可读文本"""
        lines = []
        if system_prompt:
            lines.append(f"[System] {system_prompt}\n")

        for msg in history:
            role = msg.get("role", "").upper()
            content = msg.get("content", "")
            lines.append(f"{role}: {content}")

        return "\n".join(lines)


class ChatHistoryViewerNode:
    """
    查看和编辑对话历史
    """

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "history": ("CHAT_HISTORY",),
            },
            "optional": {
                "export_format": (["raw", "markdown", "json"], {
                    "default": "markdown"
                }),
            }
        }

    RETURN_TYPES = ("STRING", "CHAT_HISTORY")
    RETURN_NAMES = ("formatted_history", "history")
    FUNCTION = "view_history"
    CATEGORY = "Ollama/Chat"

    def view_history(self, history, export_format="markdown") -> tuple:
        if not history or not isinstance(history, list):
            return ("No history available", [])

        if export_format == "raw":
            formatted = "\n".join([f"{m.get('role', 'unknown')}: {m.get('content', '')}" for m in history])
        elif export_format == "json":
            formatted = json.dumps(history, indent=2, ensure_ascii=False)
        else:  # markdown
            formatted = self._to_markdown(history)

        return (formatted, history)

    def _to_markdown(self, history: List[Dict]) -> str:
        lines = []
        for msg in history:
            role = msg.get("role", "")
            content = msg.get("content", "")
            if role == "user":
                lines.append(f"**User**: {content}")
            elif role == "assistant":
                lines.append(f"**Assistant**: {content}")
            elif role == "system":
                lines.append(f"*System: {content}*")
            lines.append("")

        return "\n".join(lines)


# 注册自定义类型
class ChatHistory:
    """自定义类型标记，用于在节点间传递对话历史"""

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {}}

    @classmethod
    def VALIDATE_INPUTS(cls, input_types):
        return True


# 导出
__all__ = ['OllamaChatNode', 'ChatHistoryViewerNode']