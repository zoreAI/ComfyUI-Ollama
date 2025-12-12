import requests
import json
import threading
import time
from typing import Dict, Any
from dataclasses import dataclass


@dataclass
class StreamState:
    """流式输出状态管理"""
    text: str = ""
    done: bool = False
    error: str = ""


class OllamaStreamNode:
    """
    流式输出的Ollama节点
    支持实时显示生成的文本（在ComfyUI界面中）
    """

    def __init__(self):
        self.ollama_base_url = "http://localhost:11434"
        self.stream_states = {}  # 存储每个执行的流状态

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "prompt": ("STRING", {
                    "multiline": True,
                    "default": "Write a short story about AI",
                }),
                "model": (["llama2", "mistral", "codellama", "custom"], {
                    "default": "llama2"
                }),
                "custom_model": ("STRING", {
                    "default": "",
                    "placeholder": "自定义模型名称"
                }),
                "enable_streaming": ("BOOLEAN", {
                    "default": True,
                    "label_on": "启用流式输出",
                    "label_off": "普通输出"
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
                    "default": "",
                }),
            }
        }

    RETURN_TYPES = ("STRING", "STRING", "BOOLEAN")
    RETURN_NAMES = ("final_text", "stream_preview", "is_generating")
    FUNCTION = "generate_stream"
    CATEGORY = "🦙 Ollama/Stream"
    OUTPUT_NODE = True  # 标记为输出节点，支持前端更新

    def generate_stream(self, prompt, model, custom_model, enable_streaming,
                        temperature, seed, system_prompt="", unique_id=None) -> tuple:
        """
        流式生成文本
        unique_id: ComfyUI自动提供的唯一节点ID
        """
        # 检查服务
        try:
            requests.get(f"{self.ollama_base_url}/api/tags", timeout=5)
        except:
            return ("错误：Ollama服务未运行", "连接失败...", False)

        model_name = custom_model if model == "custom" and custom_model else model

        if not enable_streaming:
            # 非流式模式：返回普通结果
            return self._non_stream_generate(prompt, model_name, temperature, seed, system_prompt)

        # 流式模式
        try:
            # 初始化状态
            stream_id = str(unique_id) if unique_id else "default"
            self.stream_states[stream_id] = StreamState()

            # 启动流式生成线程
            thread = threading.Thread(
                target=self._stream_worker,
                args=(stream_id, prompt, model_name, temperature, seed, system_prompt)
            )
            thread.daemon = True
            thread.start()

            # 等待生成完成或超时
            timeout = 300  # 5分钟超时
            start_time = time.time()

            while not self.stream_states[stream_id].done:
                if time.time() - start_time > timeout:
                    self.stream_states[stream_id].error = "请求超时（5分钟）"
                    break
                time.sleep(0.1)

            # 获取最终结果
            state = self.stream_states[stream_id]
            preview_text = state.text[:200] + "..." if len(state.text) > 200 else state.text

            # 清理状态
            del self.stream_states[stream_id]

            if state.error:
                return (f"错误: {state.error}", preview_text, False)

            return (state.text, preview_text, False)

        except Exception as e:
            return (f"流式生成异常: {str(e)}", "错误", False)

    def _stream_worker(self, stream_id: str, prompt: str, model: str,
                       temperature: float, seed: int, system_prompt: str):
        """后台工作线程处理流式生成"""
        try:
            request_body = {
                "model": model,
                "prompt": prompt,
                "stream": True,
                "options": {
                    "temperature": temperature,
                    "seed": seed
                }
            }

            if system_prompt:
                request_body["system"] = system_prompt

            response = requests.post(
                f"{self.ollama_base_url}/api/generate",
                json=request_body,
                stream=True,
                timeout=300
            )

            if response.status_code != 200:
                self.stream_states[stream_id].error = f"HTTP {response.status_code}: {response.text}"
                return

            # 逐块读取流式响应
            full_text = ""
            chunk_count = 0

            for line in response.iter_lines():
                if line:
                    try:
                        data = json.loads(line.decode('utf-8'))
                        if "response" in data:
                            chunk = data["response"]
                            full_text += chunk
                            chunk_count += 1

                            # 更新状态
                            self.stream_states[stream_id].text = full_text

                            # 如果生成完成
                            if data.get("done", False):
                                self.stream_states[stream_id].done = True
                                print(f"[OllamaStream] 完成，共接收 {chunk_count} 个chunk")
                                break
                    except json.JSONDecodeError:
                        continue

            self.stream_states[stream_id].text = full_text
            self.stream_states[stream_id].done = True

        except Exception as e:
            self.stream_states[stream_id].error = str(e)
            self.stream_states[stream_id].done = True

    def _non_stream_generate(self, prompt, model, temperature, seed, system_prompt):
        """非流式生成备用方法"""
        request_body = {
            "model": model,
            "prompt": prompt,
            "stream": False,
            "options": {
                "temperature": temperature,
                "seed": seed
            }
        }

        if system_prompt:
            request_body["system"] = system_prompt

        try:
            response = requests.post(
                f"{self.ollama_base_url}/api/generate",
                json=request_body,
                timeout=120
            )

            if response.status_code == 200:
                result = response.json()
                text = result.get("response", "")
                return (text, text[:100] + "...", False)
            else:
                error = f"错误 ({response.status_code}): {response.text}"
                return (error, error, False)
        except Exception as e:
            error = f"异常: {str(e)}"
            return (error, error, False)


class OllamaStreamProgressNode:
    """
    显示流式生成进度和预览（辅助节点）
    """

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "final_text": ("STRING",),
                "stream_preview": ("STRING",),
                "is_complete": ("BOOLEAN",),
            }
        }

    RETURN_TYPES = ("STRING", "STRING", "BOOLEAN")
    RETURN_NAMES = ("text", "preview", "complete")
    FUNCTION = "show_progress"
    CATEGORY = "🦙 Ollama/Stream"
    OUTPUT_NODE = True

    def show_progress(self, final_text, stream_preview, is_complete):
        """
        显示当前流状态
        """
        return (final_text, stream_preview, is_complete)


# 导出
__all__ = ['OllamaStreamNode', 'OllamaStreamProgressNode']