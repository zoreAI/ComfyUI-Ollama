from .ollama_node import NODE_CLASS_MAPPINGS, NODE_DISPLAY_NAME_MAPPINGS
from .ollama_chat import OllamaChatNode, ChatHistoryViewerNode
from .ollama_stream import OllamaStreamNode, OllamaStreamProgressNode
from .image_utils import tensor_to_base64

# 合并所有节点
NODE_CLASS_MAPPINGS.update({
    "OllamaChat": OllamaChatNode,
    "ChatHistoryViewer": ChatHistoryViewerNode,
    "OllamaStream": OllamaStreamNode,
    "OllamaStreamProgress": OllamaStreamProgressNode,
})

NODE_DISPLAY_NAME_MAPPINGS.update({
    "OllamaChat": "💬 Ollama Chat (带历史)",
    "ChatHistoryViewer": "📜 Chat History Viewer (对话历史查看器)",
    "OllamaStream": "⚡ Ollama Stream (流式生成)",
    "OllamaStreamProgress": "📊 Stream Progress (流式进度显示)",
})

# 导出
__all__ = ['NODE_CLASS_MAPPINGS', 'NODE_DISPLAY_NAME_MAPPINGS', 'tensor_to_base64']
WEB_DIRECTORY = "./web"