from .ollama_node import NODE_CLASS_MAPPINGS, NODE_DISPLAY_NAME_MAPPINGS
from .ollama_chat import OllamaChatNode, ChatHistoryViewerNode
from .ollama_stream import OllamaStreamNode, OllamaStreamProgressNode

# 合并所有节点
NODE_CLASS_MAPPINGS.update({
    "OllamaChat": OllamaChatNode,
    "ChatHistoryViewer": ChatHistoryViewerNode,
    "OllamaStream": OllamaStreamNode,
    "OllamaStreamProgress": OllamaStreamProgressNode,
})

NODE_DISPLAY_NAME_MAPPINGS.update({
    "OllamaChat": "💬 Ollama Chat (对话模式)",
    "ChatHistoryViewer": "📜 Chat History Viewer",
    "OllamaStream": "⚡ Ollama Stream (流式生成)",
    "OllamaStreamProgress": "📊 Stream Progress",
})

# 导出
__all__ = ['NODE_CLASS_MAPPINGS', 'NODE_DISPLAY_NAME_MAPPINGS']