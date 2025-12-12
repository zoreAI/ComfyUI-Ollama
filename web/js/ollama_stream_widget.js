// 为流式输出创建自定义前端显示组件
import { api } from "../../../scripts/api.js";
import { ComfyWidgets } from "../../../scripts/widgets.js";

// 注册自定义节点类型
app.registerExtension({
    name: "comfyui.ollama.stream",

    async beforeRegisterNodeDef(nodeType, nodeData, app) {
        // 处理流式输出节点
        if (nodeData.name === "OllamaStreamNode") {
            const original_nodeCreated = nodeType.prototype.onNodeCreated;

            nodeType.prototype.onNodeCreated = function() {
                const r = original_nodeCreated ? original_nodeCreated.apply(this, arguments) : undefined;

                // 添加流式预览文本框
                const streamWidget = ComfyWidgets["STRING"](this, "stream_preview", ["STRING", { multiline: true }], app).widget;
                streamWidget.inputEl.readOnly = true;
                streamWidget.inputEl.style.background = "#1e1e1e";
                streamWidget.inputEl.style.color = "#4ec9b0";
                streamWidget.inputEl.style.fontFamily = "monospace";
                streamWidget.inputEl.style.fontSize = "12px";

                // 添加进度指示器
                const progressWidget = this.addWidget("text", "progress", "等待中...", () => {}, {
                    serialize: false,
                    y: 10
                });

                // 标记为输出节点
                this.outputs[0].name = "final_text";
                this.outputs[1].name = "stream_preview";
                this.outputs[2].name = "is_generating";

                return r;
            };

            // 处理执行进度更新
            const original_onExecuted = nodeType.prototype.onExecuted;
            nodeType.prototype.onExecuted = function(message) {
                if (original_onExecuted) {
                    original_onExecuted.call(this, message);
                }

                // 更新预览文本
                if (message.stream_preview) {
                    const previewWidget = this.widgets.find(w => w.name === "stream_preview");
                    if (previewWidget) {
                        previewWidget.value = message.stream_preview;
                    }
                }

                // 更新进度
                if (message.progress !== undefined) {
                    const progressWidget = this.widgets.find(w => w.name === "progress");
                    if (progressWidget) {
                        const pct = Math.round(message.progress * 100);
                        progressWidget.value = pct >= 100 ? "完成" : `生成中... ${pct}%`;
                    }
                }
            };
        }

        // 处理对话历史查看器
        if (nodeData.name === "ChatHistoryViewerNode") {
            const original_nodeCreated = nodeType.prototype.onNodeCreated;

            nodeType.prototype.onNodeCreated = function() {
                const r = original_nodeCreated ? original_nodeCreated.apply(this, arguments) : undefined;

                // 添加对话历史显示区域
                const historyWidget = ComfyWidgets["STRING"](this, "formatted_history", ["STRING", { multiline: true }], app).widget;
                historyWidget.inputEl.readOnly = true;
                historyWidget.inputEl.style.height = "300px";
                historyWidget.inputEl.style.background = "#2d2d2d";
                historyWidget.inputEl.style.fontFamily = "monospace";
                historyWidget.inputEl.style.fontSize = "11px";

                return r;
            };
        }
    },

    // 注册自定义socket端点
    async setup() {
        // 监听流式更新事件
        api.addEventListener("ollama_stream_update", (event) => {
            const { node_id, text, progress } = event.detail;
            const node = app.graph.getNodeById(node_id);

            if (node && node.comfyClass === "OllamaStreamNode") {
                // 更新UI
                const previewWidget = node.widgets.find(w => w.name === "stream_preview");
                if (previewWidget) {
                    previewWidget.value = text || "";
                }

                const progressWidget = node.widgets.find(w => w.name === "progress");
                if (progressWidget) {
                    const pct = Math.round((progress || 0) * 100);
                    progressWidget.value = pct >= 100 ? "完成" : `生成中... ${pct}%`;
                }
            }
        });
    }
});