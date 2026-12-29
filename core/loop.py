# -*- coding: utf-8 -*-
"""手写 Agent 主循环（核心）：绝不依赖 LangChain / Dify 等框架。

流程：
  输入预处理(多模态/文件) -> 上下文检索与压缩 -> while 循环调用 Qwen
  -> 若返回 tool_calls 则本地分发执行并回填 tool 消息 -> 直到无 tool_calls 或达上限
"""
import json
from typing import Any, Dict, List, Optional

from config import MAX_TURNS, DEMO_MODE, MODEL_MAIN
from core.qwen_client import QwenClient
from core.tool_registry import ToolRegistry
from core.context import ContextEngine
from core import subagent
from tools import builtin, multimodal


DEFAULT_SYSTEM = (
    "你是基于通义千问 API 构建的通用智能体，由手写主循环驱动（禁用 LangChain/Dify）。"
    "你可以调用工具完成多模态理解、联网搜索、Python 执行、数值计算、任务拆解并发与资料检索。"
    "当任务需要多角度独立分析时，使用 delegate_tasks 并发派生子Agent；"
    "需要查资料时使用 retrieve_knowledge；需要画图时用 generate_chart。"
)


def build_registry(client: QwenClient, context: ContextEngine) -> ToolRegistry:
    """注册所有 Function Call 工具及其 JSON Schema。"""
    r = ToolRegistry()
    r.register(
        "run_python", "在隔离沙箱执行本地 Python 代码，返回 stdout 与生成的图片路径",
        {"type": "object", "properties": {"code": {"type": "string", "description": "要执行的 Python 代码"}},
         "required": ["code"]},
        builtin.run_python,
    )
    r.register(
        "calculate", "数值与符号计算：算术表达式、区间求和、解方程、积分、矩阵",
        {"type": "object", "properties": {"expression": {"type": "string", "description": "计算表达式或问题"}},
         "required": ["expression"]},
        builtin.calculate,
    )
    r.register(
        "web_search", "联网搜索实时信息（真实模式由千问内置 enable_search 提供）",
        {"type": "object", "properties": {"query": {"type": "string", "description": "搜索关键词"}},
         "required": ["query"]},
        builtin.web_search, builtin=True,
    )
    r.register(
        "understand_image", "用视觉模型理解图像内容，支持目标识别/OCR/场景描述",
        {"type": "object", "properties": {
            "question": {"type": "string", "description": "关于图片的问题"},
            "image_path": {"type": "string", "description": "图片路径，可留空自动取最近上传的图片"}},
         "required": ["question"]},
        multimodal.understand_image,
    )
    r.register(
        "transcribe_audio", "将语音/音频转写为文字",
        {"type": "object", "properties": {"audio_path": {"type": "string", "description": "音频路径，可留空"}},
         "required": []},
        multimodal.transcribe_audio,
    )
    r.register(
        "parse_office_file", "解析 PDF/Word/Excel/PPT/CSV/TXT 等办公文件",
        {"type": "object", "properties": {"path": {"type": "string", "description": "文件路径，可留空自动取最近上传"}},
         "required": []},
        multimodal.parse_office_file,
    )
    r.register(
        "generate_chart", "生成数据可视化图表（matplotlib），返回图片 URL",
        {"type": "object", "properties": {
            "topic": {"type": "string", "description": "图表主题"},
            "data_json": {"type": "string", "description": "可选，JSON 格式 {'x':[], 'y':[], 'title':''}"}},
         "required": ["topic"]},
        multimodal.generate_chart,
    )
    r.register(
        "retrieve_knowledge", "从知识库检索资料（Grep 关键词匹配，零额外模型/费用）",
        {"type": "object", "properties": {
            "query": {"type": "string", "description": "检索问题或关键词"}},
         "required": ["query"]},
        lambda query: context.retrieve(query, mode="grep"),
    )
    async def _delegate(task: str, num_subtasks: int = 3) -> str:
        return await subagent.orchestrate(task, num_subtasks, client)

    r.register(
        "delegate_tasks", "拆解任务并并发派生多个独立上下文的子Agent，汇总结果",
        {"type": "object", "properties": {
            "task": {"type": "string", "description": "待拆解的总任务"},
            "num_subtasks": {"type": "integer", "description": "子Agent 数量，默认3"}},
         "required": ["task"]},
        _delegate,
    )
    return r


class AgentLoop:
    def __init__(self, client: QwenClient = None, system_prompt: str = DEFAULT_SYSTEM):
        self.client = client or QwenClient()
        self.context = ContextEngine(self.client)
        self.registry = build_registry(self.client, self.context)
        self.system_prompt = system_prompt
        self.sessions: Dict[str, List[Dict[str, Any]]] = {}  # 多轮会话历史

    async def run(self, user_input: str, session_id: str = "default",
                  attachment_text: str = "") -> Dict[str, Any]:
        """执行一轮完整对话，返回最终答复与工具调用轨迹。"""
        import asyncio
        history = self.sessions.setdefault(session_id, [])
        trace: List[Dict[str, Any]] = []

        # 1) 输入预处理：把上传文档/图像解析结果拼进用户消息
        content = user_input
        if attachment_text:
            content += f"\n\n[附件解析内容]\n{attachment_text[:3000]}"

        # 2) 上下文工程：检索相关背景 + 压缩过长历史
        history.append({"role": "user", "content": content})
        messages = [{"role": "system", "content": self.system_prompt}]
        messages += self.context.compress(history)

        # 3) 手写主循环
        final_answer = ""
        for turn in range(MAX_TURNS):
            calls = self.registry.schemas()
            enable_search = ("联网" in content or "搜索" in content or "最新" in content or "天气" in content)
            msg = await asyncio.to_thread(
                self.client.chat, messages, calls, enable_search
            )
            messages.append(msg)
            tool_calls = msg.get("tool_calls") or []
            if not tool_calls:
                final_answer = msg.get("content", "")
                break

            # 4) 分发执行所有 tool_calls（支持并发异步工具）
            async def _one(tc):
                fn = tc["function"]
                name = fn["name"]
                try:
                    args = json.loads(fn.get("arguments") or "{}")
                except Exception:
                    args = {}
                out = await self.registry.call(name, args)
                return tc, name, args, out

            executed = await asyncio.gather(*(_one(tc) for tc in tool_calls))
            for tc, name, args, out in executed:
                trace.append({"tool": name, "args": args, "result": out[:1200]})
                messages.append({
                    "role": "tool",
                    "tool_call_id": tc.get("id"),
                    "name": name,
                    "content": out,
                })
        else:
            final_answer = "【提示】达到最大工具轮次上限，已输出当前可得结果。"

        history.append({"role": "assistant", "content": final_answer})
        return {"answer": final_answer, "trace": trace,
                "turns": len(trace), "demo": self.client.demo}
