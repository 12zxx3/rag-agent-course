# -*- coding: utf-8 -*-
"""直接调用通义千问 API（OpenAI 兼容协议），不使用 LangChain / Dify 等任何框架。

真实模式：POST {base_url}/chat/completions，透传 tools / enable_search / messages。
演示模式：无 API Key 时启用，本地规则解析器按同一 Function Calling 协议产出
          tool_calls 与最终答复，保证四大能力链路可离线端到端验证。
"""
import base64
import json
import re
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional

import requests

from config import (
    DASHSCOPE_API_KEY, DASHSCOPE_BASE_URL, MODEL_MAIN,
    MAX_TURNS, DEMO_MODE, ALLOWED_REAL_MODELS,
    ALLOW_ASR, ALLOW_EMBED,
)


def _extract_text(content: Any) -> str:
    """把 message.content（字符串或多模态块列表）规整为纯文本。"""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "".join(b.get("text", "") for b in content if isinstance(b, dict))
    return ""


class QwenClient:
    def __init__(self, api_key: Optional[str] = None, model: str = MODEL_MAIN,
                 demo_router=None):
        self.api_key = (api_key or DASHSCOPE_API_KEY).strip()
        self.model = model
        self.base_url = DASHSCOPE_BASE_URL
        self.demo = not bool(self.api_key)
        self.degraded: Optional[str] = None  # 真实模式遇到额度/限流时的降级原因
        # 可插拔课题适配钩子：离线/降级模式下由课题层注入专属意图路由（真实模式不使用）
        self.demo_router = demo_router

    # ------------------------------------------------------------------ #
    # 真实调用
    # ------------------------------------------------------------------ #
    @staticmethod
    def _assert_allowed(model: str):
        """白名单守卫：非授权模型一律拒绝发起真实请求，防止意外扣费。"""
        if model not in ALLOWED_REAL_MODELS:
            raise PermissionError(
                f"模型 {model!r} 不在费用白名单 {sorted(ALLOWED_REAL_MODELS)} 内，"
                "已拒绝发起真实调用。如需使用请先开通并显式授权。"
            )

    def chat(
        self,
        messages: List[Dict[str, Any]],
        tools: Optional[List[Dict[str, Any]]] = None,
        enable_search: bool = False,
        temperature: float = 0.5,
    ) -> Dict[str, Any]:
        """发一次 chat/completions 请求，返回 assistant 消息 dict（可能含 tool_calls）。"""
        if self.demo:
            return self._demo_chat(messages, tools, enable_search)
        self._assert_allowed(self.model)

        payload: Dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "temperature": temperature,
            "result_format": "message",
            "enable_thinking": False,
        }
        if tools:
            payload["tools"] = tools
        if enable_search:
            payload["enable_search"] = True  # 千问内置联网搜索

        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }
        resp = requests.post(
            f"{self.base_url}/chat/completions",
            headers=headers, json=payload, timeout=120,
        )
        if resp.status_code != 200:
            body = resp.text[:600]
            # 欠费 / 免费额度耗尽 / 限流：优雅降级到离线演示协议，保证系统持续在线
            if ("Arrearage" in body or "overdue-payment" in body
                    or "Insufficient" in body or resp.status_code == 429):
                self.degraded = "额度不足/限流，已自动切换离线演示模式"
                msg = self._demo_chat(messages, tools, enable_search)
                body_txt = (msg.get("content") or "").replace(
                    "说明：当前未配置 DASHSCOPE_API_KEY，模型决策由本地规则驱动；"
                    "配置 Key 后将由通义千问真实推理并自动总结。",
                    "说明：API Key 已配置，当前因额度不足/限流由离线规则驱动主循环以保证服务在线；"
                    "额度恢复后将自动切回通义千问真实推理。",
                )
                msg["content"] = ("【提示：当前百炼 API 额度不足或限流，本次自动切换离线演示模式；"
                                  "充值/恢复额度后将无缝切回真实通义千问】\n\n") + body_txt
                return msg
            raise RuntimeError(f"Qwen API {resp.status_code}: {body}")
        self.degraded = None
        data = resp.json()
        return data["choices"][0]["message"]

    # ------------------------------------------------------------------ #
    # 演示模式：按相同协议产出 tool_calls / 最终答复
    # ------------------------------------------------------------------ #
    def _demo_chat(
        self,
        messages: List[Dict[str, Any]],
        tools: Optional[List[Dict[str, Any]]],
        enable_search: bool,
    ) -> Dict[str, Any]:
        if self.demo_router:
            return self.demo_router(self, messages, tools, enable_search)
        user_text = ""
        for m in reversed(messages):
            if m.get("role") == "user":
                user_text = _extract_text(m.get("content"))
                break
        # 只按用户原始输入做意图路由，剔除附件注入内容（附件已在服务层解析）
        user_text = user_text.split("[附件解析内容]")[0].split("[图像理解]")[0].split("[文件解析")[0].strip()
        tool_names = {t["function"]["name"] for t in (tools or [])}
        tool_results = [m for m in messages if m.get("role") == "tool"]
        n_user_tools = sum(1 for m in messages if m.get("role") == "assistant" and m.get("tool_calls"))

        # 已有工具结果 → 生成最终答复（汇总所有 tool 消息）
        if tool_results:
            summary = "\n".join(
                f"- [{m.get('name', 'tool')}] {str(m.get('content'))[:600]}"
                for m in tool_results
            )
            content = (
                "【演示模式·已跑通完整主循环】以下为各工具真实执行结果汇总：\n\n"
                + summary
                + "\n\n说明：当前未配置 DASHSCOPE_API_KEY，模型决策由本地规则驱动；"
                "配置 Key 后将由通义千问真实推理并自动总结。"
            )
            return {"role": "assistant", "content": content}

        # 达到轮次上限保护
        if n_user_tools >= MAX_TURNS:
            return {"role": "assistant", "content": "已达到最大工具轮次上限，停止调用。"}

        t = user_text.lower()
        calls: List[Dict[str, Any]] = []

        def add(name: str, args: Dict[str, Any]):
            if name in tool_names:
                calls.append({
                    "id": f"call_{uuid.uuid4().hex[:8]}",
                    "type": "function",
                    "function": {"name": name, "arguments": json.dumps(args, ensure_ascii=False)},
                })

        # 意图路由：覆盖四大能力的真实工具调用
        if any(k in t for k in ("拆解", "并发", "子agent", "子智能体", "并行", "多子任务", "分工")):
            add("delegate_tasks", {"task": user_text, "num_subtasks": 3})
        elif any(k in t for k in ("检索", "资料", "知识库", "rag", "grep", "文档里", "查找")):
            add("retrieve_knowledge", {"query": user_text})
        elif any(k in t for k in ("画图", "图表", "折线", "柱状", "曲线", "正弦", "可视化", "plot", "画个", "画一", "画张", "生成图", "作图")):
            add("generate_chart", {"topic": user_text})
        elif any(k in t for k in ("运行", "执行代码", "python", "跑一下", "写代码")):
            add("run_python", {"code": self._guess_code(user_text)})
        elif any(k in t for k in ("计算", "求解", "积分", "方程", "求导", "矩阵", "数值")):
            add("calculate", {"expression": user_text})
        elif any(k in t for k in ("图片", "图像", "识图", "看图", "这张图")):
            add("understand_image", {"question": user_text})
        elif any(k in t for k in ("语音", "音频", "录音", "转写")):
            add("transcribe_audio", {"note": user_text})
        elif any(k in t for k in ("解析", "读取文件", "pdf", "word", "excel", "ppt", "文档", "表格")):
            add("parse_office_file", {"note": user_text})
        elif any(k in t for k in ("搜索", "联网", "最新", "新闻", "查一下", "weather", "天气")) or enable_search:
            add("web_search", {"query": user_text})

        if calls:
            return {"role": "assistant", "content": "", "tool_calls": calls}
        return {
            "role": "assistant",
            "content": (
                "【演示模式】你好，我是通用智能体（禁用 LangChain/Dify，手写主循环）。\n"
                "我可以：多模态识图/语音/办公文件解析与图表生成、联网搜索与Python/数值计算、"
                "任务拆解并发子Agent、Grep 关键词检索与上下文压缩。\n"
                "试着输入：『画一张正弦曲线图』『并发拆解一个调研任务』『检索知识库』"
                "『计算 1 到 100 的和』。填入 DASHSCOPE_API_KEY 即切换真实通义千问。"
            ),
        }

    @staticmethod
    def _guess_code(text: str) -> str:
        if "斐波那契" in text:
            return "a,b=0,1\nfor _ in range(10):\n    print(a, end=' ')\n    a,b=b,a+b\n"
        return "import math\nprint('sqrt(2) =', round(math.sqrt(2), 6))\nprint('2^10 =', 2**10)\n"

    # ------------------------------------------------------------------ #
    # 专用多模态接口（真实模式）
    # ------------------------------------------------------------------ #
    def chat_vision(self, question: str, image_path: str) -> str:
        """用主脑 qwen3.8-flash（原生多模态）理解图片，返回描述文本。"""
        if self.demo:
            return (
                f"【演示模式·图像理解】已接收图片 {Path(image_path).name} 与问题：{question}。"
                "配置 Key 后将调用 qwen3.8-flash 进行真实视觉理解（含目标识别、图表、文字OCR等）。"
            )
        self._assert_allowed(self.model)
        data = Path(image_path).read_bytes()
        b64 = base64.b64encode(data).decode("ascii")
        suffix = Path(image_path).suffix.lower().lstrip(".")
        mime = "image/jpeg" if suffix in ("jpg", "jpeg") else f"image/{suffix or 'png'}"
        payload = {
            "model": self.model,  # qwen3.8-flash 原生支持图片输入，不额外调用 VL 模型
            "messages": [{
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": f"data:{mime};base64,{b64}"}},
                    {"type": "text", "text": question or "请详细描述这张图片的内容"},
                ],
            }],
        }
        headers = {"Authorization": f"Bearer {self.api_key}", "Content-Type": "application/json"}
        resp = requests.post(f"{self.base_url}/chat/completions", headers=headers,
                             json=payload, timeout=120)
        resp.raise_for_status()
        return resp.json()["choices"][0]["message"]["content"]

    def transcribe(self, audio_path: str, allow_asr: bool = None) -> str:
        """语音转文字：allow_asr 由调用方按系统独立开关传入，默认回退 ALLOW_ASR。"""
        if allow_asr is None:
            allow_asr = ALLOW_ASR
        if self.demo:
            return f"【演示模式·语音转写】已接收音频 {Path(audio_path).name}，配置 Key 并授权后调用 qwen-audio-3.1-asr-flash 转写。"
        if not allow_asr:
            return (
                f"【语音转写·未启用】已接收音频 {Path(audio_path).name}。"
                "语音识别需专用模型 qwen-audio-3.1-asr-flash，当前未获授权，"
                "不会发起真实调用、不产生费用；开通并在 .env 设置对应开关为 1 后生效。"
            )
        from config import DASHSCOPE_ASR_URL, ASR_TIMEOUT, ASR_MODEL
        b64 = base64.b64encode(Path(audio_path).read_bytes()).decode("ascii")
        suffix = Path(audio_path).suffix.lower().lstrip(".")
        payload = {
            "model": ASR_MODEL,
            "input": {"messages": [{"role": "user", "content": [
                {"type": "input_audio", "input_audio": {"data": f"data:audio/{suffix};base64,{b64}"}}
            ]}]},
            "parameters": {"format": suffix, "sample_rate": 16000},
        }
        headers = {"Authorization": f"Bearer {self.api_key}", "Content-Type": "application/json"}
        try:
            resp = requests.post(DASHSCOPE_ASR_URL, headers=headers, json=payload, timeout=ASR_TIMEOUT)
            if resp.status_code == 400 and "ASR_RESPONSE_HAVE_NO_WORDS" in resp.text:
                raise RuntimeError("ASR_NO_SPEECH")
            resp.raise_for_status()
            j = resp.json()
        except RuntimeError:
            raise
        except Exception:
            # 不回显异常文本，防止 URL/请求头/密钥或音频内容进入日志与前端
            raise RuntimeError("ASR_UPSTREAM_ERROR")
        # 百炼非流式返回为顶层 sentence.text；兼容 output.text / output.sentence.text
        return (
            (j.get("sentence") or {}).get("text")
            or (j.get("output") or {}).get("text")
            or ((j.get("output") or {}).get("sentence") or {}).get("text")
            or ""
        )

    def embed(self, texts: List[str]) -> List[List[float]]:
        """保留兼容接口：按作业要求本项目不调用 Embedding、不实现向量 RAG，
        永远返回本地确定性哈希向量（零网络请求、零费用）。检索统一用 Grep。"""
        return [self._hash_vec(t) for t in texts]

    @staticmethod
    def _hash_vec(text: str, dim: int = 256) -> List[float]:
        """确定性字符 n-gram 向量（仅兼容保留，本项目的检索不使用向量）。"""
        vec = [0.0] * dim
        s = re.sub(r"\s+", "", text.lower())
        for i in range(len(s)):
            for n in (1, 2, 3):
                g = s[i:i + n]
                if len(g) == n:
                    vec[hash(g) % dim] += 1.0
        norm = sum(v * v for v in vec) ** 0.5 or 1.0
        return [v / norm for v in vec]
