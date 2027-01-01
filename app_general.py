# -*- coding: utf-8 -*-
"""通用智能体 · Streamlit 应用（复用 core/loop.py 手写主循环，不改动内核）。

启动：streamlit run app_general.py
语音：底部聊天输入栏集成附件/麦克风/发送（原生 16kHz 录音），录音或音频附件
      经 app_voice.py 统一校验后自动调用 qwen-audio-3.1-asr-flash，转写文本
      与手动输入走完全相同的 AgentLoop.run 主循环。
"""
import asyncio
import json
import os
import re
import uuid
from pathlib import Path

import streamlit as st

# Streamlit Cloud Secrets -> os.environ（仅白名单键注入，绝不打印/回显任何键值）
# config.py 用 load_dotenv(默认不覆盖已有环境变量)，因此 Secrets 优先级高于本地 .env
_SECRET_KEYS = (
    "DASHSCOPE_API_KEY", "DASHSCOPE_BASE_URL", "QWEN_MODEL_MAIN", "QWEN_MODEL_ASR",
    "ALLOW_ASR", "ALLOW_ROBOTICS_ASR", "ASR_TIMEOUT", "AUDIO_MAX_SEC",
    "ACCESS_PASSWORD", "UPLOAD_MAX_MB", "UPLOAD_MAX_FILES", "SANDBOX_TIMEOUT",
    "AGENT_MAX_TURNS", "CONTEXT_MAX_CHARS",
)
try:
    for _k in _SECRET_KEYS:
        if _k in st.secrets:
            _v = str(st.secrets[_k]).strip()
            if _v:
                os.environ[_k] = _v
except Exception:
    pass  # 本地无 .streamlit/secrets.toml 时静默跳过

from config import (
    ALLOW_ASR, ASR_MODEL, DEMO_MODE, MODEL_MAIN, UPLOAD_DIR,
)
from app_voice import (
    ASR_FLAGS, VoiceError, chat_composer, extra_audio_uploader, inject_mobile_css,
    render_audio_previews, resolve_voice_input,
)
from core.guard import CHART_NAME_RE, chart_file
from core.loop import AgentLoop
from tools.multimodal import parse_office_file, understand_image

ASR_FLAG = ASR_FLAGS["general"]
ASR_ENABLED = ALLOW_ASR
IMAGE_EXTS = (".png", ".jpg", ".jpeg", ".webp", ".bmp")
_CHART_FILE_RE = re.compile(CHART_NAME_RE.pattern.lstrip("^").rstrip("$"))  # 在 JSON 轨迹中提取文件名

st.set_page_config(page_title="通用智能体 · Qwen 手写主循环", page_icon="🤖", layout="wide")


def get_loop() -> AgentLoop:
    """每个浏览器会话持有独立的主循环与上下文。"""
    if "loop" not in st.session_state:
        st.session_state.loop = AgentLoop()
    return st.session_state.loop


def collect_charts(answer: str, trace=None) -> list:
    """从最终答复 + 工具轨迹中提取真实存在的图表文件（去重，修复真实模式模型不复述 URL 导致图不显示）。"""
    blob = str(answer or "")
    for t in trace or []:
        blob += "\n" + str(t.get("result") or "")
    names = []
    for n in _CHART_FILE_RE.findall(blob):
        if n not in names and chart_file(n):
            names.append(n)
    return names


def render_charts(names):
    """展示工具生成的图表，路径经 core/guard.py 白名单解析（不改动鉴权逻辑）。"""
    for n in names or []:
        p = chart_file(n)
        if p:
            st.image(str(p), caption=n)


def attachment_text(files) -> str:
    """按扩展名分流解析附件，与主循环协议一致。"""
    out = ""
    for f in files or []:
        name = Path(f.name or "file").name
        ext = Path(name).suffix.lower()
        dest = UPLOAD_DIR / f"{uuid.uuid4().hex[:8]}{ext}"
        dest.write_bytes(f.getvalue())
        if ext in IMAGE_EXTS:
            out += f"\n[图像理解] {understand_image(question='描述这张图片', image_path=str(dest))}"
        elif ext in (".wav", ".mp3", ".m4a", ".ogg", ".flac"):
            continue  # 音频统一走 app_voice 的 ASR 流程，不在此当作文档解析
        else:
            out += f"\n[文件解析:{name}] {parse_office_file(path=str(dest))}"
    return out


def main():
    inject_mobile_css()
    st.title("通用智能体 · Qwen 手写主循环")
    st.caption("一套内核 · 多模态交互 / 工具调用 / 子智能体并发 / Grep+压缩上下文工程")
    with st.sidebar:
        st.markdown(f"**运行模式**：{'离线演示（无 API Key·完整链路）' if DEMO_MODE else '真实模式 · ' + MODEL_MAIN}")
        st.markdown(f"**语音**：{ASR_MODEL} · 16kHz 录音自动转写")
        st.markdown("---")
        st.markdown("chat：`streamlit run app_general.py`")

    if "messages" not in st.session_state:
        st.session_state.messages = []
    for m in st.session_state.messages:
        with st.chat_message(m["role"]):
            st.markdown(m["content"])
            if m["role"] == "assistant":
                render_charts(m.get("charts"))

    text, files, audio = chat_composer(key="general_chat")
    with st.expander("📎 上传音频文件（备用入口）", expanded=False):
        extra_audio = extra_audio_uploader("general_audio_file")
        if extra_audio and audio is None:
            audio = extra_audio

    try:
        user_text, doc_files, previews = resolve_voice_input(
            text, files, audio, ASR_FLAG, ASR_ENABLED)
    except VoiceError as e:
        st.error(str(e))
        user_text, doc_files, previews = "", [], []
    if not user_text and doc_files:
        user_text = "请解析我上传的附件"
    if user_text:
        st.session_state.messages.append({"role": "user", "content": user_text})
        with st.chat_message("user"):
            st.markdown(user_text)
            render_audio_previews(previews)
        with st.chat_message("assistant"):
            with st.spinner("主循环执行中…"):
                try:
                    out = asyncio.run(get_loop().run(
                        user_text, "streamlit_general", attachment_text(doc_files)))
                except Exception as e:
                    out = {"answer": f"执行异常（已隐藏细节）：{type(e).__name__}", "trace": []}
                answer = out.get("answer") or "（无返回）"
                charts = collect_charts(answer, out.get("trace"))
                st.markdown(answer)
                render_charts(charts)
                if out.get("trace"):
                    with st.expander(f"工具调用轨迹（{len(out['trace'])} 次）"):
                        for t in out["trace"]:
                            st.markdown(f"**{t.get('tool')}** `{json.dumps(t.get('args'), ensure_ascii=False)[:160]}`")
                            st.code(str(t.get("result"))[:600])
        st.session_state.messages.append({"role": "assistant", "content": answer, "charts": charts})


if __name__ == "__main__":
    main()
