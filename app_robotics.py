# -*- coding: utf-8 -*-
"""RAG-6DPose 复现评测助手 · Streamlit 应用（复用 apps/robotics_agent.py 适配层）。

启动：streamlit run app_robotics.py
语音：底部聊天输入栏集成附件/麦克风/发送（原生 16kHz 录音），录音或音频附件
      经 app_voice.py 统一校验后自动调用 qwen-audio-3.1-asr-flash，转写文本
      与手动输入走完全相同的 RoboticsAgentLoop.run 主循环。
所有评测结果均标注 sample_demo / data_label，绝不冒充真实 T-LESS 复现或 BOP 评测结果。
"""
import asyncio
import json
import os
import re
import uuid
from pathlib import Path

import streamlit as st

# Streamlit Cloud Secrets -> os.environ（仅白名单键注入，绝不打印/回显任何键值）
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
    ALLOW_ROBOTICS_ASR, ASR_MODEL, DEMO_MODE, MODEL_MAIN, UPLOAD_DIR,
)
from app_voice import (
    ASR_FLAGS, VoiceError, chat_composer, extra_audio_uploader, inject_mobile_css,
    render_audio_previews, resolve_voice_input,
)
from core.guard import CHART_NAME_RE, chart_file
from apps.robotics_agent import RoboticsAgentLoop
from tools import robotics as rb
from tools.multimodal import parse_office_file, understand_image

ASR_FLAG = ASR_FLAGS["robotics"]
ASR_ENABLED = ALLOW_ROBOTICS_ASR
IMAGE_EXTS = (".png", ".jpg", ".jpeg", ".webp", ".bmp")
SAMPLE_NOTICE = "⚠ 示例数据，仅用于功能演示（sample_demo，seed=42；非真实 T-LESS 复现或 BOP 评测结果）；接入真实数据与 BOP Toolkit 后重算。"
_CHART_FILE_RE = re.compile(CHART_NAME_RE.pattern.lstrip("^").rstrip("$"))  # 在 JSON 轨迹中提取文件名

st.set_page_config(page_title="RAG-6DPose 复现评测助手", page_icon="📐", layout="wide")


def get_loop() -> RoboticsAgentLoop:
    if "loop" not in st.session_state:
        st.session_state.loop = RoboticsAgentLoop()
    return st.session_state.loop


def collect_charts(answer: str, trace=None) -> list:
    """从最终答复 + 工具轨迹提取真实存在的图表文件（去重，修复真实模式图表不显示）。"""
    blob = str(answer or "")
    for t in trace or []:
        blob += "\n" + str(t.get("result") or "")
    names = []
    for n in _CHART_FILE_RE.findall(blob):
        if n not in names and chart_file(n):
            names.append(n)
    return names


def render_charts(names):
    for n in names or []:
        p = chart_file(n)
        if p:
            st.image(str(p), caption=n + "（示例数据）")


def attachment_text(files) -> str:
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


def eval_pipeline():
    """一键并发三项评测（示例数据），与 FastAPI 版一致用 asyncio.gather。"""
    if st.button("一键并发三项评测（示例数据全量推理）", key="eval_pipeline"):
        async def _run():
            return await asyncio.gather(
                asyncio.to_thread(rb.pose_error_stats, pose_index=1),
                asyncio.to_thread(rb.compare_poses),
                asyncio.to_thread(rb.bop_evaluate, pose_index=1),
            )
        with st.spinner("示例数据评测中（并发子任务）…"):
            results = asyncio.run(_run())
        st.warning(SAMPLE_NOTICE)
        for title, raw in zip(("真值误差统计", "初始/精修定量对比", "BOP 正式评测"), results):
            with st.expander(f"{title}（示例数据 JSON）", expanded=True):
                st.json(json.loads(raw))
                data = json.loads(raw)
                st.caption("data_label：" + str(data.get("data_label", "")))
                if data.get("chart_url"):
                    p = chart_file(Path(data["chart_url"]).name)
                    if p:
                        st.image(str(p), caption=Path(data["chart_url"]).name + "（示例数据）")
        st.info("以上数值来自 sample_demo 示例数据，不是真实 T-LESS 复现或 BOP 评测结果。")


def main():
    inject_mobile_css()
    st.title("RAG-6DPose 复现评测助手")
    st.caption("硕士课题科研智能体 · 一套手写内核 + 可插拔课题适配层")
    st.markdown("**课题**：T-LESS（test_primesense，10252 目标）上复现 RAG-6DPose，SurfEmb 为基线 · "
                "**已完成**：示例数据全量推理、抽样可视化与三项评测功能演示（① 真值误差统计 ② 初始/精修对比 ③ BOP 代理指标） · "
                "**待完成**：接入真实 T-LESS 真值/预测与 bop_toolkit 后重算正式指标")
    st.warning(SAMPLE_NOTICE)

    with st.sidebar:
        st.markdown(f"**运行模式**：{'离线演示（完整链路）' if DEMO_MODE else '真实模式 · ' + MODEL_MAIN}")
        st.markdown(f"**语音**：{ASR_MODEL} · 16kHz 录音自动转写")
        st.markdown("**数据来源**：`sample_demo` / `real_data` 双标注")
        st.markdown("---")
        st.markdown("启动：`streamlit run app_robotics.py`")

    if "messages" not in st.session_state:
        st.session_state.messages = []
    for m in st.session_state.messages:
        with st.chat_message(m["role"]):
            st.markdown(m["content"])
            if m["role"] == "assistant":
                render_charts(m.get("charts"))

    with st.container(border=True):
        st.subheader("评测卡")
        eval_pipeline()

    text, files, audio = chat_composer(key="robotics_chat")
    with st.expander("📎 上传音频文件（备用入口）", expanded=False):
        extra_audio = extra_audio_uploader("robotics_audio_file")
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
            with st.spinner("评测助手主循环执行中…"):
                try:
                    out = asyncio.run(get_loop().run(
                        user_text, "streamlit_robotics", attachment_text(doc_files)))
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
