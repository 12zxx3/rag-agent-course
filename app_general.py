# -*- coding: utf-8 -*-
"""通用智能体 · Streamlit 应用（复用 core/loop.py 手写主循环，不改动内核）。

启动：streamlit run app_general.py
语音：默认勾选「仅上传、暂不识别」；上传只做格式/大小/时长校验并保存，
      只有手动点击「开始识别」才调用一次 qwen-audio-3.1-asr-flash（开关 ALLOW_ASR）。
"""
import asyncio
import io
import json
import os
import re
import uuid
import wave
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
    ALLOW_ASR, ASR_MODEL, DEMO_MODE, MODEL_MAIN, UPLOAD_DIR, UPLOAD_MAX_MB,
)
from core.audio import (
    AUDIO_EXTS, AudioError, check_duration_seconds, check_magic, probe_audio_duration,
)
from core.guard import CHART_NAME_RE, chart_file
from core.loop import AgentLoop
from tools.multimodal import parse_office_file, transcribe_audio, understand_image

ASR_FLAG = "ALLOW_ASR"
ASR_ENABLED = ALLOW_ASR
IMAGE_EXTS = (".png", ".jpg", ".jpeg", ".webp", ".bmp")
_CHART_FILE_RE = re.compile(CHART_NAME_RE.pattern.lstrip("^").rstrip("$"))  # 在 JSON 轨迹中提取文件名

st.set_page_config(page_title="通用智能体 · Qwen 手写主循环", page_icon="🤖", layout="wide")


def get_loop() -> AgentLoop:
    """每个浏览器会话持有独立的主循环与上下文。"""
    if "loop" not in st.session_state:
        st.session_state.loop = AgentLoop()
    return st.session_state.loop


def check_wav_complete(data: bytes):
    """额外拦截被截断的 WAV：头部声明帧数与实际数据块不符（不改动 core/audio.py）。"""
    try:
        with wave.open(io.BytesIO(data), "rb") as w:
            declared = w.getnframes() * w.getnchannels() * w.getsampwidth()
            actual = len(w.readframes(w.getnframes()))
        if actual < declared:
            raise AudioError("WAV 数据不完整（文件被截断）")
    except AudioError:
        raise
    except Exception:
        pass


def save_audio(uploaded) -> dict:
    """复用 core/audio.py 的校验规则：格式、魔数、大小、时长；失败即清理。"""
    name = Path(uploaded.name or "voice.wav").name
    ext = Path(name).suffix.lower()
    if ext not in AUDIO_EXTS:
        raise AudioError(f"不支持的音频格式 {ext or '(无扩展名)'}")
    data = uploaded.getvalue()
    if len(data) > UPLOAD_MAX_MB * 1024 * 1024:
        raise AudioError(f"文件超过 {UPLOAD_MAX_MB} MB 上限", 413)
    if not check_magic(data[:32], ext):
        raise AudioError(f"文件内容与 {ext} 格式不符（文件头校验失败）")
    if ext == ".wav":
        check_wav_complete(data)
    dest = UPLOAD_DIR / f"{uuid.uuid4().hex[:8]}{ext}"
    dest.write_bytes(data)
    try:
        duration = check_duration_seconds(probe_audio_duration(dest, ext))
    except AudioError:
        dest.unlink(missing_ok=True)
        raise
    return {"name": name, "path": str(dest), "bytes": len(data),
            "duration_sec": duration, "ext": ext}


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
        elif ext in AUDIO_EXTS:
            continue  # 音频由语音面板单独处理，绝不在此自动识别
        else:
            out += f"\n[文件解析:{name}] {parse_office_file(path=str(dest))}"
    return out


def voice_panel():
    """两步流程：仅上传（默认）→ 手动点「开始识别」才调用一次 ASR。"""
    st.subheader("🎙 语音输入")
    only = st.checkbox("仅上传、暂不识别", value=True, key="upload_only",
                       help="默认勾选；无论是否勾选，上传都不会调用 ASR，必须手动点击「开始识别」")
    if not only:
        st.caption("已取消勾选；出于计费安全，上传仍不自动识别，请手动点击「▶ 开始识别」。")
    audio = st.file_uploader("上传语音（wav / mp3 / m4a / ogg / flac）",
                             type=[e.lstrip(".") for e in AUDIO_EXTS], key="audio_uploader")
    st.caption(f"模型：{ASR_MODEL} · 独立开关 {ASR_FLAG}={'1' if ASR_ENABLED else '0'} · "
               f"上限 {UPLOAD_MAX_MB}MB / 0.3~30 秒")

    if audio is None:
        st.session_state.audio_info = None
        st.session_state.asr_result = None
        return None

    key = f"{audio.name}:{audio.size}"
    if st.session_state.get("audio_key") != key:
        try:
            st.session_state.audio_info = save_audio(audio)
            st.session_state.audio_key = key
            st.session_state.asr_result = None
        except AudioError as e:
            st.error(f"音频校验失败：{e}")
            st.session_state.audio_info = None
            return None

    info = st.session_state.audio_info
    if not info:
        return None
    st.audio(audio.getvalue(), format=f"audio/{info['ext'].lstrip('.')}")
    st.caption(f"{info['name']} · {info['duration_sec']:.1f}s · "
               f"{info['bytes'] / 1024:.1f} KB · 本次上传未调用 ASR（asr_called=false）")

    if st.button("▶ 开始识别", key="start_asr"):
        if st.session_state.get("asr_result") is None:
            st.session_state.asr_result = transcribe_audio(
                audio_path=info["path"], allow_asr=ASR_ENABLED)
            st.session_state.asr_calls = st.session_state.get("asr_calls", 0) + 1

    result = st.session_state.get("asr_result")
    if result:
        try:
            payload = json.loads(result)
        except Exception:
            payload = {"transcript": str(result)}
        text = (payload.get("transcript") or "").strip()
        st.success(f"识别完成（本会话 ASR 调用 {st.session_state.get('asr_calls', 0)} 次）"
                   + ("" if ASR_ENABLED else f"；{ASR_FLAG}=0，未发起真实调用"))
        st.text_area("识别文字", value=text or "（空）", key="asr_text", height=90)
        if text and st.button("把识别文字发给主模型", key="send_asr_text"):
            return text
    return None


def main():
    st.title("通用智能体 · Qwen 手写主循环")
    st.caption("一套内核 · 多模态交互 / 工具调用 / 子智能体并发 / Grep+压缩上下文工程")
    with st.sidebar:
        st.markdown(f"**运行模式**：{'离线演示（无 API Key·完整链路）' if DEMO_MODE else '真实模式 · ' + MODEL_MAIN}")
        st.markdown(f"**语音**：{ASR_MODEL}，开关 `{ASR_FLAG}={'1' if ASR_ENABLED else '0'}`")
        st.markdown("**说明**：未开启 `ALLOW_ASR` 或离线演示时，点击开始识别只返回说明文字，不产生费用。")
        st.markdown("---")
        st.markdown("chat：`streamlit run app_general.py`")

    if "messages" not in st.session_state:
        st.session_state.messages = []
    for m in st.session_state.messages:
        with st.chat_message(m["role"]):
            st.markdown(m["content"])
            if m["role"] == "assistant":
                render_charts(m.get("charts"))

    files = st.file_uploader("上传附件（图片 / 办公文件）", accept_multiple_files=True,
                             key="general_files")
    with st.expander("语音输入（默认仅上传，不识别）", expanded=True):
        from_voice = voice_panel()

    prompt = st.chat_input("输入问题，或上传语音后点「开始识别」")
    user_text = prompt or from_voice
    if user_text:
        st.session_state.messages.append({"role": "user", "content": user_text})
        with st.chat_message("user"):
            st.markdown(user_text)
        with st.chat_message("assistant"):
            with st.spinner("主循环执行中…"):
                try:
                    out = asyncio.run(get_loop().run(
                        user_text, "streamlit_general", attachment_text(files)))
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
