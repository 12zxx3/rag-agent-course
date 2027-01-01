# -*- coding: utf-8 -*-
"""两个 Streamlit 应用共用的聊天输入与语音识别层。

- 底部输入栏使用 Streamlit 1.65 原生 st.chat_input(accept_file="multiple",
  accept_audio=True, audio_sample_rate=16000)，直接呈现「附件 / 麦克风 / 发送」，
  点击麦克风开始录音、再次点击结束并自动提交，录音采样率 16000Hz。
- 录音与上传音频统一复用 core/audio.py 的格式/魔数/大小/时长校验；
  ASR 复用 core/qwen_client.py:QwenClient.transcribe（base64 data URI 直传音频字节，
  不依赖公网音频 URL，也不把本地路径传给云端）。
- 只返回真实转写文本；任何校验、鉴权或上游失败抛 VoiceError，由调用方明确报错，
  绝不把降级说明、空结果或失败内容当作用户问题提交进主循环。
"""
import io
import uuid
import wave
from pathlib import Path

import streamlit as st

from config import (
    ALLOW_ASR, ALLOW_ROBOTICS_ASR, ASR_MODEL, AUDIO_MAX_SEC, AUDIO_MIN_SEC,
    DEMO_MODE, UPLOAD_DIR, UPLOAD_MAX_MB,
)
from core.audio import (
    AUDIO_EXTS, AudioError, check_duration_seconds, check_magic, probe_audio_duration,
)
from core.qwen_client import QwenClient

VOICE_SAMPLE_RATE = 16000  # 与 qwen-audio-3.1-asr-flash 及原生录音组件一致
CHAT_PLACEHOLDER = "问点什么…支持文件、图片和语音"
CHAT_FILE_TYPES = (
    "png", "jpg", "jpeg", "webp", "bmp",
    "pdf", "docx", "xlsx", "xls", "pptx", "csv", "txt", "md", "json",
    "wav", "mp3", "m4a", "ogg", "flac",
)
ASR_FLAGS = {"general": "ALLOW_ASR", "robotics": "ALLOW_ROBOTICS_ASR"}

_MOBILE_CSS = """
<style>
@media (max-width: 640px) {
  .block-container { padding-left: 0.55rem; padding-right: 0.55rem; }
  [data-testid="stChatInput"] button {
    min-width: 44px; min-height: 44px; padding: 0.45rem;
  }
  [data-testid="stChatInput"] textarea,
  [data-testid="stChatInput"] input { font-size: 16px !important; }
  [data-testid="stSidebar"] { min-width: 15rem; }
}
[data-testid="stChatInput"] button { border-radius: 0.6rem; }
</style>
"""


class VoiceError(Exception):
    """语音输入校验或识别失败（含可展示给用户的明确原因，不含敏感信息）。"""


def inject_mobile_css():
    """移动端放大输入栏按钮触控区域，桌面端保持整洁。"""
    st.markdown(_MOBILE_CSS, unsafe_allow_html=True)


def check_wav_complete(data: bytes):
    """拦截被截断的 WAV：头部声明帧数与实际数据块不符。"""
    try:
        with wave.open(io.BytesIO(data), "rb") as w:
            declared = w.getnframes() * w.getnchannels() * w.getsampwidth()
            actual = len(w.readframes(w.getnframes()))
        if actual < declared:
            raise VoiceError("录音文件不完整（WAV 数据被截断），请重新录制")
    except VoiceError:
        raise
    except Exception:
        pass


def _wav_peak(data: bytes) -> int:
    """返回 16-bit PCM WAV 的峰值振幅；非 16-bit 返回 None（跳过静音检测）。"""
    try:
        with wave.open(io.BytesIO(data), "rb") as w:
            if w.getsampwidth() != 2:
                return None
            raw = w.readframes(w.getnframes())
        if len(raw) < 2:
            return 0
        return max(abs(int.from_bytes(raw[i:i + 2], "little", signed=True))
                   for i in range(0, len(raw) - 1, 2))
    except Exception:
        return None


def save_validated_audio(data: bytes, filename: str) -> dict:
    """统一校验音频格式、魔数、大小、WAV 完整性、静音与时长，保存后返回元数据。"""
    name = Path(filename or "voice.wav").name
    ext = Path(name).suffix.lower()
    if ext not in AUDIO_EXTS:
        raise VoiceError(f"不支持的音频格式 {ext or '(无扩展名)'}，请使用 wav / mp3 / m4a / ogg / flac")
    if not data:
        raise VoiceError("音频内容为空，请重新录音或选择有效文件")
    if len(data) > UPLOAD_MAX_MB * 1024 * 1024:
        raise VoiceError(f"音频文件超过 {UPLOAD_MAX_MB} MB 上限，请截取后重试")
    if not check_magic(data[:32], ext):
        raise VoiceError(f"文件内容与 {ext} 格式不符（文件头校验失败），请重新录制或转换格式")
    if ext == ".wav":
        check_wav_complete(data)
        peak = _wav_peak(data)
        if peak is not None and peak < 300:
            raise VoiceError(
                "录音音量过低或未检测到声音（请允许麦克风权限、靠近麦克风清楚说 3~5 秒）；"
                "本次未发起识别，也未提交任何问题。"
            )
    dest = UPLOAD_DIR / f"{uuid.uuid4().hex[:8]}{ext}"
    try:
        dest.write_bytes(data)
        duration = check_duration_seconds(probe_audio_duration(dest, ext))
    except AudioError as e:
        dest.unlink(missing_ok=True)
        raise VoiceError(str(e)) from None
    except Exception:
        dest.unlink(missing_ok=True)
        raise VoiceError("音频保存失败，请重试") from None
    return {"name": name, "path": str(dest), "bytes": len(data),
            "duration_sec": duration, "ext": ext}


def transcribe_audio_file(path: str, flag_name: str, allow_asr: bool = None) -> str:
    """调用 qwen-audio-3.1-asr-flash 转写；失败或空结果一律抛 VoiceError。"""
    if DEMO_MODE:
        raise VoiceError(
            "语音识别未完成：当前未配置 DASHSCOPE_API_KEY（离线演示模式），"
            "无法调用真实 ASR；请在部署 Secrets 中配置 Key 后重试。"
        )
    if allow_asr is None:
        allow_asr = ALLOW_ASR if flag_name == "ALLOW_ASR" else ALLOW_ROBOTICS_ASR
    if not allow_asr:
        raise VoiceError(
            f"语音识别未完成：{flag_name}=0，已阻止调用 {ASR_MODEL}；"
            "请在部署 Secrets 中将该开关设为 1 后重试。"
        )
    try:
        # QwenClient.transcribe 内部以 base64 data URI 直传音频字节，无需公网音频 URL
        text = QwenClient().transcribe(path, allow_asr=True)
    except RuntimeError as e:
        if str(e) == "ASR_NO_SPEECH":
            raise VoiceError(
                "未能从音频中检测到人声：请允许麦克风权限、靠近麦克风清楚说 3~5 秒，"
                "或换一段含清晰语音的音频；本次未提交任何问题。"
            ) from None
        raise VoiceError(
            f"语音识别服务异常或超时（{ASR_MODEL}）：请稍后重试；本次未提交任何问题。"
        ) from None
    except Exception:
        raise VoiceError(
            f"语音识别服务异常或超时（{ASR_MODEL}）：请稍后重试；本次未提交任何问题。"
        ) from None
    text = (text or "").strip()
    if not text or text.startswith("【演示模式") or text.startswith("【语音转写"):
        raise VoiceError("语音识别返回空结果或未进入真实识别，本次未提交任何问题，请重新录音")
    return text


def chat_composer(key: str = "chat_composer"):
    """底部聊天输入栏，返回 (text, files, audio)。

    原生 ChatInputValue 支持 text/files/audio；旧版 Streamlit 无 accept_audio 时
    降级为文本 chat_input + st.audio_input(16kHz)，保持功能不中断。
    """
    try:
        val = st.chat_input(
            CHAT_PLACEHOLDER,
            accept_file="multiple",
            file_type=list(CHAT_FILE_TYPES),
            accept_audio=True,
            audio_sample_rate=VOICE_SAMPLE_RATE,
            max_upload_size=UPLOAD_MAX_MB,
            key=key,
        )
    except TypeError:
        audio = st.audio_input("🎙 录音（16kHz）", sample_rate=VOICE_SAMPLE_RATE,
                               label_visibility="collapsed", key=f"{key}_audio_fallback")
        val = st.chat_input(CHAT_PLACEHOLDER, key=key)
        if val is None and audio is None:
            return "", [], None
        if isinstance(val, str):
            return val, [], audio
        return (val.text or ""), list(val.files or []), audio
    if val is None:
        return "", [], None
    if isinstance(val, str):
        return val, [], None
    return (val.text or ""), list(val.files or []), val.audio


def resolve_voice_input(text: str, files, audio, flag_name: str, allow_asr: bool):
    """把输入栏内容解析为 (user_text, doc_files, audio_previews)。

    - 麦克风录音与附件中的音频都走同一套校验 + ASR；
    - 任一音频失败即抛 VoiceError，调用方不得提交该轮消息；
    - 转写文本与手动文字合并后进入各自原有的智能体主循环。
    """
    files = list(files or [])
    audio_files = [f for f in files if Path(f.name or "").suffix.lower() in AUDIO_EXTS]
    doc_files = [f for f in files if Path(f.name or "").suffix.lower() not in AUDIO_EXTS]
    transcripts = []
    previews = []

    def _asr_one(data: bytes, name: str):
        info = save_validated_audio(data, name)
        transcript = transcribe_audio_file(info["path"], flag_name, allow_asr)
        st.session_state["asr_calls"] = st.session_state.get("asr_calls", 0) + 1
        transcripts.append(transcript)
        previews.append((data, info["ext"]))

    if audio is not None:
        _asr_one(audio.getvalue(), audio.name or "mic.wav")
    for a in audio_files:
        _asr_one(a.getvalue(), a.name or "voice.wav")

    typed = (text or "").strip()
    if transcripts:
        spoken = "\n\n".join(transcripts)
        user_text = f"{typed}\n\n{spoken}" if typed else spoken
    else:
        user_text = typed
    return user_text, doc_files, previews


def extra_audio_uploader(key: str):
    """折叠区备用音频文件入口：仅在选中新文件时返回一次，避免 rerun 重复识别。"""
    audio = st.file_uploader(
        "上传音频文件（wav / mp3 / m4a / ogg / flac）",
        type=[e.lstrip(".") for e in AUDIO_EXTS],
        key=key,
    )
    if audio is None:
        return None
    file_key = f"{audio.name}:{audio.size}"
    state_key = f"{key}_seen"
    if st.session_state.get(state_key) == file_key:
        return None
    st.session_state[state_key] = file_key
    return audio


def render_audio_previews(previews):
    """在用户消息气泡中提供录音/音频回放。"""
    mime_by_ext = {
        ".wav": "audio/wav", ".mp3": "audio/mpeg", ".m4a": "audio/mp4",
        ".ogg": "audio/ogg", ".flac": "audio/flac",
    }
    for data, ext in previews or []:
        st.audio(data, format=mime_by_ext.get(ext, "audio/wav"))
