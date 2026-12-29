# -*- coding: utf-8 -*-
"""语音输入公共服务：格式/大小/时长校验、ASR 超时与脱敏日志。

两个系统（通用 8000 / 科研助手 8001）共用本模块，但各自传入独立的 ASR 授权开关。
日志只记录事件名、字节数、时长、状态码，绝不记录 API Key、访问密码、识别全文或音频二进制内容。
"""
import asyncio
import json
import logging
import struct
import wave
from pathlib import Path
from typing import Any, Dict, Optional

from fastapi import UploadFile
from fastapi.responses import FileResponse, JSONResponse

from config import (
    ASR_MODEL, ASR_TIMEOUT, AUDIO_MAX_SEC, AUDIO_MIN_SEC,
    DEMO_MODE, UPLOAD_MAX_MB,
)
from core.guard import UploadError, save_uploads

AUDIO_EXTS = (".wav", ".mp3", ".m4a", ".ogg", ".flac")
AUDIO_MAGIC = {
    ".wav": lambda b: b[:4] == b"RIFF" and b[8:12] == b"WAVE",
    ".mp3": lambda b: b[:3] == b"ID3" or (len(b) >= 2 and b[0] == 0xFF and (b[1] & 0xE0) == 0xE0),
    ".m4a": lambda b: b[4:8] == b"ftyp",
    ".ogg": lambda b: b[:4] == b"OggS",
    ".flac": lambda b: b[:4] == b"fLaC",
}
_logger = logging.getLogger("agent.audio")
_SAFE_FIELDS = {"event", "status", "bytes", "duration_sec", "ext", "asr_enabled", "elapsed_sec"}


class AudioError(Exception):
    """音频校验或识别失败（返回结构化错误，不含敏感信息）。"""
    def __init__(self, msg: str, status: int = 400):
        super().__init__(msg)
        self.status = status


def log_audio_event(event: str, **fields):
    """仅输出白名单字段，避免密钥/口令/音频内容进入日志。"""
    safe = {k: v for k, v in fields.items() if k in _SAFE_FIELDS}
    safe["event"] = event
    _logger.info("audio_event %s", json.dumps(safe, ensure_ascii=False, default=str))


def probe_audio_duration(path: Path, ext: str) -> Optional[float]:
    """离线探测音频时长(秒)；无法可靠解析时返回 None。"""
    try:
        size = path.stat().st_size
        raw = path.read_bytes()
        if ext == ".wav":
            with wave.open(str(path), "rb") as w:
                return w.getnframes() / max(1, w.getframerate())
        if ext == ".flac":
            if raw[:4] != b"fLaC":
                return None
            pos, length = 4, len(raw)
            while pos + 4 <= length:
                h = raw[pos]
                blen = int.from_bytes(raw[pos + 1:pos + 4], "big")
                if (h & 0x7F) == 0 and blen >= 18:
                    data = raw[pos + 4:pos + 4 + blen]
                    rate = int.from_bytes(data[10:13], "big") >> 4
                    total = int.from_bytes(data[13:18], "big") & ((1 << 36) - 1)
                    return total / rate if rate > 0 else None
                pos += 4 + blen
            return None
        if ext == ".mp3":
            # CBR 近似：用首个帧头的比特率与采样率按文件大小估算
            bitrates = [0, 32, 40, 48, 56, 64, 80, 96, 112, 128, 160, 192, 224, 256, 320, 0]
            rates = [44100, 48000, 32000, 0]
            start = raw.find(b"ID3")
            off = 0
            if start == 0 and len(raw) > 10:
                off = 10 + ((raw[6] & 0x7F) << 21 | (raw[7] & 0x7F) << 14 |
                            (raw[8] & 0x7F) << 7 | (raw[9] & 0x7F))
            for i in range(off, min(len(raw) - 4, off + 65536)):
                if raw[i] == 0xFF and (raw[i + 1] & 0xE0) == 0xE0:
                    ver = (raw[i + 1] >> 3) & 3
                    br = (raw[i + 2] >> 4) & 0xF
                    sr = (raw[i + 2] >> 2) & 3
                    if ver != 1 and 0 < br < 15 and sr < 3:
                        kbps = bitrates[br] * (1 if ver == 3 else 0.5)
                        rate = rates[sr] * (1 if ver == 3 else (0.5 if ver == 2 else 0.25))
                        return (size - off) * 8 / (kbps * 1000) if kbps > 0 else None
            return None
        if ext == ".ogg":
            idx = raw.rfind(b"OggS")
            if idx < 0 or idx + 14 > len(raw):
                return None
            granule = int.from_bytes(raw[idx + 6:idx + 14], "little")
            return granule / 48000.0 if granule > 0 else None
        if ext == ".m4a":
            idx = raw.find(b"mvhd")
            if idx < 0 or idx + 32 > len(raw):
                return None
            ver = raw[idx + 4]
            if ver == 0:
                scale = int.from_bytes(raw[idx + 16:idx + 20], "big")
                dur = int.from_bytes(raw[idx + 20:idx + 24], "big")
            else:
                scale = int.from_bytes(raw[idx + 24:idx + 28], "big")
                dur = int.from_bytes(raw[idx + 28:idx + 36], "big")
            return dur / scale if scale > 0 else None
    except Exception:
        return None
    return None


def check_magic(head: bytes, ext: str) -> bool:
    fn = AUDIO_MAGIC.get(ext)
    return bool(fn and fn(head))


def check_duration_seconds(duration: Optional[float]) -> float:
    if duration is None or duration <= 0:
        raise AudioError("无法读取音频时长，请转为标准 WAV / MP3 后重试", 400)
    if duration < AUDIO_MIN_SEC:
        raise AudioError(f"音频过短（{duration:.2f}s），至少需要 {AUDIO_MIN_SEC}s", 400)
    if duration > AUDIO_MAX_SEC:
        raise AudioError(f"音频过长（{duration:.1f}s），上限 {AUDIO_MAX_SEC}s，请截取后重试", 400)
    return round(duration, 2)


async def prepare_audio(audio: UploadFile, allow_asr: bool, flag_name: str,
                        upload_only: bool = False) -> Dict[str, Any]:
    """校验格式/开关/大小/时长并保存音频；任一失败即清理临时文件。

    upload_only=True 时仅完成上传与离线校验，不要求授权开关，也绝不发起 ASR 调用，
    供「先上传短音频、用户核对账单后再决定是否识别」的两阶段验收使用。
    """
    orig = Path(audio.filename or "voice.wav").name
    ext = Path(orig).suffix.lower()
    if ext not in AUDIO_EXTS:
        log_audio_event("reject_format", ext=ext, status=400)
        raise AudioError(f"不支持的音频格式 {ext or '(无扩展名)'}，请上传 wav / mp3 / m4a / ogg / flac", 400)
    head = await audio.read(32)
    await audio.seek(0)
    if not check_magic(head, ext):
        log_audio_event("reject_magic", ext=ext, status=400)
        raise AudioError(f"文件内容与 {ext} 格式不符（文件头校验失败）", 400)
    if not upload_only and not allow_asr:
        log_audio_event("switch_off", ext=ext, asr_enabled=False, status=403)
        raise AudioError(
            f"语音识别未启用（{flag_name}=0），未发起任何真实调用；"
            "请先在百炼开通 qwen-audio-3.1-asr-flash 并核对账单后，在 .env 将该开关设为 1 并重启服务",
            403,
        )
    try:
        saved = await save_uploads([audio])
    except UploadError as e:
        log_audio_event("reject_size", ext=ext, status=e.status)
        raise AudioError(str(e), e.status)
    item = saved[0]
    dest = Path(item["path"])
    try:
        duration = check_duration_seconds(probe_audio_duration(dest, ext))
    except AudioError:
        dest.unlink(missing_ok=True)
        log_audio_event("reject_duration", ext=ext, status=400)
        raise
    log_audio_event("accepted", ext=ext, bytes=item["size"], duration_sec=duration,
                    asr_enabled=(allow_asr and not upload_only), status=200)
    return {
        "saved_name": item["saved_name"], "orig_name": orig,
        "path": str(dest), "audio_url": f"/api/audio/{item['saved_name']}",
        "duration_sec": duration, "bytes": item["size"],
    }


async def transcribe_with_timeout(path: str, allow_asr: bool) -> str:
    """带超时的 ASR 转写；异常统一脱敏，不回显密钥或音频内容。"""
    from core.qwen_client import QwenClient
    import time
    t0 = time.monotonic()
    try:
        text = await asyncio.wait_for(
            asyncio.to_thread(lambda: QwenClient().transcribe(path, allow_asr=allow_asr)),
            timeout=ASR_TIMEOUT,
        )
        log_audio_event("asr_done", status=200, elapsed_sec=round(time.monotonic() - t0, 2),
                        asr_enabled=allow_asr)
        return text
    except asyncio.TimeoutError:
        log_audio_event("asr_timeout", status=504, elapsed_sec=ASR_TIMEOUT, asr_enabled=allow_asr)
        raise AudioError(f"语音识别超时（>{ASR_TIMEOUT}s），请稍后重试；未产生费用明细记录", 504)
    except Exception:
        log_audio_event("asr_error", status=502, elapsed_sec=round(time.monotonic() - t0, 2),
                        asr_enabled=allow_asr)
        raise AudioError("语音识别服务异常（已隐藏详细报错，不记录密钥与音频内容）；请检查百炼额度与服务状态", 502)


async def handle_asr(audio: UploadFile, allow_asr: bool, flag_name: str,
                     upload_only: bool = False):
    """两系统共用的 /api/asr 处理函数；upload_only=True 时只上传、不调用 ASR。"""
    try:
        item = await prepare_audio(audio, allow_asr, flag_name, upload_only=upload_only)
        if upload_only:
            transcript = (
                "已上传并通过格式/大小/时长校验；本次未调用 "
                f"{ASR_MODEL}，待确认余额、免费额度与计费方式后再发起识别。"
            )
            asr_called = False
            log_audio_event("upload_only", status=200, asr_enabled=False)
        else:
            transcript = await transcribe_with_timeout(item["path"], allow_asr)
            asr_called = True
        return {
            "saved_name": item["saved_name"], "orig_name": item["orig_name"],
            "audio_url": item["audio_url"], "duration_sec": item["duration_sec"],
            "bytes": item["bytes"], "transcript": transcript,
            "asr_model": ASR_MODEL, "asr_enabled": allow_asr,
            "asr_called": asr_called, "asr_flag": flag_name,
            "demo_mode": DEMO_MODE, "audio_limits": {
                "max_mb": UPLOAD_MAX_MB, "min_sec": AUDIO_MIN_SEC,
                "max_sec": AUDIO_MAX_SEC, "timeout_sec": ASR_TIMEOUT,
            },
        }
    except AudioError as e:
        return JSONResponse({"error": str(e), "asr_enabled": allow_asr,
                             "asr_flag": flag_name, "asr_model": ASR_MODEL,
                             "asr_called": False}, status_code=e.status)
