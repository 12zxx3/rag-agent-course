# -*- coding: utf-8 -*-
"""通用智能体 Web 服务（FastAPI）：聊天 + 多模态/语音上传 + 工具轨迹 + 鉴权图表。"""
import json
from pathlib import Path
from typing import List

from fastapi import FastAPI, File, UploadFile, Form
from fastapi.responses import HTMLResponse, JSONResponse, FileResponse

from config import BASE_DIR, UPLOAD_DIR, DEMO_MODE, MODEL_MAIN, ALLOW_ASR, ASR_MODEL
from core.audio import AUDIO_EXTS, handle_asr
from core.guard import (
    UploadError, chart_file, install_access_guard, safe_upload_path, save_uploads,
)
from core.loop import AgentLoop
from tools.multimodal import parse_office_file, understand_image, transcribe_audio

app = FastAPI(title="通用智能体 · Qwen 手写主循环")
install_access_guard(app)
loop = AgentLoop()

INDEX = BASE_DIR / "apps" / "index.html"


@app.get("/", response_class=HTMLResponse)
async def home():
    return INDEX.read_text(encoding="utf-8")


@app.get("/api/health")
async def health():
    return {"status": "ok", "demo_mode": DEMO_MODE, "model": MODEL_MAIN,
            "asr_enabled": ALLOW_ASR, "asr_model": ASR_MODEL, "asr_flag": "ALLOW_ASR",
            "abilities": ["多模态交互", "工具调用", "子智能体调度", "上下文工程"]}


@app.post("/api/upload")
async def upload(files: List[UploadFile] = File(...)):
    """接收白名单内的图片/语音/办公文件，限制数量与大小后保存。"""
    try:
        return {"files": await save_uploads(files)}
    except UploadError as e:
        return JSONResponse({"error": str(e)}, status_code=e.status)


@app.get("/api/audio/{name}")
async def audio_file(name: str):
    """回放已上传音频（仅允许音频扩展名，防路径穿越；需通过访问口令）。"""
    p = safe_upload_path(name)
    if not p or p.suffix.lower() not in AUDIO_EXTS:
        return JSONResponse({"error": "音频不存在"}, status_code=404)
    return FileResponse(str(p), media_type=f"audio/{p.suffix.lower().lstrip('.')}")


@app.get("/api/chart/{name}")
async def chart(name: str):
    """生成图表经访问口令鉴权后返回（不再公开挂载 /static）。"""
    p = chart_file(name)
    if not p:
        return JSONResponse({"error": "图表不存在"}, status_code=404)
    return FileResponse(str(p), media_type="image/png")


@app.post("/api/asr")
async def asr(audio: UploadFile = File(...), upload_only: bool = Form(False)):
    """上传音频 → 校验格式/大小/时长 →（upload_only 为 False 时）ASR 识别。"""
    return await handle_asr(audio, ALLOW_ASR, "ALLOW_ASR", upload_only=upload_only)


@app.post("/api/chat")
async def chat(message: str = Form(""), session_id: str = Form("default"),
               attachments: str = Form("[]")):
    """主对话接口。attachments 为上传文件 saved_name 列表。"""
    try:
        files = json.loads(attachments or "[]")
    except Exception:
        files = []
    attach_text, extra = "", ""
    for name in files:
        p = safe_upload_path(name)
        if not p:
            continue
        ext = p.suffix.lower()
        if ext in (".png", ".jpg", ".jpeg", ".webp", ".bmp"):
            res = understand_image(question=message or "描述这张图片", image_path=str(p))
            attach_text += f"\n[图像理解] {res}"
        elif ext in AUDIO_EXTS:
            res = transcribe_audio(audio_path=str(p), allow_asr=ALLOW_ASR)
            attach_text += f"\n[语音转写] {res}"
        else:
            res = parse_office_file(path=str(p))
            attach_text += f"\n[文件解析:{name}] {res}"
        extra += f" 附件：{name}"
    out = await loop.run((message or "") + extra, session_id, attach_text)
    return JSONResponse(out)


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("apps.server:app", host="127.0.0.1", port=8000, reload=False)
