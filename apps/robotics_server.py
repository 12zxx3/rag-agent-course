# -*- coding: utf-8 -*-
"""期末科研智能体 Web 服务（FastAPI）：RAG-6DPose 复现评测助手 + 独立语音开关。"""
import asyncio
import json
from typing import List

from fastapi import FastAPI, File, Form, UploadFile
from fastapi.responses import HTMLResponse, JSONResponse, FileResponse

from config import BASE_DIR, DEMO_MODE, MODEL_MAIN, ALLOW_ROBOTICS_ASR, ASR_MODEL
from core.audio import AUDIO_EXTS, handle_asr
from core.guard import (
    UploadError, chart_file, install_access_guard, safe_data_path, safe_upload_path, save_uploads,
)
from apps.robotics_agent import RoboticsAgentLoop, ROBOTICS_KB
from tools import robotics as rb
from tools.multimodal import parse_office_file, understand_image, transcribe_audio

app = FastAPI(title="RAG-6DPose 复现评测助手 · 硕士课题科研智能体")
install_access_guard(app)
loop = RoboticsAgentLoop()
INDEX = BASE_DIR / "apps" / "robotics.html"


@app.get("/", response_class=HTMLResponse)
async def home():
    return INDEX.read_text(encoding="utf-8")


@app.get("/api/health")
async def health():
    return {
        "status": "ok", "app": "RAG-6DPose 复现评测助手",
        "demo_mode": DEMO_MODE, "model": MODEL_MAIN,
        "asr_enabled": ALLOW_ROBOTICS_ASR, "asr_model": ASR_MODEL,
        "asr_flag": "ALLOW_ROBOTICS_ASR",
        "knowledge": [p.name for p in ROBOTICS_KB.glob("*") if p.is_file()],
        "tools": ["parse_gt_and_pred", "pose_error_stats", "compare_poses",
                  "bop_evaluate", "paper_rag", "codegen_eval", "generate_sample_data"],
        "pending_tasks": ["真值误差统计", "初始/精修定量对比", "BOP 正式评测"],
    }


@app.post("/api/upload")
async def upload(files: List[UploadFile] = File(...)):
    try:
        return {"files": await save_uploads(files)}
    except UploadError as e:
        return JSONResponse({"error": str(e)}, status_code=e.status)


@app.get("/api/audio/{name}")
async def audio_file(name: str):
    """回放已上传音频（防路径穿越；需通过访问口令）。"""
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
    return await handle_asr(audio, ALLOW_ROBOTICS_ASR, "ALLOW_ROBOTICS_ASR", upload_only=upload_only)


@app.post("/api/chat")
async def chat(message: str = Form(""), session_id: str = Form("default"),
               attachments: str = Form("[]")):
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
            res = transcribe_audio(audio_path=str(p), allow_asr=ALLOW_ROBOTICS_ASR)
            attach_text += f"\n[语音转写] {res}"
        else:
            res = parse_office_file(path=str(p))
            attach_text += f"\n[文件解析:{name}] {res}"
        extra += f" 附件：{name}"
    out = await loop.run((message or "") + extra, session_id, attach_text)
    return JSONResponse(out)


@app.post("/api/eval/pipeline")
async def eval_pipeline(gt_path: str = Form(""), pred_path: str = Form("")):
    """一键并发执行三项评测（asyncio.gather），展示子任务并发与汇总。"""
    kw = {}
    for key, val in (("gt_path", gt_path), ("pred_path", pred_path)):
        safe = safe_data_path(val)
        if safe is None:
            return JSONResponse({"error": f"{key} 只允许留空(示例数据)或 data/、uploads/ 目录内的文件路径"}, status_code=400)
        kw[key] = safe
    t0, t1, t2 = await asyncio.gather(
        asyncio.to_thread(rb.pose_error_stats, **kw, pose_index=1),
        asyncio.to_thread(rb.compare_poses, **kw),
        asyncio.to_thread(rb.bop_evaluate, **kw, pose_index=1),
    )
    return JSONResponse({
        "真值误差统计": json.loads(t0),
        "初始精修对比": json.loads(t1),
        "BOP正式评测": json.loads(t2),
    })


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("apps.robotics_server:app", host="127.0.0.1", port=8001, reload=False)
