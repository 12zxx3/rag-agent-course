# -*- coding: utf-8 -*-
"""多模态工具：图像理解、语音转写、办公文件解析、图表生成。"""
import json
import re
import threading
import uuid
from pathlib import Path

from config import STATIC_DIR, UPLOAD_DIR, DEMO_MODE

_PLOT_LOCK = threading.Lock()  # matplotlib 全局状态非线程安全：图表生成必须串行化


def _client():
    from core.qwen_client import QwenClient
    return QwenClient()


def _resolve_path(path: str) -> str:
    """模型可能只传文件名，自动到 uploads 目录解析为真实路径。"""
    if not path:
        return ""
    p = Path(path)
    if p.exists():
        return str(p)
    cand = UPLOAD_DIR / Path(path).name
    return str(cand) if cand.exists() else ""


def understand_image(question: str = "", image_path: str = "") -> str:
    """用 qwen3-vl-plus 理解图像；未指定路径时自动取最近上传的图片。"""
    path = _resolve_path(image_path)
    if not path:
        imgs = sorted(UPLOAD_DIR.glob("*"), key=lambda p: p.stat().st_mtime, reverse=True)
        img = next((p for p in imgs if p.suffix.lower() in (".png", ".jpg", ".jpeg", ".webp", ".bmp")), None)
        path = str(img) if img else ""
    if not path or not Path(path).exists():
        return json.dumps({"error": "未找到可理解的图片，请先上传图像文件"}, ensure_ascii=False)
    desc = _client().chat_vision(question, path)
    return json.dumps({"image": Path(path).name, "question": question, "description": desc}, ensure_ascii=False)


def transcribe_audio(note: str = "", audio_path: str = "", allow_asr=None) -> str:
    """用 qwen-audio-3.1-asr-flash 将语音转写为文字；allow_asr 按调用系统独立传入。"""
    path = _resolve_path(audio_path)
    if not path:
        auds = sorted(UPLOAD_DIR.glob("*"), key=lambda p: p.stat().st_mtime, reverse=True)
        aud = next((p for p in auds if p.suffix.lower() in (".wav", ".mp3", ".m4a", ".ogg", ".flac")), None)
        path = str(aud) if aud else ""
    if not path or not Path(path).exists():
        return json.dumps({"error": "未找到音频文件，请先上传语音"}, ensure_ascii=False)
    try:
        text = _client().transcribe(path, allow_asr=allow_asr)
    except Exception:
        return json.dumps({"error": "语音识别服务异常或超时，请检查百炼额度与服务状态"}, ensure_ascii=False)
    return json.dumps({"audio": Path(path).name, "transcript": text}, ensure_ascii=False)


def parse_office_file(path: str = "", note: str = "") -> str:
    """解析常见办公文件格式：pdf / docx / xlsx / pptx / csv / txt。"""
    path = _resolve_path(path)
    if not path:
        files = sorted(UPLOAD_DIR.glob("*"), key=lambda p: p.stat().st_mtime, reverse=True)
        files = [p for p in files if p.is_file() and not p.suffix.lower() in (".png", ".jpg", ".jpeg", ".wav", ".mp3")]
        path = str(files[0]) if files else ""
    if not path or not Path(path).exists():
        return json.dumps({"error": "未找到可解析的办公文件，请先上传"}, ensure_ascii=False)
    p = Path(path)
    ext = p.suffix.lower()
    text = ""
    try:
        if ext == ".pdf":
            try:
                import pymupdf  # PyMuPDF (fitz 新名)
                doc = pymupdf.open(str(p))
                text = "\n".join(page.get_text() for page in doc)
            except ImportError:
                from pypdf import PdfReader
                text = "\n".join(pg.extract_text() or "" for pg in PdfReader(str(p)).pages)
        elif ext == ".docx":
            from docx import Document
            text = "\n".join(par.text for par in Document(str(p)).paragraphs)
        elif ext in (".xlsx", ".xlsm"):
            import openpyxl
            wb = openpyxl.load_workbook(str(p), data_only=True)
            parts = []
            for ws in wb.worksheets:
                parts.append(f"[Sheet: {ws.title}]")
                for row in ws.iter_rows(values_only=True):
                    if any(c is not None for c in row):
                        parts.append("\t".join("" if c is None else str(c) for c in row))
            text = "\n".join(parts)
        elif ext == ".pptx":
            from pptx import Presentation
            prs = Presentation(str(p))
            parts = []
            for i, slide in enumerate(prs.slides, 1):
                lines = [sh.text for sh in slide.shapes if sh.has_text_frame and sh.text.strip()]
                parts.append(f"[第{i}页] " + " | ".join(lines))
            text = "\n".join(parts)
        elif ext in (".csv", ".txt", ".md", ".json"):
            text = p.read_text(encoding="utf-8", errors="ignore")
        else:
            return json.dumps({"error": f"暂不支持格式: {ext}"}, ensure_ascii=False)
    except Exception as e:
        return json.dumps({"error": f"解析失败: {e}"}, ensure_ascii=False)
    summary = text.strip()[:1500]
    return json.dumps({"file": p.name, "format": ext, "chars": len(text),
                       "content_preview": summary}, ensure_ascii=False)


def generate_chart(topic: str = "", data_json: str = "") -> str:
    """用 matplotlib 生成图表并输出到 static 目录，返回可访问 URL（加锁防并发空白/覆盖）。"""
    import numpy as np
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager

    # 唯一文件名 + 绘图锁：避免并发调用互相覆盖或产生空白图
    chart_path = STATIC_DIR / f"chart_{uuid.uuid4().hex[:10]}.png"
    # 云端 Linux 常无中文字体：选不到 CJK 字体时标题/标签降级为 ASCII，避免渲染成方块
    cjk_candidates = ("Microsoft YaHei", "SimHei", "SimSun", "Noto Sans CJK SC",
                      "Noto Sans CJK JP", "WenQuanYi Micro Hei", "Source Han Sans CN",
                      "PingFang SC", "Arial Unicode MS")
    installed = [f.name.lower() for f in font_manager.fontManager.ttflist]
    cjk_font = next((f for f in cjk_candidates if f.lower() in installed), None)
    has_cjk = bool(cjk_font)

    def _label(text, fallback):
        s = str(text or "").strip()[:60]
        if has_cjk:
            return s or fallback
        ascii_only = re.sub(r"[^\x20-\x7e]", " ", s)
        ascii_only = " ".join(ascii_only.split())
        return ascii_only or fallback

    with _PLOT_LOCK:
        plt.rcParams["font.sans-serif"] = [cjk_font, "DejaVu Sans"] if has_cjk else ["DejaVu Sans"]
        plt.rcParams["axes.unicode_minus"] = False
        try:
            if data_json:
                data = json.loads(data_json)
                xs, ys = data.get("x", list(range(len(data.get("y", []))))), data.get("y", [])
                plt.figure(figsize=(8, 4.8))
                plt.plot(xs, ys, marker="o", linewidth=2)
                plt.title(_label(data.get("title") or topic or "数据图表", "Data Chart"))
                plt.xlabel(_label(data.get("xlabel"), "x"))
                plt.ylabel(_label(data.get("ylabel"), "y"))
                plt.grid(alpha=0.3)
            else:
                x = np.linspace(0, 4 * np.pi, 300)
                y = np.sin(x)
                plt.figure(figsize=(8, 4.8))
                plt.plot(x, y, linewidth=2, label="sin(x)")
                plt.title(_label(topic[:40] if topic else "示例图表：正弦曲线", "Example: sine curve"))
                plt.xlabel("x"); plt.ylabel("y"); plt.legend(); plt.grid(alpha=0.3)
            plt.tight_layout()
            plt.savefig(chart_path, dpi=130)
        finally:
            plt.close("all")
    return json.dumps({"chart_url": f"/api/chart/{chart_path.name}", "file": str(chart_path),
                       "title": topic}, ensure_ascii=False)
