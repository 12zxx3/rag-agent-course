# -*- coding: utf-8 -*-
"""线上安全守卫：简单访问密码 + 上传白名单/大小/数量限制 + 路径穿越防护。

访问密码是单用户简单口令（非多用户认证系统）：未设置 ACCESS_PASSWORD 时全部放行，
便于本地离线演示；线上部署务必在服务器 .env 设置强口令，并配合 HTTPS。
"""
import hashlib
import hmac
import logging
import re
import time
import uuid
from collections import defaultdict
from pathlib import Path
from typing import List, Optional

from fastapi import Form, Request
from fastapi.responses import HTMLResponse, JSONResponse

from config import (
    BASE_DIR, STATIC_DIR, ACCESS_PASSWORD, UPLOAD_DIR, UPLOAD_MAX_FILES, UPLOAD_MAX_MB,
)

COOKIE_NAME = "ac_auth"
LOGIN_MAX_FAILS = 5       # 同一 IP 在窗口内最多失败次数
LOGIN_WINDOW_SEC = 300    # 失败计数窗口(秒)
_login_failures = defaultdict(list)
CHART_NAME_RE = re.compile(r"^(?:chart|sandbox|pose_err|compare|bop_ar)_[A-Za-z0-9_-]+\.png$")
_SECRET_PATTERNS = [
    re.compile(r"sk-[A-Za-z0-9_\-]{12,}"),
    re.compile(r"(?i)(DASHSCOPE_API_KEY|ACCESS_PASSWORD|api_key|password)\s*[=:]\s*[^\s,\"']+"),
    re.compile(r"data:audio/[A-Za-z0-9.+\-]+;base64,[A-Za-z0-9+/=]{24,}"),
]


class SensitiveFilter(logging.Filter):
    """日志脱敏：屏蔽密钥、访问口令与音频 base64 内容。"""
    def filter(self, record: logging.LogRecord) -> bool:
        msg = record.getMessage()
        clean = msg
        for pat in _SECRET_PATTERNS:
            clean = pat.sub("[REDACTED]", clean)
        if clean != msg:
            record.msg = clean
            record.args = ()
        return True
ALLOWED_UPLOAD_EXTS = {
    ".png", ".jpg", ".jpeg", ".webp", ".bmp",
    ".wav", ".mp3", ".m4a", ".ogg", ".flac",
    ".pdf", ".docx", ".xlsx", ".xlsm", ".pptx",
    ".csv", ".txt", ".md", ".json",
}
CHUNK = 65536

LOGIN_HTML = """<!DOCTYPE html><html lang="zh-CN"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>访问验证</title>
<style>body{margin:0;min-height:100vh;display:grid;place-items:center;background:#f6f7f9;
font:14px/1.6 -apple-system,"Microsoft YaHei",sans-serif;color:#1f2329}
.card{background:#fff;border:1px solid #e5e6eb;border-radius:12px;padding:28px 32px;width:340px}
h2{margin:0 0 6px;font-size:18px}p{margin:0 0 18px;color:#646a73;font-size:12px}
input{width:100%;box-sizing:border-box;padding:10px;border:1px solid #e5e6eb;border-radius:8px;font:inherit}
button{width:100%;margin-top:12px;padding:10px;border:0;border-radius:8px;background:#185fa5;
color:#fff;cursor:pointer;font:inherit}#err{color:#c2410c;font-size:12px;margin-top:10px;min-height:18px}</style>
</head><body><div class="card"><h2>需要访问密码</h2><p>本服务已开启口令保护，请输入部署时设置的访问密码。</p>
<input id="pw" type="password" placeholder="访问密码" autofocus>
<button onclick="login()">进入</button><div id="err"></div></div>
<script>async function login(){const p=document.getElementById('pw').value;
const r=await fetch('/api/login',{method:'POST',body:new URLSearchParams({password:p})});
if(r.ok){location.reload()}else{const d=await r.json();document.getElementById('err').textContent=d.error||'验证失败';}}
document.getElementById('pw').onkeydown=e=>{if(e.key==='Enter')login()};</script></body></html>"""


class UploadError(Exception):
    """上传校验失败（返回 400 / 413）。"""
    def __init__(self, msg: str, status: int = 400):
        super().__init__(msg)
        self.status = status


def _token() -> str:
    return hashlib.sha256(("agent-course-access:" + ACCESS_PASSWORD).encode("utf-8")).hexdigest()


def _is_https(request: Request) -> bool:
    proto = (request.headers.get("x-forwarded-proto") or "").split(",")[0].strip().lower()
    return request.url.scheme == "https" or proto == "https"


def _client_ip(request: Request) -> str:
    xff = (request.headers.get("x-forwarded-for") or "").split(",")[0].strip()
    return xff or (request.client.host if request.client else "unknown")


def install_log_sanitizer():
    """给 root / uvicorn 日志器挂载脱敏过滤器，杜绝密钥、口令与音频内容入日志。"""
    flt = SensitiveFilter()
    for name in ("", "uvicorn", "uvicorn.access", "uvicorn.error", "agent.audio"):
        lg = logging.getLogger(name)
        if not any(isinstance(f, SensitiveFilter) for f in lg.filters):
            lg.addFilter(flt)


def install_access_guard(app):
    """给 FastAPI app 挂载访问密码中间件、登录限流与 /api/login、/api/logout 路由。"""
    install_log_sanitizer()

    @app.post("/api/login")
    async def login(password: str = Form(""), request: Request = None):
        if not ACCESS_PASSWORD:
            return {"ok": True, "protected": False}
        ip = _client_ip(request)
        now = time.monotonic()
        fails = [t for t in _login_failures[ip] if now - t < LOGIN_WINDOW_SEC]
        _login_failures[ip] = fails
        if len(fails) >= LOGIN_MAX_FAILS:
            retry = max(1, int(LOGIN_WINDOW_SEC - (now - fails[0])))
            return JSONResponse(
                {"error": f"登录失败次数过多，请 {retry} 秒后再试"},
                status_code=429, headers={"Retry-After": str(retry)},
            )
        if not hmac.compare_digest(password, ACCESS_PASSWORD):
            fails.append(now)
            logging.getLogger("agent.guard").warning("login_failed ip=%s count=%d", ip, len(fails))
            return JSONResponse({"error": "访问密码错误"}, status_code=401)
        _login_failures.pop(ip, None)
        resp = JSONResponse({"ok": True, "protected": True})
        resp.set_cookie(COOKIE_NAME, _token(), httponly=True, samesite="lax",
                        secure=_is_https(request), max_age=7 * 86400, path="/")
        return resp

    @app.post("/api/logout")
    async def logout():
        resp = JSONResponse({"ok": True})
        resp.delete_cookie(COOKIE_NAME, path="/")
        return resp

    @app.middleware("http")
    async def guard(request: Request, call_next):
        if not ACCESS_PASSWORD:
            return await call_next(request)
        path = request.url.path
        # /api/health 仅返回运行状态，放行供监控与验收；生成图表经 /api/chart/* 需登录
        if path in ("/api/login", "/api/logout", "/api/health"):
            return await call_next(request)
        tok = request.cookies.get(COOKIE_NAME, "") or request.headers.get("X-Access-Token", "")
        if hmac.compare_digest(tok, _token()):
            return await call_next(request)
        if path.startswith("/api/"):
            return JSONResponse({"error": "需要访问密码，请先登录"}, status_code=401)
        return HTMLResponse(LOGIN_HTML, status_code=200)


async def save_uploads(files) -> List[dict]:
    """校验扩展名/数量/大小并流式保存，超限立即清理，避免磁盘打满。"""
    if len(files) > UPLOAD_MAX_FILES:
        raise UploadError(f"单次最多上传 {UPLOAD_MAX_FILES} 个文件", 400)
    max_bytes = UPLOAD_MAX_MB * 1024 * 1024
    saved = []
    for f in files:
        orig = Path(f.filename or "file").name  # 去掉客户端路径，防穿越
        ext = Path(orig).suffix.lower()
        if ext not in ALLOWED_UPLOAD_EXTS:
            raise UploadError(f"不支持的文件类型 {ext or '(无扩展名)'}；允许：{', '.join(sorted(ALLOWED_UPLOAD_EXTS))}", 400)
        name = f"{uuid.uuid4().hex[:8]}{ext}"
        dest = UPLOAD_DIR / name
        size = 0
        try:
            with dest.open("wb") as out:
                while True:
                    chunk = await f.read(CHUNK)
                    if not chunk:
                        break
                    size += len(chunk)
                    if size > max_bytes:
                        raise UploadError(f"文件 {orig} 超过 {UPLOAD_MAX_MB} MB 上限", 413)
                    out.write(chunk)
            saved.append({"saved_name": name, "orig_name": orig,
                          "path": str(dest), "size": size})
        except Exception:
            dest.unlink(missing_ok=True)
            raise
    return saved


def safe_data_path(path: str) -> Optional[str]:
    """评测用真值/预测路径白名单：仅允许留空(样例)或 data/、uploads/ 内文件。"""
    if not path or not path.strip():
        return ""
    try:
        p = Path(path).resolve()
    except Exception:
        return None
    for root in ((BASE_DIR / "data").resolve(), UPLOAD_DIR.resolve()):
        try:
            p.relative_to(root)
            return str(p)
        except ValueError:
            pass
    return None


def safe_upload_path(name: str) -> Optional[Path]:
    """把附件名解析为 uploads 目录内的合法路径；非法或穿越返回 None。"""
    if not name or "/" in name or "\\" in name or ".." in name:
        return None
    p = UPLOAD_DIR / Path(name).name
    if p.suffix.lower() not in ALLOWED_UPLOAD_EXTS:
        return None
    return p if p.is_file() else None


def chart_file(name: str) -> Optional[Path]:
    """生成图片白名单解析：只允许固定前缀的 png，且必须位于 static/ 或其 robotics/ 子目录。"""
    if not CHART_NAME_RE.fullmatch(name or ""):
        return None
    for base in (STATIC_DIR, STATIC_DIR / "robotics"):
        p = (base / name).resolve()
        if p.parent == base.resolve() and p.is_file():
            return p
    return None
