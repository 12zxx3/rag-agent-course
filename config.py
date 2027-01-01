# -*- coding: utf-8 -*-
"""全局配置。禁用任何 Agent 框架，仅用标准库 + requests 直接调用通义千问 API。"""
import os
from pathlib import Path
from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / ".env")

# 通义千问（阿里云百炼 DashScope）OpenAI 兼容接口
DASHSCOPE_API_KEY = os.getenv("DASHSCOPE_API_KEY", "").strip()
DASHSCOPE_BASE_URL = os.getenv(
    "DASHSCOPE_BASE_URL", "https://dashscope.aliyuncs.com/compatible-mode/v1"
).rstrip("/")
DASHSCOPE_ASR_URL = os.getenv(
    "DASHSCOPE_ASR_URL",
    "https://dashscope.aliyuncs.com/api/v1/services/aigc/multimodal-generation/generation",
)

# ---------------------------------------------------------------------------
# 模型白名单锁（费用安全）：真实调用仅允许白名单内模型，防止误触高价模型扣费
# 用户明确约定：只使用 qwen3.8-flash；其它模型须用户自行开通并显式授权后才能启用。
# ---------------------------------------------------------------------------
ALLOWED_REAL_MODELS = {"qwen3.8-flash"}
MODEL_MAIN = os.getenv("QWEN_MODEL_MAIN", "qwen3.8-flash")    # 主脑：工具调用 + 联网 + 图像
# 图像理解复用主脑（qwen3.8-flash 原生支持图片/视频输入），不再单独调用 VL 模型
MODEL_VL = MODEL_MAIN
MODEL_ASR = os.getenv("QWEN_MODEL_ASR", "qwen-audio-3.1-asr-flash")   # 需授权后才调用
# 两个系统的 ASR 开关相互独立：默认启用（聊天输入栏直接录音识别，不再有页面关闭开关）
# 保留环境变量作为运维级紧急熔断：设为 0 可阻止真实 ASR 调用。
ALLOW_ASR = os.getenv("ALLOW_ASR", "1") == "1"                  # 通用智能体（8000 / app_general.py）
ALLOW_ROBOTICS_ASR = os.getenv("ALLOW_ROBOTICS_ASR", "1") == "1"  # 科研助手（8001 / app_robotics.py）
ASR_MODEL = MODEL_ASR
ASR_TIMEOUT = max(5, min(120, int(os.getenv("ASR_TIMEOUT", "60"))))  # 单次 ASR 超时(秒)
AUDIO_MIN_SEC = 0.3
AUDIO_MAX_SEC = max(1, min(60, int(os.getenv("AUDIO_MAX_SEC", "30"))))  # 音频最长时长(秒)
# 按作业要求：上下文工程仅 Grep + 压缩，不调用 Embedding、不实现向量 RAG
ALLOW_EMBED = False

# 主循环与上下文工程参数
MAX_TURNS = int(os.getenv("AGENT_MAX_TURNS", "8"))            # 单轮对话最多工具轮次
CONTEXT_MAX_CHARS = int(os.getenv("CONTEXT_MAX_CHARS", "4000"))  # 历史超此长度触发压缩
TOP_K = int(os.getenv("RAG_TOP_K", "4"))                      # 检索返回条数
SANDBOX_TIMEOUT = max(1, min(60, int(os.getenv("SANDBOX_TIMEOUT", "15"))))  # Python 沙箱超时(秒)，硬上限 60s
# 线上访问密码与上传限制（本地默认不启用密码；部署时务必在服务器 .env 设置 ACCESS_PASSWORD）
ACCESS_PASSWORD = os.getenv("ACCESS_PASSWORD", "").strip()
UPLOAD_MAX_MB = max(1, min(100, int(os.getenv("UPLOAD_MAX_MB", "20"))))     # 单文件上限(MB)
UPLOAD_MAX_FILES = max(1, min(20, int(os.getenv("UPLOAD_MAX_FILES", "8")))) # 单次请求最多文件数

# 目录
STATIC_DIR = BASE_DIR / "static"
UPLOAD_DIR = BASE_DIR / "uploads"
KNOWLEDGE_DIR = BASE_DIR / "knowledge"
for _d in (STATIC_DIR, UPLOAD_DIR, KNOWLEDGE_DIR / "general"):
    _d.mkdir(parents=True, exist_ok=True)

# 是否离线演示模式：没有 API Key 时自动启用，走完整主循环协议但用本地规则驱动，
# 便于在没有 Key 的环境验证四大能力链路；填入 DASHSCOPE_API_KEY 即无缝切真实模型。
DEMO_MODE = not bool(DASHSCOPE_API_KEY)
