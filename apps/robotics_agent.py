# -*- coding: utf-8 -*-
"""期末课题适配层：RAG-6DPose 复现评测助手（可插拔，内核 core/ 一行未改）。

复用 core/loop.py 的手写主循环，只替换三样东西：
  1) System Prompt（课题人设与评测流程）
  2) 工具注册表（追加 tools/robotics.py 的 7 个专用 Function Call）
  3) 知识库根目录（knowledge/robotics：论文翻译 + 复现进展 PPT）
"""
import json
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional

from config import KNOWLEDGE_DIR, MAX_TURNS
from core.qwen_client import QwenClient, _extract_text
from core.context import ContextEngine
from core.loop import AgentLoop, build_registry
from tools.robotics import build_robotics_registry

ROBOTICS_KB = KNOWLEDGE_DIR / "robotics"

ROBOTICS_SYSTEM = (
    "你是「RAG-6DPose 复现评测助手」，服务于硕士课题：在 T-LESS 数据集"
    "（test_primesense 子集，10252 个目标）上复现 RAG-6DPose（arXiv:2506.18856，"
    "以 SurfEmb 为基线、用 CAD 多模态知识库与 ReSPC 检索增强做 6D 位姿估计），"
    "最终服务于机器人抓取。\n"
    "用户当前已完成示例数据全量推理与抽样可视化（sample_demo），尚未完成三项定量评测："
    "① 真值误差统计（读 scene_gt.json 算平移 mm / 旋转 °）；"
    "② poses[0] 初始位姿与 poses[1] 精修位姿误差分布对比；"
    "③ BOP 正式评测（ADD/ADD-S、平均召回率 AR，与 SurfEmb 基线比较）。\n"
    "你必须主动调用专用工具完成定量计算，不要凭空编造数值；"
    "涉及指标定义、论文结论、基线数值时用 paper_rag 检索课题资料库并给出依据；"
    "复杂评测任务用 delegate_tasks 并发派生子Agent（各自独立上下文）后汇总；"
    "所有回答使用中文，给出明确统计量与图表链接。\n"
    "【强制声明】当前未接入真实 T-LESS 推理结果与 BOP Toolkit，工具默认使用示例数据（sample_demo）。"
    "凡基于示例数据的结论，必须在开头明确写出「示例数据，仅用于功能演示，非真实 T-LESS 复现或 BOP 评测结果」，"
    "平均召回率 AR 等数值须与工具 JSON 返回值完全一致，不得写成真实复现成果，也不得自行编造或改动数值。"
)


def robotics_demo_router(client: "QwenClient", messages: List[Dict[str, Any]],
                         tools: Optional[List[Dict[str, Any]]],
                         enable_search: bool) -> Dict[str, Any]:
    """离线/降级模式下的课题意图路由（与真实模式共用同一 Function Calling 协议）。"""
    user_text = ""
    for m in reversed(messages):
        if m.get("role") == "user":
            user_text = _extract_text(m.get("content"))
            break
    user_text = user_text.split("[附件解析内容]")[0].split("[图像理解]")[0].split("[文件解析")[0].strip()
    tool_names = {t["function"]["name"] for t in (tools or [])}
    tool_results = [m for m in messages if m.get("role") == "tool"]

    # 已有工具结果 → 汇总最终答复
    if tool_results:
        summary = "\n".join(
            f"- [{m.get('name', 'tool')}] {str(m.get('content'))[:900]}"
            for m in tool_results
        )
        return {"role": "assistant", "content":
                "【示例数据，仅用于功能演示｜非真实 T-LESS 复现 / BOP 评测结果】\n"
                "以下为课题专用工具基于示例数据（seed=42）的实际计算结果汇总，"
                "平均召回率等数值与下方 JSON 一致；待接入真实 scene_gt.json 与 BOP Toolkit 后重算：\n\n" + summary}

    t = user_text.lower()
    calls: List[Dict[str, Any]] = []

    def add(name: str, args: Dict[str, Any]):
        if name in tool_names:
            calls.append({
                "id": f"call_{uuid.uuid4().hex[:8]}", "type": "function",
                "function": {"name": name, "arguments": json.dumps(args, ensure_ascii=False)},
            })

    is_lookup = any(k in t for k in ("检索", "论文", "定义", "依据", "怎么算", "资料", "知识库", "原文", "文献"))
    if any(k in t for k in ("完整评测", "全部评测", "一站式", "三项", "整体方案", "并发", "拆解", "子agent", "子智能体")) and not is_lookup:
        add("delegate_tasks", {"task": user_text, "num_subtasks": 3})
    elif any(k in t for k in ("生成样例", "样例数据", "sample", "造数据")):
        add("generate_sample_data", {})
    elif is_lookup or any(k in t for k in ("rag", "指标", "surfemb", "resPC", "方法")):
        add("paper_rag", {"query": user_text})
    elif any(k in t for k in ("bop", "add-s", "adds", "召回率", "正式评测", "基线")):
        add("bop_evaluate", {"pose_index": 1})
    elif any(k in t for k in ("对比", "精修", "初始", "poses[0]", "poses0", "改善", "提升")):
        add("compare_poses", {})
    elif any(k in t for k in ("误差", "平移", "旋转", "统计", "分布", "中位数")):
        add("pose_error_stats", {"pose_index": 1})
    elif any(k in t for k in ("匹配", "真值", "scene_gt", "解析预测", "对齐")):
        add("parse_gt_and_pred", {})
    elif any(k in t for k in ("代码", "脚本", "bop_toolkit", "生成评测")):
        add("codegen_eval", {})
    elif any(k in t for k in ("图片", "识图", "可视化图", "叠加")):
        add("understand_image", {"question": user_text})

    if calls:
        return {"role": "assistant", "content": "", "tool_calls": calls}
    return {"role": "assistant", "content":
            "我是 RAG-6DPose 复现评测助手。可让我：①统计真值误差 ②对比 poses[0]/poses[1] "
            "③跑 BOP 评测与 SurfEmb 基线对比 ④检索论文与复现资料 ⑤并发完成三项评测。"}


class RoboticsAgentLoop(AgentLoop):
    """期末科研智能体：只替换人设/工具/知识库，主循环完全复用 core/loop.py。"""

    def __init__(self, client: Optional[QwenClient] = None):
        c = client or QwenClient(demo_router=robotics_demo_router)
        self.client = c
        self.context = ContextEngine(c, ROBOTICS_KB)
        base = build_registry(c, self.context)
        self.registry = build_robotics_registry(base)
        self.system_prompt = ROBOTICS_SYSTEM
        self.sessions: Dict[str, List[Dict[str, Any]]] = {}
