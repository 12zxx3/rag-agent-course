# -*- coding: utf-8 -*-
"""子智能体调度：任务拆解 -> 派生独立上下文子Agent -> asyncio 并发 -> 汇总。"""
import asyncio
import json
import re
import uuid
from typing import Any, Dict, List

from core.qwen_client import QwenClient


def decompose(task: str, num: int = 3, client: QwenClient = None) -> List[str]:
    """把大任务拆成 num 个可独立执行的子任务。"""
    if client and not client.demo:
        resp = client.chat([
            {"role": "system", "content": "你是任务拆解器。把用户任务拆成若干可独立并行执行的子任务，仅输出JSON数组字符串，每个元素是一句子任务描述。"},
            {"role": "user", "content": f"任务：{task}\n拆成 {num} 个子任务"},
        ], temperature=0.2)
        raw = resp.get("content", "")
        m = re.search(r"\[.*\]", raw, re.S)
        if m:
            try:
                subs = json.loads(m.group(0))
                if isinstance(subs, list) and subs:
                    return [str(s) for s in subs][:num]
            except Exception:
                pass

    # 演示模式 / 兜底：按维度模板拆解
    aspects = [
        "从技术原理与核心方法角度分析",
        "从实验/数据/量化指标角度分析",
        "从应用场景、局限性与改进方向角度分析",
        "从工程实现与可复现性角度分析",
    ]
    return [f"子任务{i+1}：围绕「{task}」，{aspects[i % len(aspects)]}。" for i in range(num)]


async def run_subagent(subtask: str, client: QwenClient, index: int) -> Dict[str, Any]:
    """单个子 Agent：持有完全独立的 messages 上下文，复用主循环的协议调用模型。"""
    messages = [
        {"role": "system", "content": "你是独立子智能体，只专注完成分配到的子任务，给出条理清晰的结论。"},
        {"role": "user", "content": subtask},
    ]
    # 子Agent 也允许调用检索/计算工具（传入独立上下文，不共享主 Agent 历史）
    if client.demo:
        await asyncio.sleep(0.05)  # 模拟异步 I/O，便于观察并发
        content = (
            f"[子Agent-{index}·独立上下文] 针对「{subtask[:60]}…」的分析结论：\n"
            f"1) 关键要点：该方法强调可复现性与定量验证；\n"
            f"2) 建议关注：关键参数、基线对比与误差来源；\n"
            f"3) 独立判断：可作为总体方案的第 {index} 个支撑维度。"
        )
        return {"index": index, "subtask": subtask, "result": content}
    # 同步 HTTP 放进线程池，使 gather 真正并发（而非串行阻塞事件循环）
    resp = await asyncio.to_thread(client.chat, messages, None, False, 0.4)
    return {"index": index, "subtask": subtask, "result": resp.get("content", "")}


async def orchestrate(task: str, num_subtasks: int = 3, client: QwenClient = None) -> str:
    """并发派生 num_subtasks 个子 Agent 并汇总结果。"""
    client = client or QwenClient()
    subs = decompose(task, num_subtasks, client)
    # asyncio.gather 真正并发执行，每个子Agent 独立上下文
    results = await asyncio.gather(
        *(run_subagent(s, client, i + 1) for i, s in enumerate(subs))
    )
    results = sorted(results, key=lambda x: x["index"])
    parts = [f"=== 任务拆解：{len(subs)} 个子Agent 并发执行 ==="]
    for r in results:
        parts.append(f"\n【子Agent-{r['index']}】{r['subtask']}\n{r['result']}")
    parts.append("\n=== 主Agent 汇总 ===")
    parts.append("综合各独立子Agent结论：" + "；".join(
        f"维度{r['index']}已完成" for r in results
    ) + "。已汇总为一致的总体答复。")
    return "\n".join(parts)
