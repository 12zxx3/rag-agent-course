# -*- coding: utf-8 -*-
"""上下文工程：Grep 关键词匹配 + 上下文压缩（不调用 Embedding，不实现向量 RAG）。"""
import re
from pathlib import Path
from typing import Any, Dict, List, Tuple

from config import KNOWLEDGE_DIR, CONTEXT_MAX_CHARS, TOP_K


def _load_docs(root: Path) -> List[Tuple[str, str]]:
    """加载知识目录里的纯文本资料（txt/md/csv），返回 (相对路径, 文本)。"""
    docs = []
    exts = {".txt", ".md", ".csv", ".json", ".log"}
    for p in sorted(root.rglob("*")):
        if p.is_file() and p.suffix.lower() in exts:
            try:
                docs.append((str(p.relative_to(root)), p.read_text(encoding="utf-8", errors="ignore")))
            except Exception:
                continue
    return docs


def _chunk(text: str, size: int = 400, overlap: int = 80) -> List[str]:
    """按字符滑动窗口切块。"""
    text = re.sub(r"\n{3,}", "\n\n", text).strip()
    if not text:
        return []
    chunks, i = [], 0
    while i < len(text):
        chunks.append(text[i:i + size])
        if i + size >= len(text):
            break
        i += size - overlap
    return chunks


class ContextEngine:
    def __init__(self, client, knowledge_root: Path = None):
        self.client = client
        self.root = knowledge_root or KNOWLEDGE_DIR

    def grep_search(self, query: str, top_k: int = TOP_K) -> List[Dict[str, Any]]:
        """方式一：关键词（Grep 风格）匹配，命中数打分。"""
        kws = [k for k in re.split(r"[\s，。？！,?.!；;：:]+", query) if len(k) >= 2]
        if not kws:
            kws = [query.strip()]
        hits = []
        for name, text in _load_docs(self.root):
            for idx, ch in enumerate(_chunk(text)):
                score = sum(ch.lower().count(k.lower()) for k in kws)
                if score > 0:
                    hits.append({"source": name, "chunk_id": idx, "score": score, "text": ch})
        hits.sort(key=lambda x: x["score"], reverse=True)
        return hits[:top_k]

    def retrieve(self, query: str, mode: str = "grep", top_k: int = TOP_K) -> str:
        """仅 Grep 关键词检索（兼容保留 mode 参数，忽略非 grep 值；不调用 Embedding）。"""
        hits = self.grep_search(query, top_k)
        if not hits:
            return "知识库中未检索到相关片段。"
        return "\n\n".join(
            f"[{i+1}] 来源 {h['source']}#{h['chunk_id']} (score={h['score']})\n{h['text']}"
            for i, h in enumerate(hits)
        )

    @staticmethod
    def estimate_chars(messages: List[Dict[str, Any]]) -> int:
        total = 0
        for m in messages:
            c = m.get("content")
            total += len(c) if isinstance(c, str) else len(str(c))
        return total

    def compress(self, messages: List[Dict[str, Any]], threshold: int = CONTEXT_MAX_CHARS) -> List[Dict[str, Any]]:
        """上下文压缩：历史超阈值时，把较早的多轮对话摘要成一条 system 记忆。"""
        if self.estimate_chars(messages) <= threshold:
            return messages
        # 保留 system 与最近 4 条，其余折叠为摘要
        head = [m for m in messages if m.get("role") == "system"]
        body = [m for m in messages if m.get("role") != "system"]
        keep = body[-4:]
        old = body[:-4]
        dialogue = "\n".join(
            f"{m.get('role')}: {(m.get('content') if isinstance(m.get('content'), str) else str(m.get('content')))[:300]}"
            for m in old
        )
        if self.client.demo:
            summary = f"【演示模式·上下文压缩】已折叠 {len(old)} 条历史消息，要点：{dialogue[:300]}"
        else:
            summary = self.client.chat(
                [{"role": "system", "content": "把以下对话压缩为简洁要点，保留关键事实与结论。"},
                 {"role": "user", "content": dialogue}],
                temperature=0.1,
            ).get("content", "")
        memory = {"role": "system", "content": f"[对话历史摘要]\n{summary}"}
        return head + [memory] + keep
