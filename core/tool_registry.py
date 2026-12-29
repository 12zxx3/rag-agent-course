# -*- coding: utf-8 -*-
"""Function Call 工具注册表：手写 JSON Schema 定义 + 本地函数分发。"""
import inspect
from typing import Any, Callable, Dict, List


class ToolRegistry:
    def __init__(self):
        self._tools: Dict[str, Dict[str, Any]] = {}   # name -> {schema, func, async}

    def register(self, name: str, description: str, parameters: Dict[str, Any],
                 func: Callable, builtin: bool = False) -> None:
        self._tools[name] = {
            "schema": {
                "type": "function",
                "function": {"name": name, "description": description, "parameters": parameters},
            },
            "func": func,
            "async": inspect.iscoroutinefunction(func),
            "builtin": builtin,   # builtin=True 表示由主循环特殊处理（如联网搜索）
        }

    def schemas(self, names: List[str] = None) -> List[Dict[str, Any]]:
        keys = names if names is not None else list(self._tools)
        return [self._tools[k]["schema"] for k in keys if k in self._tools]

    def has(self, name: str) -> bool:
        return name in self._tools

    def is_builtin(self, name: str) -> bool:
        return self._tools.get(name, {}).get("builtin", False)

    async def call(self, name: str, arguments: Dict[str, Any]) -> str:
        """执行工具，统一把结果转成字符串回填给模型。"""
        import json, traceback
        if name not in self._tools:
            return json.dumps({"error": f"未知工具: {name}"}, ensure_ascii=False)
        func = self._tools[name]["func"]
        try:
            res = await func(**arguments) if self._tools[name]["async"] else func(**arguments)
            if not isinstance(res, str):
                res = json.dumps(res, ensure_ascii=False, default=str)
            return res
        except Exception as e:
            return json.dumps({"error": f"{type(e).__name__}: {e}", "trace": traceback.format_exc()[-500:]},
                              ensure_ascii=False)
