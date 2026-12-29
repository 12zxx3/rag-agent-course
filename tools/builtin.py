# -*- coding: utf-8 -*-
"""内置 Function Call 工具：本地 Python 沙箱执行、数值计算、联网搜索。"""
import ast
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
import uuid
from pathlib import Path

from config import SANDBOX_TIMEOUT, DEMO_MODE, STATIC_DIR

# 允许导入的安全科学计算/标准库白名单；其余导入（os/sys/subprocess/socket 等）一律拒绝
ALLOWED_IMPORTS = {
    "math", "cmath", "numpy", "np", "scipy", "sympy", "pandas", "matplotlib",
    "random", "statistics", "itertools", "functools", "collections", "decimal",
    "fractions", "datetime", "json", "re", "string", "heapq", "bisect", "copy",
    "array", "typing", "dataclasses", "enum",
}
BANNED_CALLS = {"open", "exec", "eval", "compile", "__import__", "input", "breakpoint"}
BANNED_NAMES = {"__builtins__", "__globals__", "__subclasses__", "__class__", "__mro__", "__base__"}


def _check_ast_safety(code: str):
    """AST 静态安全检查：限制 import 白名单、禁用文件/进程/反射类高危调用。"""
    try:
        tree = ast.parse(code)
    except SyntaxError as e:
        return f"语法错误: {e}"
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for a in node.names:
                if a.name.split(".")[0] not in ALLOWED_IMPORTS:
                    return f"沙箱禁止导入模块: {a.name}"
        elif isinstance(node, ast.ImportFrom):
            mod = (node.module or "").split(".")[0]
            if mod not in ALLOWED_IMPORTS:
                return f"沙箱禁止 from-import: {node.module}"
        elif isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            if node.func.id in BANNED_CALLS:
                return f"沙箱禁止调用: {node.func.id}()"
        elif isinstance(node, ast.Name) and node.id in BANNED_NAMES:
            return f"沙箱禁止访问: {node.id}"
        elif isinstance(node, ast.Attribute) and node.attr.startswith("__") and node.attr.endswith("__"):
            if node.attr in BANNED_NAMES:
                return f"沙箱禁止属性: {node.attr}"
    return None


def run_python(code: str, timeout: int = SANDBOX_TIMEOUT) -> str:
    """在隔离临时工作目录执行 Python 代码：超时 + 独立目录 + AST 安全白名单 + Agg 后端。"""
    violation = _check_ast_safety(code)
    if violation:
        return json.dumps({"error": violation}, ensure_ascii=False)
    timeout = max(1, min(int(timeout), SANDBOX_TIMEOUT))  # 上限受全局配置约束
    workdir = tempfile.mkdtemp(prefix="agent_sandbox_")
    script = Path(workdir) / "main.py"
    script.write_text(code, encoding="utf-8")
    env = os.environ.copy()
    env["MPLBACKEND"] = "Agg"
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    try:
        proc = subprocess.run(
            [sys.executable, "-I", str(script)],
            cwd=workdir, capture_output=True, text=True, timeout=timeout, env=env,
            encoding="utf-8", errors="replace",
        )
        # 生成的图表复制回 static 目录，供前端通过鉴权接口 /api/chart/ 访问
        urls = []
        for p in sorted(Path(workdir).glob("*.png")):
            dst = STATIC_DIR / f"sandbox_{uuid.uuid4().hex[:8]}.png"
            shutil.copyfile(p, dst)
            urls.append(f"/api/chart/{dst.name}")
        out = {"stdout": proc.stdout.strip(), "stderr": proc.stderr.strip()[-800:],
               "returncode": proc.returncode, "chart_urls": urls,
               "sandbox": {"timeout_s": timeout, "isolated_cwd": True, "ast_whitelist": True}}
        return json.dumps(out, ensure_ascii=False)
    except subprocess.TimeoutExpired:
        return json.dumps({"error": f"代码执行超过 {timeout}s 超时限制，已强制终止"}, ensure_ascii=False)
    finally:
        shutil.rmtree(workdir, ignore_errors=True)


def calculate(expression: str) -> str:
    """数值/符号计算：支持算术、求和、方程、微积分、矩阵。"""
    import numpy as np
    res = {"input": expression}
    # 1) 尝试用受限 eval 做纯数值表达式
    safe_globals = {
        "__builtins__": {}, "math": math, "np": np,
        "sqrt": math.sqrt, "sin": math.sin, "cos": math.cos, "pi": math.pi,
        "e": math.e, "sum": sum, "range": range, "abs": abs, "pow": pow,
    }
    expr = expression.strip()
    try:
        val = eval(expr, safe_globals, {})  # 受限 builtins
        res["result"] = str(val)
        return json.dumps(res, ensure_ascii=False)
    except Exception:
        pass
    # 2) 求和类：'1 到 100 的和'
    import re
    m = re.search(r"(\d+)\s*(到|至|-|~)\s*(\d+)\s*的?(和|求和|sum)?", expr)
    if m:
        a, b = int(m.group(1)), int(m.group(3))
        res["result"] = sum(range(a, b + 1))
        return json.dumps(res, ensure_ascii=False)
    # 3) 交给 sympy 符号求解
    try:
        import sympy as sp
        x = sp.Symbol("x")
        if "方程" in expr or "=" in expr and "x" in expr:
            eq_str = re.sub(r"^.*?[:：]", "", expr).replace("=", "-(")  # 粗解析
            # 常规：解方程 x**2-4=0
            m2 = re.search(r"([\d\s\+\-\*/\^\.x]+)\s*=\s*0", expr)
            if m2:
                sol = sp.solve(sp.sympify(m2.group(1).replace("^", "**")), x)
                res["result"] = f"x = {sol}"
                return json.dumps(res, ensure_ascii=False)
        if "积分" in expr:
            m2 = re.search(r"([\d\s\+\-\*/\^\.x]+)", expr)
            val = sp.integrate(sp.sympify((m2.group(1) or "x").replace("^", "**")), x)
            res["result"] = str(val)
            return json.dumps(res, ensure_ascii=False)
        val = sp.sympify(expr.replace("^", "**"))
        res["result"] = str(sp.N(val))
        return json.dumps(res, ensure_ascii=False)
    except Exception as e:
        res["error"] = f"表达式无法解析: {e}"
        return json.dumps(res, ensure_ascii=False)


def web_search(query: str) -> str:
    """联网搜索工具。真实模式由主循环开启千问内置 enable_search；
    此工具用于显式声明搜索意图，并在演示模式返回可验证的占位结果。"""
    if DEMO_MODE:
        return json.dumps({
            "mode": "demo",
            "query": query,
            "note": "演示模式：真实模式下主循环会对 qwen3.8-flash 设置 enable_search=True，调用千问内置联网搜索并返回实时结果。",
        }, ensure_ascii=False)
    return json.dumps({
        "mode": "qwen_builtin_search",
        "query": query,
        "note": "已由主循环通过 enable_search=True 启用通义千问内置联网搜索，实时检索结果已随模型回复给出。",
    }, ensure_ascii=False)
