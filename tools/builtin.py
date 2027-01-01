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
BANNED_CALLS = {
    "open", "exec", "eval", "compile", "__import__", "input", "breakpoint",
    "globals", "locals", "vars", "getattr", "setattr", "delattr", "type",
}
BANNED_NAMES = {"__builtins__", "__globals__", "__subclasses__", "__class__", "__mro__", "__base__"}


def _check_ast_safety(code: str):
    """AST 静态安全检查：限制 import 白名单、禁用文件/进程/反射类高危调用与全部双下划线属性。"""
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
        elif isinstance(node, ast.Attribute) and (node.attr.startswith("__") or node.attr in ("__dict__",)):
            # 拦截一切 dunder 属性（含 __dict__ / __loader__ / __subclasses__ 等反射逃逸入口）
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


# calculate 的纯数值白名单：不使用 eval，改由 AST 解释器执行，彻底消除沙箱逃逸
_SAFE_FUNCS = {
    "sqrt": math.sqrt, "sin": math.sin, "cos": math.cos, "tan": math.tan,
    "asin": math.asin, "acos": math.acos, "atan": math.atan,
    "log": math.log, "log10": math.log10, "exp": math.exp,
    "abs": abs, "pow": pow, "round": round,
    "floor": math.floor, "ceil": math.ceil, "factorial": math.factorial,
}
_SAFE_CONSTS = {"pi": math.pi, "e": math.e, "tau": math.tau}


def _safe_eval_expr(node: "ast.AST") -> float:
    """递归解释受限算术 AST：仅数字常量、四则/乘方、一元符号、白名单函数调用。"""
    import operator
    binops = {
        ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
        ast.Div: operator.truediv, ast.FloorDiv: operator.floordiv,
        ast.Mod: operator.mod, ast.Pow: operator.pow,
    }
    if isinstance(node, ast.Expression):
        return _safe_eval_expr(node.body)
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
        return node.value
    if isinstance(node, ast.Name) and node.id in _SAFE_CONSTS:
        return _SAFE_CONSTS[node.id]
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
        v = _safe_eval_expr(node.operand)
        return v if isinstance(node.op, ast.UAdd) else -v
    if isinstance(node, ast.BinOp) and type(node.op) in binops:
        left = _safe_eval_expr(node.left)
        right = _safe_eval_expr(node.right)
        if isinstance(node.op, ast.Pow):
            if abs(right) > 100 or abs(left) > 1e6:
                raise ValueError("乘方指数/底数过大")
        val = binops[type(node.op)](left, right)
        if isinstance(val, (int, float)) and abs(val) > 1e12:
            raise ValueError("计算结果超出安全范围")
        return val
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
        fn = _SAFE_FUNCS.get(node.func.id)
        if fn is None or node.keywords or len(node.args) > 2:
            raise ValueError("不支持的函数调用")
        args = [_safe_eval_expr(a) for a in node.args]
        return fn(*args)
    raise ValueError("仅支持数字、四则运算、括号与白名单数学函数")


def calculate(expression: str) -> str:
    """数值/符号计算：AST 安全算术 + 求和 + 受限 sympy 符号求解（无 eval / 无 sympify 未净化输入）。"""
    import re as _re
    res = {"input": expression}
    expr = (expression or "").strip()
    if len(expr) > 300 or "__" in expr:
        return json.dumps({"error": "表达式过长或含非法字符"}, ensure_ascii=False)
    # 1) AST 安全解释纯数值表达式
    try:
        val = _safe_eval_expr(ast.parse(expr, mode="eval"))
        res["result"] = str(val)
        return json.dumps(res, ensure_ascii=False)
    except Exception:
        pass
    # 2) 求和类：'1 到 100 的和' / '计算 1 到 100 的和'
    #    先剥离中文引导词再整串匹配，且排除含 x/= 的符号表达式，避免误吞方程
    sum_expr = _re.sub(r"^(?:请|帮忙|帮我)?\s*(?:计算|求|算出|求和|算一下|算一算)\s*", "", expr)
    if not _re.search(r"[=xX]", expr):
        m = _re.fullmatch(r"\s*(\d+)\s*(到|至|-|~)\s*(\d+)\s*(?:的?(?:和|求和)|sum)?\s*",
                          sum_expr, _re.I)
        if m:
            a, b = int(m.group(1)), int(m.group(3))
            if b - a > 100000:
                return json.dumps({"error": "求和区间过大"}, ensure_ascii=False)
            res["result"] = sum(range(a, b + 1))
            return json.dumps(res, ensure_ascii=False)
    # 3) 受限 sympy 符号求解：先剥离中文引导词，再做严格字符集白名单校验
    try:
        import sympy as sp
        x = sp.Symbol("x")
        sym_str = _re.sub(r"[\u4e00-\u9fff，。：:？?！!、]", " ", expr.replace("^", "**")).strip()
        # 仅允许数字、变量 x、四则/乘方、括号与空格；杜绝属性、调用、下划线、字符串等
        if not sym_str or not _re.fullmatch(r"[0-9+\-*/().= xX]+", sym_str):
            return json.dumps({"error": "表达式含不受支持的字符，已拒绝解析"}, ensure_ascii=False)
        # 纯数值表达式已在 AST 阶段尝试；剩余纯数值串（如 9**9**9）交给 sympy 可能导致超大整数计算，直接拒绝
        if not ("x" in sym_str.lower() or "=" in sym_str):
            return json.dumps({"error": "纯数值表达式超出安全计算范围"}, ensure_ascii=False)
        if len(sym_str) > 120 or sym_str.count("**") > 3 or any(len(n) > 12 for n in _re.findall(r"\d+", sym_str)):
            return json.dumps({"error": "符号表达式过长或含过大数值，已拒绝"}, ensure_ascii=False)
        if "方程" in expr or ("=" in sym_str and "x" in sym_str):
            m2 = _re.search(r"([0-9+\-*/^().x\s]+)\s*=\s*0", expr.replace("^", "**"))
            if m2:
                sol = sp.solve(sp.sympify(m2.group(1).strip()), x)
                res["result"] = f"x = {sol}"
                return json.dumps(res, ensure_ascii=False)
        if "积分" in expr:
            m2 = _re.search(r"([0-9+\-*/^().x\s]+)", sym_str)
            val = sp.integrate(sp.sympify((m2.group(1) or "x").strip()), x)
            res["result"] = str(val)
            return json.dumps(res, ensure_ascii=False)
        val = sp.sympify(sym_str)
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
