"""Safe AST-based arithmetic evaluator for financial calculations."""

import ast
import math
import operator
import re
from collections.abc import Callable, Sequence

from pydantic import BaseModel

_BIN_OPS: dict[type[ast.operator], Callable[[float, float], float]] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}

_UNARY_OPS: dict[type[ast.unaryop], Callable[[float], float]] = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
}

_SAFE_FUNCS: dict[str, Callable[..., float]] = {
    "abs": abs,
    "round": round,
    "min": min,
    "max": max,
}

_MAX_EXPONENT = 100.0
_IDENT_SANITIZE_RE = re.compile(r"[^a-zA-Z0-9_]+")


class CalculationSpec(BaseModel):
    """Single arithmetic calculation requested by the generator LLM."""

    label: str
    expr: str
    description: str = ""


class CalculationResult(BaseModel):
    """Evaluated outcome of a `CalculationSpec`."""

    label: str
    expr: str
    result: float | None = None
    error: str | None = None
    description: str = ""


def _eval_node(node: ast.AST, variables: dict[str, float]) -> float:
    if isinstance(node, ast.Expression):
        return _eval_node(node.body, variables)

    if isinstance(node, ast.Constant):
        if isinstance(node.value, bool) or not isinstance(node.value, (int, float)):
            raise TypeError(f"Unsupported constant in expression: {node.value!r}")
        val = float(node.value)
        if not math.isfinite(val):
            raise ValueError(f"Non-finite constant: {val}")
        return val

    if isinstance(node, ast.Name):
        if node.id not in variables:
            raise ValueError(f"Unknown variable '{node.id}' in expression")
        return float(variables[node.id])

    if isinstance(node, ast.UnaryOp):
        op_fn = _UNARY_OPS.get(type(node.op))
        if op_fn is None:
            raise ValueError(f"Disallowed unary operator: {type(node.op).__name__}")
        val = op_fn(_eval_node(node.operand, variables))
        if not math.isfinite(val):
            raise ValueError("Non-finite unary result")
        return float(val)

    if isinstance(node, ast.BinOp):
        op_fn = _BIN_OPS.get(type(node.op))
        if op_fn is None:
            raise ValueError(f"Disallowed binary operator: {type(node.op).__name__}")
        left = _eval_node(node.left, variables)
        right = _eval_node(node.right, variables)
        if isinstance(node.op, (ast.Div, ast.FloorDiv, ast.Mod)) and right == 0.0:
            raise ValueError("Division by zero")
        if isinstance(node.op, ast.Pow) and abs(right) > _MAX_EXPONENT:
            raise ValueError(f"Exponent {right} exceeds safety limit {_MAX_EXPONENT}")
        val = float(op_fn(left, right))
        if not math.isfinite(val):
            raise ValueError("Non-finite binary result")
        return val

    if isinstance(node, ast.Call):
        if not isinstance(node.func, ast.Name) or node.keywords:
            raise ValueError("Only simple positional calls to allowed math functions are permitted")
        func = _SAFE_FUNCS.get(node.func.id)
        if func is None:
            raise ValueError(f"Disallowed function call: {node.func.id}")
        if not node.args:
            raise ValueError(f"Function '{node.func.id}' requires at least one argument")
        args = [_eval_node(arg, variables) for arg in node.args]
        if node.func.id == "round" and len(args) == 2:
            val = float(round(args[0], int(args[1])))
        else:
            val = float(func(*args))
        if not math.isfinite(val):
            raise ValueError("Non-finite function result")
        return val

    raise ValueError(f"Disallowed syntax node: {type(node).__name__}")


def safe_eval_expr(expr: str, variables: dict[str, float] | None = None) -> float:
    """Safely evaluate an arithmetic expression string using a strict AST whitelist."""
    cleaned = expr.strip()
    if not cleaned:
        raise ValueError("Empty expression")
    try:
        tree = ast.parse(cleaned, mode="eval")
    except SyntaxError as exc:
        raise ValueError(f"Invalid expression syntax: {exc.msg}") from exc
    return _eval_node(tree, dict(variables or {}))


def evaluate_calculations(specs: Sequence[CalculationSpec]) -> list[CalculationResult]:
    """Evaluate calculation steps in order, binding prior labels for chained formulas."""
    variables: dict[str, float] = {}
    results: list[CalculationResult] = []

    for spec in specs:
        try:
            value = safe_eval_expr(spec.expr, variables)
            results.append(
                CalculationResult(
                    label=spec.label,
                    expr=spec.expr,
                    result=value,
                    description=spec.description,
                )
            )
            raw_label = spec.label.strip()
            if raw_label.isidentifier():
                variables[raw_label] = value
            normalized_label = _IDENT_SANITIZE_RE.sub("_", raw_label).strip("_")
            if normalized_label and normalized_label.isidentifier():
                variables[normalized_label] = value
        except (TypeError, ValueError, ZeroDivisionError, OverflowError) as exc:
            results.append(
                CalculationResult(
                    label=spec.label,
                    expr=spec.expr,
                    result=None,
                    error=str(exc),
                    description=spec.description,
                )
            )

    return results
