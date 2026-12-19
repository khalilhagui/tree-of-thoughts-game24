from __future__ import annotations

import ast
import operator
from collections import Counter
from dataclasses import dataclass
from fractions import Fraction

_ALLOWED_OPERATORS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
}


@dataclass(frozen=True)
class ValidationResult:
    valid: bool
    reason: str
    value: Fraction | None = None


def validate_expression(expression: str, numbers: list[int | str], target: int = 24) -> ValidationResult:
    """Check safe arithmetic, exact input-number use, and equality to target."""
    try:
        tree = ast.parse(expression, mode="eval")
    except (SyntaxError, ValueError):
        return ValidationResult(False, "invalid_expression")

    used: list[str] = []

    def evaluate(node: ast.AST) -> Fraction:
        if isinstance(node, ast.Expression):
            return evaluate(node.body)
        if isinstance(node, ast.Constant) and type(node.value) is int:
            used.append(str(node.value))
            return Fraction(node.value)
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
            value = evaluate(node.operand)
            return value if isinstance(node.op, ast.UAdd) else -value
        if isinstance(node, ast.BinOp) and type(node.op) in _ALLOWED_OPERATORS:
            left, right = evaluate(node.left), evaluate(node.right)
            if isinstance(node.op, ast.Div) and right == 0:
                raise ZeroDivisionError
            return _ALLOWED_OPERATORS[type(node.op)](left, right)
        raise ValueError("unsupported syntax")

    try:
        value = evaluate(tree)
    except ZeroDivisionError:
        return ValidationResult(False, "division_by_zero")
    except (ValueError, TypeError, OverflowError):
        return ValidationResult(False, "invalid_expression")

    expected = [str(int(number)) for number in numbers]
    if Counter(used) != Counter(expected):
        return ValidationResult(False, "number_usage_mismatch", value)
    if value != Fraction(target):
        return ValidationResult(False, "wrong_result", value)
    return ValidationResult(True, "valid", value)
