"""Work out new channels from formulas such as ``[CD4] / ([CD8] + 1)``, without running code."""

import ast
import operator
import re
from collections.abc import Callable
from typing import Any

import numpy as np

_BINARY: dict[type[ast.operator], Callable[[Any, Any], Any]] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: np.divide,
    ast.Pow: np.power,
    ast.BitAnd: np.logical_and,
    ast.BitOr: np.logical_or,
}
_COMPARE: dict[type[ast.cmpop], Callable[[Any, Any], Any]] = {
    ast.Eq: np.equal,
    ast.NotEq: np.not_equal,
    ast.Lt: np.less,
    ast.LtE: np.less_equal,
    ast.Gt: np.greater,
    ast.GtE: np.greater_equal,
}
_UNARY: dict[type[ast.unaryop], Callable[[Any], Any]] = {
    ast.USub: operator.neg,
    ast.UAdd: lambda value: value,
    ast.Invert: np.logical_not,
    ast.Not: np.logical_not,
}
_EACH: dict[str, Callable[..., Any]] = {
    "abs": np.abs,
    "sqrt": np.sqrt,
    "exp": np.exp,
    "log": np.log,
    "log2": np.log2,
    "log10": np.log10,
    "round": np.round,
    "floor": np.floor,
    "ceil": np.ceil,
}
_SUMMARY: dict[str, Callable[..., Any]] = {
    "min": np.nanmin,
    "max": np.nanmax,
    "mean": np.nanmean,
    "median": np.nanmedian,
    "std": lambda values: np.nanstd(values, ddof=1),
    "sum": np.nansum,
}
_PAIR = {"min": np.minimum, "max": np.maximum}
FUNCTIONS = [*_EACH, *_SUMMARY]


def names_in(equation: str) -> list[str]:
    return list(dict.fromkeys(re.findall(r"\[([^\]]+)\]", equation)))


def evaluate(equation: str, columns: dict[str, np.ndarray], length: int) -> np.ndarray:
    """``columns`` must hold everything in ``names_in(equation)``."""
    names = names_in(equation)
    text = equation
    for i, name in enumerate(names):
        text = text.replace(f"[{name}]", f" column_{i} ")
    # MATLAB's spellings are accepted too.
    for old, new in ((".*", "*"), ("./", "/"), (".^", "^"), ("^", "**"), ("~=", "!=")):
        text = text.replace(old, new)
    if len(text) > 2000:
        raise ValueError("The equation is too long")
    try:
        tree = ast.parse(text.strip(), mode="eval")
        with np.errstate(all="ignore"):
            result = _value(tree.body, {f"column_{i}": columns[n] for i, n in enumerate(names)})
    except (SyntaxError, RecursionError):
        raise ValueError(
            "The equation could not be read. Put channel names in square brackets, such as "
            "[CD4] / 2"
        ) from None
    except (OverflowError, ZeroDivisionError) as error:
        raise ValueError(f"The equation could not be worked out: {error}") from None
    return np.broadcast_to(np.asarray(result, dtype=np.float64), length).copy()


def _value(node: ast.expr, columns: dict[str, np.ndarray]) -> Any:
    match node:
        case ast.Constant(value=bool() | int() | float() as value):
            return float(value)
        case ast.Name(id=name) if name in columns:
            return columns[name]
        case ast.Name(id=name):
            raise ValueError(f"Put channel names in square brackets: [{name}]")
        case ast.UnaryOp(op=op, operand=operand) if type(op) in _UNARY:
            return _UNARY[type(op)](_value(operand, columns))
        case ast.BinOp(left=left, op=op, right=right) if type(op) in _BINARY:
            return _BINARY[type(op)](_value(left, columns), _value(right, columns))
        case ast.Compare(left=left, ops=[op], comparators=[right]) if type(op) in _COMPARE:
            return _COMPARE[type(op)](_value(left, columns), _value(right, columns))
        case ast.Call(func=ast.Name(id=name), args=args, keywords=[]):
            values = [_value(argument, columns) for argument in args]
            if len(values) == 1 and name in _EACH:
                return _EACH[name](values[0])
            if len(values) == 1 and name in _SUMMARY:
                return _SUMMARY[name](values[0])
            if len(values) == 2 and name in _PAIR:
                return _PAIR[name](*values)
            raise ValueError(f"{name}(…) is not available. Use {', '.join(FUNCTIONS)}")
    raise ValueError("The equation can only use numbers, channels, + - * / ^ and comparisons")
