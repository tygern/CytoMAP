"""Work out new channels from formulas such as ``[CD4] / ([CD8] + 1)``, without running code.

Operations happen in MATLAB's order: powers, signs and ``~``, ``* /``, ``+ -``, comparisons, ``&``
and then ``|``.
"""

import re
from collections.abc import Callable
from typing import Any

import numpy as np

_EACH: dict[str, Callable[..., Any]] = {
    "abs": np.abs,
    "sqrt": np.sqrt,
    "exp": np.exp,
    "log": np.log,
    "log2": np.log2,
    "log10": np.log10,
    "round": lambda values: np.copysign(np.floor(np.abs(values) + 0.5), values),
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
_PAIR: dict[str, Callable[..., Any]] = {"min": np.minimum, "max": np.maximum}
FUNCTIONS = [*_EACH, *_SUMMARY]

_LEVELS: list[dict[str, Callable[[Any, Any], Any]]] = [
    {"|": np.logical_or},
    {"&": np.logical_and},
    {
        "==": np.equal,
        "!=": np.not_equal,
        "<": np.less,
        "<=": np.less_equal,
        ">": np.greater,
        ">=": np.greater_equal,
    },
    {"+": np.add, "-": np.subtract},
    {"*": np.multiply, "/": np.divide},
]
"""Loosest first. Each level works from left to right."""
_COMPARISONS = 2
_SPELLINGS = {
    "||": "|",
    "&&": "&",
    "~=": "!=",
    ".*": "*",
    "./": "/",
    ".^": "^",
    "**": "^",
    "!": "~",
}
_TOKEN = re.compile(
    r"\s*(?:(?P<number>(?:\d+(?:\.(?![*/^])\d*)?|\.\d+)(?:[eE][+-]?\d+)?)|(?P<word>[A-Za-z_]\w*)"
    r"|(?P<sign>\|\||&&|~=|!=|==|<=|>=|\*\*|\.\*|\./|\.\^|[-+*/^<>&|~!(),]))"
)
UNREADABLE = (
    "The equation could not be read. Put channel names in square brackets, such as [CD4] / 2"
)


def names_in(equation: str) -> list[str]:
    """Names in square brackets. They may hold brackets themselves, such as [Area [µm²]]."""
    return list(dict.fromkeys(value for kind, value in _pieces(equation) if kind == "name"))


def evaluate(equation: str, columns: dict[str, np.ndarray], length: int) -> np.ndarray:
    """``columns`` must hold everything in ``names_in(equation)``.

    Infinite and undefined results, such as from dividing by zero, are blank. So is anything worked
    out from a blank value, apart from summaries such as the mean, which leave blanks out.
    """
    if len(equation) > 2000:
        raise ValueError("The equation is too long")
    try:
        with np.errstate(all="ignore"):
            result = _Reader(_pieces(equation), columns).read()
    except RecursionError:
        raise ValueError(UNREADABLE) from None
    return np.broadcast_to(_number(result), length).copy()


def _number(value: Any) -> np.ndarray:
    """True and false count as 1 and 0, and infinity is blank."""
    values = np.asarray(value, dtype=np.float64)
    return np.where(np.isfinite(values), values, np.nan)


def _apply(function: Callable[..., Any], *values: np.ndarray) -> np.ndarray:
    """Blank wherever any of the values is, though NumPy says that blank > 1 is false."""
    result = _number(function(*values))
    return np.where(
        np.any([np.isnan(np.broadcast_to(v, result.shape)) for v in values], axis=0), np.nan, result
    )


def _pieces(equation: str) -> list[tuple[str, str]]:
    pieces = []
    at = 0
    text = equation.rstrip()
    while at < len(text):
        if text[at].isspace():
            at += 1
            continue
        if text[at] == "[":
            depth, end = 0, at
            while end < len(text):
                depth += {"[": 1, "]": -1}.get(text[end], 0)
                end += 1
                if depth == 0:
                    break
            if depth:
                raise ValueError("A square bracket is not closed")
            pieces.append(("name", text[at + 1 : end - 1]))
            at = end
            continue
        found = _TOKEN.match(text, at)
        if not found:
            raise ValueError(UNREADABLE)
        kind = str(found.lastgroup)
        value = found[kind]
        pieces.append((kind, _SPELLINGS.get(value, value) if kind == "sign" else value))
        at = found.end()
    return pieces


class _Reader:
    def __init__(self, pieces: list[tuple[str, str]], columns: dict[str, np.ndarray]) -> None:
        self.pieces, self.columns, self.at = pieces, columns, 0

    def read(self) -> Any:
        value = self.level(0)
        if self.at < len(self.pieces):
            raise ValueError(UNREADABLE)
        return value

    def sign(self) -> str:
        kind, value = self.pieces[self.at] if self.at < len(self.pieces) else ("", "")
        return value if kind == "sign" else ""

    def expect(self, sign: str) -> None:
        if self.sign() != sign:
            raise ValueError(UNREADABLE)
        self.at += 1

    def level(self, number: int) -> Any:
        if number == len(_LEVELS):
            return self.signed()
        value = self.level(number + 1)
        used = 0
        while (sign := self.sign()) in _LEVELS[number]:
            used += 1
            if number == _COMPARISONS and used > 1:
                raise ValueError("Join comparisons with &, such as [CD3] > 1 & [CD3] < 5")
            self.at += 1
            value = _apply(_LEVELS[number][sign], value, self.level(number + 1))
        return value

    def signed(self) -> Any:
        sign = self.sign()
        if sign and sign in "-+~":
            self.at += 1
            value = self.signed()
            if sign == "~":
                return _apply(np.logical_not, value)
            return -value if sign == "-" else value
        return self.power()

    def power(self) -> Any:
        value = self.atom()
        while self.sign() == "^":
            self.at += 1
            direction = 1.0
            while (sign := self.sign()) and sign in "-+":
                direction = -direction if sign == "-" else direction
                self.at += 1
            value = _apply(np.power, value, direction * self.atom())
        return value

    def atom(self) -> Any:
        if self.at >= len(self.pieces):
            raise ValueError(UNREADABLE)
        kind, text = self.pieces[self.at]
        self.at += 1
        if kind == "number":
            return _number(float(text))
        if kind == "name":
            return _number(self.columns[text])
        if kind == "word":
            if self.sign() != "(":
                raise ValueError(f"Put channel names in square brackets: [{text}]")
            return self.call(text)
        if text != "(":
            raise ValueError(UNREADABLE)
        value = self.level(0)
        self.expect(")")
        return value

    def call(self, name: str) -> Any:
        self.expect("(")
        values = [self.level(0)]
        while self.sign() == ",":
            self.at += 1
            values.append(self.level(0))
        self.expect(")")
        if len(values) == 1 and name in _EACH:
            return _apply(_EACH[name], values[0])
        if len(values) == 1 and name in _SUMMARY:
            if np.isnan(values[0]).all():
                return _number(np.nan)
            return _number(_SUMMARY[name](values[0]))
        if len(values) == 2 and name in _PAIR:
            return _apply(_PAIR[name], *values)
        raise ValueError(f"{name}(…) is not available. Use {', '.join(FUNCTIONS)}")
