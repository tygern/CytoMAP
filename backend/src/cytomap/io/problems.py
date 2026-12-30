"""Say what went wrong with a file, without technical words."""

import errno
import re
from pathlib import Path

RESERVED = re.compile(
    r"(con|prn|aux|nul|conin\$|conout\$|(?:com|lpt)[\d¹²³])(?=\s*(?:\.|$))", re.IGNORECASE
)
"""Windows keeps these file names for itself, whatever comes after a dot."""


def explain(error: OSError, name: str | None = None) -> str:
    """``name`` is the file that the person asked for, if the error names some other one."""
    if name is None:
        name = Path(error.filename).name if isinstance(error.filename, str | Path) else ""
    name = name or "the file"
    if isinstance(error, PermissionError):
        return f"CytoMAP is not allowed to open or change {name}"
    if isinstance(error, FileNotFoundError):
        return f"{name} no longer exists"
    if error.errno in (errno.ENOSPC, errno.EDQUOT):
        return f"There is not enough space on the disk for {name}"
    if error.errno == errno.EROFS:
        return f"{name} is in a place that cannot be changed"
    if isinstance(error, IsADirectoryError):
        return f"{name} is a folder, not a file"
    if isinstance(error, NotADirectoryError):
        return f"{name} is a file, not a folder"
    return f"{name}: {error.strerror or error}"
