"""Entry point for the packaged app."""

import multiprocessing
import os
import sys
import time
import traceback
from pathlib import Path
from typing import TextIO

LARGEST_LOG = 1_000_000


def open_log(home: Path) -> tuple[TextIO, Path | None]:
    """A file that people can send when asking for help, with earlier messages kept."""
    for folder in (home / "CytoMAP", home):
        path = folder / "log.txt" if folder != home else folder / "CytoMAP log.txt"
        try:
            folder.mkdir(exist_ok=True)
            if path.exists() and path.stat().st_size > LARGEST_LOG:
                path.replace(path.with_name(f"{path.stem} (older).txt"))
            log = path.open("a", encoding="utf-8", buffering=1)
        except OSError:
            continue
        log.write(f"\n{time.strftime('%Y-%m-%d %H:%M:%S')} CytoMAP started\n")
        return log, path
    return open(os.devnull, "w", encoding="utf-8"), None


def start() -> int:
    where, logged = None, sys.stdout is None
    if sys.stdout is None or sys.stderr is None:
        log, where = open_log(Path.home())
        sys.stdout = sys.stdout or log
        sys.stderr = sys.stderr or log
    try:
        from cytomap.cli import main

        main(window=True, logged=logged)
    except SystemExit as stopped:
        if not isinstance(stopped.code, str):
            return stopped.code or 0
        problem = stopped.code
        print(problem, file=sys.stderr)
    except Exception as error:
        problem = str(error)
        traceback.print_exc()
    else:
        return 0
    if "--no-browser" not in sys.argv:
        from tkinter import messagebox

        details = f"\n\nDetails are in {where}" if where else ""
        messagebox.showerror("CytoMAP could not start", problem + details)
    return 1


if __name__ == "__main__":
    multiprocessing.freeze_support()
    sys.exit(start())
