"""Entry point for the packaged app."""

import multiprocessing
import sys
import traceback
from pathlib import Path

if __name__ == "__main__":
    multiprocessing.freeze_support()
    folder = Path.home() / "CytoMAP"
    folder.mkdir(exist_ok=True)
    if sys.stdout is None or sys.stderr is None:
        # Without a terminal, keep messages in a file that people can send when asking for help.
        log = open(folder / "log.txt", "w", encoding="utf-8", buffering=1)  # noqa: SIM115
        sys.stdout = sys.stdout or log
        sys.stderr = sys.stderr or log

    from cytomap.cli import main

    try:
        main(window=True)
    except Exception:
        traceback.print_exc()
        if "--no-browser" not in sys.argv:
            from tkinter import messagebox

            messagebox.showerror(
                "CytoMAP could not start", f"{sys.exc_info()[1]}\n\nDetails are in {folder}"
            )
        sys.exit(1)
