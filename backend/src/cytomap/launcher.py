"""A small window that keeps CytoMAP running, reopens it in the browser and quits it."""

import tkinter as tk
import webbrowser
from collections.abc import Callable
from tkinter import messagebox

from cytomap.project import Project


def reason_to_stay(unsaved: bool, busy: bool) -> str:
    """What to ask before quitting, or blank if nothing would be lost."""
    lost = ["An analysis is still running, and will be stopped."] if busy else []
    lost += ["Your unsaved changes will be lost."] if unsaved else []
    return " ".join([*lost, "Quit anyway?"]) if lost else ""


def show_window(url: str, project: Project, busy: Callable[[], bool]) -> None:
    window = tk.Tk()
    window.title("CytoMAP")
    window.resizable(False, False)

    def open_browser() -> None:
        webbrowser.open(url)

    def leave() -> None:
        question = reason_to_stay(project.unsaved, busy())
        if not question or messagebox.askokcancel("Quit CytoMAP", question):
            window.destroy()

    tk.Label(window, text="CytoMAP is running", font=("", 16, "bold")).pack(padx=40, pady=(20, 4))
    tk.Label(window, text="It opens in your web browser. Keep this window open.").pack(padx=40)
    buttons = tk.Frame(window)
    buttons.pack(pady=20)
    tk.Button(buttons, text="Open CytoMAP", command=open_browser).pack(side="left", padx=6)
    tk.Button(buttons, text="Quit", command=leave).pack(side="left", padx=6)

    window.protocol("WM_DELETE_WINDOW", leave)
    if window.tk.call("tk", "windowingsystem") == "aqua":
        # The macOS menu and Dock icon have their own ways to quit and reopen.
        window.createcommand("tk::mac::Quit", leave)
        window.createcommand("tk::mac::ReopenApplication", open_browser)
    window.after(300, open_browser)
    window.mainloop()
