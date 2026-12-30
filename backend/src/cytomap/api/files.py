"""Browse folders on this computer, since a web page cannot see file locations itself."""

import os
import sys
from pathlib import Path

from cytomap.api.models import FileEntry, FolderListing
from cytomap.io.csv_import import SUFFIXES
from cytomap.io.workspace import SUFFIX

KINDS = {
    **dict.fromkeys((*SUFFIXES, ".txt"), "csv"),
    ".wsp": "flowjo",
    SUFFIX: "workspace",
    **dict.fromkeys((".ims", ".png", ".jpg", ".jpeg", ".tif", ".tiff"), "image"),
}
DRIVES = "drives"
"""Stands for the list of drives on Windows, which has no single top folder."""


def list_folder(path: str | None) -> FolderListing:
    if path == DRIVES and sys.platform == "win32":
        drives = [FileEntry(name=d, path=d, kind="folder") for d in os.listdrives()]
        return FolderListing(path=DRIVES, parent=None, entries=drives)

    folder = Path(path).resolve(strict=True) if path else Path.home()
    entries = []
    with os.scandir(folder) as found:
        for item in found:
            if item.name.startswith((".", "~$")):  # Hidden, or Excel's own.
                continue
            try:
                kind = "folder" if item.is_dir() else KINDS.get(Path(item.name).suffix.lower())
            except OSError:
                continue
            if kind:
                entries.append(
                    FileEntry.model_validate({"name": item.name, "path": item.path, "kind": kind})
                )
    entries.sort(key=lambda entry: (entry.kind != "folder", entry.name.lower()))

    parent: str | None = str(folder.parent)
    if folder.parent == folder:
        parent = DRIVES if sys.platform == "win32" else None
    return FolderListing(path=str(folder), parent=parent, entries=entries)
