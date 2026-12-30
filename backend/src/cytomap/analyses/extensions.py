"""Load analyses that users wrote themselves, and put them beside the built-in ones."""

import importlib.util
import logging
import sys
from pathlib import Path

from cytomap.analyses.base import REGISTRY

log = logging.getLogger(__name__)
FOLDER = Path.home() / "CytoMAP" / "extensions"


def load_extensions(folder: Path = FOLDER) -> list[str]:
    """Run every .py file in the folder. Returns a message for each that could not be used."""
    problems = []
    files = sorted(folder.glob("*.py")) if folder.is_dir() else []
    for path in files:
        module_name = f"cytomap_extension_{path.stem}"
        before = dict(REGISTRY)
        try:
            spec = importlib.util.spec_from_file_location(module_name, path)
            assert spec and spec.loader
            module = importlib.util.module_from_spec(spec)
            sys.modules[module_name] = module
            spec.loader.exec_module(module)
        except Exception as error:
            log.exception("Extension %s failed", path)
            REGISTRY.clear()
            REGISTRY.update(before)
            problems.append(f"Extension {path.name}: {type(error).__name__}: {error}")
    return problems
