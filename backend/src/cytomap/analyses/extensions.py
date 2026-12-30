"""Load analyses that users wrote themselves, and put them beside the built-in ones."""

import importlib.util
import logging
import re
import sys
from pathlib import Path

import orjson

from cytomap.analyses.base import REGISTRY
from cytomap.io.problems import explain

log = logging.getLogger(__name__)
PREFIX = "cytomap_extension_"
FOLDER = Path.home() / "CytoMAP" / "extensions"


def load_extensions(folder: Path = FOLDER) -> list[str]:
    """Run every .py file in the folder. Returns a message for each that could not be used."""
    problems = []
    try:
        files = sorted(folder.glob("*.py")) if folder.is_dir() else []
    except OSError as error:
        return [f"The extensions folder could not be read: {explain(error)}"]
    for path in files:
        module_name = PREFIX + re.sub(r"\W", "_", path.stem)
        before = dict(REGISTRY)
        try:
            spec = importlib.util.spec_from_file_location(module_name, path)
            assert spec and spec.loader
            module = importlib.util.module_from_spec(spec)
            sys.modules[module_name] = module
            spec.loader.exec_module(module)
            for key in REGISTRY.keys() - before.keys():
                # A form that cannot be made would otherwise stop every other analysis appearing.
                orjson.dumps(REGISTRY[key].options.model_json_schema())
        except KeyboardInterrupt:
            raise
        except BaseException as error:  # Even sys.exit() must not stop CytoMAP opening.
            log.exception("Extension %s failed", path)
            sys.modules.pop(module_name, None)
            REGISTRY.clear()
            REGISTRY.update(before)
            problems.append(f"Extension {path.name}: {type(error).__name__}: {error}")
    return problems
