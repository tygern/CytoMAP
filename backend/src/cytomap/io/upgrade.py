"""Open files from earlier versions, which did not say enough about how regions were found."""

import re
from typing import Any
from uuid import uuid4

import numpy as np

from cytomap.core.sample import AXES, SCAN_NAMES, Sample

RULES = 6
"""Goes up when files do not hold what this version needs to know. Files without it have 1."""

RUNS = re.compile(
    "(UMAP|t-SNE|PHATE|Principal components|TSCAN|(L|Hessian l)ocally linear embedding) [12]"
)
"""What the results of a dimensionality reduction are called unless somebody chose a name."""


def leave_out(manifest: dict[str, Any], file: str) -> list[str]:
    """Take neighbourhoods, regions and models out of a manifest before it is read, whatever they
    hold. Returns a note that lists them."""
    gone = []
    for sample in manifest["samples"]:
        for scan, table in sample.pop("neighbourhoods", {}).items():
            gone.append(f"{SCAN_NAMES[scan]} of {sample['name']} (radius {table['radius']:g})")
        sample["labels"], sample["inputs"] = [], {}
    regions = [model["name"] for model in manifest.pop("models", [])]
    if regions:
        gone.append(f"regions or clusters called {', '.join(regions)}")
    kept = (
        f"{file} was saved by an earlier version of CytoMAP. Its cells, channels, cell types, "
        "surfaces and drawings are here as a new workspace, and the file itself has not changed"
    )
    if not gone:
        return [kept]
    return [
        f"{kept}. These were left out, because that version did not keep enough about how they "
        f"were found, so make them again: {'; '.join(gone)}"
    ]


def correct_cells(samples: list[Sample], rules: int) -> list[str]:
    """Look for channels that cannot be relied on. Returns notes about them."""
    notes, run = [], uuid4().hex
    unknown = set()
    for sample in samples:
        for name in sample.channels:
            # Results from this file are only ever compared with each other.
            if RUNS.fullmatch(name) and sample.runs.get(name, "?") == "?":
                sample.runs[name] = run
                unknown.add(name)
        sample.runs = {name: r for name, r in sample.runs.items() if r != "?"}
        if rules < 3:
            notes += _without_infinity(sample)
            sample.unchecked |= _flags(sample)
    if unknown and len(samples) > 1:
        notes.append(
            f"The file does not say whether {', '.join(sorted(unknown))} was made for all of its "
            "samples together. If not, make it again before comparing them, because the numbers of "
            "separate runs do not mean the same"
        )
    if rules < 3 and any(name not in AXES for sample in samples for name in sample.channels):
        notes.append(
            "Channels made from equations need making again if they compared or divided values "
            "that were blank or infinite. The file does not say which channels were made that way"
        )
    return notes


def _flags(sample: Sample) -> set[str]:
    """Columns that could be whether something is true, where a blank used to be made 0 or 1."""
    return {
        name
        for name, values in sample.channels.items()
        if name not in AXES
        and (known := values[np.isfinite(values)]).size
        and np.isin(known, (0, 1)).all()
    }


def _without_infinity(sample: Sample) -> list[str]:
    changed = [n for n, v in sample.channels.items() if n not in AXES and np.isinf(v).any()]
    for name in changed:
        values = sample.channels[name]
        sample.channels[name] = np.where(np.isinf(values), np.nan, values)
    if not changed:
        return []
    return [
        f"{sample.name}: infinite values of {', '.join(changed)}, such as from dividing by zero, "
        "are now blank, and averages leave them out"
    ]
